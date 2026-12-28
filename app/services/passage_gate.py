"""Keep a fact only if one passage holds it and names its system (pure, no I/O).

Runs in the worker after the per-pass merge and before the graph import, so it
covers every source of a value (LLM, table overlay, post-processing).

A passage is split into rows and sentences. The one that holds the value must
name this system and no other. If it names no system, one of these must hold:
- the whole passage names this system and no other (a table row under a heading);
- the last sentence before it that names a system opens with this one, and names
  no other;
- the passage names no system, and the document is about this one only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from typing import TYPE_CHECKING, Any

from app.services.enum_support import scan_type_is_stated
from app.services.number_support import clear_cache, supports

if TYPE_CHECKING:
    from collections.abc import Iterable

# A value of one property on more than this many systems waits for a person.
MAX_SYSTEMS_SHARING_A_VALUE = 5

_ALIAS_PROPERTIES = (
    "aliases",
    "nomenclature",
    "name",
    "display_name",
    "designation",
    "dieqp",
)
_ENUM_TEXT_FIELDS = ("scan_type",)
# Rows and sentences. The full stop of an abbreviation before a number
# ("approx. 45") ends neither; before a designation ("10 min. 9M38") it does,
# since "min." is then the unit that closed the sentence.
_ABBREVIATIONS = ("approx", "ca", "max", "min", "no", "fig", "ок", "прибл", "макс", "мин")
_NOT_ABBREVIATION = "".join(rf"(?<!(?i:\b{a}\.))" for a in _ABBREVIATIONS)
_SEGMENT_RE = re.compile(
    rf"\n+|;\s+|(?<=[.!?])"
    rf"(?:{_NOT_ABBREVIATION}(?<!(?i:e\.g\.))|(?!\s+\d)|(?=\s+\d+[^\W\d_]{{1,3}}\d))"
    r"\s+(?=[^\W_a-zа-я])"
)
# What may stand before the name that a sentence opens with: a bullet, an article.
_OPENING_RE = re.compile(r"[\W_]*(?:the\s+)?[\W_]*", re.I)
# A designation, perhaps of a system nobody extracted: letters and digits.
_DESIGNATION_RE = re.compile(r"(?=[\w\-]*\d)(?=[\w\-]*[A-ZА-ЯЁ])[\w\-]+")
# A document about one system names it in at least this share of its passages.
_MAIN_SUBJECT_SHARE = 0.25
_CYRILLIC_WORD_RE = re.compile(r"[А-Яа-яЁё]+")
# Russian designations are written in Latin by transliteration: С-75 is S-75.
_TRANSLITERATION = str.maketrans(
    {
        "а": "a",
        "б": "b",
        "в": "v",
        "г": "g",
        "д": "d",
        "е": "e",
        "ё": "e",
        "ж": "zh",
        "з": "z",
        "и": "i",
        "й": "y",
        "к": "k",
        "л": "l",
        "м": "m",
        "н": "n",
        "о": "o",
        "п": "p",
        "р": "r",
        "с": "s",
        "т": "t",
        "у": "u",
        "ф": "f",
        "х": "kh",
        "ц": "ts",
        "ч": "ch",
        "ш": "sh",
        "щ": "shch",
        "ъ": "",
        "ы": "y",
        "ь": "",
        "э": "e",
        "ю": "yu",
        "я": "ya",
    }
)
# Lower-case one-letter Russian words, which are not designation letters.
_PREPOSITIONS = frozenset("авикосу")


def _fold(text: str) -> str:
    """Casefold, writing Cyrillic in Latin letters so the two forms of a name meet."""

    def latin(match: re.Match[str]) -> str:
        word = match.group()
        if word in _PREPOSITIONS and match.string[match.end() : match.end() + 1].isspace():
            return word
        return word.casefold().translate(_TRANSLITERATION)

    return _CYRILLIC_WORD_RE.sub(latin, text).casefold()


def _own_name(entity) -> str:
    return " ".join(str(v) for v in entity.identity.identity_tuple)


def _squash(name: str) -> str:
    return re.sub(r"[\W_]+", "", _fold(name))


def _names(entity, former: Iterable[str] = ()) -> set[str]:
    """Every name the entity goes by; *former* are names the merge replaced."""
    raw: list[str] = [_own_name(entity), *former]
    for key in _ALIAS_PROPERTIES:
        value = entity.properties.get(key)
        values = value if isinstance(value, list) else [value]
        for item in values:
            if isinstance(item, str):
                raw.extend(item.split(" / "))
    return {n.strip() for n in raw if len(_squash(n)) > 1}


def _former_names(identity_aliases: dict) -> dict[Any, list[str]]:
    """final identity -> the names canonicalization replaced with it."""
    from app.services.extraction_merge import _resolve_identity_alias

    former: dict[Any, list[str]] = {}
    for old in identity_aliases:
        final = _resolve_identity_alias(old, identity_aliases)
        former.setdefault(final, []).append(" ".join(str(v) for v in old.identity_tuple))
    return former


def _name_pattern(name: str) -> tuple[str, re.Pattern[str]]:
    """Match *name* however its parts are spaced or quoted: SA-2, SA 2, "SA"2.

    Also returns its longest part: a text without it cannot match, which is far
    cheaper to test than running the pattern.
    """
    parts = re.findall(r"[^\W\d_]+|\d+", _fold(name))
    between = r"""[\s\-‐-―./()\[\]«»"'“”‘’]*"""
    pattern = re.compile(r"(?<![^\W_])" + between.join(map(re.escape, parts)) + r"(?![^\W_])")
    return max(parts, key=len), pattern


@dataclass
class _Index:
    """Every name of every entity, to tell which systems a text names."""

    patterns: list[tuple[str, re.Pattern[str], frozenset[int]]]
    systems: list[str]
    listed: list[set[str]]  # every name each entity bears
    _found: dict[str, list[tuple[int, frozenset[int]]]] = dataclass_field(default_factory=dict)

    @classmethod
    def build(cls, names: list[set[str]], own_names: list[str]) -> _Index:
        """*names* holds the names of each entity, *own_names* its own one.

        A name that is some entity's own belongs to those entities only, not to
        the others that list it as an alias.
        """
        spellings: dict[str, set[str]] = {}
        owners: dict[str, set[int]] = {}
        for index, entity_names in enumerate(names):
            for name in entity_names:
                spellings.setdefault(_squash(name), set()).add(name)
                owners.setdefault(_squash(name), set()).add(index)
        systems = [_squash(name) for name in own_names]
        patterns: list[tuple[str, re.Pattern[str], frozenset[int]]] = []
        for key in sorted(owners):
            ids = frozenset({i for i in owners[key] if systems[i] == key} or owners[key])
            # "Bluejay" and "Blue Jay" squash alike but match different texts.
            found = {}
            for spelling in sorted(spellings[key]):
                anchor, pattern = _name_pattern(spelling)
                found[pattern.pattern] = (anchor, pattern, ids)
            patterns.extend(found.values())
        return cls(patterns, systems, [{_squash(n) for n in group} for group in names])

    def is_about(self, named: list[frozenset[int]], owner: int) -> bool:
        """True iff a text naming *named* can only be about *owner*.

        One name must be the owner's alone (a shared alias does not say which
        system is meant), and every other must be the owner too or a system whose
        own name the owner lists -- a second record of the same system.
        """
        if not any(owner in ids and self.one_system(ids) for ids in named):
            return False
        return all(
            owner in ids or any(self.systems[i] in self.listed[owner] for i in ids) for ids in named
        )

    def one_system(self, ids: frozenset[int]) -> bool:
        """True iff *ids* are all records of the same system."""
        return len({self.systems[i] for i in ids}) == 1

    def mentions(self, text: str) -> list[frozenset[int]]:
        """One owner set per name found; a longer name hides the ones inside it."""
        return [ids for _, ids in self._spans(text)]

    def subject(self, segment: str, before: list[frozenset[int]]) -> list[frozenset[int]]:
        """The systems the text after *segment* is about; *before* was so until it.

        Only a name that opens the segment is its subject. One further on ("it
        replaced the Alpha-1") leaves the subject unknown, which is no system.
        """
        opening = _OPENING_RE.match(segment)
        start = opening.end() if opening else 0
        spans = self._spans(segment)
        if spans:
            first = min(at for at, _ in spans)
            return self.mentions(segment) if first <= len(_fold(segment[:start])) else []
        return [] if _DESIGNATION_RE.match(segment, start) else before

    def _spans(self, text: str) -> list[tuple[int, frozenset[int]]]:
        if text not in self._found:
            self._found[text] = self._search(text)
        return self._found[text]

    def _search(self, text: str) -> list[tuple[int, frozenset[int]]]:
        folded = _fold(text)
        spans = [
            (m.start(), m.end(), ids)
            for anchor, pattern, ids in self.patterns
            if anchor in folded
            for m in pattern.finditer(folded)
        ]
        spans.sort(key=lambda s: s[0] - s[1])
        kept: list[tuple[int, int, frozenset[int]]] = []
        for start, end, ids in spans:
            if all(end <= s or start >= e for s, e, _ in kept):
                kept.append((start, end, ids))
        return [(start, ids) for start, _, ids in kept]


def _attributed(passages, index: _Index, owner: int, holds) -> tuple[str, str] | None:
    """First (chunk_id, segment) where ``holds(segment, passage)`` is about *owner*.

    ``passages`` are (chunk_id, text, mentions) that name *owner*, or that name no
    system in a document about *owner* only.
    """
    for chunk_id, passage, whole in passages:
        if not holds(passage, passage):
            continue
        sole = not whole or index.is_about(whole, owner)
        subject: list[frozenset[int]] = []
        for segment in _SEGMENT_RE.split(passage):
            named = index.mentions(segment)
            subject = index.subject(segment, subject)
            if not holds(segment, passage):
                continue
            if index.is_about(named or subject, owner) or (not named and sole):
                return chunk_id, segment.strip()
    return None


def _main_subject(entities, index: _Index, scanned, naming: dict[int, list]) -> set[int]:
    """The records of the only system of its type that the document speaks of."""
    kinds: dict[str, set[str]] = {}
    for i in naming:
        kinds.setdefault(entities[i].identity.entity_type, set()).add(index.systems[i])
    return {
        i
        for i, passages in naming.items()
        if len(kinds[entities[i].identity.entity_type]) == 1
        and len(passages) >= _MAIN_SUBJECT_SHARE * len(scanned)
    }


def _holder(field: str, value: Any):
    """The test a passage must pass for this property, or None if it is not gated."""
    if field == "confidence" or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return lambda text, passage: supports(value, field, text, context=passage)
    if field in _ENUM_TEXT_FIELDS and isinstance(value, str):
        return lambda text, _passage: scan_type_is_stated(value, text)
    return None


def drop_own_designations(entities) -> None:
    """Remove a ``nomenclature`` that only repeats the entity's own name.

    A naming rule, not a passage check, so it applies in either gate mode.
    """
    for entity in entities:
        value = entity.properties.get("nomenclature")
        if not isinstance(value, str):
            continue
        own = _squash(_own_name(entity))
        kept = _without(value, own)
        if kept == value:
            continue
        if not kept:
            del entity.properties["nomenclature"]
            entity.field_evidence.pop("nomenclature", None)
            continue
        entity.properties["nomenclature"] = kept
        rows = entity.field_evidence.get("nomenclature", [])
        for row in list(rows):
            if isinstance(row.value, str):
                row.value = _without(row.value, own)
                if not row.value:
                    rows.remove(row)


def _without(value: str, own: str) -> str:
    """The " / "-joined designations of ``value`` other than ``own``."""
    return " / ".join(part for part in value.split(" / ") if _squash(part) != own)


# Passage ids listed per held record, enough to find the source.
_CHUNKS_PER_RECORD = 5


def _diagnose(passages, holds) -> tuple[str, list[str]]:
    """Why nothing supports the value, and the passages worth reading."""
    if not passages:
        return "system_not_named", []
    with_value = [chunk_id for chunk_id, text, _ in passages if holds(text, text)]
    if with_value:
        return "value_not_tied_to_system", with_value
    return "value_not_in_naming_passages", [chunk_id for chunk_id, _, _ in passages]


def _held(
    entity,
    field: str,
    reason: str,
    detail: str | None = None,
    chunk_ids: Iterable[str] = (),
) -> dict[str, Any]:
    """Remove the property and describe it well enough for a person to judge."""
    record = {
        "entity_type": entity.identity.entity_type,
        "name": _own_name(entity),
        "field": field,
        "value": entity.properties.pop(field),
        "reason": reason,
        # Every pass that saw the entity, not only the one that gave this value.
        "entity_passes": sorted(entity.pass_origins),
    }
    if detail:
        record["detail"] = detail
    rows = entity.field_evidence.pop(field, None) or []
    chunk_ids = list(chunk_ids) or [r.chunk_id for r in rows if r.chunk_id]
    record["chunk_ids"] = chunk_ids[:_CHUNKS_PER_RECORD]
    # Extractor rows have no chunk id yet, so keep the document elements cited.
    elements = dict.fromkeys(ref for r in rows for ref in (r.self_refs or [r.element_uid]) if ref)
    if elements:
        record["cited_elements"] = list(elements)[:_CHUNKS_PER_RECORD]
    cited = next((r for r in rows if r.snippet), None)
    if cited:
        # A verified row is the gate's own passage, not the extractor's citation.
        record["supporting_text" if cited.verified else "cited_text"] = cited.snippet[:300]
        if cited.page is not None:
            record["cited_page"] = cited.page
    return record


def apply_passage_gate(merged, passages: dict[str, str]) -> list[dict[str, Any]]:
    """Remove unsupported values and relations from *merged*; return what was held.

    ``passages`` maps chunk_id to chunk text for the document being merged.
    """
    try:
        return _apply(merged, passages)
    finally:
        clear_cache()  # the number matcher caches the document's text


def _apply(merged, passages: dict[str, str]) -> list[dict[str, Any]]:
    from app.services.extraction_merge import FieldEvidenceRow

    entities = merged.entities
    former = _former_names(merged.identity_aliases)
    names = [_names(e, former.get(e.identity, ())) for e in entities]
    index = _Index.build(names, [_own_name(e) for e in entities])
    held: list[dict[str, Any]] = []
    # Each passage is searched for names once; a system is then looked for only
    # in the passages that name it.
    scanned = [(cid, text, index.mentions(text)) for cid, text in passages.items()]
    naming: dict[int, list] = {}
    for entry in scanned:
        for owner in set().union(*entry[2]):
            naming.setdefault(owner, []).append(entry)
    unnamed = [entry for entry in scanned if not entry[2]]
    main = _main_subject(entities, index, scanned, naming)
    kept: dict[tuple[str, str, Any], list[Any]] = {}

    for owner, entity in enumerate(entities):
        candidates = naming.get(owner, []) + (unnamed if owner in main else [])
        for field, value in list(entity.properties.items()):
            holds = _holder(field, value)
            if holds is None:
                continue
            found = _attributed(candidates, index, owner, holds)
            if found is None:
                why = _diagnose(naming.get(owner, ()), holds)
                held.append(_held(entity, field, "no_supporting_passage", *why))
                continue
            chunk_id, segment = found
            entity.field_evidence[field] = [
                FieldEvidenceRow(
                    chunk_id=chunk_id,
                    snippet=segment[:300],
                    element_uid=None,
                    value=value,
                    document_id=merged.document_id,
                    verified=True,
                )
            ]
            if isinstance(value, (int, float)):
                kept.setdefault((entity.identity.entity_type, field, value), []).append(entity)

    for (_, field, _), sharing in kept.items():
        if len(sharing) > MAX_SYSTEMS_SHARING_A_VALUE:
            held.extend(_held(e, field, "repeated_on_many_systems") for e in sharing)

    held.extend(_gate_edges(merged, names, naming, index))
    # Last: a designation equal to the own name still helped to find passages.
    drop_own_designations(entities)
    return held


def _uncount(merged, edge, reason: str) -> None:
    """Move a held relation from accepted to rejected in the per-pass counts."""
    for pass_name in edge.pass_origins:
        counts = merged.per_pass_edge_metrics.get(pass_name)
        if counts is None:
            continue
        # A pass counts every emission, and may have emitted this one repeatedly.
        moved = min(edge.emissions.get(pass_name, 1), counts.accepted)
        counts.accepted -= moved
        counts.rejected += moved
        counts.rejections_by_reason[reason] = counts.rejections_by_reason.get(reason, 0) + moved


def _gate_edges(
    merged,
    names: list[set[str]],
    naming: dict[int, list],
    index: _Index,
) -> list[dict[str, Any]]:
    from app.services.extraction_merge import RelationshipRejectionReason

    position = {e.identity: i for i, e in enumerate(merged.entities)}
    held: list[dict[str, Any]] = []
    edges = []
    for edge in merged.edges:
        a, b = position.get(edge.from_identity), position.get(edge.to_identity)
        if a is None or b is None:
            edges.append(edge)
            continue
        source, target = merged.entities[a], merged.entities[b]
        # An alias only means "the same thing" within one type: a radar may
        # bear the name that is also a missile's reporting name.
        same_type = source.identity.entity_type == target.identity.entity_type
        if (
            a == b
            or same_type
            and (
                _squash(_own_name(target)) in map(_squash, names[a])
                or _squash(_own_name(source)) in map(_squash, names[b])
            )
        ):
            reason = RelationshipRejectionReason.SELF_RELATION.value
        elif not any(_names_both(index, mentions, a, b) for _, _, mentions in naming.get(a, ())):
            reason = "no_passage_names_both_ends"
        else:
            edges.append(edge)
            continue
        _uncount(merged, edge, reason)
        held.append(
            {
                "rel_type": edge.rel_type,
                "from_type": source.identity.entity_type,
                "to_type": target.identity.entity_type,
                "passes": sorted(edge.pass_origins),
                "chunk_ids": [c for c, _, _ in naming.get(a, ())][:_CHUNKS_PER_RECORD],
                "from": _own_name(source),
                "to": _own_name(target),
                "reason": reason,
            }
        )
    merged.edges = edges
    return held


def _names_both(index: _Index, mentions: list[frozenset[int]], a: int, b: int) -> bool:
    """Two different names, one for each end, each meaning a single system."""
    mentions = [ids for ids in mentions if index.one_system(ids)]
    return any(
        a in first and b in second
        for i, first in enumerate(mentions)
        for j, second in enumerate(mentions)
        if i != j
    )
