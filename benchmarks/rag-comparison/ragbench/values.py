# Copied unchanged but for its imports from agentic-mmdp, commit 8084c5de (2026-12-25),
# packages/evaluation/src/mmdp_eval/values.py. Do not edit: the stored figures rest on it.
"""Values read from claim text by code (spec §7.3; plan Ruling 6; PR reviews E and round 4).

Code finds no fact stated and decides no forbidden number (owner decisions of 2026-11-27): the
judge decides every fact, and every forbidden number, whose pool holds a claim. Code reads
claim text for three things only: a forbidden string, which counts wherever it stands as a
whole word (`string_matches`); a judge's `states` for a string or set fact, which stands only
when the value is written in its claims (`value_written`); and the fact text the judge reads
(`fact_text`, `forbidden_text`, `num_text`, and `key_text` for a line of an answer key).
"""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Sequence

from ragbench.benchmark import (
    Fact,
    ForbiddenNumber,
    ForbiddenString,
    KeyEntry,
    NumberFact,
    SetFact,
    StatementFact,
    StringFact,
)

_DASHES = dict.fromkeys([*range(0x2010, 0x2016), 0x2212], "-")
_SPACE = re.compile(r"\s+")


def _normalize(text: str) -> str:
    """NFKC, ASCII digits, ASCII dashes and single spaces; the case is kept (`MHz` vs `mHz`)."""
    text = unicodedata.normalize("NFKC", text)
    text = "".join(str(d) if not ch.isascii() and (d := unicodedata.decimal(ch, None)) is not None
                   else ch for ch in text)
    return _SPACE.sub(" ", text.translate(_DASHES)).strip()


def normalize_text(text: str) -> str:
    """NFKC; every Unicode decimal digit to ASCII; U+2010-U+2015 and U+2212 to `-`; every white
    space to one space; case-folded."""
    return _normalize(text).casefold()


def _contains(value: str, text: str) -> bool:
    needle = normalize_text(value)
    return bool(needle) and re.search(rf"(?<!\w){re.escape(needle)}(?!\w)",
                                      normalize_text(text)) is not None


def string_matches(fact: StringFact | ForbiddenString, text: str) -> bool:
    """Whether `text` holds the fact's value as a whole word, after `normalize_text`."""
    return _contains(fact.value, text)


_ALNUM = re.compile(r"[^\W_]+")

# The value check (rounds 5-9) reasons about tokens of the normalized text (`normalize_text`:
# NFKC, case-folded). A token is a run of characters that continue an identifier: letters,
# digits, marks (M*), format characters (Cf) and connector punctuation (Pc) other than `_`.
# A mark NFKC or case folding produced is content like any other (`İ5` is `i̇5`, never `I-5`).
_SENTENCE_STOPS = frozenset(".!?:;\u2026")
_CLOSERS = frozenset(")]}\"\u201d,")
_OPENERS = frozenset("([{\"\u201c\u2018'")


def _continues(ch: str) -> bool:
    """Whether `ch` continues an identifier (is part of a token)."""
    if ch == "_":
        return False
    return ch.isalnum() or unicodedata.category(ch)[0] == "M" or unicodedata.category(ch) in (
        "Cf", "Pc")


def _is_join(ch: str) -> bool:
    """`-`, `_`, `.` and every Unicode dash (category Pd)."""
    return ch in "-_." or unicodedata.category(ch) == "Pd"


def _tokens(text: str) -> tuple[list[str], list[str]]:
    """The tokens of `text` and the separators around them: `seps[k]` stands before token k,
    and `seps[-1]` after the last."""
    tokens, seps, current, sep = [], [], "", ""
    for ch in text:
        if _continues(ch):
            if not current:
                seps.append(sep)
                sep = ""
            current += ch
        else:
            if current:
                tokens.append(current)
                current = ""
            sep += ch
    if current:
        tokens.append(current)
    seps.append(sep)
    return tokens, seps


def _inner(sep: str, own: str) -> bool:
    """Whether `sep` may stand inside the value where the value writes `own`: the value's own
    separator, white space, or a run of joins (never a sentence stop) with white space around
    it (`x-y`, `x - y`, `X axis`, `X__Y`, `x–y`; never `X. Y`, `X…Y`)."""
    if sep == own:
        return True
    core = sep.strip()
    return not core or (all(_is_join(c) for c in core) and "." not in core)


_SINGLE_QUOTES = "'\u2018\u2019"
# What may write a prime: after white space it still marks the identifier (`Z5 ′`), and a
# value's own prime is one of them (`Z5′` is written `Z5'` too; round 10)
_PRIME_MARKS = frozenset("'\u2019\u2032\u2033\u2034\u2035\u2036\u2037")
_MODIFIER_PRIMES = frozenset("\u02b9\u02ba\u02c8\u02ca\u02cb")
_PRIME_EQUAL = {"'": "\u2032"}  # an ASCII apostrophe in a value's edge or a text is a prime
# What a value's edge may hold that is not content: white space and sentence punctuation
_PLAIN_EDGE = frozenset(" .!?:;,\u2026)]}\"\u201c\u201d([{\u2018")


def _after(sep: str, rest: list[str], seps: list[str], quoted: bool = False) -> bool:
    """Whether what follows a matched value ends it: `sep` is what stands after it, `rest` the
    tokens after it and `seps[k]` what stands before `rest[k + 1]`; `quoted` says a single
    quote opens right before the value (`'P-15'`). The value ends at the text's end; at white
    space, unless only joins and white space lie between it and more letters or digits
    (`Z5 -0`, `Z5 . 0`) or the next token starts with a mark or format character NFKC split
    off (`Z5´0`); at a closing bracket, quote or comma, or a sentence stop, that the end or a
    boundary follows; at the possessive `'s`; at a closing single quote when one opened it;
    and at `/` before a letter (`Z5/C5`). A join, a prime (`Z5'`, `Z5′`), a bracket opening
    right after it (`Z5[0]`, `Z5(1)`), a stop glued to more (`Z5.0`, `Z5:0`) and any other
    character continue it."""
    nxt = rest[0] if rest else None
    if not sep:
        return nxt is None
    ch = sep[0]
    if ch.isspace():
        tail = sep.lstrip()
        if not tail:  # the next token must not start with what NFKC may have split off
            return nxt is None or not (unicodedata.category(nxt[0])[0] == "M"
                                       or unicodedata.category(nxt[0]) in ("Cf", "Pc")
                                       or nxt[0] in _MODIFIER_PRIMES)
        if tail[0] in _PRIME_MARKS:  # `Z5 ′`: a primed identifier, unless a quote closes
            if quoted and tail[0] in _SINGLE_QUOTES:
                return _after(tail, rest, seps, quoted)
            return _quoted_prose(tail, rest, seps)  # `Z5 'the delay timer'.`
        if _is_join(tail[0]):  # a stop is one only right after the value (`Z5.`, not `Z5 .`)
            return nxt is None or not all(_is_join(c) or c.isspace() for c in tail)
        return True  # a word's boundary: `C-Pol (circular)`, `Z5 = 3`
    if ch in _SENTENCE_STOPS or ch in _CLOSERS:
        tail = sep.lstrip("".join(_SENTENCE_STOPS | _CLOSERS))
        return (not tail and nxt is None) or (bool(tail) and _after(tail, rest, seps))
    if ch in "'\u2019" and sep == ch and nxt == "s":  # the possessive `'s`
        return _after(seps[1] if len(seps) > 1 else "", rest[1:], seps[1:])
    if ch in _SINGLE_QUOTES and quoted:  # the quote that closes `'P-15'`
        tail = sep[1:]
        return (not tail and nxt is None) or (bool(tail) and _after(tail, rest, seps))
    if ch == "/" and sep == "/" and nxt is not None:  # `Z5/C5`, never `Z5/0`
        return nxt[0].isalpha()
    return False


def _quoted_prose(tail: str, rest: list[str], seps: list[str]) -> bool:
    """Whether the quote `tail` opens after white space is quoted prose, not a prime: an
    opening `'` or `‘` right before a word, closed by `'` or `’` later in the same sentence
    (no `.`, `!`, `?` or `…` before it), the closing quote not followed by a letter or digit
    (round 11: `Z5 'the delay timer'.`)."""
    if tail not in ("'", "\u2018") or not rest:
        return False
    after = "".join(tok + sep for tok, sep in zip(rest, seps[1:], strict=False))
    return re.match(r"[^.!?\u2026'\u2019]*['\u2019](?![^\W_])", after) is not None


def _before(sep: str, prev: str | None) -> bool:
    """Whether what precedes a matched value starts it: the text's start; white space, unless
    a join stands before it after a word (`A- Z5`) or a sentence stop stands there detached
    (`so . Z5`); an opening bracket or quote at such a boundary (`'P-15'`, `(Z5)`); or `/`
    after a designator holding a letter (`C5/Z5`). A stop or closing mark glued to the value
    (`IC:Z5`, `X.Z5`, `(x)Z5`) and any other character continue it."""
    if not sep:
        return prev is None
    ch = sep[-1]
    if ch.isspace():
        head = sep.rstrip()
        if not head:
            return True
        bare = head.rstrip("".join(_SENTENCE_STOPS))
        if bare != head:  # a sentence stop, if it ends the word or closing mark before it
            return not bare or bare[-1] in _CLOSERS or prev is None
        if _is_join(head[-1]):
            return prev is None
        return True  # a word's boundary: `the IC, Z5`, `(see it.) Z5`, `= Z5`
    if ch in _OPENERS:
        head = sep.rstrip("".join(_OPENERS))
        return (not head and prev is None) or (bool(head) and _before(head, prev))
    if ch == "/" and sep == "/" and prev is not None:
        return any(c.isalpha() for c in prev)
    return False


def _edge(found: str, want: str) -> bool:
    """Whether `found` is a value's edge marks `want`, an ASCII apostrophe being a prime."""
    return len(found) == len(want) and all(
        _PRIME_EQUAL.get(a, a) == _PRIME_EQUAL.get(b, b) for a, b in zip(found, want, strict=True))


def value_written(value: str, texts: Sequence[str]) -> bool:
    """Whether `value` is written, as a whole identifier, in one of `texts`: a check against
    a judge's `states` only (rounds 5-9); it never finds a fact stated.

    Value and text are normalized alike (`normalize_text`) and split into tokens (`_tokens`):
    every letter, digit, mark, format character and connector is content, so `İ5` is not
    `I-5` and `Z5\u200b0` is not `Z5`. The value's tokens must be consecutive tokens of the
    text, joined as one token where the value has a separator (`XY` for `X-Y`), and split
    only where the value is, by its own separator, white space or a join run, never a
    sentence stop (`_inner`). The match must start and end at a boundary (`_before`,
    `_after`): `Z5.`, `(Z5)`, `'P-15'`, `Z5's`, `Z5/C5`, `Z5:` at a sentence end, `Z5` after
    "the diagram. " and `C-Pol (circular)` are; `Z5'`, `Z5[0]`, `Z5(1)`, `Z5_0`, `Z5.0`,
    `Z5:0`, `Z5/0`, `Z5 -0`, `AZ5`, `A- Z5` and `Z5` with a mark split off by NFKC (`Z5´0`)
    are not, nor is `Z5` with a prime after white space (`Z5 ′`; round 10) unless the quote
    opens quoted prose (`Z5 'the delay timer'.`; round 11). A bracket after white space is
    prose, a citation or a note (`Z5 [12]`), so a spaced index (`Z5 [0]`) is the judge's to
    read (a known limit, round 11). The value's own edge marks (`.gitignore`, `C++`, `Z5′`,
    `#5`, `20°`; only sentence punctuation at its end, as in `Z5.`, aside) must stand in the
    text at the same edge (`'` counting as `′`), the boundary being checked beyond them:
    `C++` is written in "C++." and "(C++)", never in "C" or "C+"; `.gitignore` in "in
    .gitignore." and "(.gitignore)", never in "gitignore"."""
    parts, own = _tokens(normalize_text(value))
    if not parts:
        return False
    want = "".join(parts)
    # the value's own edge marks (`.gitignore`, `C++`, `Z5′`, `#5`, `20°`) are content the
    # text must hold; only white space or brackets and quotes around the value (`(Z5)`) lead
    # it, and only sentence punctuation (`Z5.`) may end it unwritten (round 11)
    lead = own[0].lstrip(" ([{\"\u201c\u2018")
    trail = own[-1].rstrip("".join(_PLAIN_EDGE))
    cuts, at = {}, 0
    for k, part in enumerate(parts[:-1]):
        at += len(part)
        cuts[at] = own[k + 1]
    for text in texts:
        tokens, seps = _tokens(normalize_text(text))
        for i in range(len(tokens)):
            run = ""
            for j in range(i, len(tokens)):
                if j > i and (len(run) not in cuts or not _inner(seps[j], cuts[len(run)])):
                    break
                run += tokens[j]
                if run == want:
                    before, after = seps[i], seps[j + 1]
                    if not (_edge(before[len(before) - len(lead):], lead)
                            and _edge(after[:len(trail)], trail)):
                        break
                    before, after = before[:len(before) - len(lead)], after[len(trail):]
                    if (_before(before, tokens[i - 1] if i else None)
                            and _after(after, tokens[j + 1:], [after, *seps[j + 2:]],
                                       quoted=before[-1:] in ("'", "\u2018"))):
                        return True
                    break
                if not want.startswith(run):
                    break
    return False


def num_text(value: float) -> str:
    """A number as text: `50`, `0.005`."""
    return _num(value)


def _num(value: float) -> str:
    return str(int(value)) if value.is_integer() and abs(value) < 1e15 else repr(value)


def fact_text(fact: Fact) -> str:
    """The fact as the judge reads it: `sustain time: 20 s`, `paper bands: 70 MHz (± 3.5)`,
    `zero point: X-axis`, `set up names: all of: Suzanne, Ann, Evonne`, or the statement. A
    value alone does not say what it is the value of, and a claim may give several (q11: the
    Cant angle's plane `X-Y`, its zero point `X-axis` and its positive direction `Y-axis` in
    one claim), so a number, string or set fact is led by its subject: its id, underscores as
    spaces (round 3; the judge decides every string and set fact since Codex round 2). A
    statement says its own subject."""
    subject = fact.id.replace("_", " ")
    if isinstance(fact, NumberFact):
        out = " ".join([_num(fact.value), *([fact.unit] if fact.unit else [])])
        out = f"{out} (± {_num(fact.tolerance)})" if fact.tolerance else out
        return f"{subject}: {out}"
    if isinstance(fact, StringFact):
        return f"{subject}: {fact.value}"
    if isinstance(fact, SetFact):
        return f"{subject}: all of: " + ", ".join(fact.values)
    if isinstance(fact, StatementFact):
        return fact.text
    raise TypeError(f"not a fact: {type(fact).__name__}")


def forbidden_text(f: ForbiddenNumber) -> str:
    """A forbidden number as the judge reads it: `forbidden value: 50 km`, and with a nonzero
    tolerance `forbidden value: 50 km (± 5)`, as `fact_text` renders a number fact's (PR-review
    wave round 5); a zero tolerance adds nothing."""
    unit = f" {f.unit}" if f.unit else ""
    tolerance = f" (± {num_text(f.tolerance)})" if f.tolerance else ""
    return f"forbidden value: {num_text(f.value)}{unit}{tolerance}"


def key_text(entry: KeyEntry) -> str:
    """A line of an answer key as the entries call reads it: `peak power | 0.6 MW (also 600 kW) |
    variant: A/B/F | mode: -`."""
    value = " ".join([entry.value, *([entry.unit] if entry.unit else []),
                      *([f"(also {entry.also})"] if entry.also else [])])
    return (f"{entry.parameter} | {value} | variant: {entry.variant or '-'} | "
            f"mode: {entry.mode or '-'}")
