"""`score`: the judge model reads every answer once, and its reading is stored. What is right is
decided by code from that reading each time a report is made, so a report needs no model."""
from __future__ import annotations

import concurrent.futures as cf
import hashlib
import json
from collections.abc import Callable, Iterable
from typing import Any

from ragbench.benchmark import BenchmarkItem, SetFact, StringFact
from ragbench.client import CallFailed, Model
from ragbench.entries import EntryScore, Passage, Settled, StatedEntry, score
from ragbench.prompts import (
    DECLINED,
    ENTRIES_CONTEXT_MAX_CHARS,
    ENTRIES_MAX,
    ENTRIES_MAX_TOKENS,
    ENTRIES_REF,
    JUDGE_REF,
    JUDGE_SCHEMA,
    clean,
    entries_messages,
    entries_schema,
    judge_messages,
)
from ragbench.store import Row, Run, Stop, counts, kind_of, text_of
from ragbench.values import fact_text, value_written


def fingerprint(item: BenchmarkItem, answer: Row) -> str:
    """What a stored reading rests on: the question with its key, and the answer. A reading whose
    fingerprint no longer fits is made again."""
    given = [item.model_dump(mode="json"), answer["segments"]]
    text = json.dumps(given, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# --- parameter questions -----------------------------------------------------------------------

# What one answer may cost: one call per part, and every value compared. The longest stored answer
# has 12 parts, the fullest 51 values. An answer over it is not scored, never cut short.
MAX_SEGMENTS = 60
MAX_ENTRIES = 500


def over_budget(answer: Row, stated: int) -> str | None:
    """Why the answer is more than is read, if it is."""
    if (parts := len(answer["segments"])) > MAX_SEGMENTS:
        return f"the answer has {parts} parts, and at most {MAX_SEGMENTS} are read"
    if stated > MAX_ENTRIES:
        return f"the answer states more than {MAX_ENTRIES} values"
    return None


def read_entries(judge: Model, item: BenchmarkItem, answer: Row) -> Row:
    """Every parameter value the answer states, part by part, each paired with the key. A list
    that may not be whole is an error, never a shorter list."""
    ids = [e.id for e in item.entries]
    out: list[Row] = []
    before: list[str] = []
    if over := over_budget(answer, 0):
        raise CallFailed(over)
    for n, segment in enumerate(answer["segments"]):
        if not segment["text"].strip():
            continue
        if sum(map(len, before)) > ENTRIES_CONTEXT_MAX_CHARS:
            raise CallFailed("the answer's text before a part does not fit the call")
        found = judge.json(entries_messages(item, segment["text"], before),
                           name="parameter_entries", schema=entries_schema(ids),
                           max_tokens=ENTRIES_MAX_TOKENS, whole=True)
        before.append(segment["text"])
        found = found["entries"]
        if len(found) >= ENTRIES_MAX or any(
                e["key"] is not None and e["key"] not in ids for e in found):
            raise CallFailed("the judge's list is full or names an unknown key")
        out += [{"segment": n, "verified": counts(segment), **e} for e in found]
        if over := over_budget(answer, len(out)):
            raise CallFailed(over)
    return {"entries": out}


def entry_score(item: BenchmarkItem, answer: Row, scored: Row,
                settled: Iterable[Settled] = ()) -> EntryScore:
    """What the code makes of a stored reading, whichever version of the prompt it was made with,
    and of the rulings in `settled`. Every value is first looked for in the part of the answer it
    was read from. A value the answer repeats is listed once: as a checked part states it, where
    one does."""
    passages = [Passage(s["text"]) for s in answer["segments"]]
    stated = [StatedEntry(**e, written=passages[e["segment"]].states(e["value"] or ""))
              for e in scored["entries"]]
    got = score(item, sorted(stated, key=lambda s: not s.verified), settled)
    got.uncovered = sum(p.uncovered(s for s in stated if s.segment == n)
                        for n, p in enumerate(passages))
    return got


# --- fact questions ----------------------------------------------------------------------------

def _verdicts(judge: Model, item: BenchmarkItem, text: str) -> dict[str, str]:
    out = {}
    for fact in item.facts:
        if not text.strip():
            out[fact.id] = "absent"
            continue
        verdict = judge.json(judge_messages(item.question, text, fact_text(fact)), name="v",
                             schema=JUDGE_SCHEMA, max_tokens=900)["verdict"]
        written = ([fact.value] if isinstance(fact, StringFact)
                   else list(fact.values) if isinstance(fact, SetFact) else [])
        if verdict == "states" and not all(value_written(v, [text]) for v in written):
            verdict = "absent"  # a name must stand in the answer, not only be meant
        out[fact.id] = verdict
    return out


def grade(verdicts: dict[str, str], text: str) -> str:
    """`correct`: every fact stated; `partial`: some; `declined`: none, and the answer says it
    does not know; `wrong`: another value; `other`: none of these; `hand`: a person must read it."""
    v = list(verdicts.values())
    if not v:
        return "hand"
    if all(x == "states" for x in v):
        return "correct"
    if "states" in v:
        return "partial"
    if DECLINED.search(text) or not text.strip():
        return "declined"
    return "wrong" if "contradicts" in v else "other"


def read_facts(judge: Model, item: BenchmarkItem, answer: Row) -> Row:
    """The verdict on every fact: from the answer as written and, unless that states them all, from
    the answer without markdown and LaTeX marks."""
    text = text_of(answer)
    verdicts: dict[str, str] = {}
    for form in (text, clean(text)):
        verdicts = _verdicts(judge, item, form)
        if all(v == "states" for v in verdicts.values()):
            break
    return {"facts": verdicts, "grade": grade(verdicts, text)}


# --- the command -------------------------------------------------------------------------------

def score_run(run: Run, judge: Model, *, systems: list[str] | None = None,
              only: set[str] | None = None, concurrency: int = 1, again: bool = False,
              say: Callable[[str], Any] = print) -> int:
    """Score every answer that has no fitting score yet; the number of failures."""
    benchmark = run.benchmark()
    parameters = kind_of(benchmark) == "parameters"
    ref, read = (ENTRIES_REF, read_entries) if parameters else (JUDGE_REF, read_facts)
    items = {i.id: i for i in benchmark.items if (i.entries or not parameters)
             and (only is None or i.id in only)}
    failures = 0
    for name in systems or list(run.systems):
        if name not in run.systems:
            raise Stop(f"this run has no system {name!r}")
        if run.systems[name].get("void"):
            say(f"{name}: void, not scored")
            continue
        answers, scored = run.answers(name), run.scored(name)
        judges = {r["judge"] for r in scored.rows.values() if "error" not in r}
        if judges - {judge.name} and (not again or only is not None):
            raise Stop(f"{name} was scored by {', '.join(sorted(judges))}, not {judge.name}: two "
                       "judges must not mix. Use the same model, or --again (without --items) to "
                       "score all anew")
        prompts = {r["prompt"] for r in scored.rows.values() if "error" not in r}
        if prompts - {ref} and (not again or only is not None):
            raise Stop(f"{name} was read with the prompt {', '.join(sorted(prompts))}, now {ref}: "
                       "the two must not mix. `report` still scores what is stored; --again "
                       "(without --items) reads all anew")
        todo = []
        for key, answer in answers.rows.items():
            if key[0] not in items or "error" in answer or answer.get("text_left_out"):
                continue
            old, mark = scored.rows.get(key), fingerprint(items[key[0]], answer)
            fits = old and "error" not in old and old["input"] == mark
            if again or not fits:
                todo.append((answer, mark))

        def one(work: tuple[Row, str], scored=scored) -> bool:
            answer, mark = work
            row = {"item": answer["item"], "repeat": answer["repeat"], "input": mark,
                   "judge": judge.name, "prompt": ref}
            try:
                row |= read(judge, items[answer["item"]], answer)
            except CallFailed as exc:
                row["error"] = str(exc)
            scored.add(row)
            return "error" in row

        with cf.ThreadPoolExecutor(concurrency) as pool:
            failed = sum(pool.map(one, todo))
        failures += failed
        say(f"{name}: {len(todo)} scored, {failed} failed")
    return failures
