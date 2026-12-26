"""`sheet` and `settle`: what neither the judge nor the code decides, a person does.

`sheet` writes tables a person fills in a spreadsheet, without the systems' names; `settle` reads
them back into the run's `rulings.json`, which every report applies."""
from __future__ import annotations

import csv
import random
import re
from collections import Counter
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from ragbench.benchmark import BenchmarkItem
from ragbench.scoring import entry_score, over_budget
from ragbench.store import ROOT, Row, Run, Stop, kind_of, text_of
from ragbench.values import key_text

ValueKey = tuple[str, str, str, str | None, str | None, str | None, str]
KEY_NAMES = ("item", "parameter", "value", "unit", "variant", "mode", "outcome")
VALUE_VERDICTS = ("in_key", "wrong", "true_not_in_key", "not_a_parameter", "test_file")
ANSWER_VERDICTS = {"no answer": ("says_so", "gives_value"), "facts": ("right", "not_right")}
VALUE_COLUMNS = ["id", "question", "stated", "key_line_it_may_mean", "passage",
                 "verdict", "key_entry", "reason"]
ANSWER_COLUMNS = ["id", "question", "asked", "expected", "answer", "verdict", "reason"]
READERS = "ab"


def value_key(item: str, entry: Row, outcome: str) -> ValueKey:
    """One stated value of one question, the same in every answer that states it so."""
    return (item, entry["parameter"], str(entry["value"]), entry["unit"], entry["variant"],
            entry["mode"], outcome)


def loose(key: ValueKey) -> ValueKey:
    """The key a ruling is found by: case and spaces tell no two values apart, and a judge that
    writes the word `null` for a variant, mode or unit means none."""
    return tuple(None if k in (None, "null") else "".join(k.lower().split()) for k in key)


def ruling_key(ruling: Row) -> ValueKey:
    return loose(tuple(ruling[n] for n in KEY_NAMES))


def rulings_of(run: Run) -> dict[ValueKey, Row]:
    """The run's rulings on values. Of two on one value the first in the file counts."""
    out: dict[ValueKey, Row] = {}
    for r in run.rulings["values"]:
        out.setdefault(ruling_key(r), r)
    return out


def doubtful(run: Run) -> dict[ValueKey, Row]:
    """Every distinct value the code did not settle by itself, with how many answers give it.
    `unsettled` ones, `not_in_text` ones (unsettled, as the answer's text does not have them) and
    `wrong` ones decide the figures; `to_check` ones counted as found, but not on the code's word
    alone."""
    items, out = run.items(), {}
    for name, system in run.systems.items():
        if system.get("void"):
            continue
        answers = run.answers(name).rows
        for key, scored in run.scored(name).rows.items():
            if "error" in scored or over_budget(answers[key], len(scored["entries"])):
                continue
            s = entry_score(items[key[0]], answers[key], scored)
            texts = [p["text"] for p in answers[key]["segments"]]
            for outcome, entries in (*((e.open_as, [e]) for e in s.unsettled),
                                     ("wrong", s.wrong),
                                     ("to_check", [f.entry for f in s.for_a_person])):
                for e in map(vars, entries):
                    x = out.setdefault(value_key(key[0], e, outcome), {
                        "n": 0, "keys": Counter(), "passage": _passage(texts[e["segment"]], e)})
                    x["n"] += 1
                    x["keys"][e["key"]] += 1
    return out


def _passage(text: str, entry: Row) -> str:
    """The piece of the answer the value stands in; all of it when the value stands nowhere."""
    if not entry["written"]:
        return "[THE VALUE IS NOT IN THE TEXT] " + " ".join(text.split())
    m = re.search(re.escape(str(entry["value"]).strip()), text)
    at = m.start() if m else 0
    return "…" + " ".join(text[max(0, at - 260):at + 160].split())


def _stated(key: ValueKey) -> str:
    _, parameter, value, unit, variant, mode, _ = key
    return f"{parameter} | {value} {unit or ''} | variant: {variant or '-'} | mode: {mode or '-'}"


def reuse(run: Run, other: Run, say: Callable[[str], Any] = print) -> int:
    """Take over another run's rulings on values this run states too: the documents say the same
    whichever system gave the value. Only for questions with the same text and key in both runs.
    How many were taken."""
    mine, theirs = run.items(), other.items()
    same = {i for i in mine.keys() & theirs.keys() if (
        mine[i].question, mine[i].entries) == (theirs[i].question, theirs[i].entries)}
    if not same:
        raise Stop("the other run asks other questions: its rulings do not fit")
    ruled = {ruling_key(r) for r in run.rulings["values"]}
    stated = {loose(k) for k in doubtful(run)} - ruled
    taken = [r for r in other.rulings["values"] if r["item"] in same
             and ruling_key(r) in stated]
    if taken:
        run.rulings["values"] += taken
        run.write("rulings.json", run.rulings)
    say(f"{len(taken)} rulings taken from {other.folder}")
    return len(taken)


def _hand_answers(run: Run) -> list[tuple[str, str, int, str]]:
    """Answers a person must read whole, as (system, question, repeat, text): those to questions
    without an answer in the documents, and fact answers that are neither all right nor declined."""
    benchmark = run.benchmark()
    facts = kind_of(benchmark) == "facts"
    no_answer = {i.id for i in benchmark.items if i.expect_no_answer}
    ruled = {(r["system"], r["item"], r["repeat"]) for r in run.rulings["answers"]}
    out = []
    for name, system in run.systems.items():
        if system.get("void"):
            continue
        scored = run.scored(name).rows
        for (item, repeat), a in sorted(run.answers(name).rows.items()):
            if "error" in a or a.get("text_left_out") or (name, item, repeat) in ruled:
                continue
            read = (scored.get((item, repeat), {}).get("grade") in (
                "hand", "partial", "wrong", "other") if facts else item in no_answer)
            if read:
                out.append((name, item, repeat, text_of(a)))
    return out


def _cell(value: object) -> object:
    """A text on one line (a line break would start a row of its own) that no spreadsheet runs
    as a formula. Answers and documents are not ours; only id, verdict, key_entry and reason are
    read back."""
    if not isinstance(value, str):
        return value
    text = " ".join(re.sub(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]", " ", value).split())
    return "'" + text if text[:1] in ("=", "+", "-", "@", "＝", "＋", "－", "＠") else text


def _write(path: Path, columns: list[str], rows: Iterable[Row]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, columns, delimiter="\t", restval="", lineterminator="\n")
        w.writeheader()
        w.writerows({k: _cell(v) for k, v in row.items()} for row in rows)


def _expected(item: BenchmarkItem) -> str:
    if item.expect_no_answer:
        return "The documents do not answer this. " + (item.notes or "")
    return item.notes or ""


def write_sheet(run: Run, *, sample: int = 130, readers: int = 1, shared: int = 60, seed: int = 40,
                force: bool = False, say: Callable[[str], Any] = print) -> Path:
    """Write the sheets of everything without a ruling. `sample`: how many of the `to_check`
    values to look at, drawn at random, as a check on the code. With two readers each gets half,
    and `shared` cases go to both, to see whether they agree."""
    folder = run.folder / "sheet"
    if (folder / "secret.json").exists() and not force:
        raise Stop(f"{folder} holds a sheet already: `settle` it, or --force to write a new one")
    if readers not in (1, 2):
        raise Stop("one or two readers")
    items, rng = run.items(), random.Random(seed)
    facts = kind_of(run.benchmark()) == "facts"
    ruled = {k for k, r in rulings_of(run).items()  # `in_key` without a line may fit none
             if r["verdict"] != "in_key" or r["entry"]}
    values = {} if facts else {k: v for k, v in doubtful(run).items() if loose(k) not in ruled}
    must = [k for k in values if k[-1] != "to_check"]
    check = [k for k in values if k[-1] == "to_check"]
    pick = must + rng.sample(check, min(sample, len(check)))
    rng.shuffle(pick)
    hand = _hand_answers(run)
    rng.shuffle(hand)
    if not pick and not hand:
        say("nothing is left for a person")
        return folder
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.tsv"):
        old.unlink()
    ids = {f"s{n:03d}": k for n, k in enumerate(pick, 1)}
    answer_ids = {f"a{n:03d}": h[:3] for n, h in enumerate(hand, 1)}

    def line(i: str) -> Row:
        key = ids[i]
        guess = values[key]["keys"].most_common(1)[0][0]
        entry = next((e for e in items[key[0]].entries if e.id == guess), None)
        cite = entry and entry.cites[0]
        return {"id": i, "question": key[0], "stated": _stated(key),
                "key_line_it_may_mean": f"{entry.id} {key_text(entry)} | {cite.file_name} "
                                        f"p.{cite.page}" if entry else "",
                "passage": values[key]["passage"]}

    order = list(ids)
    both, rest = (order[:shared], order[shared:]) if readers == 2 else ([], order)
    rest.sort(key=lambda i: ids[i][0])
    half = len(rest) // 2 if readers == 2 else len(rest)
    parts = [both + rest[:half], both + rest[half:]][:readers]
    for who, part in zip(READERS, parts, strict=False):
        if part:
            _write(folder / f"values-{who}.tsv", VALUE_COLUMNS,
                   map(line, sorted(part, key=lambda i: ids[i][0])))
        say(f"values-{who}.tsv: {len(part)} values")
    if hand:
        verdicts = " or ".join(ANSWER_VERDICTS["facts" if facts else "no answer"])
        _write(folder / "answers-a.tsv", ANSWER_COLUMNS, (
            {"id": i, "question": h[1], "asked": items[h[1]].question,
             "expected": " ".join(_expected(items[h[1]]).split()),
             "answer": "…" + " ".join(h[3].split())}
            for (i, h) in sorted(zip(answer_ids, hand, strict=True), key=lambda x: x[1][1])))
        say(f"answers-a.tsv: {len(hand)} whole answers (verdict: {verdicts})")
    (folder / "rules.md").write_text(
        (ROOT / "questions" / "settle-rules.md").read_text(encoding="utf-8"), encoding="utf-8")
    if not facts:
        (folder / "key.txt").write_text("\n".join(map(_key_page, items.values())),
                                        encoding="utf-8")
    run.write("sheet/secret.json", {"values": {i: list(k) for i, k in ids.items()},
                                    "answers": {i: list(k) for i, k in answer_ids.items()}})
    say(f"fill the column `verdict` in {folder} (rules.md says how), then: settle")
    return folder


def _key_page(item: BenchmarkItem) -> str:
    lines = [f"## {item.id} {item.question}", f"   system asked about: {item.system or '-'}"]
    lines += [f"  {e.id} {key_text(e)} | " + "; ".join(f"{c.file_name} p.{c.page}" for c in e.cites)
              for e in item.entries]
    return "\n".join(lines) + "\n"


def _read(path: Path) -> dict[str, Row]:
    """The filled rows of one sheet by id; rows without a verdict are left out."""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    if rows and not {"id", "verdict"} <= rows[0].keys():
        raise Stop(f"{path.name}: the columns `id` and `verdict` are gone; save it as "
                   "tab-separated text")
    return {r["id"]: {k: (r.get(k) or "").strip() for k in ("verdict", "key_entry", "reason")}
            for r in rows if (r.get("verdict") or "").strip()}


def _effect(verdict: str) -> str:
    """Two verdicts that count alike: neither right nor wrong."""
    return "neither" if verdict in ("true_not_in_key", "not_a_parameter") else verdict


def _check_value(where: str, key: list, row: Row, items: dict[str, BenchmarkItem]) -> None:
    if row["verdict"] not in VALUE_VERDICTS:
        raise Stop(f"{where}: verdict {row['verdict']!r}; one of {', '.join(VALUE_VERDICTS)}")
    entry = row["key_entry"].split(",")[0].strip()
    if row["verdict"] == "in_key" and entry not in {e.id for e in items[key[0]].entries}:
        raise Stop(f"{where}: in_key needs the id of an entry of {key[0]} in `key_entry`")


def settle(run: Run, say: Callable[[str], Any] = print) -> int:
    """Read the filled sheets into rulings.json. Rows without a verdict stay open; their number."""
    folder = run.folder / "sheet"
    if not (folder / "secret.json").exists():
        raise Stop(f"no sheet in {folder}: write one with `sheet`")
    secret, items = run._json("sheet/secret.json", {}), run.items()
    filled = {who: _read(p) for who in READERS if (p := folder / f"values-{who}.tsv").exists()}
    for who, rows in filled.items():
        for i, row in rows.items():
            if i not in secret["values"]:
                raise Stop(f"values-{who}.tsv: unknown id {i!r}")
            _check_value(f"values-{who}.tsv, {i}", secret["values"][i], row, items)
    a, b = filled.get("a", {}), filled.get("b", {})
    if both := a.keys() & b.keys():
        apart = sorted(i for i in both if _effect(a[i]["verdict"]) != _effect(b[i]["verdict"]))
        say(f"{len(both)} values read by both, {len(both) - len(apart)} alike in effect"
            + (f"; the first reader's verdict stands for {', '.join(apart)}" if apart else ""))
    new = {tuple(secret["values"][i]): r for i, r in {**b, **a}.items()}
    again = set(map(loose, new))
    kept = [r for r in run.rulings["values"] if ruling_key(r) not in again]
    run.rulings["values"] = kept + [
        dict(zip(KEY_NAMES, k, strict=True)) | {"verdict": r["verdict"], "entry": r["key_entry"],
                                            "reason": r["reason"]} for k, r in new.items()]
    done = len(new)
    if (path := folder / "answers-a.tsv").exists():
        allowed = ANSWER_VERDICTS["facts" if kind_of(run.benchmark()) == "facts" else "no answer"]
        rows = _read(path)
        for i, row in rows.items():
            if i not in secret["answers"]:
                raise Stop(f"answers-a.tsv: unknown id {i!r}")
            if row["verdict"] not in allowed:
                raise Stop(f"answers-a.tsv, {i}: verdict {row['verdict']!r}; one of "
                           f"{', '.join(allowed)}")
        fresh = {tuple(secret["answers"][i]): r for i, r in rows.items()}
        run.rulings["answers"] = [r for r in run.rulings["answers"] if (
            r["system"], r["item"], r["repeat"]) not in fresh] + [
            {"system": k[0], "item": k[1], "repeat": k[2], "verdict": r["verdict"],
             "reason": r["reason"]} for k, r in fresh.items()]
        done += len(fresh)
    run.write("rulings.json", run.rulings)
    left = len(secret["values"]) + len(secret["answers"]) - done
    say(f"{done} rulings read, {left} rows still open")
    return left
