"""`report`: the figures of a run, from its stored answers, readings and rulings. No model."""
from __future__ import annotations

import random
import statistics
from collections import Counter, defaultdict
from dataclasses import replace
from typing import Any

from ragbench.benchmark import BenchmarkItem
from ragbench.entries import EntryScore, Open, Settled, StatedEntry, score
from ragbench.scoring import entry_score, over_budget
from ragbench.settle import KEY_NAMES, loose, rulings_of, value_key
from ragbench.store import GROUPS, Row, Run, Stop, kind_of, text_of
from ragbench.values import key_text

GRADES = ("correct", "partial", "declined", "wrong", "other", "hand")


def _median(rows: list[Row]) -> float | None:
    known = [r["seconds"] for r in rows if r.get("seconds") is not None]
    return statistics.median(known) if known else None


def _s(value: float | None) -> str:
    return "-" if value is None else f"{value:.0f}"


# --- parameter questions -----------------------------------------------------------------------

def _score(item: BenchmarkItem, answer: Row, scored: Row, rulings: dict) -> EntryScore:
    """The code's score; a value it counted as found and a person did not is taken out again."""
    against = [Settled(outcome="to_check", ruling="wrong" if r["verdict"] in (
                   "wrong", "test_file") else "not_a_parameter", **{n: r[n] for n in KEY_NAMES[:-1]})
               for k, r in rulings.items()
               if k[0] == item.id and k[-1] == "to_check" and r["verdict"] != "in_key"]
    try:
        return entry_score(item, answer, scored, against)
    except ValueError as exc:
        raise Stop(f"rulings.json: {exc}") from None


def _credited(item: BenchmarkItem, stated: StatedEntry, outcome: Open, named: str) -> set[str]:
    """The key lines an `in_key` ruling finds: the one it names, else the only one that can be
    meant, never the one the judge paired the value with. None when no single line fits."""
    ruling = Settled(item.id, stated.parameter, stated.value or "", stated.unit, "in_key",
                     stated.variant, stated.mode, outcome, named.split(",")[0].strip() or None)
    try:
        return set(score(item, [replace(stated, verified=True)], [ruling]).found)
    except ValueError as exc:
        raise Stop(f"rulings.json: {exc}") from None


def answer_result(item: BenchmarkItem, answer: Row, scored: Row, rulings: dict) -> Row:
    """One answer's figures after the rulings. A value ruled `true_not_in_key` or
    `not_a_parameter` counts neither way; one from a test file is counted apart. Without a ruling,
    or with an `in_key` one that fits no single line, a value the code calls wrong counts as
    wrong, and an unsettled one as open."""
    s = _score(item, answer, scored, rulings)
    key = [e.id for e in item.entries]
    found, wrong, from_test, still_open = set(s.found), [], 0, 0
    for outcome, entries in (*((e.open_as, [e]) for e in s.unsettled), ("wrong", s.wrong)):
        for e in entries:
            k = loose(value_key(item.id, vars(e), outcome))
            ruling = rulings.get(k)
            if ruling is None and outcome == "wrong":  # found by the code, and taken back
                ruling = rulings.get((*k[:-1], "to_check"))
                if ruling and ruling["verdict"] not in ("wrong", "test_file"):
                    ruling = None
            verdict = ruling["verdict"] if ruling else None
            if verdict == "in_key":
                credited = _credited(item, e, outcome, ruling["entry"])
                if not credited:
                    verdict = None
                elif e.verified:
                    found |= credited
            if verdict == "test_file":
                from_test += 1
            elif verdict == "wrong" or (verdict is None and outcome == "wrong"):
                wrong.append((e.parameter, e.value))
            if verdict is None:
                still_open += 1
    return {"item": item.id, "repeat": answer["repeat"], "seconds": answer.get("seconds"),
            "share": len(found & set(key)) / len(key), "found": len(found & set(key)),
            "key": len(key), "wrong": sorted({(p, str(v)) for p, v in wrong}),
            "from_test_files": from_test, "stated": len(scored["entries"]), "open": still_open,
            "uncovered": s.uncovered}


def parameters(run: Run) -> Row:
    """The figures per system: `groups` (values, disagree, lists), `no_answer` and `missing`."""
    items, out = run.items(), {}
    rulings = rulings_of(run)
    read = {(r["system"], r["item"], r["repeat"]): r["verdict"] for r in run.rulings["answers"]}
    for name, system in run.systems.items():
        answers, scored = run.answers(name).rows, run.scored(name).rows
        groups: dict[str, list[Row]] = {g: [] for g in ("values", "disagree", "lists")}
        no_answer: Counter[str] = Counter()
        missing = 0
        for (item, repeat), a in sorted(answers.items()):
            if system.get("void"):
                break
            if item not in items:
                raise Stop(f"{name}: question {item} is no longer in the question file")
            if items[item].expect_no_answer:
                no_answer[read.get((name, item, repeat), "error" if "error" in a else "unread")] += 1
            elif ("error" in a or "error" in (read_as := scored.get((item, repeat), {"error": ""}))
                  or over_budget(a, len(read_as["entries"]))):
                missing += 1
            else:
                groups[GROUPS[item[0]]].append(
                    answer_result(items[item], a, read_as, rulings))
        out[name] = {"label": system["label"], "void": system.get("void"), "missing": missing,
                     "groups": {g: _group(rows) for g, rows in groups.items()},
                     "no_answer": dict(no_answer)}
    return out


def _group(rows: list[Row]) -> Row:
    repeats = sorted({r["repeat"] for r in rows})
    return {
        "answers": len(rows),
        "share": statistics.mean(r["share"] for r in rows) if rows else None,
        "share_by_repeat": [statistics.mean(r["share"] for r in rows if r["repeat"] == n)
                            for n in repeats],
        "fully_right": sum(r["share"] == 1 and not r["wrong"] for r in rows),
        "answers_with_wrong": sum(bool(r["wrong"]) for r in rows),
        "wrong_values": sum(len(r["wrong"]) for r in rows),
        "from_test_files": sum(r["from_test_files"] for r in rows),
        "stated": sum(r["stated"] for r in rows), "open": sum(r["open"] for r in rows),
        "uncovered": sum(r["uncovered"] for r in rows),
        "median_seconds": _median(rows), "rows": rows}


def _share(value: float | None) -> str:
    return "-" if value is None else f"{value:.2f}"


def parameters_text(run: Run, data: Row) -> str:
    out = [f"# {run.meta['title']}", "",
           "| | Values: mean share found | fully right | Disagree: share | Lists: share | Answers "
           "with a wrong value | Median s (values / lists) |", "|---|---|---|---|---|---|---|"]
    counted = {n: s for n, s in data.items() if not s["void"]}
    for s in counted.values():
        g = s["groups"]
        out.append(
            f"| {s['label']} | {_share(g['values']['share'])} | {g['values']['fully_right']} of "
            f"{g['values']['answers']} | {_share(g['disagree']['share'])} | "
            f"{_share(g['lists']['share'])} | {sum(x['answers_with_wrong'] for x in g.values())} "
            f"of {sum(x['answers'] for x in g.values())} | {_s(g['values']['median_seconds'])} / "
            f"{_s(g['lists']['median_seconds'])} |")
    out += ["", "In detail:", ""]
    for s in counted.values():
        for name, g in s["groups"].items():
            if g["answers"]:
                out.append(
                    f"- {s['label']}, {name}: n {g['answers']}, mean share {g['share']:.2f}, runs "
                    f"{[round(x, 2) for x in g['share_by_repeat']]}, fully right "
                    f"{g['fully_right']}, answers with a wrong value {g['answers_with_wrong']}, "
                    f"wrong values {g['wrong_values']} of ~{g['stated']} "
                    f"(+{g['from_test_files']} from test files), median "
                    f"{_s(g['median_seconds'])} s")
    if any(s["no_answer"] for s in counted.values()):
        out += ["", "Questions the documents do not answer (each answer read one by one):", "",
                "| | says so | gives a value | not read |", "|---|---|---|---|"]
        out += [f"| {s['label']} | {n.get('says_so', 0)} of {sum(n.values())} | "
                f"{n.get('gives_value', 0)} | {n.get('unread', 0) + n.get('error', 0)} |"
                for s in counted.values() if (n := s["no_answer"])]
    notes = []
    if still_open := sum(g["open"] for s in counted.values() for g in s["groups"].values()):
        notes.append(f"{still_open} stated values wait for a person (`sheet`): these figures are "
                     "not final. The code's `wrong` counts as wrong until then.")
    if unread := [f"{s['label']} {n}" for s in counted.values()
                  if (n := sum(g["uncovered"] for g in s["groups"].values()))]:
        notes.append("numbers of the answers that stand in no value read from them, in no figure "
                     "above (a page, a date, or a value the judge left out): " + ", ".join(unread))
    notes += [f"{s['label']}: {s['missing']} answers failed or are not scored"
              for s in counted.values() if s["missing"]]
    notes += [f"{s['label']} is void: {s['void']}" for s in data.values() if s["void"]]
    return "\n".join(out + ([""] + [f"- {n}" for n in notes] if notes else [])) + "\n"


# --- fact questions ----------------------------------------------------------------------------

def facts(run: Run) -> Row:
    """The figures per system, and the difference of each pair in run.json's `pairs`."""
    ruled = {(r["system"], r["item"], r["repeat"]): r["verdict"] == "right"
             for r in run.rulings["answers"]}
    out: Row = {"systems": {}, "pairs": []}
    before: dict[str, dict[str, list[bool]]] = {}
    after: dict[str, dict[str, list[bool]]] = {}
    hand: set[str] = set()
    for name, system in run.systems.items():
        answers, scored = run.answers(name).rows, run.scored(name).rows
        rows = [{**a, "grade": scored[k]["grade"]} for k, a in answers.items()
                if "grade" in scored.get(k, {})]
        graded = [r for r in rows if r["grade"] != "hand"]
        hand |= {r["item"] for r in rows if r["grade"] == "hand"}
        before[name], after[name] = defaultdict(list), defaultdict(list)
        for r in rows:
            right = r["grade"] == "correct"
            before[name][r["item"]].append(right)
            after[name][r["item"]].append(ruled.get((name, r["item"], r["repeat"]), right))
        times = sorted(r["seconds"] for r in graded if r.get("seconds") is not None)
        out["systems"][name] = {
            "label": system["label"], "graded": len(graded), "answers": len(rows),
            "missing": len(answers) - len(rows), "grades": Counter(r["grade"] for r in rows),
            "right_after_rulings": sum(map(sum, after[name].values())),
            "median_seconds": statistics.median(times) if times else None,
            "p90_seconds": times[int(0.9 * len(times))] if times else None,
            "by_question": {i: [sum(v), len(v)] for i, v in after[name].items()}}
    rng, pairs = random.Random(1), run.meta.get("pairs", [])
    first = [_difference(before[a], before[b], hand, rng) for a, b in pairs]
    second = [_difference(after[a], after[b], set(), rng) for a, b in pairs]
    out["pairs"] = [{"from": a, "to": b, "before_rulings": x, "after_rulings": y}
                    for (a, b), x, y in zip(pairs, first, second, strict=True)]
    out["ruled"] = bool(ruled)
    return out


def _difference(a: dict[str, list[bool]], b: dict[str, list[bool]], leave_out: set[str],
                rng: random.Random) -> list[float]:
    """The mean difference of right answers per question, and its 95 % interval from 10,000
    draws of the questions."""
    d = [sum(b[i]) / len(b[i]) - sum(a[i]) / len(a[i])
         for i in sorted(a.keys() & b.keys()) if i not in leave_out]
    if not d:
        raise Stop("a pair in run.json has no question in common")
    draws = sorted(sum(rng.choices(d, k=len(d))) / len(d) for _ in range(10000))
    return [sum(d) / len(d), draws[250], draws[9750]]


def facts_text(run: Run, data: Row) -> str:
    out = [f"# {run.meta['title']}", "",
           "| | right | share | partial | declined | wrong | other | by hand | "
           + ("right after a person's rulings | " if data["ruled"] else "") + "median s | p90 s |",
           "|---" * (11 if data["ruled"] else 10) + "|"]
    for s in data["systems"].values():
        g, n = s["grades"], s["graded"]
        share = f"{g['correct'] / n:.3f}" if n else "-"
        after = (f"{s['right_after_rulings']} of {s['answers']} = "
                 f"{s['right_after_rulings'] / s['answers']:.0%} | " if data["ruled"] else "")
        out.append(f"| {s['label']} | {g['correct']} of {n} | {share} | "
                   + " | ".join(str(g[x]) for x in GRADES[1:]) + f" | {after}"
                   f"{_s(s['median_seconds'])} | {_s(s['p90_seconds'])} |")
    if data["pairs"]:
        out += ["", "Differences, with their 95 % intervals (before, after a person's rulings):", ""]
    for p in data["pairs"]:
        x, y = ("{:+.3f} [{:.3f}, {:.3f}]".format(*p[k])
                for k in ("before_rulings", "after_rulings"))
        out.append(f"- {data['systems'][p['from']]['label']} -> "
                   f"{data['systems'][p['to']]['label']}: {x}, {y}")
    missing = [f"- {s['label']}: {s['missing']} answers failed or are not scored"
               for s in data["systems"].values() if s["missing"]]
    return "\n".join(out + ([""] + missing if missing else [])) + "\n"


# --- reading side by side ----------------------------------------------------------------------

def side_by_side(run: Run, data: Row, longest: int = 1500) -> str:
    """Every question with its key and the first answer of each system."""
    parameter_run = kind_of(run.benchmark()) == "parameters"
    out = [f"# {run.meta['title']}: answer by answer", "",
           "The first answer of each system; long ones are cut (`answers/` holds them whole)."]
    stored = {n: run.answers(n).rows for n in run.systems}
    for i in run.benchmark().items:
        out += ["", f"## {i.id}: {i.question}", ""]
        if i.entries:
            out += [f"- key: {key_text(e)}" for e in i.entries] + [""]
        elif i.notes:
            out += [f"**{' '.join(i.notes.split())}**", ""]
        for name, system in run.systems.items():
            rows = sorted(k for k in stored[name] if k[0] == i.id)
            if not rows:
                continue
            a = stored[name][rows[0]]
            text = ("(not kept: the passages found)" if a.get("text_left_out")
                    else " ".join(text_of(a).split()) if "error" not in a else a["error"])
            text = text if len(text) <= longest else text[:longest] + " […]"
            out.append(f"- **{system['label']}**{_verdict(data, name, i.id, parameter_run)}: "
                       + (text or "(no answer given)"))
    return "\n".join(out) + "\n"


def _verdict(data: Row, name: str, item: str, parameter_run: bool) -> str:
    if not parameter_run:
        right, n = data["systems"][name]["by_question"].get(item, (0, 0))
        return f" ({right} of {n} right)"
    if data[name]["void"]:
        return " (void)"
    if item[0] not in GROUPS or GROUPS[item[0]] == "no answer":
        return ""
    rows = [r for r in data[name]["groups"][GROUPS[item[0]]]["rows"] if r["item"] == item]
    if not rows:
        return " (not scored)"
    wrong = sorted({f"{p} {v}" for r in rows for p, v in r["wrong"]})
    return (" (share " + ", ".join(f"{r['share']:.2f}" for r in rows)
            + (f"; wrong: {'; '.join(wrong)}" if wrong else "") + ")")


def report(run: Run) -> tuple[Any, str]:
    """(the figures, the same as text)"""
    if kind_of(run.benchmark()) == "parameters":
        data = parameters(run)
        return data, parameters_text(run, data)
    data = facts(run)
    return data, facts_text(run, data)
