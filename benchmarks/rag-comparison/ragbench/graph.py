"""The figures of a comparison of two stored graphs, from the verdicts two readers gave.

`facts.jsonl`: one line per stored fact: `graph`, `kind` (number, relation or text), `system`,
`parameter`, `value`, `source`, and for the facts that were looked up `id`, `first` and `second`
(each `{"verdict", "evidence"}`; most facts had one reader). `completeness.jsonl`: one line per
line of the answer key: `key` and for each graph `{"verdict", "facts"}`; the facts are listed in
`stored-<graph>.tsv`. The readers' rules are `accuracy-rules.md` and `completeness-rules.md`."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Any

from ragbench.store import Row

VERDICTS = ("right", "partial", "wrong")
KINDS = {"number": "numeric values", "relation": "relations", "text": "text fields"}


def is_graph(folder: Path) -> bool:
    return (folder / "completeness.jsonl").exists()


def _lines(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _verdict(fact: Row, reader: str) -> str:
    """`not_found` counts as wrong: no document gives the fact."""
    given = fact[reader]["verdict"]
    return "wrong" if given == "not_found" else given


def _placeholder(fact: Row) -> bool:
    """EIP gave 56 systems the same launch mass of 200 kg; one table row shows them apart."""
    return fact["graph"] == "eip" and fact["parameter"].startswith("total") and (
        fact["value"] == "200 kg")


def figures(folder: Path) -> dict[str, Any]:
    facts = _lines(folder / "facts.jsonl")
    rated = [f for f in facts if "first" in f or "second" in f]
    both = [f for f in rated if "first" in f and "second" in f]
    rows: dict[str, Counter[str]] = {}
    for f in rated:
        # where both read a fact, the first reader's verdict stands
        verdict = _verdict(f, "first" if "first" in f else "second")
        names = [f"{f['graph']}, {KINDS[f['kind']]}"]
        if f["graph"] == "eip" and f["kind"] == "number" and not _placeholder(f):
            names.append("eip, numeric values without the masses of 200 kg")
        for name in names:
            rows.setdefault(name, Counter())[verdict] += 1
    key = _lines(folder / "completeness.jsonl")
    graphs = [g for g in key[0] if g != "key"]
    checked = set()
    for g in graphs:
        with (folder / f"stored-{g}.tsv").open(encoding="utf-8", newline="") as f:
            checked |= {(g, r["id"]) for r in csv.DictReader(f, delimiter="\t")
                        if r.get("status") == "automatically_checked"}
    full = {g: [k for k in key if k[g]["verdict"] == "yes"] for g in graphs}
    return {
        "rated": len(rated), "read_by_both": len(both),
        "alike": sum(_verdict(f, "first") == _verdict(f, "second") for f in both),
        "accuracy": {n: {v: c[v] for v in VERDICTS} for n, c in sorted(rows.items())},
        "text_fields": Counter(f["graph"] for f in facts if f["kind"] == "text"),
        "self_loops": sum(f["kind"] == "relation" and f["graph"] == "eip"
                          and f["system"] == f["value"] for f in rated),
        "key_lines": len(key),
        "completeness": {g: Counter(k[g]["verdict"] for k in key) for g in graphs},
        "full_in_both": sum(all(k[g]["verdict"] == "yes" for g in graphs) for k in key),
        "full_in_either": sum(any(k[g]["verdict"] == "yes" for g in graphs) for k in key),
        "usable_by_search": sum(all(("agentic", f) in checked for f in k["agentic"]["facts"])
                                for k in full.get("agentic", []))}


def report(folder: Path) -> tuple[dict[str, Any], str]:
    d = figures(folder)
    out = ["# The two stored graphs", "",
           f"{d['rated']} facts looked up in the documents; {d['read_by_both']} by both readers, "
           f"{d['alike']} of them alike.", "", "| | right | partial | wrong |", "|---|---|---|---|"]
    for name, c in d["accuracy"].items():
        n = sum(c.values())
        out.append(f"| {name} ({n}) | " + " | ".join(f"{c[v]} ({c[v] / n:.0%})" for v in VERDICTS)
                   + " |")
    out += ["", f"{d['self_loops']} of EIP's relations link a system to itself; its text fields "
            f"are a sample of {d['text_fields']['eip']}.", "",
            f"Of the {d['key_lines']} values of the key's lists:", "",
            "| | full | partly | missing |", "|---|---|---|---|"]
    out += [f"| {g} | {c['yes']} | {c['partial']} | {c['no']} |"
            for g, c in d["completeness"].items()]
    out += ["", f"In both graphs: {d['full_in_both']}, in either: {d['full_in_either']}. Of "
            f"agentic-mmdp's {d['completeness']['agentic']['yes']}, its searches could use "
            f"{d['usable_by_search']} (all facts checked)."]
    return d, "\n".join(out) + "\n"
