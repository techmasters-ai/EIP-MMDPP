"""The files of a run: a folder with `run.json`, `answers/<system>.jsonl`, `scored/<system>.jsonl`
and `rulings.json`. The two `.jsonl` files hold one line per answer and only ever grow, so a
stopped command goes on where it was; of two lines for one answer the later one counts."""
from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

import yaml

from ragbench.benchmark import Benchmark, BenchmarkItem

ROOT = Path(__file__).resolve().parent.parent
QUESTIONS = ROOT / "questions"
# What the first letter of a parameter question's id says about it; the report groups by it.
GROUPS = {"v": "values", "d": "disagree", "l": "lists", "x": "no answer"}
SYSTEM_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,59}")
Row = dict[str, Any]


class Stop(Exception):
    """A mistake the person can mend: the command prints it and ends."""


def kind_of(benchmark: Benchmark) -> str:
    """`parameters`: scored against a key of values; `facts`: scored fact by fact."""
    return "parameters" if any(i.entries for i in benchmark.items) else "facts"


def questions(name: str) -> Benchmark:
    """The question file `questions/<name>.yaml`, checked."""
    path = QUESTIONS / f"{name}.yaml"
    if not path.is_file():
        known = ", ".join(sorted(p.stem for p in QUESTIONS.glob("*.yaml")))
        raise Stop(f"no question file {name!r}; there are: {known}")
    benchmark = Benchmark.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
    if kind_of(benchmark) == "parameters":
        for item in benchmark.items:
            group = GROUPS.get(item.id[0])
            fits = {"lists": item.answer == "list", "no answer": item.expect_no_answer}.get(
                group or "", item.answer == "values")
            if group is None or not fits:
                raise Stop(f"question {item.id}: its id must start with v (values), d (documents "
                           "disagree), l (list) or x (no answer), and fit its kind")
    return benchmark


class Lines:
    """One `.jsonl` file of answers or scores."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self.rows: dict[tuple[str, int], Row] = {}
        if not path.exists():
            return
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines(keepends=True)
        for n, line in enumerate(lines, 1):
            try:
                row = json.loads(line)
            except ValueError:
                if n == len(lines):  # the write a stopped command never ended
                    path.write_text("".join(lines[:-1]), encoding="utf-8")
                    break
                raise Stop(f"{path.name}, line {n}: not JSON") from None
            self.rows[row["item"], row["repeat"]] = row
        else:
            if text and not text.endswith("\n"):
                path.write_text(text + "\n", encoding="utf-8")

    def add(self, row: Row) -> None:
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            self.rows[row["item"], row["repeat"]] = row


class Run:
    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.meta: Row = self._json("run.json", {})
        self.rulings: Row = self._json("rulings.json", {"values": [], "answers": []})

    def _json(self, name: str, default: Row) -> Row:
        path = self.folder / name
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default

    def write(self, name: str, data: Any) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / name).write_text(
            json.dumps(data, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    @property
    def systems(self) -> dict[str, Row]:
        return self.meta.get("systems", {})

    def benchmark(self) -> Benchmark:
        if not self.meta:
            raise Stop(f"{self.folder} holds no run: start one with `ask`")
        return questions(self.meta["questions"])

    def items(self) -> dict[str, BenchmarkItem]:
        return {i.id: i for i in self.benchmark().items}

    def answers(self, system: str) -> Lines:
        return Lines(self.folder / "answers" / f"{system}.jsonl")

    def scored(self, system: str) -> Lines:
        return Lines(self.folder / "scored" / f"{system}.jsonl")

    def add_system(self, name: str, entry: Row, question_file: str, title: str) -> None:
        """Enter a system, or check that it is asked as before: answers given under other
        settings must not stand under one name."""
        if not SYSTEM_NAME.fullmatch(name):
            raise Stop(f"system name {name!r}: small letters, digits, '.', '_' and '-' only")
        if not self.meta:
            self.meta = {"questions": question_file, "title": title, "systems": {}}
        if self.meta["questions"] != question_file:
            raise Stop(f"this run asks {self.meta['questions']}, not {question_file}: "
                       "take another folder")
        old = self.systems.get(name)
        if old is not None and (old["adapter"], old["settings"]) != (
                entry["adapter"], entry["settings"]):
            raise Stop(f"{name} was asked with {old['settings']}, now {entry['settings']}: take "
                       "the same settings, another --name or another folder")
        if old is None:
            self.systems[name] = entry
            self.write("run.json", self.meta)


def text_of(answer: Row) -> str:
    """The whole answer as a reader sees it."""
    return " ".join(s["text"] for s in answer["segments"])


def counts(segment: Row) -> bool:
    """Whether a value in this part of an answer can count as found: a `claim` (checked by the
    system) or plain `text` can; `framing`, the words between claims, and any other kind cannot. A
    wrong value counts wherever it stands."""
    return segment["kind"] in ("claim", "text")
