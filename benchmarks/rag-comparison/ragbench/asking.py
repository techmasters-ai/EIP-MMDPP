"""`ask`: put the questions to a system and keep its answers."""
from __future__ import annotations

import concurrent.futures as cf
import datetime as dt
from collections.abc import Callable
from pathlib import Path
from typing import Any

from ragbench.client import CallFailed
from ragbench.store import Row, Run, questions
from ragbench.systems import ADAPTERS, Config, read_file


def ask_system(run: Run, system: str, cfg: Config, *, question_file: str, title: str,
               name: str | None = None, repeats: int = 3, only: set[str] | None = None,
               concurrency: int = 1, say: Callable[[str], Any] = print) -> int:
    """Ask every question `repeats` times; an answer the run already holds is not asked again, a
    failed one is. The number of failures."""
    adapter, name = ADAPTERS[system], name or system
    items = [i for i in questions(question_file).items if only is None or i.id in only]
    run.add_system(name, {"label": adapter.label if name == system else name, "adapter": system,
                          "settings": adapter.settings(cfg), "asked": dt.date.today().isoformat()},
                   question_file, title)
    answers = run.answers(name)
    todo = [(i, r) for i in items for r in range(1, repeats + 1)
            if "error" in answers.rows.get((i.id, r), {"error": "not asked yet"})]

    def one(work) -> bool:
        item, repeat = work
        row: Row = {"item": item.id, "repeat": repeat}
        try:
            row |= adapter.ask(cfg, item, repeat)
        except CallFailed as exc:
            row["error"] = str(exc)
        answers.add(row)
        say(f"{name} {item.id} repeat {repeat}: {row.get('error') or str(row['seconds']) + ' s'}")
        return "error" in row

    with cf.ThreadPoolExecutor(concurrency) as pool:
        work = [pool.submit(one, w) for w in todo]
        try:
            return sum(w.result() for w in cf.as_completed(work))
        except BaseException:  # a refused sign-in or Ctrl-C: start no further question
            pool.shutdown(wait=False, cancel_futures=True)
            raise


def take_file(run: Run, path: Path, *, name: str, question_file: str, title: str,
              say: Callable[[str], Any] = print) -> int:
    """Take another system's answers from a file; an answer the run already holds the same is left."""
    rows = read_file(path, {i.id: i for i in questions(question_file).items})
    run.add_system(name, {"label": name, "adapter": "file", "settings": {},
                          "asked": dt.date.today().isoformat()}, question_file, title)
    answers = run.answers(name)
    new = [r for r in rows if answers.rows.get((r["item"], r["repeat"])) != r]
    for row in new:
        answers.add(row)
    say(f"{name}: {len(rows)} answers in the file, {len(new)} new")
    return 0
