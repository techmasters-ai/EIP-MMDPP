"""The command line. `python -m ragbench <command> --help` explains each command.

Addresses, model names and keys come from the environment (ragbench.env.example lists them) or,
except keys, from options. A key is never written to a file."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from pydantic import ValidationError

from ragbench import graph
from ragbench.asking import ask_system, take_file
from ragbench.client import Model
from ragbench.report import report, side_by_side
from ragbench.scoring import score_run
from ragbench.settle import reuse, settle, write_sheet
from ragbench.simple import Passages
from ragbench.store import Run, Stop, questions
from ragbench.systems import ADAPTERS, Config


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(f"RAGBENCH_{name}") or default


def _model(args: argparse.Namespace, role: str) -> Model | None:
    """The writer, the judge or the embedding model; the judge's settings serve the writer too when it has none."""
    url = getattr(args, f"{role}_url", None) or _env(f"{role.upper()}_URL")
    name = getattr(args, f"{role}_model", None) or _env(f"{role.upper()}_MODEL")
    key = _env(f"{role.upper()}_KEY")
    if role == "writer" and not url and not name:
        return _model(args, "judge")
    if not url or not name:
        return None
    return Model(url, name, key)


def _items(args: argparse.Namespace, question_file: str) -> set[str] | None:
    if not args.items:
        return None
    wanted = set(args.items.split(","))
    if unknown := wanted - {i.id for i in questions(question_file).items}:
        raise Stop(f"no such question: {', '.join(sorted(unknown))}")
    return wanted


def _ask(args: argparse.Namespace) -> int:
    run = Run(args.run)
    question_file = args.questions or run.meta.get("questions", "parameters-v1")
    title = args.title or run.meta.get("title") or args.run.name
    if args.system == "file":
        if not args.file or not args.name:
            raise Stop("`ask ... file` needs --file ANSWERS.json and --name NAME")
        return take_file(run, args.file, name=args.name, question_file=question_file, title=title)
    cfg = Config(eip_url=(args.eip_url or _env("EIP_URL") or "").rstrip("/") or None,
                 agentic_url=args.agentic_url or _env("AGENTIC_URL"),
                 agentic_key=_env("AGENTIC_KEY"),
                 agentic_labels=tuple((_env("AGENTIC_LABELS") or "UNCLASSIFIED").split(",")),
                 writer=_model(args, "writer"), embedder=_model(args, "embed"),
                 passages=Passages(args.passages) if args.passages else None, top_k=args.top_k,
                 writer_max_tokens=args.writer_max_tokens)
    return ask_system(run, args.system, cfg, question_file=question_file, title=title,
                      name=args.name, repeats=args.repeats, only=_items(args, question_file),
                      concurrency=args.concurrency)


def _score(args: argparse.Namespace) -> int:
    run, judge = Run(args.run), _model(args, "judge")
    if judge is None:
        raise Stop("RAGBENCH_JUDGE_URL and RAGBENCH_JUDGE_MODEL are not set")
    run.benchmark()
    return score_run(run, judge, systems=args.systems.split(",") if args.systems else None,
                     only=_items(args, run.meta["questions"]), concurrency=args.concurrency,
                     again=args.again)


def _sheet(args: argparse.Namespace) -> int:
    run = Run(args.run)
    if args.rulings_from:
        reuse(run, Run(args.rulings_from))
    write_sheet(run, sample=args.sample, readers=args.readers, shared=args.shared,
                force=args.force)
    return 0


def _settle(args: argparse.Namespace) -> int:
    settle(Run(args.run))
    return 0


def _report(args: argparse.Namespace) -> int:
    if graph.is_graph(args.run):
        if args.answers:
            raise Stop("a graph comparison has no answers")
        data, text = graph.report(args.run)
    else:
        run = Run(args.run)
        data, text = report(run)
        if args.answers:
            args.answers.write_text(side_by_side(run, data), encoding="utf-8")
    print(text, end="")
    if args.json:
        args.json.write_text(json.dumps(data, ensure_ascii=False, indent=1) + "\n",
                             encoding="utf-8")
    return 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m ragbench", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def command(name: str, does, text: str) -> argparse.ArgumentParser:
        c = sub.add_parser(name, help=text, description=text)
        c.set_defaults(does=does)
        c.add_argument("run", type=Path, help="the run's folder, such as runs/my-run")
        return c

    a = command("ask", _ask, "ask a system the questions, or take its answers from a file")
    a.add_argument("system", choices=[*ADAPTERS, "file"])
    a.add_argument("--questions", help="question file in questions/ (default: parameters-v1)")
    a.add_argument("--repeats", type=int, default=3)
    a.add_argument("--items", help="only these questions: v01,l02")
    a.add_argument("--name", help="another name for the system in this run")
    a.add_argument("--title", help="the run's title in reports")
    a.add_argument("--file", type=Path, help="with `file`: the answers")
    a.add_argument("--concurrency", type=int, default=1, help="questions at a time")
    a.add_argument("--top-k", type=int, default=30, help="passages for EIP Basic, Hybrid and the simple search")
    a.add_argument("--passages", type=Path, help="with simple-search: a folder of passages")
    a.add_argument("--writer-max-tokens", type=int, default=6000)
    for option in ("eip-url", "agentic-url", "writer-url", "writer-model", "embed-url",
                   "embed-model"):
        a.add_argument(f"--{option}")

    s = command("score", _score, "let the judge model read the answers not scored yet")
    s.add_argument("--systems", help="only these: eip-basic,my-system")
    s.add_argument("--items", help="only these questions: v01,l02")
    s.add_argument("--concurrency", type=int, default=1, help="answers at a time")
    s.add_argument("--again", action="store_true", help="score everything anew")
    s.add_argument("--judge-url")
    s.add_argument("--judge-model")

    t = command("sheet", _sheet, "write the doubtful values for a person, system names hidden")
    t.add_argument("--sample", type=int, default=130,
                   help="how many values the code accepted to check too (default 130)")
    t.add_argument("--readers", type=int, choices=(1, 2), default=1)
    t.add_argument("--shared", type=int, default=60, help="with two readers: values both read")
    t.add_argument("--rulings-from", type=Path, metavar="RUN",
                   help="first take over another run's rulings on the same values")
    t.add_argument("--force", action="store_true", help="replace a sheet that is there")

    command("settle", _settle, "read the filled sheet into the run's rulings")

    r = command("report", _report, "print the figures of a run")
    r.add_argument("--answers", type=Path, help="also write all answers side by side (markdown)")
    r.add_argument("--json", type=Path, help="also write the figures as JSON")
    return p


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return 1 if args.does(args) else 0
    except Stop as exc:
        print(f"ragbench: {exc}", file=sys.stderr)
    except ValidationError as exc:
        print(f"ragbench: the question file is not valid:\n{exc}", file=sys.stderr)
    except KeyboardInterrupt:
        print("ragbench: stopped; the same command goes on from here", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
