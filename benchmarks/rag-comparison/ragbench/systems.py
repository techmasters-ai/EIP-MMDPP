"""How each system is asked. An adapter takes a question and the repeat's number and returns the
answer's line: `seconds`, `segments`, and what else is worth keeping. To add a system, write one
more function and enter it in ADAPTERS, or bring its answers in a file (`read_file`)."""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ragbench.benchmark import BenchmarkItem
from ragbench.client import CallFailed, Model, call
from ragbench.prompts import WRITER
from ragbench.simple import Passages, prompt
from ragbench.store import QUESTIONS, Row, Stop


@dataclass
class Config:
    eip_url: str | None = None  # ends in /v1
    agentic_url: str | None = None
    agentic_key: str | None = field(default=None, repr=False)
    agentic_labels: tuple[str, ...] = ("UNCLASSIFIED",)
    writer: Model | None = None  # writes the answer for systems that only find passages
    embedder: Model | None = None  # for the simple search
    passages: Passages | None = None  # what the simple search searches
    top_k: int = 30
    writer_max_tokens: int = 6000
    poll_seconds: float = 2.0
    wait_seconds: float = 1800.0


def _need(value: Any, what: str) -> Any:
    if not value:
        raise Stop(f"{what} is not set (see ragbench.env.example)")
    return value


def _text(text: str) -> list[Row]:
    return [{"kind": "text", "text": text}]


def _written(cfg: Config, item: BenchmarkItem, repeat: int, found: str, started: float) -> Row:
    """An answer the writer model makes from what the system found. The first repeat is asked at
    temperature 0, the others at 0.7, so they show how much the answer varies."""
    searched = time.monotonic() - started
    writer = _need(cfg.writer, "the writer model")
    text = writer.chat([{"role": "system", "content": WRITER},
                        {"role": "user", "content": f"Question: {item.question}\n\n{found}"}],
                       temperature=0.0 if repeat == 1 else 0.7, max_tokens=cfg.writer_max_tokens)
    return {"seconds": round(time.monotonic() - started, 1), "search_seconds": round(searched, 1),
            "segments": _text(text)}


# --- EIP-MMDPP ---------------------------------------------------------------------------------

def _eip_passages(strategy: str) -> Callable[[Config, BenchmarkItem, int], Row]:
    def ask(cfg: Config, item: BenchmarkItem, repeat: int) -> Row:
        url, started = _need(cfg.eip_url, "RAGBENCH_EIP_URL"), time.monotonic()
        found = call("GET", f"{url}/agent/context", params={
            "query": item.question, "strategy": strategy, "top_k": cfg.top_k})
        return _written(cfg, item, repeat, found["context"], started) | {
            "passages": len(found.get("sources") or [])}
    return ask


def _eip_global(cfg: Config, item: BenchmarkItem, repeat: int) -> Row:
    """`Global Research` in EIP's pages: its own written answer from the community reports."""
    url, started = _need(cfg.eip_url, "RAGBENCH_EIP_URL"), time.monotonic()
    found = call("POST", f"{url}/retrieval/query", body={
        "query_text": item.question, "strategy": "global", "top_k": 10})
    text = found["results"][0]["content_text"] if found.get("results") else ""
    return {"seconds": round(time.monotonic() - started, 1), "segments": _text(text or "")}


_INTERNAL = ("updated_at", "node_id", "system_name_key")


def _fields(entry: Row) -> list[str]:
    return [f"- {k}: {v}" for k, v in (entry.get("properties") or {}).items()
            if not k.startswith("_") and k not in _INTERNAL]


def dossier_sheet(found: Row | None) -> str:
    """The dossier's stored fields as text for the writer model."""
    if found is None:
        return "The graph holds no such system."
    root = found["resolved_root"]
    out = [f"System: {root['name']} ({root['entity_type']})", *_fields(root)]
    if found["field_groups"]:
        groups = [{k: v for k, v in g.items() if k != "evidence"} for g in found["field_groups"]]
        out.append("Field groups: " + json.dumps(groups, ensure_ascii=False)[:20000])
    for other in found["related_systems"]:
        out += [f"Related system: {other['name']} ({other['entity_type']})", *_fields(other)]
    return "\n".join(out)


def _eip_dossier(cfg: Config, item: BenchmarkItem, repeat: int) -> Row:
    """`System Dossier`: the graph's stored fields of one system. A person names the system: the
    names for each question stand in questions/eip-dossier-names.json."""
    url = _need(cfg.eip_url, "RAGBENCH_EIP_URL")
    names = json.loads((QUESTIONS / "eip-dossier-names.json").read_text(encoding="utf-8"))
    if item.id not in names:
        raise Stop(f"question {item.id} has no system name in questions/eip-dossier-names.json")

    def sheet(name: str) -> str:
        try:
            return dossier_sheet(call("POST", f"{url}/query-profiles/search/section", body={
                "profile_id": "system_dossier", "query_text": name}))
        except CallFailed as exc:
            if exc.status == 404:
                return dossier_sheet(None)
            raise
    started = time.monotonic()
    return _written(cfg, item, repeat, "\n\n".join(map(sheet, names[item.id])), started)


# --- agentic-mmdp ------------------------------------------------------------------------------

ENDED = ("COMPLETE", "PARTIAL", "FAILED")


def _agentic(mode: str, profile: str) -> Callable[[Config, BenchmarkItem, int], Row]:
    def ask(cfg: Config, item: BenchmarkItem, repeat: int) -> Row:
        url = _need(cfg.agentic_url, "RAGBENCH_AGENTIC_URL").rstrip("/")
        headers = {"X-API-Key": _need(cfg.agentic_key, "RAGBENCH_AGENTIC_KEY")}
        started = time.monotonic()
        run = call("POST", f"{url}/search", headers=headers, body={
            "question": item.question, "mode": mode, "budget_profile": profile,
            "query_labels": list(cfg.agentic_labels)})["run_id"]
        while True:
            state = call("GET", f"{url}/runs/{run}/status", headers=headers)
            if state.get("status") in ENDED:
                break
            if time.monotonic() - started > cfg.wait_seconds:
                raise CallFailed(f"no answer within {cfg.wait_seconds:.0f} s")
            time.sleep(cfg.poll_seconds)
        waited = round(time.monotonic() - started, 1)
        detail = call("GET", f"{url}/runs/{run}", headers=headers)
        trace = call("GET", f"{url}/runs/{run}/trace", headers=headers, params={"marked": "true"})
        events = trace.get("events") if isinstance(trace, dict) else trace
        # the server's own clock, as in the stored results; it leaves out the wait for a free place
        own = next((e["payload"]["budget"]["seconds"] for e in events or []
                    if e.get("event_type") == "finished"
                    and "seconds" in ((e.get("payload") or {}).get("budget") or {})), None)
        return {"seconds": waited if own is None else own, "waited_seconds": waited,
                "state": state["status"], "stop_reason": state.get("stop_reason"),
                "segments": [{"kind": s["kind"], "text": s.get("text") or ""}
                             for s in detail.get("segments") or []]}
    return ask


# --- the simple search -------------------------------------------------------------------------

def _simple(cfg: Config, item: BenchmarkItem, repeat: int) -> Row:
    passages = _need(cfg.passages, "--passages FOLDER")
    embedder, writer = _need(cfg.embedder, "the embedding model"), _need(cfg.writer, "the writer model")
    passages.prepare(embedder)
    started = time.monotonic()
    found = passages.find(item.question, embedder, cfg.top_k)
    searched = time.monotonic() - started
    text = writer.chat(prompt(item.question, found), temperature=0.0 if repeat == 1 else 0.7,
                       max_tokens=cfg.writer_max_tokens)
    return {"seconds": round(time.monotonic() - started, 1), "search_seconds": round(searched, 1),
            "passages": len(found), "segments": _text(text)}


@dataclass(frozen=True)
class Adapter:
    label: str
    ask: Callable[[Config, BenchmarkItem, int], Row]
    writes: bool = False  # needs the writer model
    passages: bool = False  # takes --top-k
    searches_folder: bool = False  # needs --passages and the embedding model
    fixed: tuple[tuple[str, str], ...] = ()

    def settings(self, cfg: Config) -> Row:
        """What the answers depend on, for run.json. Never an address or a key."""
        out: Row = dict(self.fixed)
        if self.passages:
            out["top_k"] = cfg.top_k
        if self.writes:
            out |= {"writer": _need(cfg.writer, "the writer model").name,
                    "writer_max_tokens": cfg.writer_max_tokens}
        if self.searches_folder:
            out |= {"embedder": _need(cfg.embedder, "the embedding model").name,
                    "passages": _need(cfg.passages, "--passages FOLDER").digest}
        return out


ADAPTERS = {
    "eip-basic": Adapter("EIP Basic", _eip_passages("basic"), writes=True, passages=True),
    "eip-hybrid": Adapter("EIP Hybrid", _eip_passages("hybrid"), writes=True, passages=True),
    "eip-global": Adapter("EIP Global", _eip_global),
    "eip-dossier": Adapter("EIP System Dossier", _eip_dossier, writes=True),
    "agentic-thorough": Adapter("agentic-mmdp, thorough", _agentic("full", "normal"),
                                fixed=(("mode", "full"), ("budget_profile", "normal"))),
    "agentic-fast": Adapter("agentic-mmdp, fast", _agentic("full", "quick"),
                            fixed=(("mode", "full"), ("budget_profile", "quick"))),
    "agentic-graph": Adapter("agentic-mmdp, graph only", _agentic("graph_only", "normal"),
                             fixed=(("mode", "graph_only"), ("budget_profile", "normal"))),
    "simple-search": Adapter("Simple search", _simple, writes=True, passages=True,
                             searches_folder=True),
}


def read_file(path: Path, items: dict[str, BenchmarkItem]) -> list[Row]:
    """Another system's answers: `{"answers": [{"item": "v01", "repeat": 1, "seconds": 3.2,
    "text": "..."}]}`. `repeat` is 1 and `seconds` unknown when left out; `segments` (a list of
    `{"kind": "claim" | "framing" | "text", "text": "..."}`) may stand in place of `text`."""
    try:
        given = json.loads(path.read_text(encoding="utf-8"))["answers"]
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise Stop(f"{path.name}: cannot be read as {{\"answers\": [...]}} "
                   f"({type(exc).__name__})") from None
    out, seen = [], set()
    for n, a in enumerate(given, 1):
        where = f"{path.name}, answer {n}"
        if not isinstance(a, dict) or a.get("item") not in items:
            raise Stop(f"{where}: `item` is not a question of this file")
        if ("text" in a) == ("segments" in a):
            raise Stop(f"{where}: needs either `text` or `segments`")
        segments = a["segments"] if "segments" in a else _text(a["text"])
        if not isinstance(segments, list) or not all(
                isinstance(s, dict) and s.get("kind") in ("claim", "framing", "text")
                and isinstance(s.get("text"), str) for s in segments):
            raise Stop(f"{where}: every part needs `kind` (claim, framing or text) and `text`")
        repeat, seconds = a.get("repeat", 1), a.get("seconds")
        if type(repeat) is not int or repeat < 1 or type(seconds) not in (int, float, type(None)):
            raise Stop(f"{where}: `repeat` is a whole number from 1, `seconds` a number")
        if (a["item"], repeat) in seen:
            raise Stop(f"{where}: {a['item']} repeat {repeat} stands twice")
        seen.add((a["item"], repeat))
        out.append({"item": a["item"], "repeat": repeat, "seconds": seconds, "segments": [
            {"kind": s["kind"], "text": s["text"]} for s in segments]})
    return out
