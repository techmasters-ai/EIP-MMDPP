"""Asking, scoring, settling and reporting a new run, with stubs in place of every server."""
import csv
import json

import httpx
import pytest

from ragbench import client, scoring, systems
from ragbench.__main__ import main
from ragbench.report import parameters
from ragbench.settle import doubtful
from ragbench.store import Lines, Run, Stop

ENV = {"EIP_URL": "http://eip.test/v1", "AGENTIC_URL": "http://agentic.test",
       "AGENTIC_KEY": "secret-key", "JUDGE_URL": "http://model.test/v1", "JUDGE_MODEL": "judge-1"}


def reply(data, status=200):
    return httpx.Response(status, json=data)


def stated(**kw):
    return {"system": None, "own": True, "parameter": "prf", "variant": None, "mode": None,
            "value": "1", "unit": "Hz", "key": None, "same": False} | kw


class Servers:
    """The three servers: what they were asked, and what they answer."""

    def __init__(self):
        self.asked = []
        self.judged = []  # the entries the judge returns next
        self.end = "stop"  # how the model's replies end
        self.fail = 0  # this many of the next calls fail

    def __call__(self, method, url, *, headers=None, params=None, json=None, timeout=None):
        self.asked.append((method, url, headers, params, json))
        if self.fail:
            self.fail -= 1
            return reply({}, 503)
        if url.endswith("/agent/context"):
            return reply({"context": "PRF 1750-3500 Hz", "sources": [{}, {}]})
        if url.endswith("/retrieval/query"):
            return reply({"results": [{"content_text": "a report"}]})
        if url.endswith("/search/section"):
            return reply({}, 404)
        if url.endswith("/embeddings"):  # the meaning of a text: whether it names the radar
            return reply({"data": [{"index": i, "embedding": [1.0, float("Low Blow" in t)]}
                                   for i, t in enumerate(json["input"])]})
        if url.endswith("/chat/completions"):
            text = "search 1750-3500 Hz"
            if "response_format" in json:
                name = json["response_format"]["json_schema"]["name"]
                text = client.json.dumps({"entries": self.judged} if name == "parameter_entries"
                                         else {"verdict": "states", "reason": "r"})
            return reply({"choices": [{"finish_reason": self.end, "message": {"content": text}}]})
        if url.endswith("/search"):
            return reply({"run_id": "run_1"}, 202)
        if url.endswith("/status"):
            done = sum(a[1].endswith("/status") for a in self.asked) > 1
            return reply({"status": "COMPLETE" if done else "RUNNING", "stop_reason": None})
        if url.endswith("/trace"):
            return reply({"events": [{"event_type": "finished",
                                      "payload": {"budget": {"seconds": 12.5}}}]})
        return reply({"segments": [{"kind": "framing", "text": "It is:"},
                                   {"kind": "claim", "text": "PRF 1750-3500 Hz in search"}]})


@pytest.fixture
def servers(monkeypatch):
    stub = Servers()
    monkeypatch.setattr(httpx, "request", stub)
    monkeypatch.setattr(systems.time, "sleep", lambda s: None)
    for name in ("WRITER_URL", "WRITER_MODEL", "WRITER_KEY", "JUDGE_KEY", "AGENTIC_LABELS"):
        monkeypatch.delenv(f"RAGBENCH_{name}", raising=False)
    for name, value in ENV.items():
        monkeypatch.setenv(f"RAGBENCH_{name}", value)
    return stub


def test_eip_basic_is_asked_as_in_the_stored_runs(servers, tmp_path):
    assert main(["ask", str(tmp_path), "eip-basic", "--items", "v01", "--repeats", "2"]) == 0
    search, write, _, second = servers.asked
    assert search[1] == "http://eip.test/v1/agent/context"
    assert (search[3]["strategy"], search[3]["top_k"]) == ("basic", 30)
    assert write[1] == "http://model.test/v1/chat/completions"
    assert write[4]["messages"][1]["content"].endswith("\n\nPRF 1750-3500 Hz")
    assert (write[4]["temperature"], second[4]["temperature"]) == (0.0, 0.7)
    row = Run(tmp_path).answers("eip-basic").rows["v01", 1]
    assert row["segments"] == [{"kind": "text", "text": "search 1750-3500 Hz"}]
    assert row["passages"] == 2


def test_the_other_eip_searches(servers, tmp_path):
    for name in ("eip-hybrid", "eip-global", "eip-dossier"):
        assert main(["ask", str(tmp_path), name, "--items", "v01", "--repeats", "1"]) == 0
    run = Run(tmp_path)
    assert run.answers("eip-global").rows["v01", 1]["segments"][0]["text"] == "a report"
    assert "The graph holds no such system." in servers.asked[-1][4]["messages"][1]["content"]


@pytest.mark.parametrize(("name", "mode", "profile"), [
    ("agentic-thorough", "full", "normal"), ("agentic-fast", "full", "quick"),
    ("agentic-graph", "graph_only", "normal")])
def test_agentic_mmdp_is_asked_through_its_api(servers, tmp_path, name, mode, profile):
    assert main(["ask", str(tmp_path), name, "--items", "v01", "--repeats", "1"]) == 0
    method, url, headers, _, body = servers.asked[0]
    assert (method, url, headers) == ("POST", "http://agentic.test/search",
                                      {"X-API-Key": "secret-key"})
    assert body["question"].startswith("What pulse repetition frequency")
    assert (body["mode"], body["budget_profile"], body["query_labels"]) == (
        mode, profile, ["UNCLASSIFIED"])
    row = Run(tmp_path).answers(name).rows["v01", 1]
    assert (row["seconds"], row["state"]) == (12.5, "COMPLETE")  # the server's clock
    assert [s["kind"] for s in row["segments"]] == ["framing", "claim"]


def test_the_simple_search(servers, tmp_path, monkeypatch):
    monkeypatch.setenv("RAGBENCH_EMBED_URL", "http://model.test/v1")
    monkeypatch.setenv("RAGBENCH_EMBED_MODEL", "embed-1")
    folder, run = tmp_path / "passages", tmp_path / "run"
    folder.mkdir()
    (folder / "a.json").write_text(json.dumps(
        [{"file": "b.pdf", "page": n, "text": f"Another page {n}"} for n in range(1, 40)]
        + [{"file": "a.pdf", "page": 13, "section": "Table", "text": "Low Blow PRF 1750 Hz"}]))
    ask = ["ask", str(run), "simple-search", "--items", "v01", "--repeats", "1"]
    assert main(ask) == 2  # no passages given
    assert main([*ask, "--passages", str(folder)]) == 0
    sent = servers.asked[-1][4]["messages"][1]["content"]
    assert "\n\n[1] a.pdf, page 13, Table\nLow Blow PRF 1750 Hz\n\n[2] b.pdf" in sent
    assert "[30]" in sent and "[31]" not in sent
    assert Run(run).answers("simple-search").rows["v01", 1]["passages"] == 30


def test_no_key_or_address_reaches_a_file(servers, tmp_path):
    servers.fail = 1
    main(["ask", str(tmp_path), "agentic-fast", "--items", "v01"])
    main(["ask", str(tmp_path), "eip-basic", "--items", "v01"])
    written = "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file())
    assert "HTTP 503" in written
    assert not [x for x in ("secret-key", ".test") if x in written]


def test_ask_goes_on_where_it_stopped(servers, tmp_path):
    servers.fail = 1
    ask = ["ask", str(tmp_path), "eip-global", "--items", "v01,v02", "--repeats", "2"]
    assert main(ask) == 1  # one of four failed
    assert "error" in Run(tmp_path).answers("eip-global").rows["v01", 1]
    path = tmp_path / "answers" / "eip-global.jsonl"
    path.write_text(path.read_text() + '{"item": "v02", "rep')  # stopped while it wrote
    servers.asked.clear()
    assert main(ask) == 0
    assert len(servers.asked) == 1
    rows = Run(tmp_path).answers("eip-global").rows
    assert len(rows) == 4 and not any("error" in r for r in rows.values())


def test_a_run_does_not_mix_settings(servers, tmp_path, capsys):
    ask = ["ask", str(tmp_path), "eip-basic", "--items", "v01"]
    main(ask)
    assert main([*ask, "--top-k", "10"]) == 2
    assert "was asked with" in capsys.readouterr().err


def test_a_broken_line_inside_a_file_is_no_silent_loss(tmp_path):
    path = tmp_path / "x.jsonl"
    path.write_text('{"item": \n{"item": "v01", "repeat": 1}\n')
    with pytest.raises(Stop, match="line 1"):
        Lines(path)


def answers_file(tmp_path, answers):
    path = tmp_path / "mine.json"
    path.write_text(json.dumps({"answers": answers}))
    return ["ask", str(tmp_path / "run"), "file", "--file", str(path), "--name", "mine"]


@pytest.mark.parametrize("bad", [
    {"item": "v99", "text": "x"}, {"item": "v01"}, {"item": "v01", "text": "x", "repeat": 0},
    {"item": "v01", "text": 5}, {"item": "v01", "segments": [{"kind": "other", "text": "x"}]}])
def test_a_wrong_answers_file_is_refused(tmp_path, bad):
    assert main(answers_file(tmp_path, [bad])) == 2
    assert not (tmp_path / "run").exists()


def test_from_a_file_to_the_final_figures(servers, tmp_path, capsys):
    """ask, score (resumed), sheet, settle, report."""
    assert main(answers_file(tmp_path, [
        {"item": "v01", "seconds": 3, "text": "The PRF is 1750-3500 Hz in search, 99 Hz in track, "
                                              "and the odd PRF is 7 Hz."},
        {"item": "x01", "text": "It is not given."}])) == 0
    folder = tmp_path / "run"
    servers.judged = [stated(value="1750-3500", mode="search", key="e01", same=True),
                      stated(value="99", mode="track", key="e02"), stated(value="7")]
    servers.fail = 1
    assert main(["score", str(folder)]) == 1
    assert "1 answers failed or are not scored" in report_of(folder, capsys)
    assert main(["score", str(folder)]) == 0
    servers.asked.clear()
    assert main(["score", str(folder)]) == 0
    assert servers.asked == []  # nothing left to do
    assert main(["score", str(folder), "--judge-model", "judge-2"]) == 2  # no mixing of judges

    group = parameters(Run(folder))["mine"]["groups"]["values"]
    assert (group["share"], group["wrong_values"], group["open"]) == (0.5, 1, 2)
    assert "2 stated values wait for a person" in report_of(folder, capsys)

    assert main(["sheet", str(folder)]) == 0
    assert main(["sheet", str(folder)]) == 2  # never over a sheet someone may be filling
    sheet = folder / "sheet"
    for path in sheet.glob("*.tsv"):
        assert "mine" not in path.read_text()  # the system's name is hidden
    fill(sheet / "values-a.tsv", lambda r: {"verdict": "wrong", "reason": "p. 13"}
         if "| 99 Hz" in r["stated"] else {"verdict": "in_key", "key_entry": "e02"})
    assert main(["settle", str(folder)]) == 0
    group = parameters(Run(folder))["mine"]["groups"]["values"]
    assert (group["share"], group["wrong_values"], group["open"]) == (1.0, 1, 0)
    assert "| mine | 0 of 1 | 0 | 1 |" in report_of(folder, capsys)
    fill(sheet / "answers-a.tsv", lambda r: {"verdict": "says_so"})
    assert main(["settle", str(folder)]) == 0
    assert "| mine | 1 of 1 | 0 | 0 |" in report_of(folder, capsys)
    assert main(answers_file(tmp_path, [  # in other spacing, and `null` for no variant: ruled already
        {"item": "v01", "repeat": 2, "text": "the odd prf is 7 hz"}])) == 0
    servers.judged = [stated(parameter="P R F", value="7", unit="hz", variant="null")]
    assert main(["score", str(folder)]) == 0
    assert main(["sheet", str(folder), "--force"]) == 0
    assert "nothing is left" in capsys.readouterr().out


def report_of(folder, capsys):
    capsys.readouterr()
    assert main(["report", str(folder), "--answers", str(folder / "all.md")]) == 0
    return capsys.readouterr().out


def fill(path, verdict):
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    with path.open("w", encoding="utf-8-sig", newline="") as f:  # as a spreadsheet saves it
        w = csv.DictWriter(f, rows[0].keys(), delimiter="\t")
        w.writeheader()
        w.writerows(r | verdict(r) for r in rows)


@pytest.mark.parametrize("row", [{"verdict": "maybe"}, {"verdict": "in_key", "key_entry": "e99"}])
def test_a_verdict_that_cannot_be_is_refused(servers, tmp_path, row, capsys):
    main(answers_file(tmp_path, [{"item": "v01", "text": "PRF 7 Hz"}]))
    folder = tmp_path / "run"
    servers.judged = [stated(value="7")]
    main(["score", str(folder)])
    main(["sheet", str(folder)])
    fill(folder / "sheet" / "values-a.tsv", lambda r: row)
    assert main(["settle", str(folder)]) == 2
    assert "s001" in capsys.readouterr().err
    assert not (folder / "rulings.json").exists()


def test_a_value_the_code_accepted_can_be_taken_back(servers, tmp_path):
    main(answers_file(tmp_path, [{"item": "v01", "text": "The rate is 1750-3500 Hz"}]))
    folder = tmp_path / "run"
    servers.judged = [stated(parameter="rate", value="1750-3500", key="e01", same=True)]
    main(["score", str(folder)])
    main(["sheet", str(folder)])
    fill(folder / "sheet" / "values-a.tsv", lambda r: {"verdict": "wrong"})
    before = parameters(Run(folder))["mine"]["groups"]["values"]
    main(["settle", str(folder)])
    after = parameters(Run(folder))["mine"]["groups"]["values"]
    assert (before["share"], before["wrong_values"]) == (0.5, 0)
    assert (after["share"], after["wrong_values"], after["open"]) == (0.0, 1, 0)


def test_rulings_of_an_earlier_run_are_taken_over(servers, tmp_path, capsys):
    """What a stored answer gave and a reader ruled on needs no second look."""
    from ragbench.store import ROOT
    stored = Run(ROOT / "results" / "2026-12-25" / "parameters")
    ruling = next(r for r in stored.rulings["values"] if r["item"][0] == "v"
                  and r["outcome"] == "unsettled" and r["verdict"] == "in_key")
    main(answers_file(tmp_path, [{"item": ruling["item"], "text": f"It is {ruling['value']}."}]))
    folder = tmp_path / "run"
    servers.judged = [stated(**{k: ruling[k] for k in (
        "parameter", "value", "unit", "variant", "mode")})]
    main(["score", str(folder)])
    assert main(["sheet", str(folder), "--rulings-from", str(stored.folder)]) == 0
    out = capsys.readouterr().out
    assert "1 rulings taken" in out and "nothing is left" in out
    group = parameters(Run(folder))["mine"]["groups"]["values"]
    assert (group["open"], group["wrong_values"], group["share"] > 0) == (0, 0, True)


def test_the_fact_questions(servers, tmp_path, capsys):
    ask = answers_file(tmp_path, [{"item": "q01", "seconds": 2, "text": "2,760 days"},
                                  {"item": "n04", "text": "No photograph states it."}])
    assert main([*ask, "--questions", "facts-v1"]) == 0
    folder = tmp_path / "run"
    assert main(["score", str(folder)]) == 0
    assert "| mine | 1 of 1 | 1.000 | 0 | 0 | 0 | 0 | 1 | 2 | 2 |" in report_of(folder, capsys)
    main(["sheet", str(folder)])  # n04 has no fact to grade: a person reads it
    fill(folder / "sheet" / "answers-a.tsv", lambda r: {"verdict": "right"})
    main(["settle", str(folder)])
    assert "2 of 2 = 100%" in report_of(folder, capsys)


def test_two_readers_share_some_values(tmp_path, capsys):
    """On the stored run without its rulings: each reader gets half, and 60 values go to both."""
    from ragbench.settle import write_sheet
    from ragbench.store import ROOT
    stored = ROOT / "results" / "2026-12-25" / "parameters"
    for part in ("answers", "scored"):
        (tmp_path / part).symlink_to(stored / part)
    (tmp_path / "run.json").write_text((stored / "run.json").read_text())
    run = Run(tmp_path)
    del run.systems["simple-search"]
    write_sheet(run, readers=2)
    ids = [{r["id"] for r in csv.DictReader((tmp_path / "sheet" / f"values-{w}.tsv").open(
        encoding="utf-8", newline=""), delimiter="\t")} for w in "ab"]
    assert (len(ids[0] | ids[1]), len(ids[0] & ids[1])) == (413 + 130, 60)


def scored_one(servers, tmp_path, segments, *judged):
    """The run of one answer to v01, after `score`; `judged`: the entries read in every part."""
    main(answers_file(tmp_path, [{"item": "v01", "segments": [
        {"kind": "claim", "text": t} for t in segments]}]))
    servers.judged = list(judged)
    main(["score", str(tmp_path / "run")])
    return Run(tmp_path / "run")


def values(run):
    return parameters(run)["mine"]["groups"]["values"]


RIGHT = stated(value="1750-3500", mode="search", key="e01", same=True)


def test_a_value_the_answer_does_not_state_is_neither_found_nor_wrong(servers, tmp_path, capsys):
    run = scored_one(servers, tmp_path, ["The PRF is 900 Hz in search"], RIGHT,
                     stated(value="99", mode="track", key="e02"))
    group = values(run)
    assert (group["share"], group["wrong_values"], group["open"], group["uncovered"]) == (0, 0, 2, 1)
    assert "stand in no value read" in report_of(run.folder, capsys)
    main(["sheet", str(run.folder)])
    path = run.folder / "sheet" / "values-a.tsv"
    assert "[THE VALUE IS NOT IN THE TEXT] The PRF is 900 Hz in search" in path.read_text()
    fill(path, lambda r: {"verdict": "not_a_parameter"})
    main(["settle", str(run.folder)])
    run = Run(run.folder)
    assert {r["outcome"] for r in run.rulings["values"]} == {"not_in_text"}
    assert (values(run)["share"], values(run)["wrong_values"], values(run)["open"]) == (0, 0, 0)


def test_a_value_is_looked_for_in_its_own_part(servers, tmp_path):
    run = scored_one(servers, tmp_path, ["PRF 1750-3500 Hz in search", "It is a radar"], RIGHT)
    assert (values(run)["share"], values(run)["open"]) == (0.5, 1)


def test_the_judge_reads_a_part_with_the_text_before_it(servers, tmp_path):
    scored_one(servers, tmp_path, ["In search:", " ", "PRF 1750-3500 Hz", "Good."])
    title = 'title="text before the passage">\n'
    sent = [a[4]["messages"][1]["content"] for a in servers.asked]
    assert [s.count(title) for s in sent] == [0, 1, 2]
    assert title + "In search:\n" in sent[1] and 'title="passage">\nPRF 1750' in sent[1]


def test_an_in_key_ruling_credits_a_line_it_names_or_the_only_one_that_fits(servers, tmp_path):
    # the judge pairs the value with e01, but nothing in the answer says which line it is
    odd = stated(value="7", key="e01")
    run = scored_one(servers, tmp_path, ["PRF 7 Hz"], odd)
    ruling = {k: odd[k] for k in ("parameter", "value", "unit", "variant", "mode")} | {
        "item": "v01", "outcome": "wrong", "verdict": "in_key", "reason": ""}

    def ruled(*entries):
        run.rulings["values"] = [ruling | {"entry": e} for e in entries]
        group = values(run)
        return group["share"], group["wrong_values"], group["open"]
    assert ruled() == ruled("") == (0, 1, 1)
    assert ruled("e02") == (0.5, 0, 0)
    assert ruled("", "e02") == (0, 1, 1)  # of two rulings on a value the first in the file counts
    with pytest.raises(Stop, match="key entry"):
        ruled("e99")


def test_an_answer_over_the_budget_is_not_scored(servers, tmp_path, capsys):
    run = scored_one(servers, tmp_path, ["PRF 1750-3500 Hz"] * (scoring.MAX_SEGMENTS + 1), RIGHT)
    assert servers.asked == []
    assert "at most 60" in run.scored("mine").rows["v01", 1]["error"]
    assert "1 answers failed or are not scored" in report_of(run.folder, capsys)


def test_an_answer_with_too_many_values_is_not_scored(servers, tmp_path):
    run = scored_one(servers, tmp_path, ["PRF 1750-3500 Hz"] * 8, *[RIGHT] * 79)
    assert len(servers.asked) == scoring.MAX_ENTRIES // 79 + 1  # and nothing is asked in vain
    assert "more than 500" in run.scored("mine").rows["v01", 1]["error"]


def test_a_stored_reading_is_held_to_the_budget_too(servers, tmp_path, monkeypatch):
    run = scored_one(servers, tmp_path, ["PRF 1750-3500 Hz"] * 2, RIGHT)
    monkeypatch.setattr(scoring, "MAX_ENTRIES", 1)
    assert (parameters(run)["mine"]["missing"], doubtful(run)) == (1, {})


@pytest.mark.parametrize("end", ["length", "content_filter", None])
def test_a_reply_that_did_not_end_by_itself_is_no_reading(servers, tmp_path, end):
    servers.end = end
    run = scored_one(servers, tmp_path, ["PRF 1750-3500 Hz"], RIGHT)
    assert run.scored("mine").rows["v01", 1]["error"] == "the reply did not end normally"


def test_readings_of_two_prompt_versions_do_not_mix(servers, tmp_path, capsys):
    run = scored_one(servers, tmp_path, ["PRF 1750-3500 Hz"], RIGHT)
    path = run.folder / "scored" / "mine.jsonl"
    path.write_text(path.read_text().replace("eval_entries@2", "eval_entries@1"))
    main(answers_file(tmp_path, [{"item": "v02", "text": "7"}]))
    assert main(["score", str(run.folder)]) == 2
    assert "--again" in capsys.readouterr().err
    assert values(Run(run.folder))["share"] == 0.5  # what is stored is scored all the same
    assert main(["score", str(run.folder), "--again"]) == 0
    assert {r["prompt"] for r in run.scored("mine").rows.values()} == {"eval_entries@2"}
