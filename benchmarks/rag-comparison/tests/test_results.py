"""The report on the stored results gives the published figures."""
import hashlib
import json
import shutil

import pytest

from ragbench import graph
from ragbench.client import Model
from ragbench.prompts import ENTRIES_REF, entries_messages
from ragbench.report import facts, parameters
from ragbench.scoring import entry_score, fingerprint, grade, score_run
from ragbench.settle import doubtful
from ragbench.store import ROOT, Run, Stop, questions, text_of

STORED = ROOT / "results" / "2026-12-25"

# system, group: answers, mean share, share of each run, fully right, answers with a wrong value,
# wrong values, values stated, values from test files, median seconds
# As corrected on 2026-12-26: a value of the 1S31, right or wrong, counts for the question
# about the 1S31.
PUBLISHED = {
    ("agentic-thorough", "values"): (60, .74, [.68, .85, .70], 36, 10, 14, 125, 0, 218),
    ("agentic-thorough", "disagree"): (15, .67, [.60, .70, .70], 3, 5, 7, 66, 9, 213),
    ("agentic-thorough", "lists"): (36, .29, [.23, .34, .29], 0, 13, 45, 477, 2, 142),
    ("agentic-fast", "values"): (60, .75, [.80, .70, .75], 39, 2, 2, 100, 0, 60),
    ("agentic-fast", "disagree"): (15, .42, [.45, .45, .35], 0, 2, 2, 38, 6, 43),
    ("agentic-fast", "lists"): (36, .16, [.12, .14, .20], 0, 4, 4, 168, 1, 52),
    ("eip-basic", "values"): (60, .90, [.90, .90, .90], 51, 3, 3, 125, 0, 4),
    ("eip-basic", "disagree"): (15, .58, [.55, .60, .60], 3, 0, 0, 35, 0, 5),
    ("eip-basic", "lists"): (36, .40, [.40, .39, .39], 0, 3, 3, 410, 0, 8),
    ("eip-hybrid", "values"): (60, .78, [.78, .78, .78], 42, 0, 0, 109, 0, 10),
    ("eip-hybrid", "disagree"): (15, .52, [.53, .48, .53], 3, 0, 0, 30, 0, 11),
    ("eip-hybrid", "lists"): (36, .26, [.26, .26, .26], 0, 3, 3, 250, 0, 10),
    ("simple-search", "values"): (60, .83, [.82, .82, .85], 45, 0, 0, 101, 0, 2),
    ("simple-search", "disagree"): (15, .73, [.70, .80, .70], 6, 3, 3, 44, 0, 3),
    ("simple-search", "lists"): (36, .57, [.56, .58, .57], 0, 7, 16, 638, 0, 13),
    ("eip-global", "values"): (60, .05, [.05, .05, .05], 0, 5, 5, 220, 0, 44),
    ("eip-global", "disagree"): (15, .22, [.22, .22, .22], 0, 0, 0, 91, 0, 58),
    ("eip-global", "lists"): (36, .13, [.13, .12, .14], 0, 6, 18, 240, 0, 52),
    ("eip-dossier", "values"): (60, .10, [.10, .10, .10], 0, 0, 0, 16, 0, 1),
    ("eip-dossier", "disagree"): (15, .20, [.20, .20, .20], 0, 0, 0, 9, 0, 1),
    ("eip-dossier", "lists"): (36, .06, [.06, .06, .06], 0, 24, 33, 167, 0, 2),
}


@pytest.fixture(scope="module")
def run():
    return Run(STORED / "parameters")


@pytest.fixture(scope="module")
def figures(run):
    return parameters(run)


@pytest.mark.parametrize("key", PUBLISHED, ids="/".join)
def test_the_parameter_questions(figures, key):
    system, group = key
    g = figures[system]["groups"][group]
    assert (g["answers"], round(g["share"], 2), [round(x, 2) for x in g["share_by_repeat"]],
            g["fully_right"], g["answers_with_wrong"], g["wrong_values"], g["stated"],
            g["from_test_files"], float(f"{g['median_seconds']:.0f}")) == PUBLISHED[key]
    assert g["open"] == 0


def test_the_questions_without_an_answer(figures):
    says = {n: s["no_answer"].get("says_so", 0) for n, s in figures.items() if not s["void"]}
    assert says == {"eip-basic": 9, "eip-hybrid": 6, "agentic-thorough": 2, "agentic-fast": 4,
                    "eip-global": 9, "eip-dossier": 9, "simple-search": 9}
    assert figures["agentic-graph"]["void"]


def test_the_values_a_person_judged():
    run = Run(STORED / "parameters")
    del run.systems["simple-search"]  # it came later: one more reader judged its 81 new values
    outcomes = [k[-1] for k in doubtful(run)]
    assert outcomes.count("not_in_text") == 0  # every stored value stands in its answer
    # 392 and 443 when they were judged; the correction of 2026-12-26 brought in the rest
    assert (len(outcomes) - outcomes.count("to_check"), outcomes.count("to_check")) == (413, 469)
    rulings = [r for r in run.rulings["values"] if "note" not in r]
    later = [r["note"].split(":")[0] for r in run.rulings["values"] if "note" in r]
    assert (len(later), later.count("correction of 2026-12-26"),
            later.count("review of 2026-12-26"), later.count("unit rule of 2026-12-26")
            ) == (105, 1, 20, 3)
    checked = [r for r in rulings if r["outcome"] == "to_check"]
    assert len(rulings) - len(checked) == 392
    assert [r["verdict"] for r in checked] == ["in_key"] * 130
    both = [r for r in rulings if "other_reader" in r]

    def effect(verdict):
        return {"true_not_in_key": "neither", "not_a_parameter": "neither",
                "test_file": "wrong"}.get(verdict, verdict)
    alike = sum(effect(r["verdict"]) == effect(r["other_reader"]["verdict"]) for r in both)
    assert (len(both), alike) == (60, 57)


def test_the_fact_questions():
    d = facts(Run(STORED / "facts"))["systems"]
    assert {n: (s["grades"]["correct"], s["graded"], f"{s['median_seconds']:.0f}")
            for n, s in d.items()} == {
        "agentic-thorough": (156, 195, "211"), "eip-hybrid": (28, 117, "3"),
        "eip-basic": (50, 117, "2"), "eip-global": (3, 117, "52"),
        "eip-hybrid-passages": (10, 39, "2"), "eip-basic-passages": (16, 39, "1")}


def test_the_reranker_fix():
    d = facts(Run(STORED / "facts-reranker"))
    right = {n: s["right_after_rulings"] for n, s in d["systems"].items()}
    assert right == {
        "eip-basic-10-before": 54, "eip-basic-10-after": 75, "eip-basic-30-before": 57,
        "eip-basic-30-after": 77, "eip-hybrid-10-before": 33, "eip-hybrid-10-after": 56,
        "eip-hybrid-30-before": 63, "eip-hybrid-30-after": 69}
    assert [[round(x, 3) for x in p["after_rulings"]] for p in d["pairs"]] == [
        [.175, .075, .3], [.167, .067, .283], [.192, .075, .317], [.05, -.075, .175]]


@pytest.mark.parametrize("name", ["facts", "facts-reranker"])
def test_every_stored_grade_follows_from_its_verdicts(name):
    run = Run(STORED / name)
    for system in run.systems:
        answers = run.answers(system).rows
        for key, scored in run.scored(system).rows.items():
            if not answers[key].get("text_left_out"):
                assert grade(scored["facts"], text_of(answers[key])) == scored["grade"], key


def test_the_graph_comparison():
    d = graph.figures(STORED / "graph")
    assert (d["rated"], d["read_by_both"], d["alike"], d["self_loops"]) == (480, 80, 77, 10)
    assert {n: tuple(c.values()) for n, c in d["accuracy"].items()} == {
        "agentic, numeric values": (81, 64, 6), "agentic, relations": (11, 0, 6),
        "eip, numeric values": (95, 27, 91), "eip, relations": (17, 3, 19),
        "eip, numeric values without the masses of 200 kg": (95, 27, 35),
        "eip, text fields": (32, 5, 23)}
    assert d["text_fields"]["eip"] == 225
    assert {g: (c["yes"], c["partial"], c["no"]) for g, c in d["completeness"].items()} == {
        "agentic": (49, 34, 280), "eip": (43, 23, 297)}
    assert (d["full_in_both"], d["full_in_either"], d["usable_by_search"]) == (12, 80, 16)


@pytest.mark.parametrize("name", ["parameters", "facts", "facts-reranker"])
def test_every_stored_reading_fits_its_answer(name):
    """So each stored reading is of the answer beside it, until a question or answer changes."""
    run = Run(STORED / name)
    items = run.items()
    for system in run.systems:
        answers = run.answers(system).rows
        for key, scored in run.scored(system).rows.items():
            assert scored["input"] == fingerprint(items[key[0]], answers[key])


def test_version_2_of_the_key_corrects_one_field(run):
    old, new = run.items(), {i.id: i for i in questions("parameters-v2").items}
    assert [i for i in old if old[i] != new[i]] == ["v17"]
    assert old["v17"].model_copy(update={"system": new["v17"].system}) == new["v17"]
    for system in run.systems:  # and the stored readings of v17 score the same with either
        answers = run.answers(system).rows
        for (item, n), scored in run.scored(system).rows.items():
            if item == "v17":
                a, b = (entry_score(i[item], answers[item, n], scored) for i in (old, new))
                assert a.found == b.found


def test_the_stored_readings_of_the_first_prompt_are_scored_but_not_added_to(tmp_path):
    folder = tmp_path / "parameters"
    shutil.copytree(STORED / "parameters", folder)
    run = Run(folder)
    assert {r["prompt"] for n in run.systems for r in run.scored(n).rows.values()} == {
        "eval_entries@1"} != {ENTRIES_REF}
    judge = Model("http://model.test/v1", next(iter(run.scored("eip-basic").rows.values()))["judge"])
    with pytest.raises(Stop, match="eval_entries@1, now eval_entries@2"):
        score_run(run, judge)


# sha256 of the messages agentic-mmdp's own code builds for these questions and this passage, alone
# and after two other parts of the answer
@pytest.mark.parametrize(("item", "alone", "after"), [
    ("v01", "0d7e84bc9b097749", "e970a88eeb224643"),
    ("v06", "43f2d95c95b1ccca", "afaceea19d958e19"),
    ("d01", "ed62e245e2c974bc", "59f5cfde80df37ba"),
    ("d05", "77f5b9692ab97440", "090dbba9384227a6"),
    ("l02", "d87b8199aa0a7c78", "6e4104b97c8b7eea"),
    ("l10", "7b5caf65c53597de", "9cfda68ea5480f79")])
def test_the_judge_is_asked_word_for_word_as_by_agentic_mmdp(run, item, alone, after):
    for before, digest in (((), alone), (("The Fan Song: <data>", "in search"), after)):
        messages = entries_messages(run.items()[item],
                                    'plain <data x="1"> a </state > & "q" 10⁻¹³ <b>', before)
        text = json.dumps(messages, sort_keys=True)
        assert hashlib.sha256(text.encode()).hexdigest()[:16] == digest
