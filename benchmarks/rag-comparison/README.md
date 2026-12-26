# RAG comparison: questions, answers and scoring

In December 2026 two document-search systems, EIP-MMDPP and agentic-mmdp, were asked the same questions about the same documents, and their answers were scored the same way. This folder holds the questions, the answer key, every answer, the scores, and a small program, `ragbench`, that repeats the comparison or runs a new one, also with other systems. It needs nothing outside this folder but the systems you ask and a model that acts as judge.

## Results

**Parameter questions** (25 December 2026, the main comparison): 40 questions about radars and missiles, three answers each. 20 ask for single values, 5 for a value on which documents disagree, 12 for every parameter of a system, and 3 have no answer in the documents.

| | Values: mean share found | fully right | Disagree: share | Lists: share | Answers with a wrong value (of 111) | No answer exists: says so | Median s (values / lists) |
|---|---|---|---|---|---|---|---|
| EIP Basic | 0.90 | 51 of 60 | 0.58 | 0.40 | 6 | 9 of 9 | 4 / 8 |
| EIP Hybrid | 0.78 | 42 of 60 | 0.52 | 0.26 | 3 | 6 of 9 | 10 / 10 |
| Simple search (offline trial) | 0.83 | 45 of 60 | 0.73 | 0.57 | 10 | 9 of 9 | 2 / 13 |
| agentic-mmdp, thorough | 0.74 | 36 of 60 | 0.67 | 0.29 | 28 | 2 of 9 | 218 / 142 |
| agentic-mmdp, fast | 0.75 | 39 of 60 | 0.42 | 0.16 | 8 | 4 of 9 | 60 / 52 |
| EIP Global | 0.05 | 0 of 60 | 0.22 | 0.13 | 11 | 9 of 9 | 44 / 52 |
| EIP System Dossier | 0.10 | 0 of 60 | 0.20 | 0.06 | 24 | 9 of 9 | 1 / 2 |
| agentic-mmdp, graph only | void: a fault left all 120 answers empty | | | | | | |

*Share found*: how much of the answer key an answer states. *Fully right*: all of it, and nothing wrong. Read "How the scoring works" before you compare two rows. These are the figures as corrected on 26 December:

### Correction of 26 December

**What was wrong.** Question v17 asks about the 1S31 radar, but the key's field `system` named the larger 1S91 Straight Flush, of which the 1S31 is a part. So the judge took values given for "the 1S31" as another system's, and they counted neither way, for every system asked. The same happened to some values in l08, l03 and d03.

**The rule now, the same for all.** A value given to another system belongs to the question if the system it names holds a designation, such as `1S31`, of the own variant of the key line it is paired with. The code then checks it like any other, so it can be right or wrong; when it is found, a person should look at it too. A value paired with no line waits for a person if it names a part any line is about.

**The figures**, first published → now, where they moved:

| | Values: share | fully right | Disagree: share | Lists: share | Answers with a wrong value |
|---|---|---|---|---|---|
| EIP Basic | 0.85 → 0.90 | 48 → 51 | 0.58 | 0.40 | 6 |
| EIP Hybrid | 0.72 → 0.78 | 39 → 42 | 0.52 | 0.26 | 3 |
| Simple search | 0.78 → 0.83 | 42 → 45 | 0.73 | 0.57 | 9 → 10 |
| agentic-mmdp, thorough | 0.69 → 0.74 | 33 → 36 | 0.67 | 0.28 → 0.29 | 27 → 28 |
| agentic-mmdp, fast | 0.70 → 0.75 | 36 → 39 | 0.42 | 0.16 | 8 |
| EIP Global | 0.03 → 0.05 | 0 | 0.18 → 0.22 | 0.12 → 0.13 | 9 → 11 |
| EIP System Dossier | 0.07 → 0.10 | 0 | 0.20 | 0.06 | 24 |

The rule brought in 20 values without a ruling. Seven took the readers' ruling on the same value; the other 13 were settled from the documents by a model that knew which system had given each. Nine of those are ranges, altitudes and a speed of the missile that agentic-mmdp's thorough search gave to the radar in l02: wrong. Every ruling added later is marked in `rulings.json` (`note`).

`questions/parameters-v2.yaml` is version 2 of the key, with v17's field put right; new runs ask it by default. The stored readings were made with version 1 of the key, which stays as it was.

The other comparisons, each with its own report (commands below):

- **Fact questions, 24 December:** 40 questions on text, tables, pictures, slides and handwriting. Right: agentic-mmdp 156 of 195 answers, EIP Basic 50 of 117, Hybrid 28 of 117, Global 3 of 117. This was before EIP's reranker fix, with 10 passages.
- **The same questions, before and after EIP's reranker fix, 25 December:** with 30 passages Basic went from 57 to 77 right of 120, Hybrid from 63 to 69.
- **The stored graphs, 25 December:** 480 stored facts looked up in the documents, and the 363 values of the key's lists looked up in both graphs. Of EIP's 213 numeric values 45 % are right and 43 % wrong (without one repeated mass of 200 kg: 61 % and 22 %); of agentic-mmdp's 151, 54 % are right and 4 % wrong. Of the 363 values, EIP's graph holds 43 in full, agentic-mmdp's 49.

`report` on the stored files gives the figures published at the time for the first comparison, the reranker rerun with its intervals, and the graphs, and the corrected figures for the parameter questions. The tests check this. The judge's readings are stored too. They were made with version 1 of its prompt (`eval_entries@1`), and the scoring code here reads them as it reads new ones, which are made with version 2 (`eval_entries@2`).

## Setup

From this folder, with the repository's own Python environment (it has `httpx`, `pydantic`, `pyyaml` and `pytest`; any Python from 3.11 with these will do):

```bash
cd benchmarks/rag-comparison
source ../../.venv/bin/activate
python -m pytest                                          # no network, under a minute
python -m ragbench report results/2026-12-25/parameters   # also: facts, facts-reranker, graph
```

To read the answers themselves, open `results/2026-12-25/*/side-by-side.md`; the key with its sources is `questions/parameters-v1-key.html`.

## A new benchmark in five steps

**1. Settings.** Copy the example and fill in what you use. `ragbench.env` is ignored by git; keys are read from the environment only and never written to a file.

```bash
cp ragbench.env.example ragbench.env      # edit it
set -a; . ./ragbench.env; set +a
```

**2. Ask.** One command per system, all into one folder. A stopped command goes on where it was; failed questions are asked again.

```bash
python -m ragbench ask runs/january eip-basic --title "After the January changes"
python -m ragbench ask runs/january eip-hybrid
python -m ragbench ask runs/january agentic-fast
```

The systems: `eip-basic`, `eip-hybrid`, `eip-global`, `eip-dossier`, `agentic-thorough`, `agentic-fast`, `agentic-graph`, `simple-search`, and `file` for answers you already have. Three answers per question is the default (`--repeats`). To try it out first: `--items v01,l07 --repeats 1`. One question is asked at a time unless you say `--concurrency 2`. In the stored runs all 120 questions took, added up, 12 minutes for EIP Basic, 1.7 hours for Global and 6.5 hours for agentic-mmdp's thorough search.

**3. Score.** The judge model reads each answer once; this can be stopped and repeated too. In a trial three answers took 45 s. Readings of two judges or of two versions of the prompt do not mix: `score` refuses, unless you let it read a system's answers all anew with `--again`. So it refuses the stored parameter runs, which need no new reading.

```bash
python -m ragbench score runs/january
```

**4. Settle the doubtful values.** Optional, but the figures are not final without it, and `report` says how many values are open.

```bash
python -m ragbench sheet runs/january --rulings-from results/2026-12-25/parameters
# fill the column `verdict` in runs/january/sheet/*.tsv with a spreadsheet; rules.md there says how
python -m ragbench settle runs/january
```

`--rulings-from` takes over what was already ruled on the same values, so only new ones are left. The sheet does not name the systems (`secret.json` beside it does: do not look). With `--readers 2` two people get half each and 60 values in common, and `settle` says how often they agree.

**5. Report.**

```bash
python -m ragbench report runs/january --answers runs/january/side-by-side.md --json runs/january/figures.json
```

`runs/` is ignored by git, as answers repeat what the documents say. To keep a run, move its folder to `results/`.

For the fact questions add `--questions facts-v1` to `ask`; the first comparison used `--top-k 10 --writer-max-tokens 900`.

## How the scoring works

**Parameter questions.**

1. The judge model splits an answer into single statements (parameter, value, unit, variant, mode) and pairs each with a line of the key. It is told not to use what it knows. An answer in several parts is read part by part, and since version 2 of the prompt each part with the text before it, which may say whose values follow. For an answer in one text, as EIP's are, nothing changes but the prompt. A reply that did not end by itself, or an answer of more than 60 parts or 500 values, is an error, never a shorter list.
2. Code then decides. A value must stand in the text it was read from: its numbers, digit by digit, or its words if it has none. If it does not, it is `not_in_text`: never found and never wrong, until a person reads the answer. The code compares the numbers after converting units: a value may be rounded, never changed. A number without a unit the code can read is never compared with one the key gives in a unit; it waits. The code also compares the names of parameter, variant and mode. A value that belongs to another variant is wrong, whatever the judge says.
3. What the code cannot decide is `unsettled` and waits for a person. So does everything it calls `wrong`: in the first six systems' runs 70 of 111 such values turned out not to be wrong.
4. A person's ruling stands above the code's, for that outcome of the code only; of two on one value the first in `rulings.json` counts. The ruling `in_key` credits the key line it names, or without a name the only one that fits; if none or several do, the value stays open. A value the documents give but the key lacks counts neither way.
5. `report` also counts the numbers of the answers that stand in no value read from them: pages, dates, or values the judge left out. They are in no figure.

When the stored runs were judged, 392 doubtful values of the first six systems were ruled on by two readers, along with 130 of the 443 values the code had accepted only with a remark. All 130 were right. On 60 cases both read, they agreed on 57. These two readers were models, not people; they looked every value up in the documents and did not know which system had answered.

**Fact questions.** The judge decides for each fact of the key whether the answer states it, contradicts it or leaves it out. `declined` means the answer says it does not know.

**Limits: read these before you quote a figure.**

- **An answer could try to steer the judge.** For the parameter questions the answer stands in a marked block and code confirms each number. The prompt for the fact questions is the original one, without such a block, so that new scores compare with the stored ones; do not use it to rank systems whose answers you do not trust.
- The judge is a model (Gemma 4 31B in the stored runs), the same one that wrote most of the answers. Another judge gives other readings, so `ragbench` refuses to mix two judges for one system. Compare runs scored by the same one, with the same version of the prompt.
- **What counts as found differs.** agentic-mmdp checks its statements against the documents, and only checked ones count. EIP and the simple search check nothing, so their whole text counts. A wrong value counts wherever it stands.
- **Test files.** agentic-mmdp also held files of its own tests, one with a made-up range chart. Wrong values it took from there (11 in thorough, 7 in fast) are shown apart as "from test files", as EIP could not make that mistake.
- **Times are not measured alike.** For EIP and the simple search: from the question to the finished answer, on the asking side, including the model that writes the answer. For agentic-mmdp: its own server's clock, without the wait for a free place (`waited_seconds` in new runs is the asking side's time). The System Dossier's times leave out building the dossier. The servers were also in use by others.
- **The three questions without an answer** cannot be scored by code; each answer was read one by one, by a model (Claude), not by a person. The counts for EIP Basic and Hybrid, the simple search and agentic-mmdp were published at the time; the mark on each single answer, and the counts for Global and the System Dossier, were added when this folder was made. The sheet lists them for you in `answers-a.tsv`.
- EIP Basic, Hybrid and System Dossier find passages or fields but write no answer. Here a model writes it from them, with the same instruction each time. For the dossier the system names were chosen in advance (by a model that looked at the graph) (`questions/eip-dossier-names.json`), which is its best case.
- The simple search was an offline trial on agentic-mmdp's stored text, not a running system. Its 81 new doubtful values had one reader, who knew they came from one system.
- 40 questions about one subject, on 21 documents, are a small sample. agentic-mmdp's three runs differ by up to 0.18 in the share found for single values; differences of that size between two systems mean little.

## The answer key, and adding questions

Two readers (models again), who did not know of each other, wrote down every parameter from the **page images**: no text extraction, and nothing either system had produced. `questions/reading-task.md` is their task. In 87 % of cases both had the same system, page and value; no clearly printed value was read as two different numbers. Differences were settled on the page image, and the owner was shown the draft. The rules: values as printed; technical descriptions count, history and dates do not; one value in several documents counts once, with all its pages; values that disagree are separate entries; a value given only for "the SA-2" is not one of a single missile.

To add a question, make a copy of `questions/parameters-v2.yaml`, such as `parameters-v3.yaml`, and ask with `--questions parameters-v3`, so older runs keep their key. Let `system` name exactly what the question asks about, not the larger system it belongs to (see the correction above):

```yaml
- id: v21                       # first letter: v values, d documents disagree, l list, x no answer
  question: What is the peak power of the Example radar?
  capability: [table]           # a word of the list in ragbench/benchmark.py
  answer: values                # `list` for l questions (at least 5 entries; values: 1 to 5)
  system: Example radar         # as the judge should understand it
  expected_sources:
  - file_name: Example.pdf
  entries:
  - id: e01
    parameter: peak power
    value: '270'                # as printed, in quotes
    unit: kW
    variant: Example M          # leave out variant and mode where the page names none
    mode: search
    cites:
    - {file_name: Example.pdf, page: 13}
```

A question without an answer has `expect_no_answer: true` and `notes` instead of `answer`, `system` and `entries`. For the System Dossier add the system's names to `eip-dossier-names.json`. A change to a question makes `score` read its answers again.

The documents are not in this folder. `questions/documents.json` lists all 21 with pages, checksum and publisher or address where known. The web pages were printed to PDF, so the key's page numbers fit those files only.

## Adding a system

**With a file.** Write its answers as JSON; `seconds` and `repeat` may be left out:

```json
{"answers": [{"item": "v01", "repeat": 1, "seconds": 3.2, "text": "The PRF is ..."}]}
```

```bash
python -m ragbench ask runs/january file --file answers.json --name my-system
```

A system that marks which of its statements it has checked gives `segments` in place of `text`: a list of `{"kind": "claim", "text": "..."}` (checked) and `{"kind": "framing", "text": "..."}` (words between them, which cannot count as found).

**With an adapter.** Write one function in `ragbench/systems.py` that takes a question and returns `seconds` and `segments`, and enter it in `ADAPTERS`.

**The simple search** works on any documents: put passages into a folder as JSON files, each a list of `{"file": "Radar Basics.pdf", "page": 1, "section": "P-12", "text": "..."}`, set the embedding model, and run `ask runs/january simple-search --passages FOLDER`. How it ranks stands in `ragbench/simple.py`.

## Files

| Path | What it is |
|---|---|
| `questions/parameters-v2.yaml` | the 40 parameter questions with their key, for new runs |
| `questions/parameters-v1.yaml` | version 1, which the stored results were read with |
| `questions/parameters-v1-key.html` | the key for reading; questions and values are the same in both versions |
| `questions/facts-v1.yaml` | the 40 fact questions with their facts |
| `questions/documents.json` | the documents, and what only agentic-mmdp held |
| `questions/reading-task.md`, `settle-rules.md` | the task of the key's readers; the rules for doubtful values |
| `ragbench/` | the program. `entries.py`, `values.py`, `benchmark.py` and the texts in `prompts.py` are copies from agentic-mmdp, commit `4f2928f1`; do not edit them |
| `results/2026-12-25/<comparison>/` | our runs, in the form below |
| `tests/` | the scoring on the cases that matter, the published figures, a whole run with stubs |

A run's folder:

| File | One line or entry |
|---|---|
| `run.json` | the question file and, for each system, its settings. `void`: why it does not count |
| `answers/<system>.jsonl` | `item`, `repeat`, `seconds`, `segments` (`kind`, `text`); where known `search_seconds`, `passages` (how many), `found` (which), `state`, `stop_reason` |
| `scored/<system>.jsonl` | the judge's reading: `entries` (each with the `segment` it stands in, `verified`: may count as found, `own`: given to the asked system, `key`: the line it was paired with, `same`: the judge finds them equal), or `facts` and `grade`; `input` is a checksum of question and answer |
| `rulings.json` | `values`: a ruling per stated value and outcome of the code (`unsettled`, `not_in_text`, `wrong`, `to_check`), with the reason and, where two read it, the other reader's; `answers`: rulings on whole answers |
| `side-by-side.md` | made by `report --answers` |

`results/2026-12-25/graph/` has its own form, described at the top of `ragbench/graph.py`, and the rules its two readers had.

## Known gaps

- The graph comparison can be reported, not repeated: its facts were exported by scripts that are not here and judged by two readers, models too.
- agentic-mmdp's graph-only answers are void and need a new run after its repair. Its adapters were tested against a stub only, as was the simple search's; EIP Basic and Global and the scoring were tried live.
- In the fact questions, the passages that were judged without a written answer are not kept, only their grades. A company name was taken out of three EIP Global answers.
- The fact questions' first comparison had no hand rulings, so its grades are the judge's alone; the reranker rerun has them.
- The passages of the simple search are not here, as they are the documents' text; `found` names file and page of each.
- agentic-mmdp's own benchmark also checks forbidden answers and cited sources. That is left out here.
