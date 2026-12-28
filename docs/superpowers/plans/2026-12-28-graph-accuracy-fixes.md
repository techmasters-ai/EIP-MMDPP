# Graph accuracy fixes: plan

Source list: `FIXES_NOT_DONE_BY_CLAUDE.txt` (FIX 1-10, Q1-Q7).
Status: **Phase 1 implemented and running in shadow mode. See Handoff at the end.**

## Code review findings (2026-12-28)

1. **One system's value is written to every missile (reproduced).**
   `_mechanically_supported_missile_fields` (`docker/docling-graph/app/evidence_gate.py`)
   collects weight, range, altitude and launch angle from the whole batch text
   without tying them to a system, and `_clear_unsupported_missile_properties`
   overwrites each item's value with them.
2. **Source of the repeated 200 kg (parser reproduced; link to the export inferred).**
   `app/services/spec_overlay.py` `_LABEL_CANONICALS` matches "weight" inside
   "Warhead weight 200 kg", which maps to `total_mass_kg`. The export holds
   200.0 on 56 missiles. This replaces the list's guess that the missing
   component-weight field was the cause.
3. **The evidence check matches inside other numbers (reproduced).**
   `value_is_supported_by_text` (`_numeric_evidence.py`) is a plain substring
   test: 35 is "supported" by "1350".
4. **No self-relation check (by reading).** Neither path in `merge_and_resolve`
   (`app/services/extraction_merge.py`) compares the two ends.
5. 130 of the 213 stored numbers are in the six fields of finding 1. How many of
   them came through that path is unknown without reprocessing.

## Phase 1: fewer wrong facts (FIX 1, 2, 7)

Revised after an independent review (claude-opus-5-5, 2026-12-28). Test first.
Run pytest directly (`run_tests.sh` can report false green).

1. Remove the batch-wide override (`evidence_gate.py` fill loop) and the
   spec-overlay bridge; then fix or delete `spec_overlay` ("warhead weight" is
   not total mass; "mass" is not read). Museum-note, `WEIGHT: ... LBS` and
   launch-angle values: at most fill an empty field, only when the batch has one
   missile, and keep only if a test shows step 2 accepts the result; else delete.
2. One strict number matcher, used by the gate and the passage check (and
   mirrored in `provenance.py` with its fixture): whole numbers, so 200 is not
   found in "3,200"; thousands separators; unit required; unit conversion, so
   "45 km" is found as "45,000 m". Passage check in the worker, after merge and
   before graph import: number, unit and system name or alias in one passage
   (prefer the field's own source chunk, `__property_provenance`; same row or
   sentence when several systems are named). Test table-overlay values, whose
   chunks may not name the system. Repeat rule (>5 systems) kept minimal.
   Held-back values go to run metrics (merge after
   `_write_pipeline_run_metrics`, which replaces them); store the matched
   passage as evidence.
3. Relations: refuse A to A after alias resolution, on both merge paths (DTO and
   walker); require one passage naming both ends. Measure before adding more.
4. Text fields: refuse `nomenclature` equal to the entry's own name (not `name`,
   which equals it by design); remove the radar `emitter_function` inference that
   overrides the model (`evidence_gate.py` radar postprocessor); require
   `scan_type` evidence tied to the system; check the table designation overlay.

Deferred out of Phase 1: cue phrases and relation direction (rest of FIX 2);
quote-required and "unknown" choices (rest of FIX 7, needs schema fields, Phase
3; absent stays None so it never overwrites a real value).

Deployment: steps 1-2 touch the docling-graph image (rebuild); all sibling
bundles share the post-processing. Tests to revise:
test_clear_unsupported_missile_properties, test_max_launch_angle_evidence,
tests/unit/test_spec_fact_overlay, tests/unit/test_numeric_evidence.

**Stored wrong values are not removed by Phase 1.** Upsert only sets properties
that are present, so reprocessing keeps old values on shared system vertices.
Measure on a fresh graph copy rebuilt from all documents.

## Later phases (each discussed before it starts)

Order: 4, 2, 3, 5 (developer's decision, 2026-12-28). Tables hold most of the
missing values and are a main reason the passage gate holds right ones. To settle when
Phase 4 is discussed: which parts need the variant names of FIX 5 (Phase 2) or
the extra fields of FIX 3 (Phase 3), since a table column often is a variant.

- Phase 2: FIX 5, 8, Q1-Q3 (names, lookup, "not in the graph", sources)
- Phase 3: FIX 3, 4, 9, Q4 (data model change, one reprocessing)
- Phase 4: FIX 6 (table rows); Q5, Q6 (query routing)
- Phase 5: FIX 10, Q7. Deletes and merges data: backup and approved list first.

### Found while preparing Phase 4 (2026-12-28)

**The merge, not table reading, lost most table values.** It compared names by
their words but skipped one-character words, so "SA-2" became "SA" and joined
SA-1, SA-10 and SA-2D; joins chained, and the shortest name won. In the stored
runs 18 groups joined different numbers of one series: ten missiles of the SA-2
variants table became "1D", some 40 systems became "Osa".

Fixed as the developer asked, without naming any system in the code
(`_group_same_systems` in `extraction_merge.py`): whole designations are compared;
words of the entity's own ontology type do not count; a family name, or a name
listing several systems, joins nothing; two numbers of one series never meet. In
`_table_facts.py` a name heading several columns is no column's alias.

Replay of the 17 stored documents: systems 226 -> 495, values 215 -> 435, groups
joining one series 18 -> 0. In the variants table 69 of 72 cells are now stored
right (before: 7), none wrong; 3 values stand where the cell is empty. The other
new values were not judged. More systems also means more duplicates of one system
under its family name (Phase 2: aliases).

For the Phase 4 discussion:
- `synthesize_table_facts` was withdrawn for its cost (it adds text to the model's
  input, +10-30 % time), not for wrong cells.
- `extract_table_overlay` is on and reads cells right, but takes only the first
  table with four or more system columns and a designation row: 1 of 20 tables.
  The rest hold one system per row, or label/value pairs of one system.
- The passage gate holds every table value, since no sentence names the system
  and the value. A value read from a cell needs that cell as its evidence.
- `V-75 SA-2 GUIDELINE.pdf` has tables that the parser does not find at all.

## Checking the result

Section 9 of the source list, but on a fresh copy built from all documents (see
above). Any reprocessing needs the developer's go-ahead.

## Handoff (2026-12-28, after the cleanup pass)

Worktree `.worktrees/graph-accuracy`, branch `feat/graph-accuracy-phase1`, base
ff8ed26 (`main`). Committed and pushed. Running since 2026-12-28 21:35 UTC in the
`eip-mmdpp` stack (docling-graph and the four workers); nothing reprocessed yet.

How it runs, and how to undo it:
- `eip-mmdpp-docling-graph:latest` is the previous image with only the code
  replaced. A normal rebuild also upgraded 40-odd packages (requirements are not
  pinned), among them litellm, openai and torch, which would blur a comparison.
- The workers were recreated from the main checkout with an override that mounts
  this worktree's `app/` and `ontology_bundles/`, so **edits here reach them at
  their next restart**. The api and beat containers still run the main checkout.
- Re-extraction started 2026-12-28 (graph backup
  `eip_knowledge_graph-backup-20261228-213755504.zip` in the ArcadeDB backups
  volume): run adb5cdbe for `S-75 Dvina.pdf`, then the Engagement document. A first
  run, 70f8e73d, failed at the anchors step because the free-text document date
  was written to a DATETIME column; fixed in `_document_datetime`.
- Undo: `docker tag eip-mmdpp-docling-graph:before-graph-accuracy
  eip-mmdpp-docling-graph:latest`, then in the main checkout `docker compose
  --profile split up -d --no-build --no-deps --force-recreate docling-graph worker
  worker-ingest worker-embed worker-graph`. Any plain `up` there also puts the
  workers back on the main checkout's code, but not docling-graph.

Done: Phase 1 steps 1-4, then the cleanup pass with four fixes the developer
approved: names replaced by canonicalization count in the passage gate; missing
units added to the matcher; `designation` and `dieqp` count as system names;
`scan_type` accepts the schema's mapped prose in both gates
(`app/services/enum_support.py`). Gate-cited rows now carry `document_id`.

Next:
1. Do not set `enforce` yet: right values are still held (see "Replay on stored
   runs"). Side-by-side tables, the largest group, belong to Phase 4.
2. With the developer's go-ahead: back up the graph (the newest automatic backup is
   from 2026-07-01), then re-extract `S-75 Dvina.pdf` and the Engagement and Fire
   Control Radars document (mode `graph_only`) in shadow mode.

Replay on stored runs (2026-12-28, read-only, no model calls): the pass outputs of
the latest run of 17 ingested documents were merged and gated with this code.
- At first 183 of 216 values and 4 of 31 relations would be held. Many are wrong, such as
  one 200 kg weight on 50 systems of the S-75 wiki page, but about half of the
  held values outside that page are right.
- Right values are held because the document names the system once, then states
  its values in later sentences ("The 9S32 ... The transmitter is rated at 150
  kW"), a page is about one system ("Weight: 4,850 lbs."), or a comparison table
  has one column per system ("35km B/F, 44km C, 50km D/E").
- The number matcher rejected 15 of the 216 values everywhere in their document.
  Fixed: "18 miles/5 miles", a unit in its own table cell, `300 \text{ kW}`, "six
  seconds", and an interval stated as its PRF. Now 0. This was measured on whole
  documents; the live check sees one batch at a time.
- Also fixed: a long chain of numbers made the matcher run exponentially long.
- Then the gate learned to carry a system from the sentence that opens with it to
  the ones after it, and to give a passage that names no system to the document's
  only system of that type (named in at least 25% of the passages; the documents
  about one system had 31-79%, a demo document with a generic radar 12%). 167 of
  216 values are now held; the 16 newly kept ones all match their text.
- Read one by one, about 30 of the 64 values still held outside the wiki page are
  right: comparison tables, and sentences that name two systems ("Like the 9S19,
  the 9S32 ..."). The 103 held on the wiki page were not all judged; 50 are the
  repeated 200 kg.
- Known limit: a system nobody extracted, whose name has no digits ("Grave
  Stone"), does not end the previous system's text.

Reviews done: cleanup, both Codex reviews, Opus 5.5 after each round. Codex did not
see the fixes made after it. Final suites match the base: 112 unit failures (with a
database), 78 docling-graph.

Fixed after the Opus 5.5 review: a unit label now covers only its own line
before others; names match through brackets, quotes and Cyrillic
transliteration; more unit spellings and space-grouped thousands; a scan type
needs "scan" or mapped prose; abbreviations do not split sentences;
self-relation by alias applies within one entity type.

Developer's decision (2026-12-28): the passage gate runs in shadow mode
(`PASSAGE_GATE_MODE`, default `shadow`: records, removes nothing) until real
documents show what it would hold. So it keeps no wrong fact out yet.

Shadow records do not preview one thing `enforce` also does: it replaces the
extractor's evidence rows of each kept value with its own passage (no
`element_uid`).

Opus 5.5 reviewed shadow mode: nothing let it change the graph or a run. Fixed
after it: held records say why and where to look (detail, passage ids, passes,
endpoint types, cited elements) with counts by reason and field; "10 min. 9M38"
splits again; a time limit is no longer swallowed; evidence follows a dropped
`nomenclature`. Tried and removed: reading a one-letter unit label at a line end
("Altitude, m" then "45000" on the next line is still not read), because it also
read the wrapped Russian "с" as seconds. Not done: a large record set (about 1 MB) loads with every `PipelineRun` row.

Codex review and adversarial review: all findings fixed (space-grouped digits
across collapsed lines and before "-kg"; a shared alias verifying several
systems; alias spellings; denied scan types; the shadow chunk query; a time limit
while recording; per-pass relation counts; container test loading; a label with
its own number covering other lines). Still ambiguous: "4 250 kg" without a
hyphen reads as 4250. The number matcher runs in the live extraction gate, which
has no shadow mode. Opus 5.5 then found that the negation and label-scope fixes
rejected correct values; both were narrowed, as were the two-records-of-one-system
and repeat-emission cases. Its last check found three more, also fixed: a dash
after a unit label, "no mechanically rotating antenna", and per-pass counts, which
now use the emissions recorded at merge. Still open: in `enforce`, held relations are not in
`overall_relationship_rejection_ratio`.

OPEN, to settle from shadow records before setting `enforce`:
- SI-unit tables: docling-graph accepts "Max Range: 45000" as 45 km because its
  table render carries a units line. The worker's chunks do not, so the gate
  holds every such value.
- Comparison tables, unit columns, and lower-case triplet rows: values are held
  because no one row or sentence both names the system and carries the unit.
- A sentence naming two systems holds both values.
- In `enforce` mode held values are removed and nothing restores them. The
  repeat rule also holds real shared values (360 degrees on many radars).
- A name is not matched by part of itself ("Fan Song" for "Fan Song (SNR-75)"
  when the order differs, "S-75" for "S-75 Dvina").
- "45.000 m" (German thousands) is read as 45.

Opus 5.5 re-review: fixed a number at the start of a line being read as a
designation, one-letter units in triplet rows, and abbreviations merging
sentences.

OPEN from the final Opus 5.5 check (each reproduced; suggested patterns are in its
report). Not patched, because each round of wording fixes brought new ones; let
real documents show which matter. Always on in docling-graph once it is rebuilt:
- Denials outside the fixed word list keep the scan type: "does not require
  mechanical rotation", "without the need for", "not a true phased array".
- "Mobile: No" followed by "Phased array: Yes" clears a correct scan type (the
  scan check sees the batch on one line).
- "Range (km): up to 45", "~45", "**Range (km):** 45": the label still covers
  other lines, so "Crew: 3" supports 3 km.
Mainly the passage gate:
- A heading is lost when the next cell starts with a digit ("| Range (km) | 1st
  stage mass (kg) |", "Range (km) | 5V55R"): correct values are held.
- A radar that lists a missile's name as an alias keeps the missile's value. Fix:
  compare entity types in `_Index.is_about`, as `_gate_edges` does.
- Of two records of one system, only the one listing the other's name keeps a
  value; a family name listing its variant as an alias takes the variant's value.

STILL OPEN from the re-review, to decide together with the items above:
- "4 250 kg" without a hyphen reads as 4250 even when 4 is a count.
- Transliteration turns capitalised Russian words into designations ("С 300 м"
  matches S-300; "куб. м" matches Kub).
- Scan type: "Scan type, R-1 = Circular" is held; "Scan sector: 360" accepts
  SECTOR.
- Some one-letter labels still misfire ("(m)" as a list marker, "M=2.5"), and
  "nautical miles" is not read.

Deviations and gaps:
- Step 2 asked for the strict matcher to be mirrored in `provenance.py`; only a
  digit-boundary fix was made. `build_auto_field_evidence` and `value_in_chunk`
  still match loosely, so a citation can point at text the gates reject.
- Passage gate does not prefer the field's own source chunk; it cites the first
  chunk that supports the value, and that row has no `element_uid`.
- Passage gate has not run on real documents; losses of right values are
  unknown. There is no mode that skips it, only `shadow`.
- Name fields and gated enum fields are listed in the gate, not read from the
  schema.
- A value written in dBm does not support a dBW field.
- Radar role inference still fills an EMPTY `emitter_function`; it no longer
  replaces a model value (a disagreement leaves it empty).
- Table designation overlay ("13DM" on 3 systems) not examined or changed.
- A component's weight in a sentence naming only that system still passes
  (needs FIX 3/9), unless more than five systems share it.
- `nomenclature` equal to the own name is now dropped; relation direction and
  "unknown"/quoted choices remain deferred.
- A plain `pytest tests/unit` run errors 94 database tests (URL cannot be
  parsed, same on the base). With `DATABASE_URL_SYNC` and `DATABASE_URL` set to
  a disposable Postgres after `alembic upgrade head`, all of them run, the
  merge-task tests pass, and failures match the base (one Ollama stream-watchdog
  test is flaky on both).
- `run_tests.sh` names none of the evidence-gate test files, including the two
  new ones.
