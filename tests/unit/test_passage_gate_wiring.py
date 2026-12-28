"""The merge phase keeps a passage the gate verified."""

import contextlib
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from celery.exceptions import SoftTimeLimitExceeded

from app.config import Settings
from app.services.extraction_merge import (
    FieldEvidenceRow,
    LogicalIdentity,
    MergedEdgeRecord,
    MergedEntityRecord,
    MergedExtraction,
)
from app.workers.pipeline import (
    _apply_passage_gate_to_merged,
    _record_held_values,
    _record_lineage_rejection,
    _resolve_field_evidence_chunk_ids,
    derive_ontology_graph_merge,
    settings,
)


def _merged_with(**properties):
    missile = MergedEntityRecord(
        identity=LogicalIdentity("MISSILE_SYSTEM", ("system_name",), ("Alpha-1",), "global", None),
        properties={"system_name": "Alpha-1", **properties},
        confidence=1.0,
        pass_origins={"p"},
        display_label="Alpha-1",
    )
    merged = MergedExtraction(
        entities=[missile],
        edges=[],
        rejected_edges=[],
        rejections_by_pass={},
        pipeline_run_id="r",
        document_id="d",
    )
    return merged, missile


def _db_with(*texts):
    db = MagicMock()
    db.execute.return_value.scalars.return_value.all.return_value = [
        SimpleNamespace(id=uuid.uuid4(), chunk_text=text) for text in texts
    ]
    return db


def _run_gate(mode, merged, *texts, read_error=None):
    """Shadow mode reads the chunks in its own session, enforce in the merge's."""
    merge_db, own_db = _db_with(*texts), _db_with(*texts)
    if read_error:
        merge_db.execute.side_effect = own_db.execute.side_effect = read_error
    with (
        patch.object(settings, "passage_gate_mode", mode),
        patch("app.workers.pipeline.get_sync_session") as factory,
    ):
        factory.return_value.__enter__.return_value = own_db
        held = _apply_passage_gate_to_merged(merge_db, str(uuid.uuid4()), merged)
    if mode == "shadow":
        merge_db.execute.assert_not_called()
    return held


def test_a_failing_chunk_query_does_not_stop_a_shadow_run():
    merged, missile = _merged_with(nomenclature="Alpha-1")
    assert _run_gate("shadow", merged, read_error=OSError("timeout")) == "OSError: timeout"
    assert "nomenclature" not in missile.properties


def test_a_failing_chunk_query_stops_an_enforced_run():
    merged, _ = _merged_with()
    with pytest.raises(OSError):
        _run_gate("enforce", merged, read_error=OSError("timeout"))


def test_a_time_limit_while_recording_is_not_swallowed():
    with (
        patch("app.workers.pipeline.get_sync_session", side_effect=SoftTimeLimitExceeded()),
        patch.object(settings, "passage_gate_mode", "shadow"),
        pytest.raises(SoftTimeLimitExceeded),
    ):
        _record_held_values("run", [])


def test_the_gate_only_records_unless_told_to_enforce(monkeypatch):
    monkeypatch.delenv("PASSAGE_GATE_MODE", raising=False)
    assert Settings(_env_file=None).passage_gate_mode == "shadow"


def test_shadow_mode_reports_what_would_be_held_and_changes_nothing():
    merged, missile = _merged_with(max_intercept_km=45.0, total_mass_kg=200.0)
    evidence = FieldEvidenceRow(chunk_id=None, snippet="mass 200 kg", element_uid="#/texts/1")
    missile.field_evidence["total_mass_kg"] = [evidence]

    held = _run_gate("shadow", merged, "Alpha-1 reaches 45 km.")

    assert [(h["field"], h["cited_text"]) for h in held] == [("total_mass_kg", "mass 200 kg")]
    assert missile.properties["total_mass_kg"] == 200.0
    assert missile.field_evidence == {"total_mass_kg": [evidence]}


def test_shadow_mode_still_drops_a_designation_that_repeats_the_name():
    merged, missile = _merged_with(nomenclature="Alpha-1")
    _run_gate("shadow", merged, "Alpha-1.")
    assert "nomenclature" not in missile.properties


def test_a_failing_shadow_check_does_not_stop_the_merge():
    merged, _ = _merged_with(max_intercept_km=45.0)
    with patch("app.services.passage_gate.apply_passage_gate", side_effect=ValueError("boom")):
        assert _run_gate("shadow", merged, "text") == "ValueError: boom"


def test_a_time_limit_during_a_shadow_check_is_not_swallowed():
    merged, _ = _merged_with(max_intercept_km=45.0)
    with (
        patch("app.services.passage_gate.apply_passage_gate", side_effect=SoftTimeLimitExceeded()),
        pytest.raises(SoftTimeLimitExceeded),
    ):
        _run_gate("shadow", merged, "text")


def test_shadow_mode_leaves_relations_alone():
    merged, missile = _merged_with()
    other = MergedEntityRecord(
        identity=LogicalIdentity("RADAR_SYSTEM", ("system_name",), ("Bravo-2",), "global", None),
        properties={"system_name": "Bravo-2"},
        confidence=1.0,
        pass_origins={"p"},
        display_label="Bravo-2",
    )
    edge = MergedEdgeRecord(missile.identity, other.identity, "CUES", 1.0, {"system_links"})
    merged.entities.append(other)
    merged.edges = [edge]

    held = _run_gate("shadow", merged, "Alpha-1 is old.")

    assert [h["rel_type"] for h in held] == ["CUES"]
    assert merged.edges == [edge]


@pytest.mark.parametrize("mode,raises", [("shadow", False), ("enforce", True)])
def test_failing_to_record_only_stops_an_enforced_run(mode, raises):
    with (
        patch("app.workers.pipeline.get_sync_session", side_effect=OSError("db")),
        patch.object(settings, "passage_gate_mode", mode),
    ):
        if raises:
            with pytest.raises(OSError):
                _record_held_values("run", [])
        else:
            _record_held_values("run", [])


def test_the_counts_by_reason_and_field_are_recorded():
    run = SimpleNamespace(metrics={})
    session = MagicMock()
    session.get.return_value = run
    held = [
        {"field": "a", "reason": "no_supporting_passage", "detail": "system_not_named"},
        {"field": "a", "reason": "repeated_on_many_systems"},
        {"rel_type": "CUES", "reason": "no_passage_names_both_ends"},
    ]
    with patch("app.workers.pipeline.get_sync_session") as factory:
        factory.return_value.__enter__.return_value = session
        _record_held_values("run", held)

    assert run.metrics["passage_gate_held_by_reason"] == {
        "system_not_named": 1,
        "repeated_on_many_systems": 1,
        "no_passage_names_both_ends": 1,
    }
    assert run.metrics["passage_gate_held_by_field"] == {"a": 2, "CUES": 1}


def test_a_failing_enforced_check_stops_the_merge():
    merged, _ = _merged_with(max_intercept_km=45.0)
    with (
        patch("app.services.passage_gate.apply_passage_gate", side_effect=ValueError("boom")),
        pytest.raises(ValueError),
    ):
        _run_gate("enforce", merged, "text")


@pytest.mark.parametrize(
    "held,expected",
    [
        (
            [{"field": "a", "reason": "r"} for _ in range(600)],
            {"passage_gate_held_count": 600},
        ),
        ([], {"passage_gate_held_count": 0}),
        ("ValueError: boom", {"passage_gate_error": "ValueError: boom"}),
    ],
)
def test_every_check_is_recorded_with_its_mode_and_every_held_fact(held, expected):
    run = SimpleNamespace(metrics={})
    session = MagicMock()
    session.get.return_value = run
    with (
        patch("app.workers.pipeline.get_sync_session") as factory,
        patch.object(settings, "passage_gate_mode", "shadow"),
    ):
        factory.return_value.__enter__.return_value = session
        _record_held_values("run", held)

    assert run.metrics["passage_gate_mode"] == "shadow"
    assert expected.items() <= run.metrics.items()
    assert run.metrics.get("passage_gate_held") == (held if isinstance(held, list) else None)


def test_gate_reads_the_document_chunks_from_the_database():
    missile = MergedEntityRecord(
        identity=LogicalIdentity("MISSILE_SYSTEM", ("system_name",), ("Alpha-1",), "global", None),
        properties={"system_name": "Alpha-1", "max_intercept_km": 45.0},
        confidence=1.0,
        pass_origins={"p"},
        display_label="Alpha-1",
    )
    merged = MergedExtraction(
        entities=[missile],
        edges=[],
        rejected_edges=[],
        rejections_by_pass={},
        pipeline_run_id="r",
        document_id="d",
    )
    chunk_id = uuid.uuid4()
    db = MagicMock()
    db.execute.return_value.scalars.return_value.all.return_value = [
        SimpleNamespace(id=chunk_id, chunk_text="Alpha-1 reaches 45 km."),
    ]

    with patch.object(settings, "passage_gate_mode", "enforce"):
        assert _apply_passage_gate_to_merged(db, str(uuid.uuid4()), merged) == []
    assert missile.field_evidence["max_intercept_km"][0].chunk_id == str(chunk_id)


def test_merge_task_gates_before_metrics_and_import_then_records():
    order: list[str] = []
    held = [{"field": "total_mass_kg", "reason": "no_supporting_passage"}]
    merged = SimpleNamespace(entities=[], edges=[], identity_aliases={})

    def step(name, result=None):
        return lambda *a, **k: order.append(name) or result

    stubbed = [
        "load_bundle_manifest",
        "load_ontology",
        "is_run_cancelled",
        "_assert_stage_run_pass_output_consistency",
        "check_required_pass_gate",
        "load_completed_pass_outputs",
        "merge_and_resolve",
        "_apply_post_merge_yield_updates",
        "_write_pipeline_run_metrics",
        "_record_held_values",
        "_apply_passage_gate_to_merged",
        "_build_provenance_envelope",
        "_import_graph_phase_nodes",
    ]
    patches = {name: patch(f"app.workers.pipeline.{name}") for name in stubbed}
    patches["_get_db"] = patch("app.workers.pipeline._get_db")
    mocks = {name: p.start() for name, p in patches.items()}
    try:
        mocks["is_run_cancelled"].return_value = False
        mocks["load_completed_pass_outputs"].return_value = {}
        mocks["merge_and_resolve"].return_value = merged
        mocks["_apply_passage_gate_to_merged"].side_effect = step("gate", held)
        mocks["_write_pipeline_run_metrics"].side_effect = step("metrics")
        mocks["_record_held_values"].side_effect = step("record")

        class Stop(Exception):
            pass

        def import_nodes(*a, **k):
            order.append("import")
            raise Stop

        mocks["_import_graph_phase_nodes"].side_effect = import_nodes
        task = MagicMock()
        task.request.retries = task.max_retries = 0
        task.retry.side_effect = Stop
        with contextlib.suppress(Stop):
            derive_ontology_graph_merge.run.__wrapped__(task, str(uuid.uuid4()), str(uuid.uuid4()))
    finally:
        for p in patches.values():
            p.stop()

    assert order == ["gate", "metrics", "record", "import"]
    assert mocks["_record_held_values"].call_args.args[1] == held


def test_lineage_resolution_keeps_a_verified_passage():
    verified = FieldEvidenceRow(chunk_id="passage", snippet="s", element_uid=None, verified=True)
    other = FieldEvidenceRow(chunk_id=None, snippet="s", element_uid="#/texts/1")
    entity = SimpleNamespace(
        field_evidence={"a": [verified], "b": [other]},
        provenance=[],
    )
    _resolve_field_evidence_chunk_ids(entity, {"#/texts/1": ["elsewhere"]}, {})
    assert verified.chunk_id == "passage"
    assert other.chunk_id == "elsewhere"


def test_recording_held_values_adds_to_the_metrics_already_written():
    run = SimpleNamespace(metrics={"kept": 1})
    session = MagicMock()
    session.get.return_value = run
    with patch("app.workers.pipeline.get_sync_session") as factory:
        factory.return_value.__enter__.return_value = session
        _record_held_values("run", [{"field": "a", "reason": "r"}])
        rejected = SimpleNamespace(
            identity=SimpleNamespace(identity_values_dict=lambda: {"n": "b"})
        )
        _record_lineage_rejection("run", [rejected])

    assert run.metrics["kept"] == 1
    assert run.metrics["passage_gate_held_count"] == 1
    assert run.metrics["passage_gate_held"] == [{"field": "a", "reason": "r"}]
    assert run.metrics["lineage_rejected_count"] == 1
    assert run.metrics["lineage_rejected_sample"] == [{"n": "b"}]
    assert session.commit.call_count == 2
