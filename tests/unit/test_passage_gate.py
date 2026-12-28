"""A stored fact needs one passage that holds it and names its system."""

import json

import pytest

from app.services.extraction_merge import (
    FieldEvidenceRow,
    LogicalIdentity,
    MergedEdgeRecord,
    MergedEntityRecord,
    MergedExtraction,
    PerPassEdgeMetrics,
)
from app.services.number_support import _scan
from app.services.passage_gate import _Index, apply_passage_gate


def _entity(system, entity_type="MISSILE_SYSTEM", **properties):
    return MergedEntityRecord(
        identity=LogicalIdentity(entity_type, ("system_name",), (system,), "global", None),
        properties={"system_name": system, **properties},
        confidence=1.0,
        pass_origins={"p"},
        display_label=system,
    )


def _edge(a, b, rel="CUES"):
    return MergedEdgeRecord(a.identity, b.identity, rel, 1.0, {"system_links"})


def _merged(entities, edges=()):
    return MergedExtraction(
        entities=list(entities),
        edges=list(edges),
        rejected_edges=[],
        rejections_by_pass={},
        pipeline_run_id="r",
        document_id="d",
    )


def _gate(entities, *passages, edges=()):
    merged = _merged(entities, edges)
    held = apply_passage_gate(merged, {f"c{i}": text for i, text in enumerate(passages)})
    return merged, held


def test_value_with_its_system_in_the_sentence_is_kept_and_cited():
    missile = _entity("Alpha-1", max_intercept_km=45.0)
    missile.field_evidence["max_intercept_km"] = [
        FieldEvidenceRow(chunk_id=None, snippet="", element_uid="#/texts/9")
    ]
    _, held = _gate([missile], "Intro.", "The Alpha 1 reaches 45,000 m.")
    assert missile.properties["max_intercept_km"] == 45.0
    assert held == []
    cited = missile.field_evidence["max_intercept_km"][0]
    assert (cited.chunk_id, cited.verified, cited.document_id) == ("c1", True, "d")
    assert "45,000 m" in cited.snippet


def test_value_in_a_passage_naming_only_another_system_is_held():
    alpha = _entity("Alpha-1", max_intercept_km=45.0)
    bravo = _entity("Bravo-2")
    _, held = _gate([alpha, bravo], "Alpha-1 is a missile.", "Bravo-2 reaches 45 km.")
    assert "max_intercept_km" not in alpha.properties
    assert [(h["field"], h["value"], h["reason"]) for h in held] == [
        ("max_intercept_km", 45.0, "no_supporting_passage")
    ]


def test_held_value_loses_its_evidence_rows():
    alpha = _entity("Alpha-1", max_intercept_km=45.0)
    alpha.field_evidence["max_intercept_km"] = [
        FieldEvidenceRow(chunk_id="c0", snippet="x", element_uid="#/texts/1")
    ]
    _gate([alpha], "Alpha-1 is a missile.")
    assert "max_intercept_km" not in alpha.field_evidence


def test_heading_names_the_system_and_a_row_holds_the_number():
    alpha = _entity("Alpha-1", total_mass_kg=2300.0)
    _gate([alpha], "Alpha-1\nWeight, kg = 2300")
    assert alpha.properties["total_mass_kg"] == 2300.0


def test_two_systems_in_the_sentence_is_not_clear_enough():
    alpha = _entity("Alpha-1", max_intercept_km=45.0)
    bravo = _entity("Bravo-2")
    _gate([alpha, bravo], "Alpha-1 and Bravo-2 reach 45 km.")
    assert "max_intercept_km" not in alpha.properties


def test_the_row_that_names_the_system_decides():
    alpha = _entity("Alpha-1", max_intercept_km=45.0)
    bravo = _entity("Bravo-2", max_intercept_km=45.0)
    _gate([alpha, bravo], "Alpha-1 reaches 30 km.\nBravo-2 reaches 45 km.")
    assert "max_intercept_km" not in alpha.properties
    assert bravo.properties["max_intercept_km"] == 45.0


def test_a_longer_designation_is_not_the_shorter_one():
    short = _entity("SA-2", max_intercept_km=45.0)
    long = _entity("SA-2C")
    _gate([short, long], "The SA-2 C reaches 45 km.")
    assert "max_intercept_km" not in short.properties


def test_alias_names_the_system():
    alpha = _entity("Alpha-1", nomenclature="Kestrel", max_intercept_km=45.0)
    _gate([alpha], "Kestrel reaches 45 km.")
    assert alpha.properties["max_intercept_km"] == 45.0


def test_same_value_on_more_than_five_systems_is_held():
    names = [f"M-{i}0" for i in range(1, 7)]
    missiles = [_entity(n, total_mass_kg=200.0) for n in names]
    _, held = _gate(missiles, *[f"{n} weighs 200 kg." for n in names])
    assert not any("total_mass_kg" in m.properties for m in missiles)
    assert {h["reason"] for h in held} == {"repeated_on_many_systems"}


def test_confidence_and_identity_are_left_alone():
    alpha = _entity("Alpha-1", confidence=0.7)
    _gate([alpha], "nothing relevant")
    assert alpha.properties == {"system_name": "Alpha-1", "confidence": 0.7}


def test_designation_that_repeats_the_own_name_is_dropped():
    same = _entity("SNR-75", "RADAR_SYSTEM", nomenclature="SNR 75", name="SNR-75")
    mixed = _entity("R-9", "RADAR_SYSTEM", nomenclature="R-9 / Kestrel")
    _gate([same, mixed], "SNR-75 and R-9.")
    assert "nomenclature" not in same.properties
    assert same.properties["name"] == "SNR-75"
    assert mixed.properties["nomenclature"] == "Kestrel"


def test_scan_type_needs_a_passage_about_this_system():
    alpha = _entity("R-1", "RADAR_SYSTEM", scan_type="CONICAL_SCAN")
    bravo = _entity("R-2", "RADAR_SYSTEM", scan_type="CONICAL_SCAN")
    _gate([alpha, bravo], "R-1 uses a conical scan.", "R-2 is a radar.")
    assert alpha.properties["scan_type"] == "CONICAL_SCAN"
    assert "scan_type" not in bravo.properties


def test_relation_needs_one_passage_naming_both_ends():
    a, b, c = _entity("R-1"), _entity("M-2"), _entity("M-3")
    merged, held = _gate(
        [a, b, c],
        "R-1 guides the M-2.",
        "M-3 is a missile.",
        edges=[_edge(a, b), _edge(a, c)],
    )
    assert [e.to_identity for e in merged.edges] == [b.identity]
    assert [h["reason"] for h in held] == ["no_passage_names_both_ends"]


def test_relation_to_an_alias_of_itself_is_refused():
    a = _entity("Alpha-1", nomenclature="Kestrel")
    b = _entity("Kestrel")
    merged, held = _gate([a, b], "Alpha-1 (Kestrel).", edges=[_edge(a, b, "VARIANT_OF")])
    assert merged.edges == []
    assert held[0]["reason"] == "self_relation"


def test_no_passages_holds_everything_checkable():
    alpha = _entity("Alpha-1", max_intercept_km=45.0)
    _, held = _gate([alpha])
    assert "max_intercept_km" not in alpha.properties
    assert held


def test_name_replaced_by_canonicalization_still_names_the_system():
    alpha = _entity("Alpha-1", max_intercept_km=45.0)
    bravo = _entity("Bravo-2")
    merged = _merged([alpha, bravo], [_edge(alpha, bravo)])
    merged.identity_aliases = {_entity("Xray-9").identity: alpha.identity}

    held = apply_passage_gate(merged, {"c0": "Xray-9 reaches 45 km. Xray-9 cues Bravo-2."})

    assert held == []
    assert alpha.properties["max_intercept_km"] == 45.0
    assert len(merged.edges) == 1


@pytest.mark.parametrize("key", ["dieqp", "designation"])
def test_other_identifiers_name_the_system(key):
    missile = _entity("Alpha-1", max_intercept_km=45.0, **{key: "QZ-771"})
    _, held = _gate([missile], "QZ-771 reaches 45 km.")
    assert held == []


def test_scan_type_is_confirmed_by_the_prose_the_schema_maps_to_it():
    radar = _entity("Alpha-1", "RADAR_SYSTEM", scan_type="CIRCULAR")
    _, held = _gate([radar], "Alpha-1 uses a rotating antenna.")
    assert held == []


def test_scan_type_is_not_confirmed_by_prose_for_another_value():
    radar = _entity("Alpha-1", "RADAR_SYSTEM", scan_type="CIRCULAR")
    _gate([radar], "Alpha-1 uses a phased array.")
    assert "scan_type" not in radar.properties


def test_gate_does_not_keep_document_text_after_it_returns():
    _gate([_entity("Alpha-1", max_intercept_km=45.0)], "Alpha-1 reaches 45 km.")
    assert _scan.cache_info().currsize == 0


@pytest.mark.parametrize(
    "name,text",
    [
        ("Fan Song (QX-75)", "Fan Song (QX-75) reaches 45 km."),
        ('QX-75 "Fan Song"', "QX-75 «Fan Song» reaches 45 km."),
        ("S-75", "Комплекс С-75: дальность 45 км."),
    ],
)
def test_name_is_found_however_it_is_punctuated_or_alphabet(name, text):
    _, held = _gate([_entity(name, max_intercept_km=45.0)], text)
    assert held == []


@pytest.mark.parametrize(
    "text",
    [
        "Alpha-1 uses circular polarization.",
        "Alpha-1 covers two sectors.",
    ],
)
def test_the_bare_word_does_not_state_a_scan_type(text):
    value = "CIRCULAR" if "circular" in text else "SECTOR"
    radar = _entity("Alpha-1", "RADAR_SYSTEM", scan_type=value)
    _gate([radar], text)
    assert "scan_type" not in radar.properties


@pytest.mark.parametrize("text", ["Alpha-1 scan type: circular.", "Alpha-1 has a circular scan."])
def test_the_word_next_to_scan_states_a_scan_type(text):
    radar = _entity("Alpha-1", "RADAR_SYSTEM", scan_type="CIRCULAR")
    _, held = _gate([radar], text)
    assert held == []


def test_an_abbreviation_does_not_end_the_sentence():
    alpha = _entity("Alpha-1", max_intercept_km=45.0)
    bravo = _entity("Bravo-2")
    _, held = _gate([alpha, bravo], "Alpha-1 reaches approx. 45 km. Bravo-2 is older.")
    assert held == []


def test_an_alias_shared_across_types_is_not_a_self_relation():
    missile = _entity("Alpha-1", nomenclature="Guideline")
    radar = _entity("Guideline", "RADAR_SYSTEM")
    merged, held = _gate(
        [radar, missile],
        "Guideline radar cues Alpha-1.",
        edges=[_edge(radar, missile)],
    )
    assert held == []
    assert len(merged.edges) == 1


def test_document_text_is_dropped_even_when_the_gate_fails():
    broken = _entity("Alpha-1", max_intercept_km=45.0)
    broken.field_evidence = None
    with pytest.raises(TypeError):
        _gate([broken], "Alpha-1 reaches 45 km.")
    assert _scan.cache_info().currsize == 0


def test_a_russian_preposition_before_a_number_is_not_a_designation():
    missile = _entity("S-75", max_intercept_km=45.0)
    _gate([missile], "Комплекс вооружён, с 75 ракетами, дальность 45 км.")
    assert "max_intercept_km" not in missile.properties


@pytest.mark.parametrize(
    "text",
    [
        "The Bravo-2 rotates every 2 min. The Alpha-1 reaches 45 km.",
        "Alpha-1 reaches ок. 45 km. Bravo-2 is older.",
    ],
)
def test_sentences_split_around_abbreviations(text):
    alpha = _entity("Alpha-1", max_intercept_km=45.0)
    bravo = _entity("Bravo-2")
    _, held = _gate([alpha, bravo], text)
    assert held == []


@pytest.mark.parametrize(
    "passages,detail,chunks",
    [
        (["Nothing here."], "system_not_named", []),
        (["Alpha-1 is old."], "value_not_in_naming_passages", ["c0"]),
        (["Alpha-1 and Bravo-2 reach 45 km."], "value_not_tied_to_system", ["c0"]),
    ],
)
def test_a_held_value_says_why_and_where_to_look(passages, detail, chunks):
    alpha = _entity("Alpha-1", max_intercept_km=45.0)
    alpha.field_evidence["max_intercept_km"] = [
        FieldEvidenceRow(chunk_id=None, snippet="", element_uid="#/texts/1"),
        FieldEvidenceRow(chunk_id=None, snippet="range 45 km", element_uid="#/texts/2", page=3),
    ]
    _, held = _gate([alpha, _entity("Bravo-2")], *passages)

    (record,) = held
    assert (record["detail"], record["chunk_ids"]) == (detail, chunks)
    assert (record["cited_text"], record["cited_page"]) == ("range 45 km", 3)
    assert record["entity_passes"] == ["p"]
    assert record["cited_elements"] == ["#/texts/1", "#/texts/2"]
    json.dumps(held, allow_nan=False)


def test_a_repeated_value_shows_the_text_that_supported_it():
    systems = [_entity(f"Q{i}-X", max_launch_angle_deg=60.0) for i in range(6)]
    _, held = _gate(systems, *[f"Q{i}-X launches at 60 degrees." for i in range(6)])
    assert held[0]["supporting_text"] == "Q0-X launches at 60 degrees."
    assert held[0]["chunk_ids"] == ["c0"]


def test_a_held_relation_names_the_types_the_passes_and_where_to_look():
    alpha = _entity("Alpha-1")
    bravo = _entity("Bravo-2", "RADAR_SYSTEM")
    _, held = _gate([alpha, bravo], "Alpha-1 is old.", edges=[_edge(alpha, bravo)])

    (record,) = held
    assert (record["from_type"], record["to_type"]) == ("MISSILE_SYSTEM", "RADAR_SYSTEM")
    assert (record["passes"], record["chunk_ids"]) == (["system_links"], ["c0"])


@pytest.mark.parametrize(
    "text",
    [
        "Alpha-1 reload time is 10 min. 9M38 range is 30 km.",
        "Alpha-1: перезарядка 10 мин. 9М38 старше.",
    ],
)
def test_a_unit_before_a_designation_still_ends_the_sentence(text):
    alpha = _entity("Alpha-1", reload_time_sec=600.0)
    _, held = _gate([alpha, _entity("9M38")], text)
    assert held == []


@pytest.mark.parametrize(
    "value,kept,row_value",
    [("Alpha-1", False, None), ("Alpha-1 / Guideline", True, "Guideline")],
)
def test_evidence_follows_a_designation_that_repeats_the_name(value, kept, row_value):
    missile = _entity("Alpha-1", nomenclature=value)
    missile.field_evidence["nomenclature"] = [
        FieldEvidenceRow(chunk_id=None, snippet="s", element_uid=None, value=value)
    ]
    _gate([missile], "Alpha-1.")
    rows = missile.field_evidence.get("nomenclature", [])
    assert [r.value for r in rows] == ([row_value] if kept else [])


def test_only_the_evidence_for_the_dropped_designation_goes():
    missile = _entity("Alpha-1", nomenclature="Alpha-1 / Guideline")
    missile.field_evidence["nomenclature"] = [
        FieldEvidenceRow(chunk_id=None, snippet="s", element_uid=None, value=value)
        for value in ("Alpha-1", "Guideline")
    ]
    _gate([missile], "Alpha-1.")
    assert [r.value for r in missile.field_evidence["nomenclature"]] == ["Guideline"]


def _aliased(name, entity_type="MISSILE_SYSTEM", **properties):
    return _entity(name, entity_type, aliases=["Scout"], **properties)


@pytest.mark.parametrize(
    "text,kept",
    [
        ("Scout has a range of 45 km.", []),
        ("Alpha-1 (Scout) has a range of 45 km.", ["Alpha-1"]),
    ],
)
def test_an_alias_two_systems_share_does_not_say_which_one(text, kept):
    systems = [
        _aliased("Alpha-1", max_intercept_km=45.0),
        _aliased("Bravo-2", max_intercept_km=45.0),
    ]
    _gate(systems, text)
    assert [
        s.properties["system_name"] for s in systems if "max_intercept_km" in s.properties
    ] == kept


def test_a_shared_alias_does_not_tie_a_relation_to_both():
    alpha, bravo = _aliased("Alpha-1"), _aliased("Bravo-2")
    radar = _entity("Delta", "RADAR_SYSTEM")
    merged, held = _gate(
        [alpha, bravo, radar],
        "Scout uses Delta.",
        edges=[_edge(alpha, radar), _edge(bravo, radar)],
    )
    assert merged.edges == []


def test_a_name_that_is_one_systems_own_is_not_shared_with_an_alias():
    radar = _entity("Echo", "RADAR_SYSTEM", tx_peak_power_kw=300.0)
    missile = _entity("Alpha-1", aliases=["Echo"])
    _, held = _gate([radar, missile], "Echo transmits 300 kW.")
    assert held == []


def test_every_spelling_of_a_name_is_looked_for():
    assert len(_Index.build([{"Bluejay", "Blue Jay"}], ["Bluejay"]).patterns) == 2


def test_an_enforced_hold_leaves_the_accepted_relation_counts():
    alpha, bravo = _entity("Alpha-1"), _entity("Bravo-2")
    merged = _merged([alpha, bravo], [_edge(alpha, bravo)])
    merged.per_pass_edge_metrics = {
        "system_links": PerPassEdgeMetrics(attempted=1, accepted=1, rejected=0)
    }
    apply_passage_gate(merged, {"c0": "Alpha-1 is old."})

    counts = merged.per_pass_edge_metrics["system_links"]
    assert (counts.accepted, counts.rejected) == (0, 1)
    assert counts.rejections_by_reason == {"no_passage_names_both_ends": 1}


def test_two_records_of_one_system_do_not_cancel_each_other():
    plain = _entity("S-75", max_intercept_km=45.0)
    full = _entity("SA-2", aliases=["S-75"], max_intercept_km=45.0)
    _gate([plain, full], "SA-2 (S-75) has a range of 45 km.")
    assert full.properties["max_intercept_km"] == 45.0


def test_only_the_emissions_of_the_held_relation_are_moved_to_rejected():
    alpha, bravo, delta = _entity("Alpha-1"), _entity("Bravo-2"), _entity("Delta-3")
    kept, lost = _edge(alpha, bravo), _edge(alpha, delta)
    kept.emissions, lost.emissions = {"system_links": 4}, {"system_links": 2}
    merged = _merged([alpha, bravo, delta], [kept, lost])
    merged.per_pass_edge_metrics = {
        "system_links": PerPassEdgeMetrics(attempted=6, accepted=6, rejected=0)
    }
    apply_passage_gate(merged, {"c0": "Alpha-1 cues Bravo-2."})

    counts = merged.per_pass_edge_metrics["system_links"]
    assert (counts.accepted, counts.rejected) == (4, 2)
    assert counts.rejections_by_reason == {"no_passage_names_both_ends": 2}


@pytest.mark.parametrize(
    "text,kept",
    [
        # A sentence that opens with a system passes it on to the ones after it.
        ("Bravo-2 is older.\nThe Alpha-1 is a missile. It is new. Its range is 45 km.", True),
        ("Bravo-2\nRange 20 km\nAlpha-1\nRange 45 km", True),
        ("- Bravo-2 is older.\n- Alpha-1 is new.\nIts range is 45 km.", True),
        # ... until another system is named, whatever its place in the sentence.
        ("Alpha-1 is a missile. Bravo-2 is older. Its range is 45 km.", False),
        ("Alpha-1 is new. It was developed after the Bravo-2. Its range is 45 km.", False),
        # A system that is only mentioned is not what the next sentence is about.
        ("Bravo-2 is new. It replaced the Alpha-1. Its range is 45 km.", False),
        ("Bravo-2 is new. Like the Alpha-1, it is mobile. Its range is 45 km.", False),
        ("The Alpha-1 replaced the Bravo-2. Its range is 45 km.", False),
        # A designation nobody extracted still starts a new subject.
        ("Bravo-2 is older. Alpha-1 is new.\nThe 9X99 launcher\nRange 45 km", False),
    ],
)
def test_sentences_after_the_one_that_opens_with_the_system(text, kept):
    alpha = _entity("Alpha-1", max_intercept_km=45.0)
    _gate([alpha, _entity("Bravo-2")], text)
    assert ("max_intercept_km" in alpha.properties) is kept


def test_a_passage_naming_no_system_belongs_to_the_documents_only_one():
    alpha = _entity("Alpha-1", max_intercept_km=45.0)
    radar = _entity("Echo-5", entity_type="RADAR_SYSTEM")
    passages = ["Alpha-1 is a missile.", "Echo-5 guides the Alpha-1.", "Range: 45 km"]
    _gate([alpha, radar], *passages)
    assert alpha.properties["max_intercept_km"] == 45.0
    assert alpha.field_evidence["max_intercept_km"][0].chunk_id == "c2"


@pytest.mark.parametrize(
    "passages",
    [
        # another system of the same kind is named somewhere
        ["Alpha-1 is a missile.", "Bravo-2 is a missile.", "Range: 45 km"],
        # the passage is about something else that has a name
        ["Alpha-1 is a missile.", "Echo-5 is a radar. Range: 45 km"],
        # the document hardly speaks of the system
        ["Alpha-1 is a missile.", "Range: 45 km", "Theory.", "More theory.", "The end."],
    ],
)
def test_an_unnamed_value_is_held_when_the_document_is_not_about_one_system(passages):
    alpha = _entity("Alpha-1", max_intercept_km=45.0)
    radar = _entity("Echo-5", entity_type="RADAR_SYSTEM")
    _gate([alpha, _entity("Bravo-2"), radar], *passages)
    assert "max_intercept_km" not in alpha.properties
