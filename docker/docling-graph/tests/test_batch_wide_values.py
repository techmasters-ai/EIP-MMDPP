"""A value found somewhere in the batch must not be written to every system."""

import importlib.util
import pathlib
import sys

import pytest

_APP = pathlib.Path(__file__).resolve().parent.parent / "app"


def _load(modname, path):
    spec = importlib.util.spec_from_file_location(modname, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod


_load("app._numeric_evidence", _APP / "_numeric_evidence.py")
_eg = _load("_dgp_evidence_gate_batch", _APP / "evidence_gate.py")


@pytest.mark.parametrize(
    "text",
    [
        "Warhead weight 200 kg (440 lb)",
        "WEIGHT: 4,850 LBS",
        "RANGE: MINIMUM 5 MILES; MAXIMUM EFFECTIVE RANGE ABOUT 19 MILES",
        "CEILING: UP TO 60,000 FT",
        "MAX LAUNCH ANGLE: 60 DEGREES",
    ],
)
def test_nothing_is_filled_from_text_that_names_no_system(text):
    item = {"system_name": "Alpha-1"}
    _eg._clear_unsupported_missile_properties(item, _eg.normalize_evidence_text(text))
    assert item == {"system_name": "Alpha-1"}


def test_model_value_is_not_overwritten_by_another_weight():
    text = _eg.normalize_evidence_text("Alpha-1 weighs 2,300 kg. Warhead weight 200 kg.")
    item = {"system_name": "Alpha-1", "total_mass_kg": 2300}
    _eg._clear_unsupported_missile_properties(item, text)
    assert item["total_mass_kg"] == 2300


def test_value_only_inside_a_longer_number_is_cleared():
    item = {"system_name": "Alpha-1", "max_speed_mps": 35}
    _eg._clear_unsupported_missile_properties(item, "ALPHA-1 REACHES 1350 M/S")
    assert item["max_speed_mps"] is None


def test_converted_unit_is_kept():
    item = {"system_name": "Alpha-1", "total_mass_kg": 2199.5}
    _eg._clear_unsupported_missile_properties(item, "ALPHA-1 WEIGHT: 4,850 LBS")
    assert item["total_mass_kg"] == 2199.5


@pytest.mark.parametrize(
    "emitted,expected",
    [
        ("SEARCH", None),  # disagrees with the text: cleared, not replaced
        (None, "FIRE_CONTROL"),  # empty: filled, as before
        ("FIRE_CONTROL", "FIRE_CONTROL"),  # agrees with the text: kept
    ],
)
def test_inferred_radar_role_never_overrides(monkeypatch, emitted, expected):
    monkeypatch.setattr(_eg, "_infer_radar_emitter_function", lambda *_: "FIRE_CONTROL")
    output = {"radar_systems": [{"system_name": "R-1", "emitter_function": emitted}]}
    result, _ = _eg._postprocess_air_defense_radars(output, "R-1 GUIDANCE RADAR")
    assert result["radar_systems"][0].get("emitter_function") == expected


def _doc(*texts):
    return {"texts": [{"text": text} for text in texts]}


@pytest.mark.parametrize("value,kept", [(250, True), (4250, False)])
def test_digits_on_separate_lines_are_not_one_number(value, kept):
    lines = _eg.collect_batch_evidence_lines(_doc("Alpha-1 sample 4", "250 kg"))
    item = {"system_name": "Alpha-1", "total_mass_kg": value}
    output, _ = _eg.apply_bundle_postprocessing(
        "air_defense_v3", "missile_propulsion", {"missile_systems": [item]}, lines
    )
    assert (output["missile_systems"][0]["total_mass_kg"] == value) is kept


def test_the_collapsed_batch_text_is_the_lines_collapsed():
    document = _doc("Alpha-1  sample\n4", "250 kg")
    assert _eg.collect_batch_evidence_lines(document) == "ALPHA-1 SAMPLE\n4\n250 KG"
    assert _eg.collect_batch_evidence_text(document) == "ALPHA-1 SAMPLE 4 250 KG"
