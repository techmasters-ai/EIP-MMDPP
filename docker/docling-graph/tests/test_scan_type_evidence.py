"""A scan type stated in the schema's mapped prose survives the evidence gate."""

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
_eg = _load("_dgp_evidence_gate_scan", _APP / "evidence_gate.py")


@pytest.mark.parametrize(
    "value,text,kept",
    [
        ("CIRCULAR", "The radar uses a rotating antenna.", True),
        ("ELECTRONIC", "It has a phased-array face.", True),
        ("CIRCULAR", "It has a phased-array face.", False),
    ],
)
def test_scan_type_needs_prose_for_that_value(value, text, kept):
    item = {"system_name": "Alpha-1", "scan_type": value}
    _eg._clear_unsupported_radar_properties(item, _eg.normalize_evidence_text(text))
    assert (item["scan_type"] == value) is kept


def test_postprocessing_does_not_keep_the_batch_text_afterwards():
    """The number matcher caches its input; a long-running service must not."""
    from app.services.number_support import _scan

    _eg.apply_bundle_postprocessing(
        "air_defense_v3",
        "radar_power_rf",
        {"radar_systems": [{"system_name": "Alpha-1", "tx_peak_power_kw": 600.0}]},
        _eg.normalize_evidence_text("Alpha-1 peak power 600 kW."),
    )

    assert _scan.cache_info().currsize == 0
