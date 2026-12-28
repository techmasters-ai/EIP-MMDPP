"""max_launch_angle_deg: kept only when the text supports the model's value.

Angle phrases are never copied onto a missile from batch text.
"""
import importlib.util
import sys
from pathlib import Path

_SERVICE_APP_ROOT = Path(__file__).resolve().parent.parent / "app"

_NUM_EV_SPEC = importlib.util.spec_from_file_location(
    "app._numeric_evidence", _SERVICE_APP_ROOT / "_numeric_evidence.py"
)
_NUM_EV_MOD = importlib.util.module_from_spec(_NUM_EV_SPEC)
sys.modules["app._numeric_evidence"] = _NUM_EV_MOD
assert _NUM_EV_SPEC.loader is not None
_NUM_EV_SPEC.loader.exec_module(_NUM_EV_MOD)

_MODULE_PATH = _SERVICE_APP_ROOT / "evidence_gate.py"
_SPEC = importlib.util.spec_from_file_location("docling_graph_evidence_gate", _MODULE_PATH)
_EVIDENCE_GATE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_EVIDENCE_GATE)


# ===== Evidence parsing =====

def test_angle_in_prose_is_not_filled_into_every_missile():
    evidence = _EVIDENCE_GATE.normalize_evidence_text(
        "Max launch angle: 75 degrees. Usually launched the missile at 60 degrees."
    )
    assert _EVIDENCE_GATE._mechanically_supported_missile_fields(
        evidence, system_name="S-75",
    ) == {}


# ===== Hard-clear removal =====

def test_clear_unsupported_missile_preserves_angle_when_evidence_present():
    """The unconditional hard-clear must NOT null max_launch_angle_deg
    when evidence supports it."""
    evidence = _EVIDENCE_GATE.normalize_evidence_text(
        "The S-75's launcher rotated 360 degrees and usually launched the missile at 60 degrees."
    )
    item = {"system_name": "S-75", "max_launch_angle_deg": 60.0}
    cleared = _EVIDENCE_GATE._clear_unsupported_missile_properties(item, evidence)
    assert item.get("max_launch_angle_deg") == 60.0
    assert "max_launch_angle_deg" not in cleared


def test_clear_unsupported_missile_clears_angle_when_no_evidence():
    """When NO angle phrase is in evidence, the field is cleared. This is
    the same evidence-discipline as other numeric fields."""
    evidence = _EVIDENCE_GATE.normalize_evidence_text(
        "The S-75 is a surface-to-air missile."
    )
    item = {"system_name": "S-75", "max_launch_angle_deg": 60.0}
    cleared = _EVIDENCE_GATE._clear_unsupported_missile_properties(item, evidence)
    assert item.get("max_launch_angle_deg") is None
    assert "max_launch_angle_deg" in cleared


def test_model_angle_the_text_does_not_hold_is_cleared_not_replaced():
    evidence = _EVIDENCE_GATE.normalize_evidence_text(
        "S-75 specifications: Max launch angle: 75 degrees"
    )
    item = {"system_name": "S-75", "max_launch_angle_deg": 60.0}
    _EVIDENCE_GATE._clear_unsupported_missile_properties(item, evidence)
    assert item.get("max_launch_angle_deg") is None
