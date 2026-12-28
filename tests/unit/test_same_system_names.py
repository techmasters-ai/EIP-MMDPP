"""Which names the merge may treat as one system. SA-2 is not SA-10."""

import pytest
from pydantic import BaseModel, ConfigDict

from app.services.extraction_merge import canonicalize_cross_pass_identities

pytestmark = pytest.mark.unit


class _System(BaseModel):
    model_config = ConfigDict(graph_id_fields=["system_name"])
    system_name: str
    nomenclature: str | None = None
    name: str | None = None


class _Pass:
    def __init__(self, *systems):
        self.systems = list(systems)

    def iter_entities_of_type(self, _entity_type):
        return iter(self.systems)


def _names_after(*systems, alias_map=None, entity_type="RADAR_SYSTEM"):
    systems = [s if isinstance(s, _System) else _System(system_name=s) for s in systems]
    # One pass each, as when passes name the same system differently.
    passes = {f"p{i}": _Pass(s) for i, s in enumerate(systems)}
    ontology = {"entity_types": [{"name": entity_type}]}
    canonicalize_cross_pass_identities(passes, ontology, table_alias_map_by_entity_type=alias_map)
    return [s.system_name for s in systems]


@pytest.mark.parametrize(
    "names",
    [
        ["SA-2", "SA-1", "SA-10", "SA-20"],
        ["SA-2", "SA-2A", "SA-2D", "SA-2E"],
        ["AS-1", "AS-10", "AS-2"],
        ["SS-1", "SS-1 Scud", "SS-10 Scrag"],
        ["S-75", "S-75M", "S-75M1", "S-300", "S-300V"],
        ["1D", "13D", "13DM", "20D", "5Ya23"],
        ["9K33", "9K33M2", "9K331M"],
        ["HQ-2", "HQ-2B", "HQ-1"],
        ["P-18", "P-18M", "P-12"],
        ["С-75", "С-125"],
    ],
)
def test_different_designations_stay_different_systems(names):
    after = _names_after(*names)
    # "SS-1 Scud" is SS-1; nothing else here is the same system.
    assert after == [n.removesuffix(" Scud") for n in names]


@pytest.mark.parametrize(
    "names,expected",
    [
        (["SA-2", "SA-2 Guideline"], "SA-2"),
        (["S-75", "S 75", "S75"], "S75"),
        (["Bar Lock", "Bar Lock (P-35)", "Bar Lock Radar"], "Bar Lock"),
        (["RSN-75V", "RSN- 75V"], "RSN-75V"),
    ],
)
def test_the_same_designation_with_more_words_is_one_system(names, expected):
    assert set(_names_after(*names)) == {expected}


def test_a_family_name_does_not_join_its_variants():
    names = ["Fan Song", "Fan Song A", "Fan Song E"]
    assert _names_after(*names) == names
    names = ["Guideline", "SA-2 Guideline", "S-75 Guideline"]
    assert _names_after(*names) == names


def test_a_name_found_in_another_records_nomenclature_is_the_same_system():
    missile = _System(
        system_name="MIM-104F",
        nomenclature="MIM-104F Patriot Advanced Capability-3 (PAC-3)",
        name="Patriot",
    )
    assert len(set(_names_after(missile, "PAC-3"))) == 1
    assert _names_after("SM-6", "PAC-3") == ["SM-6", "PAC-3"]


def test_table_aliases_do_not_chain_systems_together():
    after = _names_after("SA-2", "SA-2D", "5Ya23", alias_map={"RADAR_SYSTEM": {"SA-2D": "5Ya23"}})
    assert after == ["SA-2", "5Ya23", "5Ya23"]


@pytest.mark.parametrize("prefix", ["QX", "ZT-", "Vexol ", "7Ж", "Ω/"])
def test_the_rule_knows_no_particular_designation(prefix):
    """Invented names: numbers and suffixes tell systems apart whatever the prefix."""
    names = [f"{prefix}{n}" for n in ("2", "20", "21", "2B", "2B1", "3")]
    assert _names_after(*names) == names
    assert set(_names_after(f"{prefix}2", f"{prefix}2 Marlin")) == {f"{prefix}2"}


@pytest.mark.parametrize(
    "entity_type,name,described",
    [
        ("RADAR_SYSTEM", "Quill Door", "Quill Door Radar"),
        ("LAUNCHER_SYSTEM", "Quill Door", "Quill Door Launcher System"),
        ("ELECTRONIC_WARFARE_SYSTEM", "QX-9", "QX-9 electronic warfare system"),
    ],
)
def test_words_of_the_entity_type_do_not_name_a_system(entity_type, name, described):
    other = f"{name} (ZT-4)"
    assert set(_names_after(name, described, other, entity_type=entity_type)) == {name}


def test_a_name_made_only_of_type_words_is_still_a_name():
    assert _names_after("Radar System", "QX-9 Radar") == ["Radar System", "QX-9 Radar"]


@pytest.mark.parametrize(
    "names",
    [
        ["QX-2", "QX-10", "QX-2/QX-10"],
        ["7K11", "7K12", "7K11 and 7K12"],
        ["QX-2", "QX-10", "ZT-4", "ZT-4 (QX-2, QX-10)"],
    ],
)
def test_a_name_listing_several_systems_joins_none_of_them(names):
    after = _names_after(*names)
    assert after[:-1] == names[:-1]


def test_numbers_of_one_series_never_meet_through_other_names():
    """Each step looks right (QX-2 = Marlin = Heron = QX-10); the result cannot be."""
    after = _names_after(
        "QX-2",
        _System(system_name="Marlin", nomenclature="QX-2"),
        _System(system_name="Heron", nomenclature="Marlin", name="QX-10"),
        "QX-10",
    )
    assert after[0] != after[3]


def test_the_result_does_not_depend_on_the_order_of_the_passes():
    names = ["QX-2", "QX-2 Marlin", "Marlin", "QX-10 Heron", "QX-10", "QX-2B"]
    expected = dict(zip(names, _names_after(*names), strict=True))
    backwards = names[::-1]
    assert dict(zip(backwards, _names_after(*backwards), strict=True)) == expected
