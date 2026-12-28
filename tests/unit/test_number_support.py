"""A number supports a value only when it is whole and carries the right unit."""

import importlib.util
import pathlib
import time

import pytest

from app.services.number_support import supports

_ALIAS_MAP = (
    pathlib.Path(__file__).resolve().parents[2]
    / "docker"
    / "docling-graph"
    / "app"
    / "_alias_map.py"
)


@pytest.mark.parametrize(
    "value,field,text",
    [
        (45, "max_intercept_km", "Maximum range 45 km."),
        (45, "max_intercept_km", "Range: 45,000 m"),
        (45, "max_intercept_km", "range of 45-km"),
        (45.0, "max_intercept_km", "Дальность 45 км"),
        (45, "max_intercept_km", "engages at 7-45 km"),
        (7, "min_intercept_km", "engages at 7–45 km"),
        (7, "min_intercept_km", "from 7 to 45 km"),
        (2300, "total_mass_kg", "Mass 2,300 kg (5,100 lb)"),
        (2199.5, "total_mass_kg", "WEIGHT: 4,850 LBS"),
        (2.5, "body_length_m", "length 2,5 m"),
        (10000, "nominal_rf_mhz", "operates at 10 GHz"),
        (2391, "total_mass_kg", "Weight, kg = 2391"),
        (45, "max_intercept_km", "Max Range (km): 45"),
        (
            45,
            "max_intercept_km",
            "UNITS: NUMERIC VALUES IN THIS BLOCK ARE IN SI BASE UNITS MAX RANGE: 45000",
        ),
        (3, "number_of_elements", "an array of 3 elements"),
        (8.0, "min_intercept_km", "minimum 5 miles"),
        (30.6, "max_intercept_km", "about 19 miles"),
        (18.3, "max_altitude_km", "up to 60,000 ft"),
    ],
)
def test_supported(value, field, text):
    assert supports(value, field, text)


@pytest.mark.parametrize(
    "value,field,text",
    [
        (200, "total_mass_kg", "Mass 3,200 kg"),
        (35, "max_intercept_km", "1350 km"),
        (35, "max_intercept_km", "launched after 35 seconds; range in km unknown"),
        (35, "max_intercept_km", "there were 35 launchers"),
        (45, "max_intercept_km", "45 m"),
        (8.2, "min_intercept_km", "minimum 5 miles"),
        (0.5, "max_intercept_km", "0.3 miles"),
        (5, "max_speed_mps", "Mach 3.5"),
        (2391, "total_mass_kg", "Warhead 200 kg. Built in 2391 units."),
        (3, "number_of_elements", "13 elements, 3.5 m long"),
    ],
)
def test_not_supported(value, field, text):
    assert not supports(value, field, text)


def _table_overlay_units():
    """(unit, factor, field) for every unit the table overlay converts from.

    A value it converted must be found again in the source text. "in" is left
    out (a preposition in free text), and "dbm" under dBW (an offset, not a
    factor).
    """
    spec = importlib.util.spec_from_file_location("_alias_map_under_test", _ALIAS_MAP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for category, units in module.UNIT_TABLE.items():
        suffix = category.split("_", 1)[1]
        for unit, factor in units.items():
            if unit == "in" or (category == "power_dbw" and unit == "dbm"):
                continue
            yield pytest.param(unit, factor, f"x_{suffix}", id=f"{category}-{unit}")


@pytest.mark.parametrize("unit,factor,field", _table_overlay_units())
def test_every_unit_the_table_overlay_converts_is_recognised(unit, factor, field):
    assert supports(2000 * factor, field, f"Value 2000 {unit}.")


@pytest.mark.parametrize(
    "value,field,text",
    [
        (2000, "body_length_m", "2 kilometres"),
        (5000, "total_mass_kg", "5 metric ton"),
        (5000, "total_mass_kg", "5 tons"),
        (514.4, "max_speed_mps", "1,000 knots"),
    ],
)
def test_supported_in_spelled_out_units(value, field, text):
    assert supports(value, field, text)


@pytest.mark.parametrize(
    "value,field,text",
    [
        (1, "nominal_pd_usec", "1 µsec"),
        (1, "nominal_pd_usec", "a 1-microsecond pulse"),
        (45, "max_intercept_km", "a 45-kilometer range"),
        (200, "total_mass_kg", "a 200-kilogram warhead"),
        (226.8, "total_mass_kg", "a 500-pound warhead"),
        (600, "tx_peak_power_kw", "600 kilowatts"),
        (1000, "max_speed_mps", "1,000 meters per second"),
        (10, "burn_time_sec", "10 сек"),
        (60, "burn_time_sec", "1 minute"),
        (900, "max_speed_kmh", "900 kmh"),
        (900, "max_speed_kmh", "900 км/ч"),
        (45, "max_intercept_km", "Дальность 45 000 м"),
        (0.125, "pulse_width_sec", "длительность 0,125 с"),
        (200, "total_mass_kg", "m=200 kg"),
        (2391, "total_mass_kg", "Масса, кг 2391"),
        (4, "burn_time_sec", "Burn time (s): 4"),
    ],
)
def test_supported_in_forms_found_in_documents(value, field, text):
    assert supports(value, field, text)


@pytest.mark.parametrize(
    "value,field,text",
    [
        (3, "max_altitude_km", "The missile (range 45 km) is served by 3 operators."),
        (4, "burn_time_sec", "Each battery has 4 launcher(s) and 6 missile(s)."),
        (6, "burn_time_sec", "Батарея имеет 6 пусковых установок, с дальностью 45 км."),
        (45, "total_mass_kg", "| Range (km) | 45 |\n| Weight (kg) | 2300 |"),
    ],
)
def test_a_unit_that_belongs_elsewhere_does_not_cover_the_number(value, field, text):
    assert not supports(value, field, text)


def test_a_unit_label_between_commas_covers_the_number():
    assert supports(45, "max_intercept_km", "Max range, km, Alpha-1 = 45")


@pytest.mark.parametrize(
    "value,field,text",
    [
        (10.6, "body_length_m", "Length, m, Alpha-1 = 10.6"),
        (10, "scan_period_sec", "Reaction time, s, Alpha-1 = 10"),
        (45, "max_intercept_km", "The maximum range is\n45 km."),
        (2300, "total_mass_kg", "Weight, kg\n2300"),
    ],
)
def test_supported_across_triplets_and_line_breaks(value, field, text):
    assert supports(value, field, text)


@pytest.mark.parametrize(
    "value,field_name,text",
    [
        (6, "burn_time_sec", "Батарея имеет 6 пусковых установок, с\nдальностью 45 км."),
        (45, "reaction_time_sec", "Комплекс 2 года, с\n45 ракетами"),
        (4, "reaction_time_sec", "Each battery has 4 launcher(s), s\nand more"),
        (45, "reaction_time_sec", "Комплекс принят, с\nдальностью в 45 раз больше."),
    ],
)
def test_a_wrapped_word_is_not_a_unit_label(value, field_name, text):
    assert not supports(value, field_name, text)


@pytest.mark.parametrize(
    "value,field_name,text,expected",
    [
        (4250, "total_mass_kg", "Alpha-1 carries 4 250-kg components.", False),
        (250, "total_mass_kg", "Alpha-1 carries 4 250-kg components.", True),
        (500, "max_intercept_km", "A 1 500 000-km orbit.", False),
        (25000, "max_altitude_m", "Высота 25 000 м", True),
        (4250, "total_mass_kg", "Mass of 4,250-kg class", True),
        (250, "max_intercept_km", "SA-5 250 km", True),
    ],
)
def test_space_grouped_digits_are_one_number_only_when_they_can_be(
    value, field_name, text, expected
):
    assert supports(value, field_name, text) is expected


@pytest.mark.parametrize(
    "value,field_name,text,expected",
    [
        (4, "total_mass_kg", "Mass (kg): 12\nQuantity: 4", False),
        (3, "max_intercept_km", "Max. range (km) – 45\nCrew: 3", False),
        (3, "max_intercept_km", "Дальность (км) — 45\nРасчёт: 3", False),
        (3, "max_intercept_km", "Max. range (km) - 45\nCrew: 3", False),
        (45, "max_intercept_km", "Table 2 (km)\nAlpha-1 | 45", True),
        (45, "max_intercept_km", "Range, km\nAlpha-1 | 45", True),
    ],
)
def test_a_label_with_its_own_number_does_not_cover_other_lines(value, field_name, text, expected):
    assert supports(value, field_name, text) is expected


@pytest.mark.parametrize(
    "value,field_name,text",
    [
        (45, "max_intercept_km", "Range (km) of the 3 variants\nAlpha-1 | 45"),
        (45, "max_intercept_km", "Range (km), 1985 estimates\nAlpha-1 | 45"),
        (2300, "total_mass_kg", "Weight (kg) for 2 stages\n2300"),
    ],
)
def test_a_heading_with_a_number_later_on_its_line_still_covers_the_rows(value, field_name, text):
    assert supports(value, field_name, text)


@pytest.mark.parametrize("separator", ["-", " - ", "/", " to ", ".."])
@pytest.mark.parametrize("number", ["1,000", "1 000", "1.5", "1000"])
def test_a_long_chain_of_numbers_is_scanned_quickly(separator, number):
    """Uploaded text must not be able to hang the matcher by backtracking."""
    started = time.perf_counter()
    assert not supports(7, "max_intercept_km", separator.join([number] * 500))
    assert time.perf_counter() - started < 1


def test_a_chain_of_numbers_still_shares_the_unit_at_its_end():
    assert supports(10, "max_intercept_km", "10/20/30/40 km")
    assert supports(1000, "max_altitude_m", "1,000 - 25,000 m")


@pytest.mark.parametrize(
    "value,field_name,text,expected",
    [
        # Wordings found in the ingested documents.
        (28.968, "max_intercept_km", "Maximum/minimum effective range:\n18 miles/5 miles", True),
        (24.994, "max_altitude_km", "effective altitude:\n82,000 feet/1,500 feet", True),
        (2163, "total_mass_kg", "Weight, 1 = kg. Weight, 2 = 2163. Weight, 3 = 2283.", True),
        (10.726, "body_length_m", "Length, 1 = mm. Length, 2 = 10726.", True),
        (2163, "total_mass_kg", "| Weight | kg | 2163 |", True),
        (300, "tx_peak_power_kw", r"a peak power $P_t = 300 \text{ kW}$", True),
        (2450, "nominal_rf_mhz", r"$f = 2.45 \text{ GHz}$ (S-band)", True),
        (6, "booster_time_sec", "then dropped off after about six seconds", True),
        # Their counterparts that must not count.
        (650, "max_intercept_km", "Max speed, 1 = m/s. Max speed, 2 = 650.", False),
        (45, "max_intercept_km", "a speed of 45 km/h", False),
        (2, "max_intercept_km", "two systems at 40 km", False),
        (4, "total_mass_kg", "Weight, 1 = kg. Weight, 2 = 2163.\nCrew, 2 = 4.", False),
    ],
)
def test_wordings_from_real_documents(value, field_name, text, expected):
    assert supports(value, field_name, text) is expected


@pytest.mark.parametrize(
    "value,field_name,text,expected",
    [
        (500, "nominal_pri_usec", "Cited PRF is 2.0 kHz, with a 0.5 μsec pulse width.", True),
        (2000, "nominal_pri_usec", "a PRF of 500 Hz", True),
        (400, "nominal_pri_usec", "Cited PRF is 2.0 kHz", False),
        (500, "nominal_pd_usec", "Cited PRF is 2.0 kHz", False),
    ],
)
def test_a_pulse_interval_may_be_stated_as_its_frequency(value, field_name, text, expected):
    """The schema tells the model to convert: PRI_usec = 1_000_000 / PRF_Hz."""
    assert supports(value, field_name, text) is expected


@pytest.mark.parametrize("text", ["slew rate is 20°/sec", "20 °/s", "20 deg/sec"])
def test_a_turning_rate_is_not_an_angle(text):
    assert not supports(20, "coverage_limits_el_deg", text)
