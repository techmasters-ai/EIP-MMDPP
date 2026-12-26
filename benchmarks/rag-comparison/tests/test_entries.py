"""The scoring code on the cases that matter: a selection of agentic-mmdp's own tests of it
(packages/evaluation/tests/test_entries.py, commit 8084c5de, with those of the correction of 2026-12-26)."""

import pytest

from ragbench.benchmark import BenchmarkItem, KeyEntry
from ragbench.entries import EntryScore, Settled, StatedEntry, numbers_agree, score

DOC = "sa2.pdf"


def entry(id, parameter, value, unit=None, **kw):
    return KeyEntry(id=id, parameter=parameter, value=value, unit=unit,
                    cites=[{"file_name": DOC, "page": 1}], **kw)


def item(entries, answer="list", system="Fan Song", id="q1"):
    return BenchmarkItem(id=id, question=f"List every parameter given for the {system}.",
                         capability=["table"], answer=answer, system=system, entries=entries,
                         expected_sources=[{"file_name": DOC}])


def stated(parameter, value, unit=None, *, key=None, same=False, segment=1, verified=True,
           own=True, system="Fan Song", variant=None, mode=None):
    return StatedEntry(segment=segment, verified=verified, own=own, system=system,
                       parameter=parameter, variant=variant, mode=mode, value=value, unit=unit,
                       key=key, same=same)


def perfect(e, **kw):
    return stated(e.parameter, e.value, e.unit, key=e.id, same=True, variant=e.variant,
                  mode=e.mode, **kw)


def listed(s):
    assert all(f.reason for f in s.for_a_person)
    return [f.entry for f in s.for_a_person]


FAN_SONG = item([
    entry("prf_search", "PRF", "828-1,440", "Hz", mode="search"),
    entry("prf_track", "PRF", "1,656-2,880", "Hz", mode="track"),
    entry("scan_rate", "scan rate", "15.5 - 17.0", "Hz"),
    entry("beamwidth", "beamwidth", "1.5 x 7.5", "°"),
    entry("power_abf", "peak power", "0.6", "MegaWatt", variant="A/B/F"),
    entry("power_ce", "peak power", "1.0 - 1.5", "MegaWatt", variant="Fan Song C/E; G band"),
    entry("deploy", "deploy/stow time", "~60", "min"),
])
LOW_BLOW = item([
    entry("prf_search", "PRF", "1750-3500", "Hz", mode="search"),
    entry("prf_track", "PRF", "3560-3585", "Hz", mode="track"),
    entry("peak_power", "peak power", "0.270", "MegaWatt"),
    entry("pulse", "pulse width", "0.2 - 5.0", "usec"),
    entry("range", "range", "110.0", "km"),
    entry("sensitivity", "receiver sensitivity", "10^-13", "Watts"),
    entry("polarisation", "polarisation", "C-Pol"),
], system="Low Blow")
DISAGREE = item([
    entry("p600", "peak power", "600", "kW"),
    entry("p1000", "peak power", "1.0", "MW"),
], answer="values")


def agree(key, said):
    """`key` and `said` are (value, unit) or (value, unit, also)."""
    value, unit, *also = key
    return numbers_agree(entry("e", "p", value, unit, also=also[0] if also else None),
                         stated("p", *said))


@pytest.mark.parametrize(("key", "said"), [
    # converted units, right within 1 %
    (("0.270", "MegaWatt"), ("270", "kW")),
    (("200", "nautical miles"), ("370", "km")),
    (("0.2 - 5.0", "usec"), ("200-5000", "ns")),
    (("7-29", "km"), ("3.8-15.7", "nmi")),
    (("2.8", "kHz"), ("2,800", "Hz")),
    (("377", "microseconds"), ("0.377", "ms")),
    (("885", "m/s"), ("3186", "km/h")),
    (("2,075", "kp"), ("4,575", "lbf")),
    (("2163", "kg"), ("4,769", "lb")),
    (("10,600", "mm"), ("10.6", "m")),
    (("0.3", "milliradians"), ("0.0172", "deg")),
    (("20", "min"), ("1200", "s")),
    # ranges, pairs and lists, number by number
    (("828-1,440", "Hz"), ("828 to 1440", "Hz")),
    (("828-1,440", "Hz"), ("0.828–1.44", "kHz")),
    (("828-1,440", "Hz"), ("828 Hz - 1.44 kHz", None)),
    (("5.010-5.090 / 4.910-4.990", "GHz"), ("5010–5090 MHz / 4910–4990 MHz", None)),
    (("5.010-5.090 / 4.910-4.990", "GHz"), ("5.010 GHz-5.090 GHz, 4.910 GHz-4.990 GHz", None)),
    (("between 2,075 and 3,500", "kp"), ("2075-3500", "kp")),
    (("6 ... 30", "seconds"), ("6...30", "s")),
    (("15 mm to 18", "mm"), ("15-18", "mm")),
    (("~3.2:1", None), ("3.2:1", None)),
    # the order of a product does not matter
    (("10 x 2", "deg"), ("2° × 10°", None)),
    (("1.5 x 7.5", "°"), ("7.5 by 1.5", "degrees")),
    (("1° x 15", "°"), ("1x15", "deg")),
    (("10x2", "deg"), ("10 * 2", "°")),
    (("10x2", "deg"), ("2 x 10°", None)),
    (("1.5 x 7.5", "°"), ("7.5x1.5 degrees", None)),
    # separators, dashes, signs, words, fractions
    (("32,000", "fragments"), ("32 000", "fragments")),
    (("0.72", "usec"), ("0,72", "µs")),
    (("~60", "min"), ("approximately 60", "minutes")),
    (("up to 540", "watts"), ("540", "W")),
    (("½", "nautical mile"), ("0.5", "nmi")),
    (("½", "nautical mile"), ("1/2 nautical mile", None)),
    (("2.5", "km"), ("2½", "km")),
    (("3-4", "missiles"), ("3 missiles - 4 missiles", None)),
    (("15.5 - 17.0", "Hz"), ("15.5 Hz (low) - 17 Hz (high)", None)),
    (("−3", "dB"), ("- 3 dB", None)),
    (("-5 - 85", "°"), ("azimuth ~-5 to 85", "°")),
    (("828-1,440", "Hz"), ("828 - 1.44 kHz", "Hz")),
    (("828-1,440", "Hz"), ("828-1,440", "pulses per second")),
    (("−3", "dB"), ("-3", "dB")),
    (("-12° to +78", "°"), ("−12…78", "°")),
    (("-5 - 85", "°"), ("-5° and 85°", None)),
    (("±45", "°"), ("-45 to +45", "°")),
    (("+/-10", "m"), ("± 10 m", None)),
    (("nine", "targets"), ("9", "targets")),
    (("one or two", "missile rounds"), ("1-2 missiles", None)),
    (("two orthogonal antennas", "antennas"), ("two orthogonal antennas", None)),
    # powers of ten
    (("10^-13", "W"), ("10⁻¹³", "W")),
    (("10^-13", "Watts"), ("1e-13", "W")),
    (("2*10^-13", "Watt"), ("2 × 10^−13 W", None)),
    (("2*10^-13", "Watt"), ("0.2", "pW")),
    (("2*10^-13", "Watt"), ("2 x 10^{-13}", "Watts")),
    # the unit in the value text
    (("600", "kiloWatt"), ("600 kW", None)),
    (("600", "kiloWatt"), ("600kW", "kW")),
    (("up to ±45", "° of arc"), ("±45°", None)),
    (("10 to 1,100", "metres / sec"), ("10-1100 m/s", None)),
    # a conversion rounded to its trailing zeros
    (("76000", "m"), ("249,000", "ft")),
    (("249,000", "ft"), ("76000", "m")),
    (("76000", "m"), ("250,000", "ft")),
    (("3000", "m"), ("9,800", "ft")),
    # a unit in brackets, after a sign, or half abbreviated
    (("0.270", "MegaWatt"), ("270 (kW)", None)),
    (("0.270", "MegaWatt"), ("270", "[kW]")),
    (("0.270", "MegaWatt"), ("270", "= kW")),
    (("600", "kiloWatt"), ("600 kWatt", None)),
    (("30.0", "MHz"), ("30 MHertz", None)),
    (("30.0", "MHz"), ("30", "MegaHz")),
    (("1.0", "MW"), ("1.0", "MWatts")),
    (("100", "km"), ("100", "kms")),
    (("1.5 x 7.5", "°"), ("1.5 (H) x 7.5 (V)", "°")),
    (("2", None), ("2", None)),
    (("4", None), ("4 channels", None)),
    # no unit in the key: the printed numbers
    (("0.6", None), ("0.6", "MW")),
    (("00-20", None), ("0-20°", None)),
    # words beside a number: `score` lists them for a person
    (("two orthogonal antennas", "antennas"), ("2 fan-beam arrays", None)),
    # the answer gives both notations
    (("45", "km"), ("45 km (28 mi)", None)),
    (("45", "km"), ("28 miles (45 km; 24 nmi)", None)),
    (("40", "km"), ("40 km (22 nmi)", None)),
    # the page's own second notation
    (("6 ... 30", "seconds", "0 ... 10 rpm."), ("0-10", "RPM")),
    (("150 - 170", "megahertzes", "lower VHF-Band"), ("lower VHF band", None)),
    # text
    (("X-band", None), ("X band", None)),
    (("X", None), ("X-Band", None)),
    (("E band/F band and G band", None), ("E/F band and G band", None)),
    (("S2.720", None), ("s2.720", None)),
    (("AK-20F", None), ("AK‑20F", None)),
    (("2D acquisition radar", None), ("2D Acquisition Radar", None)),
])
def test_the_same_value_agrees(key, said):
    assert agree(key, said)


@pytest.mark.parametrize(("key", "said"), [
    (("0.270", "MegaWatt"), ("0.720", "MW")),
    (("0.270", "MegaWatt"), ("270", "MW")),
    (("0.270", "MegaWatt"), ("270", "mW")),
    (("270", "kW"), ("270 mw", None)),
    (("200", "nmi"), ("380", "km")),
    (("200", "nmi"), ("200", "km")),
    (("200", "nmi"), ("200", "miles")),
    (("20", "min"), ("20", "m")),
    (("20", "°"), ("20", "°/sec")),
    (("40", "dB"), ("40", "dBm")),
    # one number of several
    (("828-1,440", "Hz"), ("828", "Hz")),
    (("828-1,440", "Hz"), ("1,440", "Hz")),
    (("828-1,440", "Hz"), ("1,440-828", "Hz")),
    (("5.010-5.090 / 4.910-4.990", "GHz"), ("4.910-4.990 / 5.010-5.090", "GHz")),
    (("5.010-5.090", "GHz"), ("5.010-5.050", "GHz")),
    (("10 x 2", "deg"), ("2-10", "deg")),
    (("10 x 2", "deg"), ("10 x 3", "deg")),
    # integers, and anything in the same unit, are read, not converted
    (("1", None), ("4", None)),
    (("5", "targets"), ("4", "targets")),
    (("1959", None), ("1960", None)),
    (("828-1,440", "Hz"), ("828-1,441", "Hz")),
    (("15.5", "Hz"), ("15.6", "Hz")),
    (("1.1", "°"), ("1", "°")),
    (("17", "Hz"), ("17.1", "Hz")),
    # signs, bounds and powers
    (("-5 - 85", "°"), ("5-85", "°")),
    (("±45", "°"), ("45", "°")),
    (("−3", "dB"), ("3", "dB")),
    (("over 100", "nmi"), ("up to 100", "nmi")),
    (("over 100", "nmi"), ("not over 100", "nmi")),
    (("over 100", "nmi"), ("not above 100", "nmi")),
    (("up to 540", "watts"), ("not under 540", "watts")),
    (("up to 540", "watts"), ("not below 540", "watts")),
    (("up to 540", "watts"), ("not up to 540", "watts")),
    (("up to 540", "watts"), ("no less than 540", "watts")),
    (("10^-13", "W"), ("10^-12", "W")),
    (("10^-13", "W"), ("10-13", "W")),
    (("10^-13", "W"), ("10^13", "W")),
    (("1/2", "nmi"), ("12", "nmi")),
    (("½", "nmi"), ("1.5", "nmi")),
    # a conversion moves the last digit written, no more
    (("10778", "mm"), ("10.726", "m")),
    (("10778", "mm"), ("10,700", "mm")),
    (("76000", "m"), ("260,000", "ft")),
    (("260,000", "ft"), ("76000", "m")),
    (("76000", "m"), ("76.4", "km")),  # the page's own zeros excuse no other value
    (("5.010-5.090", "GHz"), ("5010-5050", "MHz")),
    (("0.270", "MegaWatt"), ("272", "kW")),
    # no unit, or none that can be read
    (("0.270", "MegaWatt"), ("0.27", None)),
    (("0.270", "MegaWatt"), ("0.270", "foo")),
    (("0.270", "MegaWatt"), ("0.270 (kW)", None)),
    (("0.270", "MegaWatt"), ("270", None)),
    (("~12 CW", "W"), ("12 CW", None)),
    (("0.270", "MegaWatt"), ("0.271", None)),
    # a unit the key does not give: only the printed numbers count
    (("0.6", None), ("600", "kW")),
    (("0.6", None), ("0.601", "MW")),
    (("6", "targets"), ("6", "s")),
    (("6", "targets"), ("5", "channels")),
    (("14 tubes of NMF-2 propellant", "tubes"), ("14 tubes of NDSI-2 propellant", None)),
    (("6", "s"), ("6", "s/scan")),
    # nm is a nautical mile only where the key says so
    (("185.2", "km"), ("100", "nm")),
    # a second notation that contradicts the first
    (("40", "km"), ("40 km (30 nmi)", None)),
    # text
    (("X-band", None), ("S-band", None)),
    (("X-band", None), ("9.0 GHz", None)),
    (("9.0", "GHz"), ("X-band", None)),
    (("AK-20F", None), ("AK-27I", None)),
    (("S2.720", None), ("S2.711", None)),
    (("2", None), (None, None)),
    (("2", None), ("-", None)),
])
def test_another_value_does_not_agree(key, said):
    assert not agree(key, said)


@pytest.mark.parametrize("key", [("100", "nmi"), ("100", "nm"), ("185", "km", "100 nmi")])
def test_nm_is_a_nautical_mile_where_the_key_says_so(key):
    assert agree(key, ("100", "nm"))
    assert agree(key, ("185", "km"))


@pytest.mark.parametrize(("spelling", "same_as"), [
    ("usec", "0.000001 s"), ("μsec", "0.000001 s"), ("µs", "0.000001 s"),
    ("microseconds", "0.000001 s"), ("msec", "0.001 s"), ("milliseconds", "0.001 s"),
    ("sec", "1 s"), ("minutes", "60 s"),
    ("MegaWatt", "1000000 W"), ("kilowatts", "1000 W"), ("kiloWatts", "1000 W"),
    ("KW", "1000 W"), ("Watts", "1 W"),
    ("megahertzes", "1000000 Hz"), ("MHz", "1000000 Hz"), ("GHz", "1000000000 Hz"),
    ("KHz", "1000 Hz"),
    ("nautical miles", "1852 m"), ("NMI", "1852 m"), ("nmi", "1852 m"),
    ("miles", "1609.344 m"), ("mi", "1609.344 m"), ("ft", "0.3048 m"), ("feet", "0.3048 m"),
    ("metres", "1 m"), ("meters", "1 m"), ("mm", "0.001 m"), ("inches", "0.0254 m"),
    ("degrees", "1 deg"), ("Degree", "1 deg"), ("°", "1 deg"), ("º", "1 deg"),
    ("milliradians", "0.0572958 deg"), ("mrad", "0.0572958 deg"),
    ("RPM", "6 deg/s"), ("°/sec", "1 deg/s"), ("degrees per second", "1 deg/s"),
    ("m/sec", "1 m/s"), ("metres / sec", "1 m/s"), ("knots", "0.514444 m/s"),
    ("kp", "9.80665 N"), ("kgf", "9.80665 N"), ("lbs", "0.45359237 kg"),
])
def test_the_spellings_of_the_documents(spelling, same_as):
    number, unit = same_as.split(" ", 1)
    assert agree(("1", spelling), (number, unit))
    assert not agree(("1", spelling), (str(float(number) * 1.1), unit))


def test_mach_stands_before_or_after_the_number():
    assert agree(("3.5", "Mach"), ("Mach 3.5", None))
    assert agree(("2.5-3.5", "Mach"), ("Mach 2.5-3.5", None))
    assert not agree(("3.5", "Mach"), ("3.5", "km/s"))


def test_shifted_fan_song_row_is_wrong():
    s = score(FAN_SONG, [stated("scan rate", "828-1,440", "Hz", key="scan_rate", same=False)], [])
    assert (s.found, len(s.wrong)) == ([], 1)


@pytest.mark.parametrize("asked", [FAN_SONG, LOW_BLOW, DISAGREE])
def test_perfect_answer_from_the_key(asked):
    s = score(asked, [perfect(e) for e in asked.entries], [])
    assert s == EntryScore(found=[e.id for e in asked.entries], missing=[], wrong=[],
                           unsettled=[], others=[], for_a_person=[], share=1.0, complete=True)


def test_one_value_moved_to_another_parameter_is_one_wrong():
    said = [perfect(e) for e in LOW_BLOW.entries if e.id != "pulse"]
    said.append(stated("pulse width", "110.0", "km", key="pulse", same=False))
    s = score(LOW_BLOW, said, [])
    assert (s.missing, len(s.wrong), s.complete) == (["pulse"], 1, False)
    assert s.share == pytest.approx(6 / 7)


def test_judge_says_same_but_the_numbers_differ():
    s = score(LOW_BLOW, [stated("peak power", "0.720", "MW", key="peak_power", same=True)], [])
    assert (s.found, len(s.wrong)) == ([], 1)


def test_a_converted_unit_is_found():
    s = score(LOW_BLOW, [stated("peak power", "270", "kW", key="peak_power", same=True)], [])
    assert (s.found, s.wrong) == (["peak_power"], [])


@pytest.mark.parametrize("key", ["power_abf", "power_ce"])
def test_a_value_right_for_one_variant_and_given_for_another_is_wrong(key):
    said = stated("peak power", "1.0-1.5", "MW", key=key, same=False, variant="A/B/F")
    s = score(FAN_SONG, [said], [])
    assert (s.found, s.wrong) == ([], [said])


def test_a_value_paired_with_the_wrong_variant_line_is_found_under_its_own():
    said = stated("peak power", "1.0-1.5", "MW", key="power_abf", same=False,
                  variant="C and E, G-band")
    s = score(FAN_SONG, [said], [])
    assert (s.found, s.wrong, listed(s)) == (["power_ce"], [], [said])


def test_each_mode_is_its_own_entry():
    s = score(LOW_BLOW, [stated("PRF", "1750-3500", "Hz", key="prf_search", same=True,
                                mode="search")], [])
    assert s.found == ["prf_search"]
    assert "prf_track" in s.missing
    # paired with the other mode's line, and the mode spelt otherwise
    s = score(LOW_BLOW, [stated("PRF", "3560-3585", "Hz", key="prf_search", same=False,
                                mode="tracking")], [])
    assert (s.found, s.wrong) == (["prf_track"], [])


def test_repeats_count_once():
    right = [stated("PRF", v, u, key="prf_search", same=True, mode="search", segment=n)
             for n, (v, u) in enumerate([("828-1,440", "Hz"), ("828 to 1440", "Hz"),
                                         ("0.828-1.44", "kHz")])]
    wrong = [stated(p, v, u, key="scan_rate", segment=n)
             for n, (p, v, u) in enumerate([("scan rate", "828-1,440", "Hz"),
                                            ("Scan rate", "828–1440", "Hz"),
                                            ("scanning rate", "0.828-1.44", "kHz")])]
    s = score(FAN_SONG, right + wrong, [])
    assert (s.found, s.wrong) == (["prf_search"], wrong[:1])


def test_documents_that_disagree_are_both_to_be_found():
    one = stated("peak power", "600", "kW", key="p600", same=True)
    s = score(DISAGREE, [one], [])
    assert (s.found, s.missing, s.share, s.complete) == (["p600"], ["p1000"], 0.5, False)


@pytest.mark.parametrize("same", [True, False])
def test_a_value_paired_with_the_other_document_s_entry_is_found(same):
    said = stated("peak power", "1000", "kW", key="p600", same=same)
    s = score(DISAGREE, [said], [])
    assert (s.found, s.wrong) == (["p1000"], [])


def test_the_judge_s_no_and_another_wording_wait():
    for said in (stated("peak power", "0.270", "MW", key="peak_power", same=False, variant="B"),
                 stated("output", "0.270", "MW", key="peak_power", same=False)):
        s = score(LOW_BLOW, [said], [])
        assert (s.found, s.wrong, s.unsettled) == ([], [], [said])


def test_an_unverified_segment_finds_nothing_but_can_be_wrong():
    right = stated("range", "110", "km", key="range", same=True, verified=False)
    bad = stated("peak power", "0.720", "MW", key="peak_power", same=True, verified=False)
    s = score(LOW_BLOW, [right, bad], [])
    assert (s.found, s.wrong) == ([], [bad])
    s = score(LOW_BLOW, [right, stated("range", "110", "km", key="range", same=True)], [])
    assert (s.found, s.wrong) == (["range"], [])


def test_another_system_s_value_is_counted_apart():
    other = stated("range", "45", "km", key="range", same=False, own=False, system="P-12")
    s = score(LOW_BLOW, [other, other, *map(perfect, LOW_BLOW.entries)], [])
    assert (s.others, s.wrong, s.unsettled, s.complete) == ([other], [], [], True)
    third = stated("range", "45", "km", own=False, system="Pat Hand")
    assert score(LOW_BLOW, [other, third], []).others == [other, third]


# A key whose system is named more widely than the question asks: the 1S31 is a part of the 1S91
PART = item([
    entry("e01", "peak power", "270", "kiloWatt", variant="1S31"),
    entry("e02", "maximum antenna slew rate", "20", "degrees/sec", variant="1S31"),
    entry("e03", "polarisation", "C-Pol"),
], answer="values", system="1S91 Straight Flush radar")


@pytest.mark.parametrize("system", [
    "1S31", "1S31 tracking and illumination radar", "the 1s31", "1S11/1S31"])
def test_a_part_the_key_entry_names_is_not_another_system(system):
    said = stated("peak power", "270", "kW", key="e01", same=True, own=False, system=system,
                  variant="1S31")
    s = score(PART, [said], [])
    assert (s.found, s.wrong, s.unsettled, s.others) == (["e01"], [], [], [])


@pytest.mark.parametrize("kw", [
    {"system": "1S32 Pat Hand"},  # another designation
    {"system": "Straight Flush"},  # none
    {"system": None},
    {"system": "1S31", "same": False},  # the judge finds another value
    {"system": "1S31", "key": None, "same": False},
    {"system": "1S310"},  # only a whole designation counts
])
def test_any_other_value_of_another_system_stays_its_own(kw):
    said = stated("peak power", "270", "kW", **{"key": "e01", "same": True, "own": False} | kw)
    s = score(PART, [said], [])
    assert (s.found, s.wrong, s.unsettled, s.others) == ([], [], [], [said])


def test_a_key_entry_without_a_variant_makes_no_other_system_the_asked_one():
    said = stated("polarisation", "C-Pol", key="e03", same=True, own=False, system="1S31")
    assert score(PART, [said], []).others == [said]


def test_the_judge_s_word_brings_a_part_s_value_in_but_does_not_confirm_it():
    said = stated("peak power", "720", "kW", key="e01", same=True, own=False, system="1S31",
                  variant="1S31")
    s = score(PART, [said], [])
    assert (s.found, s.wrong) == ([], [said])


def test_an_unpaired_entry_waits_and_keeps_the_answer_incomplete():
    extra = stated("crew", "7", None)
    s = score(LOW_BLOW, [*map(perfect, LOW_BLOW.entries), extra, extra], [])
    assert (s.unsettled, s.wrong, s.share, s.complete) == ([extra], [], 1.0, False)


@pytest.mark.parametrize(("ruling", "wrong", "complete"),
                         [("wrong", 1, False), ("not_a_parameter", 0, True)])
def test_a_ruling_settles_an_unpaired_entry(ruling, wrong, complete):
    extra = stated("Crew", "7", None)
    s = score(LOW_BLOW, [*map(perfect, LOW_BLOW.entries), extra],
              [Settled("q1", "crew", "7", None, ruling)])
    assert (len(s.wrong), s.unsettled, s.complete) == (wrong, [], complete)


@pytest.mark.parametrize("value", [None, "", " ", "-", "—", "n/a", "not given", "Not specified."])
def test_a_blank_row_is_no_entry(value):
    s = score(LOW_BLOW, [stated("weight", value), stated("range", value, key="range")], [])
    assert (s.wrong, s.unsettled) == ([], [])


def test_a_values_item_counts_only_what_it_asks_for():
    said = [stated("range", "45", "km"), stated("peak power", "700", "kW", key="p600")]
    s = score(DISAGREE, said, [])
    assert (s.unsettled, s.wrong) == ([], said[1:])


L02 = item([
    entry("e02", "prf", "828-1,440", "Hz", variant="Fan Song C/E; G band", mode="search"),
    entry("e03", "prf", "1,656-2,880", "Hz", variant="Fan Song C/E; G band", mode="track"),
    entry("e09", "peak power", "1.0 - 1.5", "MegaWatt", variant="Fan Song C/E"),
    entry("e10", "peak power", "0.6", "MegaWatt", variant="A/B/F; E/F band"),
    entry("e11", "displayed range", "75.0-150.0", "km", variant="Fan Song C/E"),
    entry("e12", "beamwidth", "1.5 x 7.5", "°", variant="Fan Song C/E"),
    entry("e13", "beamwidth", "2.0 x 10.0", "°", variant="A/B/F"),
    entry("e14", "scan rate", "15.5 - 17.0", "Hz", variant="Fan Song C/E"),
    entry("e17", "deploy/stow time", "~60", "min", variant="Fan Song C/E"),
    entry("e18", "beamwidth", "1.7", "°", variant="SNR-75M / Fan Song E",
          mode="P-14 narrow beam, β-channel; P-13 narrow beam, ε-channel"),
    entry("e26", "scan type", "Scan On Receive Only (SORO)", variant="late model Fan Song E"),
    entry("e35", "beamwidth", "10 × 2", "degree"),
    entry("e38", "beamwidth", "10x2", "deg", variant="E/F band"),
    entry("e39", "range", "60-120", "km", variant="E/F band"),
    entry("e40", "range", "75-145", "km", variant="G band"),
    entry("e41", "peak power", "1.0", "MW", variant="G band"),
    entry("e55", "peak power", "300", "kW"),
    entry("e61", "range", "about 65", "km", also="40 mi"),
], system="SNR-75 Fan Song radar")
L04 = item([
    entry("e10", "prf", "2.8", "kHz", mode="engagement radar; acquisition radar"),
    entry("e27", "beamwidth", "14", "°", mode="missile tracking receivers, wide beam"),
    entry("e30", "peak power", "100.0", "kW", mode="missile uplink transmitters"),
    entry("e32", "beamwidth", "10-18", "°", mode="missile uplink transmitters, wide beam"),
    entry("e35", "peak power", "270.0", "kW", mode="acquisition radar"),
    entry("e49", "peak power", "~200", "kiloWatt", mode="tracking and missile guidance"),
], system="Land Roll radar of the 9K33 Osa (SA-8)")
PANTSIR = "engagement radars of the Pantsir (1RS2, 1RS2-1 and 1L36)"
L06 = item([
    entry(i, "detection range", v, "km", variant="1RS2-1 / 1RS2-1E",
          mode=f"{m2} m2 RCS airborne target")
    for i, v, m2 in (("e32", "24", "2.0"), ("e33", "21", "1"), ("e34", "16", "0.5"),
                     ("e35", "10", "0.1"), ("e36", "7", "0.03"))], system=PANTSIR)
L08 = item([
    entry("e01", "peak power", "600", "kiloWatt", variant="1S11",
          mode="acquisition, each of two MTI channels"),
    entry("e11", "peak power", "270", "kiloWatt", variant="1S31",
          mode="tracking and illumination, each of two channels"),
    entry("e20", "scan rate", "15", "RPM", variant="1S11, early variants", mode="acquisition"),
    entry("e21", "scan rate", "20", "RPM", variant="1S11, later variants", mode="acquisition"),
    entry("e22", "frequency", "lower X-band", variant="1S11", mode="acquisition"),
], system="1S91 Straight Flush radar")
L10 = item([
    entry("e03", "oxidiser", "AK-20F oxidiser melange", variant="1D (V-750)"),
    entry("e08", "sustainer engine", "S2.720", variant="1D (V-750)"),
    entry("e11", "booster propellant", "14 tubes of NMF-2 propellant", "tubes",
          variant="1D (V-750)"),
    entry("e13", "oxidiser composition", "~80% nitric acid / ~20% N2O4", "%",
          variant="1D (V-750), AK-20F"),
    entry("e20", "length", "10726", "mm", variant="1D (SA-2A)"),
    entry("e21", "weight", "2163", "kg", variant="1D (SA-2A)"),
], system="V-750 (1D) missile of the SA-2")


def outcome(asked, said, rulings=()):
    """Where one stated entry ends."""
    s = score(asked, [said], list(rulings))
    assert len(s.wrong) + len(s.unsettled) + bool(s.found) == 1
    if s.found:
        return s.found, "listed" if listed(s) else "found"
    assert not listed(s) and not s.complete
    return [], "wrong" if s.wrong else "unsettled"


@pytest.mark.parametrize("asked", [L02, L04, L06, L08, L10])
def test_a_perfect_answer_needs_no_person(asked):
    s = score(asked, [perfect(e) for e in asked.entries], [])
    assert (s.share, s.complete, s.for_a_person) == (1.0, True, [])


@pytest.mark.parametrize("same", [True, False])
@pytest.mark.parametrize(("asked", "parameter", "value", "unit", "names", "keys"), [
    (L02, "peak power", "0.6", "MW", {"variant": "Fan Song E"}, ["e09", "e10", "e55"]),
    (L02, "beamwidth", "10x2", "deg", {"variant": "Fan Song E"}, ["e12", "e13", "e35", "e38"]),
    (L02, "range", "60-120", "km", {"variant": "Fan Song E"}, ["e39", "e40", "e61"]),
    (L02, "peak power", "300", "kW", {"variant": "Fan Song E"}, ["e09", "e55"]),
    (L02, "peak power", "1.0-1.5", "MW", {"variant": "A/B/F"}, ["e09", "e10"]),
    (L02, "PRF", "828-1,440", "Hz", {"variant": "Fan Song C/E; G band", "mode": "track"},
     ["e02", "e03"]),
    (L06, "detection range", "24", "km", {"mode": "1 m2 RCS airborne target"}, ["e32", "e33"]),
    (L06, "detection range", "16", "km", {"mode": "1 m2 RCS airborne target"}, ["e34", "e33"]),
    (L06, "detection range", "10", "km", {"mode": "1 m² RCS airborne target"}, ["e35", "e33"]),
    (L06, "detection range", "7", "km", {"mode": "1 m2 RCS"}, ["e36", "e33"]),
    (L08, "scan rate", "15", "RPM", {"variant": "1S11, later variants"}, ["e20", "e21"]),
    (L02, "peak power", "1.0-1.5", "MW", {"variant": "Fan Song (A/B/F)"}, ["e09", "e10"]),
    (L02, "peak power", "1.0-1.5", "MW", {"variant": "variant A"}, ["e09", "e10"]),
    (L02, "peak power", "1.0-1.5", "MW", {"variant": "E/F band"}, ["e09", "e10"]),
    (L08, "peak power", "600", "kW", {"variant": "1S31"}, ["e01", "e11"]),
])
def test_a_value_of_another_variant_or_mode_is_wrong(asked, parameter, value, unit, names, keys,
                                                     same):
    for key in keys:
        said = stated(parameter, value, unit, key=key, same=same, **names)
        assert outcome(asked, said) == ([], "wrong"), key


@pytest.mark.parametrize("same", [True, False])
@pytest.mark.parametrize(("asked", "parameter", "value", "unit", "names", "key"), [
    # partly the paired entry's name, partly a rival's
    (L04, "peak power", "200", "kW", {"mode": "missile"}, "e30"),
    (L02, "peak power", "1.0-1.5", "MW", {"variant": "Fan Song E and F"}, "e09"),
    (L02, "peak power", "0.6", "MW", {"variant": "Fan Song E (E/F band)"}, "e10"),
])
def test_a_name_that_does_not_settle_the_entry_waits(asked, parameter, value, unit, names, key,
                                                     same):
    said = stated(parameter, value, unit, key=key, same=same, **names)
    assert outcome(asked, said) == ([], "unsettled")


@pytest.mark.parametrize(("asked", "parameter", "value", "unit", "names", "key"), [
    (L02, "scan type", "Scan On Receive Only (SORO)", None, {"variant": "Fan Song E"}, "e26"),
    # a name of several entries: the judge says which
    (L04, "beamwidth", "14", "°", {"mode": "wide beam"}, "e27"),
    (L08, "scan rate", "15", "RPM", {"variant": "1S11", "mode": "acquisition"}, "e20"),
    (L02, "beamwidth", "1.5 x 7.5", "°", {"variant": "Fan Song E"}, "e12"),
    (L02, "PRF", "828-1,440", "Hz", {"variant": "Fan Song C/E; G band"}, "e02"),  # no mode
    (L02, "peak power", "1.0-1.5", "MW", {}, "e09"),  # no variant
    (L02, "peak power", "1.0-1.5", "MW", {"variant": "Fan Song E"}, "e09"),  # one of two
    (L02, "instrumented range", "75-150", "km", {"variant": "C/E"}, "e11"),
    (L04, "PRF", "2.8", "kHz", {"mode": "acquisition"}, "e10"),
    (L02, "displayed range", "75-150", "km", {"variant": "C/E", "mode": "search"}, "e11"),
    (L02, "peak power", "0.6", "MW", {"variant": "E and F band"}, "e10"),
    (L08, "peak power", "270", "kW", {"variant": "1S31", "mode": "tracking"}, "e11"),
])
def test_other_wording_is_found_and_listed(asked, parameter, value, unit, names, key):
    said = stated(parameter, value, unit, key=key, same=True, **names)
    assert outcome(asked, said) == ([key], "listed")
    said = stated(parameter, value, unit, key=key, same=False, **names)
    assert outcome(asked, said) == ([], "unsettled")


@pytest.mark.parametrize(("asked", "parameter", "value", "unit", "names", "key"), [
    (L02, "Peak Power", "1.0-1.5", "MW", {"variant": "C and E"}, "e09"),
    (L02, "peak power", "600", "kW", {"variant": "Fan Song A, B and F, E/F-band"}, "e10"),
    (L02, "beamwidth", "10 x 2", "°", {"variant": "Fan Song"}, "e35"),
    (L02, "PRF", "828-1440", "Hz", {"variant": "C/E and G band", "mode": "a search mode"}, "e02"),
    (L02, "PRF", "828-1440", "Hz", {"variant": "Fan Song C/E (G-band)", "mode": "search"}, "e02"),
    (L04, "peak power", "270", "kW", {"mode": "acquisition"}, "e35"),
    (L06, "detection range", "21", "km",
     {"variant": "1RS2-1/1RS2-1E", "mode": "1.0 m² RCS airborne target"}, "e33"),
    (L10, "weight", "2163", "kg", {}, "e21"),  # the 1D is the system itself
    (L10, "weight", "2163", "kg", {"variant": "SA-2A"}, "e21"),
])
def test_the_key_s_names_in_another_spelling_need_no_person(asked, parameter, value, unit, names,
                                                            key):
    said = stated(parameter, value, unit, key=key, same=True, **names)
    assert outcome(asked, said) == ([key], "found")


@pytest.mark.parametrize("same", [True, False])
@pytest.mark.parametrize(("parameter", "value", "unit", "names", "key"), [
    ("scan rate", "828-1,440", "Hz", {"variant": "Fan Song C/E; G band", "mode": "search"}, "e02"),
    ("scan rate", "828-1,440", "Hz", {}, "e02"),
    ("deploy/stow time", "1.5 x 7.5", None, {}, "e12"),
    ("Deploy/Stow Time", "1.5 x 7.5", "°", {"variant": "Fan Song C/E"}, "e12"),
])
def test_a_value_under_another_parameter_of_the_key_is_wrong(parameter, value, unit, names, key,
                                                             same):
    said = stated(parameter, value, unit, key=key, same=same, **names)
    assert outcome(L02, said) == ([], "wrong")


@pytest.mark.parametrize("same", [True, False])
@pytest.mark.parametrize(("value", "unit"), [
    ("270", None), ("270.0", "foo"), ("270", "mw"), ("0.270", None), ("270 foo", None)])
def test_a_missing_or_unread_unit_waits(value, unit, same):
    said = stated("peak power", value, unit, key="e35", same=same, mode="acquisition radar")
    assert outcome(L04, said) == ([], "unsettled")
