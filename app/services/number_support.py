"""Does a text support a numeric field value? (pure, no I/O)

A number counts only as a whole number ("200" is not in "3,200") and only with
the field's unit: written next to it, or given once by a label such as
"Weight, kg" or "Range (km):" that the number has no other unit against.
Values are compared after unit conversion, so "45,000 m" supports 45 km.

Shared by the docling-graph evidence gate (the Dockerfile copies this file into
that image) and the worker passage gate.
"""

from __future__ import annotations

import math
import re
from functools import lru_cache

_MILE_KM, _FOOT_M, _LB_KG = 1.609344, 0.3048, 0.45359237

# field suffix -> {unit as written (casefolded): size in the field's unit}
_UNITS: dict[str, dict[str, float]] = {
    "km": {
        "km": 1,
        "км": 1,
        "kilometers": 1,
        "kilometres": 1,
        "m": 0.001,
        "meters": 0.001,
        "metres": 0.001,
        "miles": _MILE_KM,
        "mile": _MILE_KM,
        "mi": _MILE_KM,
        "nm": 1.852,
        "nmi": 1.852,
        "ft": _FOOT_M / 1000,
        "feet": _FOOT_M / 1000,
    },
    "m": {
        "m": 1,
        "м": 1,
        "meters": 1,
        "metres": 1,
        "meter": 1,
        "metre": 1,
        "km": 1000,
        "kilometers": 1000,
        "kilometres": 1000,
        "cm": 0.01,
        "mm": 0.001,
        "ft": _FOOT_M,
        "feet": _FOOT_M,
        "inch": 0.0254,
        "inches": 0.0254,
    },
    "cm": {"cm": 1, "mm": 0.1, "m": 100},
    "mm": {"mm": 1, "cm": 10, "m": 1000},
    "kg": {
        "kg": 1,
        "кг": 1,
        "kilograms": 1,
        "g": 0.001,
        "grams": 0.001,
        "lb": _LB_KG,
        "lbs": _LB_KG,
        "pounds": _LB_KG,
        "t": 1000,
        "tonne": 1000,
        "tonnes": 1000,
        "ton": 1000,
        "tons": 1000,
        "metric ton": 1000,
        "metric tons": 1000,
    },
    "mps": {
        "m/s": 1,
        "mps": 1,
        "м/с": 1,
        "km/s": 1000,
        "km/h": 1 / 3.6,
        "kmh": 1 / 3.6,
        "kph": 1 / 3.6,
        "mph": 0.44704,
        "knots": 0.514444,
        "knot": 0.514444,
        "kt": 0.514444,
        "kts": 0.514444,
    },
    "kmh": {"km/h": 1, "kph": 1, "m/s": 3.6, "mph": _MILE_KM},
    "mach": {"mach": 1, "m=": 1},
    "kn": {"kn": 1, "knot": 1, "knots": 1},
    "sec": {
        "s": 1,
        "с": 1,
        "sec": 1,
        "second": 1,
        "seconds": 1,
        "ms": 0.001,
        "milliseconds": 0.001,
        "min": 60,
        "minutes": 60,
    },
    "usec": {
        "μs": 1,
        "us": 1,
        "usec": 1,
        "мкс": 1,
        "microsec": 1,
        "microseconds": 1,
        "ms": 1000,
        "milliseconds": 1000,
        "s": 1e6,
        "sec": 1e6,
        "ns": 0.001,
        "nanoseconds": 0.001,
    },
    "ms": {"ms": 1, "milliseconds": 1, "s": 1000, "μs": 0.001},
    "ghz": {"ghz": 1, "ггц": 1, "mhz": 0.001},
    "mhz": {"mhz": 1, "мгц": 1, "ghz": 1000, "ггц": 1000, "khz": 0.001, "hz": 1e-6},
    "khz": {"khz": 1, "кгц": 1, "mhz": 1000, "hz": 0.001},
    "kw": {
        "kw": 1,
        "квт": 1,
        "mw": 1000,
        "megawatt": 1000,
        "megawatts": 1000,
        "w": 0.001,
        "watts": 0.001,
    },
    "mw": {"mw": 1, "kw": 0.001, "gw": 1000},
    "dbi": {"dbi": 1, "db": 1, "дб": 1},
    "dbw": {"dbw": 1, "db": 1},
    "dbm": {"dbm": 1},
    "deg": {
        "deg": 1,
        "°": 1,
        "degree": 1,
        "degrees": 1,
        "град": 1,
        "rad": 180 / math.pi,
        "radians": 180 / math.pi,
    },
}
# Spelled-out and Russian forms of units already in the tables.
_SPELLINGS = {
    "km": {"kilometer": "km", "kilometre": "km", "м": "m"},
    "m": {"kilometer": "km", "kilometre": "km"},
    "kg": {"kilogram": "kg", "pound": "lb"},
    "kw": {"kilowatt": "kw", "kilowatts": "kw"},
    "mps": {
        "meter per second": "m/s",
        "meters per second": "m/s",
        "metres per second": "m/s",
        "км/ч": "km/h",
    },
    "kmh": {"kmh": "km/h", "км/ч": "km/h"},
    "sec": {"сек": "s", "мин": "min", "minute": "min"},
    "usec": {"μsec": "μs", "мксек": "μs", "microsecond": "μs"},
    "ms": {"millisecond": "ms"},
}
for _suffix, _forms in _SPELLINGS.items():
    for _spelling, _known in _forms.items():
        _UNITS[_suffix][_spelling] = _UNITS[_suffix][_known]
_UNITS["s"] = _UNITS["sec"]
_UNITS["us"] = _UNITS["usec"]
_SI_PREAMBLE = "numeric values in this block are in si base units"
_HERTZ = {"hz": 1, "khz": 1e3, "кгц": 1e3}
_SI_BASE = {"km": 0.001, "m": 1.0, "kg": 1.0, "mps": 1.0, "sec": 1.0}

_ALL_UNITS = sorted({u for table in _UNITS.values() for u in table}, key=len, reverse=True)
_UNIT = (
    "(?:"
    + "|".join(
        re.escape(u) + (r"(?!\w|/[^\W\d_])" if u[-1].isalnum() else r"(?!/[^\W\d_])")
        for u in _ALL_UNITS
    )
    + ")"
)
# Thousands are grouped by a comma or a space; "0,125" is a decimal. A plain space
# before a hyphenated unit separates a count from a quantity ("4 250-kg bombs"),
# and a designation's digits never start a group ("SA-5 250 km").
_THOUSANDS = (
    r"(?<![^\W\d_])(?<![^\W\d_]-)[1-9]\d{0,2}"
    r"(?:(?:[,\u00a0\u202f]\d{3})+(?!\d)(?:\.\d+)?"
    r"|(?: \d{3})+(?!\d)(?! \d{3}(?!\d))(?!(?:\.\d+)?-[^\W\d_])(?:\.\d+)?)"
)
# Atomic: "1,000" fits both forms, and trying each one along a chain of numbers
# would double the work per number.
_NUMBER = rf"(?>{_THOUSANDS}|\d+(?:[.,]\d+)?)"
_NUMBER_RE = re.compile(_NUMBER)
_RANGE_TAIL = rf"(?:\s*(?:-|–|—|to|\.\.+|/)\s*{_NUMBER}){{0,5}}+"
_LATEX = r"(?:\\(?:text|mathrm)\s*\{\s*)?"  # 300 \\text{ kW}
_ADJACENT_RE = re.compile(rf"{_RANGE_TAIL}\s*[\(\[\-–]?\s*{_LATEX}(?P<unit>{_UNIT})")
# Spelled-out numbers count only right before a unit: "six seconds".
_WORDS = [
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
]
_WORD_NUMBER_RE = re.compile(rf"(?<![^\W_])({'|'.join(_WORDS)})[\s\-]+(?P<unit>{_UNIT})")
_PREFIXED_RE = re.compile(r"(?<![^\W\d_])(mach|m=)\s*$")
# A unit that labels other numbers: "(km)", "Weight, kg", "кг:". A single
# letter is too often a word ("с") or part of one ("launcher(s)") to count
# unless it is bracketed on its own or followed by ":" or "=".
_LABEL_RE = re.compile(
    rf"(?<![^\W_])[\(\[]\s*(?P<a>{_UNIT})\s*[\)\]]"
    rf"|,\s*(?P<b>{_UNIT})(?=\s*(?:[\)\]:=|,]|\d|$))"
    rf"|(?<![\w/])(?P<c>{_UNIT})\s*[:=\)\]]"
    # a table cell holding only the unit: "Weight, 1 = kg." or "| kg |"
    rf"|[=|]\s*(?P<d>{_UNIT})(?=\s*(?:\||\.\s|\.?$))",
    re.MULTILINE,
)
# Digits that belong to a designation ("S-75", "V750") are not quantities.
_DESIGNATION_RE = re.compile(r"[^\W\d_]-?\Z")
# A number straight after a label: "Mass (kg): 12", but not "(km) of 3 variants".
_OWN_NUMBER_RE = re.compile(r"[ \t]*[:=|\-–—]?[ \t]*[-−]?\d")


def field_suffix(field_name: str) -> str:
    tail = (field_name or "").lower().rsplit("_", 1)
    return tail[1] if len(tail) == 2 and tail[1] in _UNITS else ""


def _parse(token: str) -> float:
    if re.fullmatch(_THOUSANDS, token):
        return float(re.sub(r"[, \u00a0\u202f]", "", token))
    return float(token.replace(",", "."))


def _is_label(match: re.Match[str], text: str) -> bool:
    """False where the match is really a number's own unit, or a stray letter."""
    if match.group("a") or match.group("d"):
        return True
    group = "b" if match.group("b") else "c"
    unit = match.group(group)
    closer = text[match.end(group) :].lstrip()[:1]
    if len(unit) == 1 and closer not in (":", "=", "|", "]", ",", ""):
        return False
    # "range 45 km)" is a quantity, not a heading.
    return not (match.group("c") and text[: match.start()].rstrip()[-1:].isdigit())


Number = tuple[float, str | None, frozenset[str]]


@lru_cache(maxsize=4096)
def _scan(text: str) -> tuple[tuple[Number, ...], frozenset[str], bool]:
    """-> (numbers, units used as headings, has the SI preamble).

    Each number comes with the unit written against it and the label units of
    its own line. A label with its number straight after it ("Mass (kg): 12")
    describes that line only, as does a table cell holding only a unit; any other
    label is a heading for the whole text.
    """
    folded = text.casefold()
    line_labels: dict[int, set[str]] = {}
    headings: set[str] = set()
    for m in _LABEL_RE.finditer(folded):
        if _is_label(m, folded):
            group = m.lastgroup or "a"  # exactly one of the four matched
            line = folded.count("\n", 0, m.start(group))
            line_labels.setdefault(line, set()).add(m.group(group))
            if group != "d" and not _OWN_NUMBER_RE.match(folded, m.end()):
                headings.add(m.group(group))
    numbers: list[Number] = []
    for m in _NUMBER_RE.finditer(folded):
        before = folded[max(0, m.start() - 8) : m.start()]
        prefix = _PREFIXED_RE.search(before)
        if prefix is None and _DESIGNATION_RE.search(before):
            continue
        value = _parse(m.group())
        if re.search(r"(?:^|[\s:=\(])[-−]\Z", before):
            value = -value
        adjacent = _ADJACENT_RE.match(folded, m.end())
        unit = adjacent.group("unit") if adjacent else None
        # "m=" also abbreviates mass: there the unit after the number decides.
        if prefix and (unit is None or prefix.group(1) == "mach"):
            unit = prefix.group(1)
        line = folded.count("\n", 0, m.start())
        numbers.append((value, unit, frozenset(line_labels.get(line, ()))))
    for m in _WORD_NUMBER_RE.finditer(folded):
        numbers.append((_WORDS.index(m.group(1)) + 1.0, m.group("unit"), frozenset()))
    return tuple(numbers), frozenset(headings), _SI_PREAMBLE in folded


def clear_cache() -> None:
    """Drop the scanned texts. Call when a document or request is done."""
    _scan.cache_clear()


def _close(found: float, value: float, factor: float) -> bool:
    difference = abs(found * factor - value)
    if factor == 1:
        return difference <= 1e-9 * max(1.0, abs(value))
    # A converted value is usually rounded: 5 miles is written as 8.0 km.
    rounding = 0.05 if isinstance(value, float) and abs(value) >= 1 else 0.0
    return difference <= max(0.005 * abs(value), rounding)


def supports(
    value: float,
    field_name: str,
    text: str,
    context: str | None = None,
) -> bool:
    """True iff *text* holds *value* as a whole number in the field's unit.

    ``context`` is the passage *text* was cut from: a unit label or table
    preamble given there covers the numbers in *text*.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    if not math.isfinite(value):
        return False
    context = context or text or ""
    numbers, _, _ = _scan(text or "")
    _, labels, si_base_units = _scan(context)
    suffix = field_suffix(field_name)
    if not suffix:
        return any(_close(found, value, 1) for found, _, _ in numbers)
    units = _UNITS[suffix]
    si_factor = [_SI_BASE[suffix]] if suffix in _SI_BASE and si_base_units else []
    # The schema has the model turn a pulse repetition frequency into an interval.
    from_frequency = field_name.lower().endswith("pri_usec")
    for found, unit, own_labels in numbers:
        if unit is not None:
            if unit in units and _close(found, value, units[unit]):
                return True
            hertz = found * _HERTZ.get(unit, 0) if from_frequency else 0
            if hertz and _close(1e6 / hertz, value, 1):
                return True
            continue
        # A label on the number's own line outranks those elsewhere.
        detached = [units[u] for u in (own_labels or labels) if u in units] + si_factor
        if any(_close(found, value, factor) for factor in detached):
            return True
    return False
