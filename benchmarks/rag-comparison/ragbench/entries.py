# Copied unchanged but for its imports from agentic-mmdp, branch feat/parameter-questions, commit
# 8084c5de with the correction of 2026-12-26 (`_Scorer.of_part`),
# packages/evaluation/src/mmdp_eval/entries.py. Do not edit: the stored figures rest on it.
"""Scoring the parameters an answer states against the key (parameter questions design §5, §6).

A judge model splits an answer into stated entries and pairs each with a key entry. Its word is
never enough: `numbers_agree` reads both values, and `score` confirms every pairing and computes
the figures. Everything here takes plain values and does no I/O, as a local script scores another
system's answers with the same code.

A score must never flatter, nor call ordinary wording wrong. An entry is wrong only when it
contradicts the key: another number, or a value given for another parameter, variant or mode that
has its own (`_OUTCOMES`). It is found when its numbers and names agree by the code. Where the
names, the words beside the numbers or a text without any number (`C-Pol`) are worded otherwise,
that rests on the judge, and the entry is also listed `for_a_person`. Everything between is
`unsettled` until a person rules on it. In the key's own unit a value may be rounded, never changed;
a converted one may differ by half its last digit before trailing zeros, and by 1 % at most.
"""
from __future__ import annotations

import itertools
import math
import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from functools import lru_cache
from typing import Literal, NamedTuple, get_args

from ragbench.benchmark import BenchmarkItem, KeyEntry
from ragbench.values import normalize_text

Ruling = Literal["wrong", "not_a_parameter", "in_key"]
# The outcomes of the code a person may rule on; `to_check`: found, but listed `for_a_person`
Open = Literal["unsettled", "to_check", "wrong"]


@dataclass(frozen=True, kw_only=True)
class StatedEntry:
    """One value an answer states, as the judge read it. `own`: the text gives the value to the
    system asked about (`_Scorer.of_part` corrects it for a part of that system). `key`: the key
    entry of the same parameter, if any; `same`: the judge finds value, unit, variant and mode all
    equal to it."""

    segment: int
    verified: bool
    own: bool
    system: str | None
    parameter: str
    variant: str | None
    mode: str | None
    value: str | None
    unit: str | None
    key: str | None
    same: bool


@dataclass(frozen=True)
class Settled:
    """A person's ruling on a stated entry of one item, for its own variant and mode only, and
    only where the code's outcome is `outcome`: one on an unsettled value never clears the same
    value where another answer states it in a way the code finds wrong."""

    item: str
    parameter: str
    value: str
    unit: str | None
    ruling: Ruling
    variant: str | None = None
    mode: str | None = None
    outcome: Open = "unsettled"


@dataclass(frozen=True)
class Ruled:
    """A stated entry a ruling was given for, with the code's outcome. `applied` is false for an
    `in_key` ruling that fits no one key entry: the code's outcome stands."""

    entry: StatedEntry
    outcome: Open
    ruling: Ruling
    applied: bool


@dataclass(frozen=True)
class ForAPerson:
    """A stated entry the code did not confirm on every point, and which one."""

    entry: StatedEntry
    reason: str


@dataclass
class EntryScore:
    found: list[str]  # key entry ids, in the key's order
    missing: list[str]
    wrong: list[StatedEntry]
    unsettled: list[StatedEntry]  # for a person: while any is left, `wrong` is not final
    others: list[StatedEntry]  # values the answer gives to another system: neither right nor wrong
    for_a_person: list[ForAPerson]  # to check: found if verified, but not on the code's word alone
    share: float
    complete: bool
    ruled: list[Ruled] = field(default_factory=list)


# --- units -------------------------------------------------------------------------------------

class _Unit(NamedTuple):
    dim: str  # "" for a unit field that names what is counted (`missile rounds`); `?...` for a
    #           unit that cannot be read for sure (`mw`, `s/scan`)
    factor: float = 1.0


_PREFIXES = {"p": 1e-12, "n": 1e-9, "μ": 1e-6, "u": 1e-6, "m": 1e-3, "c": 1e-2, "": 1.0,
             "k": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}
_PREFIX_WORDS = {"pico": 1e-12, "nano": 1e-9, "micro": 1e-6, "milli": 1e-3, "centi": 1e-2,
                 "": 1.0, "kilo": 1e3, "mega": 1e6, "giga": 1e9, "tera": 1e12}
_NAUTICAL, _MILE, _FOOT, _POUND, _G = 1852.0, 1609.344, 0.3048, 0.45359237, 9.80665
_RAD = math.degrees(1)
_COUNTED = _Unit("")
_NM = _Unit("?nm")  # nautical miles or nanometres: `numbers_agree` decides by the key

_WORDED = {"W": ("Watt", "Watts", "watt", "watts"), "Hz": ("Hertz", "hertz"),
           "V": ("Volt", "Volts", "volt", "volts")}  # `kWatt`, `MHertz`

# Symbols, whose case matters (`MW`, `mW`): base symbol, the prefixes it takes, its unit
_SYMBOLS: dict[str, _Unit] = {
    prefix + spelling: _Unit(dim, factor * _PREFIXES[prefix])
    for base, prefixes, dim, factor in (
        ("Hz", ["", "k", "M", "G", "T"], "frequency", 1.0),
        ("W", ["p", "n", "μ", "u", "m", "", "k", "M", "G"], "power", 1.0),
        ("s", ["n", "μ", "u", "m", ""], "time", 1.0),
        ("m", ["μ", "u", "m", "c", "", "k"], "length", 1.0),
        ("V", ["m", "", "k", "M"], "voltage", 1.0),
        ("N", ["", "k"], "force", 1.0),
        ("rad", ["m", ""], "angle", _RAD))
    for prefix in prefixes
    for spelling in (base, *(_WORDED.get(base, ()) if prefix else ()))
} | {
    "Mw": _Unit("power", 1e6), "nm": _NM, "NM": _Unit("length", _NAUTICAL), "Nm": _Unit("torque"),
    "M": _Unit("mach"), "t": _Unit("mass", 1000.0), "h": _Unit("time", 3600.0),
    "m^2": _Unit("area"), "m2": _Unit("area"),
}

# Names and abbreviations, in any case
_NAMES: dict[str, _Unit] = {
    prefix + gap + name: _Unit(dim, factor * scale)
    for names, dim, factor in (
        (("hertz", "hertzes", "hz"), "frequency", 1.0), (("watt", "watts"), "power", 1.0),
        (("second", "seconds", "sec", "secs"), "time", 1.0),
        (("metre", "metres", "meter", "meters"), "length", 1.0),
        (("gram", "grams"), "mass", 1e-3), (("volt", "volts"), "voltage", 1.0),
        (("newton", "newtons"), "force", 1.0), (("radian", "radians"), "angle", _RAD))
    for name in names
    for prefix, scale in _PREFIX_WORDS.items()
    for gap in (("", " ", "-") if prefix else ("",))
}
for _spellings, _unit in (
        (("nsec", "nsecs"), _Unit("time", 1e-9)), (("msec", "msecs"), _Unit("time", 1e-3)),
        (("usec", "usecs", "μsec", "μsecs"), _Unit("time", 1e-6)), (("kms",), _Unit("length", 1e3)),
        (("min", "mins", "minute", "minutes"), _Unit("time", 60.0)),
        (("hr", "hrs", "hour", "hours"), _Unit("time", 3600.0)),
        (("nmi", "n mi", "n.mi.", "n.m.", "nautical mile", "nautical miles", "nmile",
          "nmiles", "n miles", "naut mi", "naut. miles"),
         _Unit("length", _NAUTICAL)),
        (("mi", "mile", "miles", "statute mile", "statute miles"), _Unit("length", _MILE)),
        (("ft", "foot", "feet"), _Unit("length", _FOOT)),
        (("in", "inch", "inches"), _Unit("length", 0.0254)),
        (("kg",), _Unit("mass")), (("lb", "lbs", "pound", "pounds"), _Unit("mass", _POUND)),
        (("tonne", "tonnes", "metric ton", "metric tons"), _Unit("mass", 1000.0)),
        (("kp", "kgf", "kilopond", "kiloponds"), _Unit("force", _G)),
        (("lbf",), _Unit("force", _POUND * _G)),
        (("°", "deg", "degs", "degree", "degrees"), _Unit("angle")),
        (("°c", "° c", "deg c", "degc", "degrees c", "degrees celsius"), _Unit("celsius")),
        (("°f", "° f", "deg f", "degf", "degrees f", "degrees fahrenheit"), _Unit("fahrenheit")),
        (("db", "decibel", "decibels"), _Unit("dB")), (("dbi",), _Unit("dBi")),
        (("dbm",), _Unit("dBm")), (("dbw",), _Unit("dBW")),
        (("%", "percent", "per cent"), _Unit("percent")), (("mach",), _Unit("mach")),
        (("pps", "pulses per second", "pulses/s", "pulses/sec", "cps", "cycles per second"),
         _Unit("frequency")),
        (("rpm", "r.p.m.", "r/min", "rev/min"), _Unit("angle/time", 6.0)),
        (("rev", "revs", "revolution", "revolutions", "rotation", "rotations"),
         _Unit("angle", 360.0)),
        (("mph",), _Unit("length/time", _MILE / 3600)),
        (("kph", "kmh"), _Unit("length/time", 1 / 3.6)),
        (("fps",), _Unit("length/time", _FOOT)),
        (("kts", "knot", "knots"), _Unit("length/time", _NAUTICAL / 3600))):
    _NAMES |= dict.fromkeys(_spellings, _unit)
# A symbol in another case (`KW`, `mhz`) stands for the one symbol it can be; `mw` could be two.
_folded: dict[str, set[str]] = {}
for _symbol in _SYMBOLS:
    _folded.setdefault(_symbol.casefold(), set()).add(_symbol)
for _fold, _symbols in _folded.items():
    _one = len({_SYMBOLS[s] for s in _symbols}) == 1
    _NAMES.setdefault(_fold, _SYMBOLS[min(_symbols)] if _one else _Unit("?" + _fold))

# A unit ends at its last letter: `m` is none in `m2`, `m^2`, `missiles` or `S-band`.
_UNIT_END = r"(?![^\W_]|\^|-[^\W\d_])"


def _any_of(spellings: Iterable[str]) -> str:
    return "|".join(re.escape(s) for s in sorted(spellings, key=len, reverse=True))


_SYMBOL_RE = re.compile(rf"(?:{_any_of(_SYMBOLS)}){_UNIT_END}")
_NAME_RE = re.compile(rf"(?:{_any_of(_NAMES)})(?:(?<=[°%])|{_UNIT_END})", re.IGNORECASE)
_PER_RE = re.compile(r"\.?(?:\s?/\s?|\s+per\s+)(?=[^\W\d_°])", re.IGNORECASE)
_COMPOUND_RE = re.compile(r"[^\s,;()]*")
_IN_RE = re.compile(r"\s*(?:$|[^\w\s])")


def _simple_unit(text: str, pos: int) -> tuple[_Unit, int] | None:
    symbol, name = _SYMBOL_RE.match(text, pos), _NAME_RE.match(text, pos)
    if name and not (symbol and symbol.end() == name.end()):  # `m` starts `metres`
        end, unit = name.end(), _NAMES.get(name.group().casefold())
    elif symbol:
        end, unit = symbol.end(), _SYMBOLS[symbol.group()]
    else:
        return None
    if unit is None:
        return None
    if text[pos:end].casefold() == "in" and not _IN_RE.match(text, end):
        return None  # the preposition: `5 in search mode`
    return unit, end


def _unit_at(text: str, pos: int) -> tuple[_Unit, int] | None:
    """The unit that starts at `pos`, with what it is per (`°/sec`, `metres / sec`)."""
    first = _simple_unit(text, pos)
    if first is None:
        return None
    unit, end = first
    while per := _PER_RE.match(text, end):
        below = _simple_unit(text, per.end())
        if below is not None:
            unit = _Unit(f"{unit.dim}/{below[0].dim}", unit.factor / below[0].factor)
            end = below[1]
        elif re.search(r"/\s", per.group()):
            break  # a list goes on: `9 GHz / X-band`
        else:  # `s/scan` is not a time
            end = _COMPOUND_RE.match(text, per.end()).end()
            return _Unit("?" + text[pos:end].casefold()), end
    return unit, end


# Words about a value that name no unit
_PLAIN_WORDS = frozenset("""a about above an and approx approximately around as at average below
    between by ca circa each far for from in less many max maximum mean min minimum more near no
    nominal not of on or over peak per roughly some than the to typical typically under up with
    within""".split())


def _field_unit(unit: str | None) -> _Unit | None:
    """The unit field: a known unit it starts with (`° of arc`), else what is counted."""
    text = _clean(unit or "").lstrip("([= ")
    known = _unit_at(text, 0)
    if known is not None:
        return known[0]
    return _COUNTED if re.search(r"[^\W_]", text) else None


# --- numbers -----------------------------------------------------------------------------------

class _Number(NamedTuple):
    value: float
    step: float  # one unit of its last written digit: how exactly it is given
    unit: _Unit | None = None
    times: bool = False  # `x` stands before it: `10 x 2`


_NUMBER_WORDS = {w: n for n, w in enumerate(
    "one two three four five six seven eight nine ten eleven twelve".split(), start=1)}
_SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻", "0123456789+-")
_DECIMAL = (r"(?:[1-9]\d{0,2}(?:,\d{3})+(?!\d)(?:\.\d+)?"  # 1,440
            r"|[1-9]\d{0,2}(?: \d{3})+(?![\d.,])"  # 32 000
            r"|0,\d+(?![\d,])|\d+,\d{1,2}(?![\d,])"  # a decimal comma: 0,72
            r"|\d+\.\d+|(?<!\.)\.\d+|\d+)")
_TIMES = r"[x×*·]"
_NUMBER_RE = re.compile(
    rf"(?:(?P<times>{_DECIMAL})\s*{_TIMES}\s*)?10\s*(?:\^|\*\*)\s*[({{]?\s*(?P<power>[+-]?\d{{1,2}}(?!\d))[)}}]?"
    rf"|(?P<plain>{_DECIMAL})(?:[eE](?P<exp>[+-]?\d{{1,2}})(?![^\W_]))?", re.IGNORECASE)
_PRODUCT_RE = re.compile(rf"(?:{_TIMES}|by\b)(?=\s*[-+±~]?\s*[\d.])", re.IGNORECASE)
# `9S36`, `2D`: digits with letters that are no unit name something
_NAME_WITH_DIGITS_RE = re.compile(r"\d+(?!x\s*\d|e[+-]?\d)[^\W\d_]\w*(?:[-.]\w+)*", re.IGNORECASE)
_WORD_RE = re.compile(r"[^\W\d_]+")
_IDENTIFIER_RE = re.compile(r"[^\W\d_]\w*(?:[-.]\w+)*")
_MACH_RE = re.compile(r"(?:(?i:mach)|M)\s*(?=\.?\d)")
_UNIT_GAP_RE = re.compile(r"\s*(?P<mark>[(\[=]\s*|-)?(?=[^\W\d_]|[°%])|\s*")  # `5 (km)`
_LABEL_RE = re.compile(r"[A-LN-Za-ln-rt-z]\b(?!/)")  # `1.5 (H) x 7.5 (V)`: no unit
_FRACTION_RE = re.compile(r"(?<![\d.,/])(?:(\d{1,9}) )?([1-3])/([234])(?![\d.,/])")


def _fraction(whole: str | None, part: float) -> str:
    return f"{int(whole or 0) + part:.4f}".rstrip("0")


def _clean(text: str) -> str:
    """`normalize_text` but with the case kept, and with what NFKC would garble rewritten first:
    `10⁻¹³` (to `10-13`), `7½` (to `71/2`), `º` (to `o`)."""
    text = re.sub("[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻]+", lambda m: "^" + m.group().translate(_SUPERSCRIPTS), text)
    text = re.sub(r"(\d{1,9})?\s?([¼-¾⅐-⅞])",
                  lambda m: " " + _fraction(m[1], unicodedata.numeric(m[2])), text)
    text = text.replace("º", "°").replace("˚", "°").replace("⁄", "/")
    text = unicodedata.normalize("NFKC", text)
    text = "".join(c if c.isalpha() else normalize_text(c) or " " for c in text)
    text = re.sub(r"\s+", " ", text).strip()
    text = re.sub(r"\+\s?/\s?-|\+-", "±", text)
    return _FRACTION_RE.sub(lambda m: _fraction(m[1], int(m[2]) / int(m[3]))
                            if m[2] < m[3] else m[0], text)


def _decimal(written: str) -> tuple[float, float]:
    """A written number and the step of its last digit."""
    if re.fullmatch(r"0,\d+|\d+,\d{1,2}", written):
        written = written.replace(",", ".")
    written = re.sub(r"[, ]", "", written)
    return float(written), 10.0 ** -len(written.partition(".")[2])


def _stem(word: str) -> str:
    return word.removesuffix("s") if len(word) > 3 else word


def _read(value: str, unit: str | None) -> tuple[list[_Number], tuple[str, ...]]:
    """The numbers of a value in order, each with its unit: the one written after it, else the
    unit field, else the next one written in the value (`828-1,440 Hz`); and the other words that
    say something, in order (`14 tubes of NMF-2 propellant`)."""
    text = _clean(value)
    out: list[_Number] = []
    words: list[str] = []
    pos, minus, plus_minus, times, mach = 0, False, False, False, False
    brackets: list[int] = []  # for each number, the bracket it stands in, if any
    inside, opened = 0, 0
    after = ""  # what the last token was, to tell a minus sign from a range's dash
    while pos < len(text):
        ch = text[pos]
        if ch.isspace():
            pos += 1
            continue
        if out and after in ("number", "unit") and (m := _PRODUCT_RE.match(text, pos)):
            times, after, pos = True, "", m.end()
            continue
        if ch == "-":
            # `azimuth -5` is a sign, `3 missiles - 4 missiles` a range
            minus = after not in ("number", "unit") and (
                text[pos + 1:pos + 2] != " " or (not out and not after))
            after, pos = "", pos + 1
            continue
        if ch == "±":
            plus_minus, after, pos = True, "", pos + 1
            continue
        if m := _MACH_RE.match(text, pos):
            mach, after, pos = True, "", m.end()
            continue
        read = _number_at(text, pos)
        if read is not None:
            (number, step), pos = read
            gap = _UNIT_GAP_RE.match(text, pos)
            found = _unit_at(text, gap.end())
            if found and (gap["mark"] or "")[:1] in ("(", "[") and _LABEL_RE.match(text, gap.end()):
                found = None
            if found is not None:
                own, pos = found
                after = "unit"
            else:
                own, after = _Unit("mach") if mach else None, "number"
            if plus_minus:
                out += [_Number(-number, step, own, times), _Number(number, step, own)]
            else:
                out.append(_Number(-number if minus else number, step, own, times))
            brackets += [inside] * (len(out) - len(brackets))
            minus = plus_minus = times = False
            continue
        if ch in "([":
            opened += 1
            inside = opened
        elif ch in ")]":
            inside = 0
        if ch in "~+≈":  # they stand before a number and change nothing
            pos += 1
            continue
        if m := _NAME_WITH_DIGITS_RE.match(text, pos) or _WORD_RE.match(text, pos):
            if m.group().casefold() not in _PLAIN_WORDS:
                m = _IDENTIFIER_RE.match(text, pos) or m
                words.append(_stem(m.group().casefold()))
            after, pos = "word", m.end()
        else:
            after, pos = "", pos + 1
        minus = plus_minus = times = False
    field_unit = _field_unit(unit)
    if field_unit == _COUNTED:
        named = (_stem(w) for w in re.findall(r"[^\W_]+", _clean(unit or "").casefold()))
        words += [w for w in named if w not in words and w not in _PLAIN_WORDS]
    following: _Unit | None = None
    for i in range(len(out) - 1, -1, -1):
        # `6-30 (0-10 rpm)`, unit seconds: the rpm holds for its whole bracket
        within = brackets[i] and i + 1 < len(out) and brackets[i] == brackets[i + 1]
        following = out[i].unit or (following if within else None) or field_unit or following
        out[i] = out[i]._replace(unit=following)
    if mach:  # `Mach 2.5-3.5`
        out = [n._replace(unit=n.unit or _Unit("mach")) for n in out]
    return out, tuple(words)


def _number_at(text: str, pos: int) -> tuple[tuple[float, float], int] | None:
    if m := _WORD_RE.match(text, pos):
        word = _NUMBER_WORDS.get(m.group().casefold())
        return None if word is None else ((float(word), 1.0), m.end())
    m = _NUMBER_RE.match(text, pos)
    if m is None:
        return None
    if m["power"] is not None:
        number, step = _decimal(m["times"]) if m["times"] else (1.0, 1.0)
        scale = 10.0 ** int(m["power"])
        return (number * scale, step * scale), m.end()
    glued = _NAME_WITH_DIGITS_RE.match(text, pos)
    if glued and m["exp"] is None and _unit_at(text, m.end()) is None:
        return None
    number, step = _decimal(m["plain"])
    scale = 10.0 ** int(m["exp"] or 0)
    return (number * scale, step * scale), m.end()


# --- agreement ---------------------------------------------------------------------------------

_TOLERANCE = 0.01  # the most a converted value is rounded by
_ROUNDED = 0.5 * (1 + 1e-9)  # of the last digit written


class _Match(IntEnum):
    """How far a stated value is a key entry's, the better the higher."""

    OTHER = 0
    UNSURE = 1  # the code cannot tell: a missing or unread unit, another designation
    REWORDED = 2  # both are texts without a number, in different words
    EQUAL = 3


def _readable(unit: _Unit | None) -> bool:
    return unit is not None and unit.dim != "" and not unit.dim.startswith("?")


def _nautical(numbers: list[_Number]) -> list[_Number]:
    return [n._replace(unit=_Unit("length", _NAUTICAL)) if n.unit == _NM else n for n in numbers]


def _converted(a: _Number, b: _Number) -> bool:
    """Whether both have a unit that can be read, of one dimension but another size."""
    return (_readable(a.unit) and _readable(b.unit) and a.unit.dim == b.unit.dim
            and not math.isclose(a.unit.factor, b.unit.factor))


def _rounded_to(n: _Number) -> float:
    """The place a converted number may be rounded to: `249,000 ft` to the thousands."""
    if n.step != 1 or not n.value or abs(n.value) >= 1e15:
        return n.step
    digits = str(abs(int(n.value)))
    return 10.0 ** (len(digits) - len(digits.rstrip("0")))


def _same_number(key: _Number, said: _Number) -> bool:
    if (key.unit is None) != (said.unit is None):  # no unit to compare: the printed number
        return not _readable(key.unit) and math.isclose(key.value, said.value)
    if key.unit is not None and key.unit.dim != said.unit.dim:
        return False
    # In the key's own unit a value is read, not converted: it may be rounded, never changed
    # (5 is not 4, 15.6 is not 15.5). A conversion is as exact as the coarser of the two numbers,
    # and the answer may have rounded it to its trailing zeros.
    a, b, step = key.value, said.value, said.step
    if _converted(key, said):
        a, b = a * key.unit.factor, b * said.unit.factor
        step = max(key.step * key.unit.factor, _rounded_to(said) * said.unit.factor)
    return abs(a - b) <= step * _ROUNDED and abs(a - b) <= abs(a) * _TOLERANCE


def _same_numbers(key: Sequence[_Number], said: Sequence[_Number],
                  same: Callable[[_Number, _Number], bool] = _same_number) -> bool:
    if len(key) != len(said):
        return False
    orders: Iterable[Sequence[_Number]] = [said]
    if 1 < len(key) <= 4 and all(n.times for n in (*key[1:], *said[1:])):
        orders = itertools.permutations(said)  # `10 x 2` is `2 x 10`
    return any(all(map(same, key, order)) for order in orders)


_SIZES: dict[str, set[float]] = {}
for _unit in (*_SYMBOLS.values(), *_NAMES.values()):
    _SIZES.setdefault(_unit.dim, set()).add(_unit.factor)


def _could_be_same(key: Sequence[_Number], said: Sequence[_Number]) -> bool:
    """Whether some unit would make the stated numbers the key's, where they have none or one
    that cannot be read. A number no unit can make right is just wrong."""
    if not any(_readable(k.unit) for k in key) or all(_readable(n.unit) for n in said):
        return False
    units = {k.unit for k in key if _readable(k.unit)}
    units |= {_Unit(u.dim, size) for u in units for size in _SIZES.get(u.dim, ())}
    return any(_same_numbers(key, [n if _readable(n.unit) else n._replace(unit=u) for n in said])
               for u in units)


def _same_notation(a: _Number, b: _Number) -> bool:
    """Whether `b` repeats `a` in another unit: `40 km (22 nmi)` is rounded to its last digit."""
    if not _converted(a, b):
        return False
    x, y = a.value * a.unit.factor, b.value * b.unit.factor
    rounding = max(a.step * a.unit.factor, b.step * b.unit.factor) / 2
    return math.isclose(x, y, rel_tol=_TOLERANCE) or (
        abs(x - y) <= rounding and math.isclose(x, y, rel_tol=5 * _TOLERANCE))


def _notations(numbers: list[_Number]) -> list[list[_Number]]:
    """The value's notations: `45 km (28 mi; 24 nmi)` gives one value three times. Numbers that
    do not repeat each other are one value of several numbers."""
    for count in (3, 2):
        size, rest = divmod(len(numbers), count)
        if size and not rest:
            parts = [numbers[i:i + size] for i in range(0, len(numbers), size)]
            if all(_same_numbers(parts[0], p, _same_notation) for p in parts[1:]):
                return parts
    return [numbers]


_LOWER = r"(?:(?:more|greater) than|over|above|exceeding|at least)\b"
_UPPER = r"(?:(?:less|fewer) than|up to|under|below|within|at most|as (?:far|many|much) as)\b"
_NOT = r"\b(?:not?|never) "


def _bound(value: str) -> str | None:
    """Which way a value is a limit, when it is one: `up to 40`, `over 40`, `not over 40`."""
    text = normalize_text(value)
    text = re.sub(_NOT + _LOWER, "<", re.sub(_NOT + _UPPER, ">", text))
    lower, upper = re.search(rf"[>≥]|\b{_LOWER}", text), re.search(rf"[<≤]|\b{_UPPER}", text)
    return None if bool(lower) == bool(upper) else ">" if lower else "<"


def _plain_text(value: str) -> str:
    """A text value to compare: `X-Band` is `X band` is `X`."""
    text = re.sub(r"[-_\s]+", " ", normalize_text(value)).strip(" .\"'")
    return re.sub(r" ?\bbands?\b", "", text).strip() or text


def _same_text(key: tuple[str, str | None], said: tuple[str, str | None]) -> bool:
    (key_value, key_unit), (value, unit) = key, said
    if _plain_text(f"{key_value} {key_unit or ''}") == _plain_text(f"{value} {unit or ''}"):
        return True
    return not (key_unit and unit) and _plain_text(key_value) == _plain_text(value)


_NOT_GIVEN = re.compile(r"[-\s]*|n/?a|not (?:given|stated|specified|available|provided|listed)")


def _is_blank(value: str | None) -> bool:
    return value is None or _NOT_GIVEN.fullmatch(normalize_text(value).strip(" .()")) is not None


def _designations(words: Iterable[str]) -> set[str]:
    """The words that name one thing by letters and digits: `AK-20F`, `S2.720`."""
    return {re.sub(r"[-.]", "", w) for w in words
            if re.search(r"\d", w) and re.search(r"[^\W\d_]", w)}


_Value = tuple[str, str | None]  # a value and its unit field


@lru_cache(maxsize=16384)
def _compare(key: _Value, said: _Value, nautical: bool) -> tuple[_Match, bool]:
    """How far two values match, and whether the words beside their numbers do."""
    (ours, our_words), (theirs, their_words) = _read(*key), _read(*said)
    if not ours and not theirs:
        return (_Match.EQUAL if _same_text(key, said) else _Match.OTHER), True
    if not ours or not theirs or {_bound(key[0]), _bound(said[0])} == {"<", ">"}:
        return _Match.OTHER, False
    ours = _nautical(ours)
    if nautical:
        theirs = _nautical(theirs)
    match = _Match.OTHER
    for a, b in itertools.product(_notations(ours), _notations(theirs)):
        if _same_numbers(a, b):
            match = _Match.EQUAL
        elif _could_be_same(a, b):
            match = max(match, _Match.UNSURE)
    if match and not _designations(their_words) <= _designations(our_words):
        match = _Match.UNSURE
    return match, our_words == their_words


def _equal(a: _Value, b: _Value, nautical: bool = False) -> bool:
    """Whether two values are one, neither being the rounded one, words and all."""
    return (_compare(a, b, nautical) == (_Match.EQUAL, True)
            and _compare(b, a, nautical) == (_Match.EQUAL, True))


def _is_text(entry: KeyEntry) -> bool:
    """Whether a key value holds no number, so its wording is all there is to compare."""
    return not _read(entry.value, entry.unit)[0]


def _match(key: KeyEntry, stated: StatedEntry) -> tuple[_Match, bool]:
    """How far the stated value is the key entry's, in the page's notation or its second one
    (`also`), and whether the words beside the numbers are the same."""
    if stated.value is None or _is_blank(stated.value):
        return _Match.OTHER, False
    said = (stated.value, stated.unit)
    given: list[_Value] = [(key.value, key.unit), *([(key.also, None)] if key.also else [])]
    read = [_read(*g) for g in given]
    # `nm` could be nanometres: it is a nautical mile only where the key gives those
    nautical = any(n.unit in (_NM, _Unit("length", _NAUTICAL)) for numbers, _ in read
                   for n in numbers)
    if key.also:  # an answer may quote both: `6-30 seconds (0-10 rpm)`
        ours = f"{key.value} {key.unit or ''}"
        given += [(f"{ours}, {key.also}", None), (f"{key.also}, {ours}", None)]
    best = max(_compare(g, said, nautical) for g in given)
    if best[0] is _Match.OTHER and not read[0][0]:
        numbers, words = _read(*said)
        known = _designations(w for _, ours in read for w in ours)
        other = numbers or not _designations(words) <= known
        return (_Match.UNSURE if other else _Match.REWORDED), False
    return best


def numbers_agree(key: KeyEntry, stated: StatedEntry) -> bool:
    """Whether the stated value is the key entry's by the code's own reading: the same numbers in
    order, after unit conversion; the printed numbers where the page names no unit; the same words
    where the value is a text. Words beside the numbers do not count here, but for another
    designation (`NMF-2`, `NDSI-2`); `score` lists an entry whose words differ for a person. A
    value without a readable unit does not agree with one the page gives in a unit."""
    return _match(key, stated)[0] is _Match.EQUAL


# --- scoring -----------------------------------------------------------------------------------

# Words of a variant or mode that tell nothing apart
_NAME_FILLER = frozenset("""the of in during for when with against at from by
    variant variants version versions model
    models mode modes operation radar radars component""".split())
_LETTERS = r"(?:[a-z]{1,2}|vhf|uhf|mmw)"
# `Ku-band`, `E/F band`, `E and F band`; in `C/E and G band` the C and E are variants
_BAND_RE = re.compile(rf"\b(?:(?<!/){_LETTERS}\s*(?:&|\band\b)\s*{_LETTERS}[\s-]*bands?"
                      rf"|{_LETTERS}(?:\s*/\s*{_LETTERS})*[\s-]*bands?)\b")
_OR_RE = re.compile(r"\s*(?:;|/|&|\band\b|,(?!\d))\s*")  # what stands between two names
_OUTSIDE = r"(?![^()]*\))"

_Alias = frozenset[str]
_Names = tuple[frozenset[_Alias], ...]  # alternatives, each with its other names in brackets


def _name_words(text: str) -> set[str]:
    words = set()
    for word in re.findall(r"[^\W_]+(?:[-.][^\W_]+)*", text):
        if re.fullmatch(r"\d+(?:\.\d+)?", word):
            words.add(str(float(word)))  # `1 m2` is `1.0 m2`, never `0.1 m2`
        elif re.search(r"\d", word) or word.startswith("band-"):
            words.add(word)
        else:
            words |= {w.removesuffix("ing") if len(w) > 5 else w for w in re.split(r"[-.]", word)}
    return words


@lru_cache(maxsize=4096)
def _names(text: str | None, system: str | None) -> _Names:
    """What a variant or mode names: `Fan Song C/E; G band` is C, E or the G band. An alternative
    is matched whole, and a band is one name, never the letters of variants. With `system`, its own
    words are left out, so a name that says no more than the system is the empty one."""
    skip = set()
    if system:
        system = normalize_text(system)
        # a system of several (`1RS2, 1RS2-1 and 1L36`) is told apart by its designations
        several = _OR_RE.search(system) is not None
        skip = {w for w in _name_words(system) if not (several and re.search(r"\d", w))}
    text = normalize_text(text or "").replace("m^2", "m2")
    text = re.sub(r"[\"“”]([^\"“”]*)[\"“”]", r"(\1)", text)
    if not system:
        text = re.sub(r"\ban? (?=\d|[^\W\d_]{3})", "", text)  # an article, not the variant A
    bands = _BAND_RE.findall(text)
    out = [frozenset({frozenset({"band-" + ".".join(re.findall(
        r"\b(?!and\b|bands?\b)[a-z]+", band))})}) for band in bands]
    text = _BAND_RE.sub(" ", text)
    for part in re.split(_OR_RE.pattern + _OUTSIDE, text):
        aliases = set()
        for name in (re.sub(r"\([^()]*\)", " ", part),
                     *(n for inner in re.findall(r"\(([^()]*)\)", part)
                       for n in _OR_RE.split(inner))):
            words = _name_words(name) - _NAME_FILLER
            if words:
                aliases.add(frozenset(words - skip))
        if aliases:
            out.append(frozenset(aliases))
    return tuple(out)


def _qualified(text: str | None, system: str | None) -> set[_Alias]:
    """The names a comma joins to another, as a head and what qualifies it."""
    out: set[_Alias] = set()
    for part in re.split(r"(?:;|/|&|\band\b)" + _OUTSIDE, normalize_text(text or "")):
        if "," in re.sub(r"\([^()]*\)", "", part):
            out |= {alias for name in _names(part, system) for alias in name}
    return out


class _Relation(IntEnum):
    """How a stated parameter, variant or mode stands to a key entry's, the closer the higher."""

    RIVAL = 0  # it is another entry's, which has another value
    UNCLEAR = 1  # it may be another's: partly a rival's, or with an opposing word or number
    OTHER_WORDS = 2
    PART = 3  # some of the same words or names, or all with a rival's added
    FULLER = 4  # all the variants or modes the key names, and more
    SAME = 5


_REASONS = {_Relation.OTHER_WORDS: "in other words", _Relation.PART: "partly the same words",
            _Relation.FULLER: "with more words"}


class _Outcome(IntEnum):
    WRONG = 0
    UNSETTLED = 1
    FOUND = 2


# The outcome where the numbers agree: the farthest relation of parameter, variant and mode, by
# whether the judge finds the entries the same. Whatever is not SAME is listed for a person.
_OUTCOMES = {
    _Relation.SAME: {True: _Outcome.FOUND, False: _Outcome.FOUND},
    _Relation.FULLER: {True: _Outcome.FOUND, False: _Outcome.FOUND},
    _Relation.PART: {True: _Outcome.FOUND, False: _Outcome.UNSETTLED},
    _Relation.OTHER_WORDS: {True: _Outcome.FOUND, False: _Outcome.UNSETTLED},
    _Relation.UNCLEAR: {True: _Outcome.UNSETTLED, False: _Outcome.UNSETTLED},
    _Relation.RIVAL: {True: _Outcome.WRONG, False: _Outcome.WRONG},
}

_GENERAL: _Alias = frozenset()  # a name that says no more than the system


def _is_general(names: _Names) -> bool:
    return all(name == {_GENERAL} for name in names)


def _shares(said: _Names, ours: _Names, whole: bool = False) -> set[_Alias]:
    """The stated names that are among a key entry's, `whole` or as a part of one."""
    known = {alias for name in ours for alias in name if alias}
    return {x for name in said for x in name if x and any(
        x == y or (not whole and (x < y or y < x)) for y in known)}


def _marks(names: _Names) -> tuple[set[str], set[str]]:
    """The numbers and the designations in names: `1 m2 RCS`, `V-750V`. Of two names that have
    them, those with none in common are not one thing in other words."""
    words = {w for name in names for alias in name for w in alias if re.search(r"\d", w)}
    numbers = {w for w in words if re.fullmatch(r"[\d.]+", w)}
    return numbers, words - numbers


def _clash(a: _Names, b: _Names) -> bool:
    return any(x and y and not x & y for x, y in zip(_marks(a), _marks(b), strict=True))


def _naming(said: _Names, ours: _Names) -> _Relation:
    """How a stated variant or mode stands to a key entry's, whatever other entries are named."""
    if _is_general(said):
        return (_Relation.SAME if not ours or any(_GENERAL in n for n in ours)
                else _Relation.PART)
    if _is_general(ours):
        return _Relation.OTHER_WORDS
    known = {alias for name in ours for alias in name}
    given = {alias for name in said for alias in name if alias or name == {_GENERAL}}
    covered = all(name & given for name in ours)
    if covered:
        return _Relation.SAME if given <= known else _Relation.FULLER
    if _shares(said, ours):
        return _Relation.PART
    return _Relation.UNCLEAR if _clash(said, ours) else _Relation.OTHER_WORDS


# One thing in several words, and words that set two parameters apart
_SYNONYMS = {
    r"pulse repetition frequency": "prf", r"pulse width": "pulse duration",
    r"(?:beam|main ?lobe) ?width": "beamwidth", r"mass": "weight",
    r"receiver sensitivity": "sensitivity", r"min\b\.?": "minimum", r"max\b\.?": "maximum",
    r"(?:avg|mean)\b\.?": "average", r"1st": "first", r"2nd": "second",
    r"mainlobe": "main lobe", r"sidelobe": "side lobe", r"boosters?(?: stage)?": "first stage"}
_OPPOSITES = [frozenset(pair.split()) for pair in (
    "minimum maximum", "first second", "peak average", "azimuth elevation", "transmit receive",
    "approaching receding", "main side", "uplink downlink")]
# A name with one of these is of another thing than a name without it
_PARTS = frozenset("""warhead stage sustainer accuracy resolution error ratio approaching
    receding if""".split())
_COUNTING = frozenset({"number"})  # shared by `number of targets` and `number of antennas`


# `(g0)`, `(gs)`: a symbol, but for the abbreviations that say something
_SYMBOL_TAIL = re.compile(r" \((?!(?:min|max|avg|1st|2nd|az|el|tx|rx|if)\))[^\W_]{1,3}\)$")


def _spelled(parameter: str) -> str:
    text = re.sub(r"[-_/\s]+", " ", normalize_text(parameter)).strip()
    return _SYMBOL_TAIL.sub("", text)


@lru_cache(maxsize=4096)
def _parameter(text: str) -> frozenset[str]:
    text = _spelled(text)
    for spelling, word in _SYNONYMS.items():
        text = re.sub(rf"\b{spelling}(?!\w)", word, text)
    words = frozenset(_stem(w) for w in re.findall(r"[^\W_]+", text)
                      if w not in ("the", "of", "in", "a", "an", "and"))
    return words or frozenset({text})


def _same_parameter(a: str, b: str) -> bool:
    return _parameter(a) == _parameter(b)


def _opposed(a: frozenset[str], b: frozenset[str]) -> bool:
    """Whether a word sets two names apart: minimum and maximum, a stage's weight and the weight."""
    return a & _PARTS != b & _PARTS or any(
        a & pair and b & pair and not a & b & pair for pair in _OPPOSITES)


def _within(a: frozenset[str], b: frozenset[str]) -> bool:
    """Whether one parameter name is the other with words left out."""
    return (a <= b or b <= a) and bool((a & b) - _COUNTING) and not _opposed(a, b)


_Dim = Literal["variant", "mode"]
_DIMS: tuple[_Dim, ...] = ("variant", "mode")


class _Scorer:
    """The pairing check for one item."""

    def __init__(self, item: BenchmarkItem) -> None:
        self.item = item
        self.names = {(e.id, dim): self.read_names(e, dim) for e in item.entries for dim in _DIMS}
        self.parameters = {e.id: _parameter(e.parameter) for e in item.entries}

    def read_names(self, entry: KeyEntry | StatedEntry | Settled, dim: _Dim) -> _Names:
        # the system's own words say nothing in a variant, but may be all a mode says
        return _names(getattr(entry, dim), self.item.system if dim == "variant" else None)

    def _parameter_relation(self, s: StatedEntry, e: KeyEntry) -> _Relation:
        said, ours = _parameter(s.parameter), self.parameters[e.id]
        if said == ours:
            return _Relation.SAME
        known = said in self.parameters.values()
        if known and (said ^ ours) & _COUNTING and (said & ours):
            return _Relation.UNCLEAR  # `peak power`, `number of peak power channels`
        if _opposed(said, ours):
            return _Relation.RIVAL if known else _Relation.UNCLEAR
        if _within(said, ours):
            return _Relation.PART
        if known:
            return _Relation.UNCLEAR if (said & ours) - _COUNTING else _Relation.RIVAL
        return _Relation.OTHER_WORDS

    def _name_relation(self, s: StatedEntry, e: KeyEntry, dim: _Dim) -> _Relation:
        """How the stated variant or mode stands to the entry's, beside its rivals: the entries
        of the parameter with another value."""
        said, ours = self.read_names(s, dim), self.names[e.id, dim]
        relation = _naming(said, ours)
        if relation is _Relation.SAME or _is_general(said):
            return relation
        mine = _shares(said, ours)
        clash = _clash(said, ours)
        # `1S11, later variants` is not `1S11, early variants`: a shared head tells nothing
        system = self.item.system if dim == "variant" else None
        heads = _qualified(getattr(s, dim), system) & _qualified(getattr(e, dim), system)
        for o in self.item.entries:
            a, b = self.parameters[o.id], self.parameters[e.id]
            if o.id == e.id or not (a == b or _within(a, b)) or _equal(
                    (o.value, o.unit), (e.value, e.unit), nautical=True):
                continue
            theirs = _shares(said, self.names[o.id, dim], whole=True)
            if clash and not _clash(said, self.names[o.id, dim]):  # `target with RCS of 1 m2`
                theirs |= _shares(said, self.names[o.id, dim])
            if not theirs - mine:
                continue
            if _naming(said, ours) is _Relation.FULLER:  # all of the entry's name, and a rival's
                relation = _Relation.PART
            elif mine - theirs - heads or not self._goes_with(
                    s, o, "mode" if dim == "variant" else "variant"):
                relation = _Relation.UNCLEAR
            elif _shares(said, ours, whole=True) - heads:  # `SNR-75M / Fan Song E` for `C/E`
                relation = _Relation.UNCLEAR
            else:
                return _Relation.RIVAL
        return relation

    def _goes_with(self, s: StatedEntry, rival: KeyEntry, dim: _Dim) -> bool:
        """Whether the rest of what is stated leaves the rival in question."""
        said, theirs = self.read_names(s, dim), self.names[rival.id, dim]
        return _is_general(said) or bool(_shares(said, theirs))

    def _twins(self, a: KeyEntry, b: KeyEntry) -> bool:
        """Whether two key entries are of one parameter, variant and mode."""
        return self.parameters[a.id] == self.parameters[b.id] and all(_Relation.SAME in (
            _naming(self.names[a.id, dim], self.names[b.id, dim]),
            _naming(self.names[b.id, dim], self.names[a.id, dim])) for dim in _DIMS)

    def doubles(self, entry: KeyEntry) -> set[str]:
        """The entry and every other that holds the same value: it is stated once."""
        return {e.id for e in self.item.entries if e.id == entry.id or (
            self._twins(entry, e)
            and _equal((entry.value, entry.unit), (e.value, e.unit), nautical=True))}

    def _grade(self, s: StatedEntry, e: KeyEntry, paired: KeyEntry) -> tuple[_Outcome, list[str]]:
        """What a stated entry is as the key entry `e`, and what a person should look at."""
        match, same_words = _match(e, s)
        relations = {"parameter": self._parameter_relation(s, e),
                     **{dim: self._name_relation(s, e, dim) for dim in _DIMS}}
        # the judge's word is about the paired entry, or one with its names and another value
        vouched = s.same and (e.id == paired.id or self._twins(e, paired))
        if match is _Match.OTHER:
            return _Outcome.WRONG, []
        if match is _Match.REWORDED:
            if e.id != paired.id and relations["parameter"] is not _Relation.SAME:
                return _Outcome.WRONG, []
            if e.id != paired.id and self._parameter_relation(s, paired) is not _Relation.RIVAL:
                return _Outcome.WRONG, []  # another text: only the paired one can be meant
            # a shifted row gives one parameter the text of another: no rewording of this one
            shifted = any(_match(o, s)[0] is _Match.EQUAL for o in self.item.entries)
            if not vouched or shifted or min(relations.values()) < _Relation.OTHER_WORDS:
                return _Outcome.UNSETTLED, []
        outcome = _OUTCOMES[min(relations.values())][vouched]
        if match is _Match.UNSURE:
            outcome = min(outcome, _Outcome.UNSETTLED)
        if outcome is not _Outcome.FOUND:
            return outcome, []
        reasons = [f"{name}: {_REASONS[relation]}" for name, relation in relations.items()
                   if relation in _REASONS]
        if relations["parameter"] is _Relation.SAME and _spelled(s.parameter) != _spelled(
                e.parameter):
            reasons.append("parameter: in other words")
        if match is _Match.REWORDED:
            reasons.append("value: in other words")
        elif not same_words:
            reasons.append("value: other words beside the numbers")
        if not vouched:
            if any(reason.startswith("value") for reason in reasons):
                return _Outcome.UNSETTLED, []  # neither the judge nor the code says yes
            reasons.append("the judge found it different" if e.id == paired.id
                           else "the judge paired it with another entry")
        return outcome, reasons

    def check(self, s: StatedEntry, paired: KeyEntry) -> tuple[_Outcome, KeyEntry | None, str]:
        """Where a paired entry ends: the best it is as the paired entry or any other of the
        parameter it was paired with or names; with the key entry found and what to look at."""
        said = _parameter(s.parameter)
        grades = [(e, *self._grade(s, e, paired)) for e in self.item.entries
                  if self.parameters[e.id] in (said, self.parameters[paired.id])
                  or _within(said, self.parameters[e.id])]
        found = [(e, reasons) for e, outcome, reasons in grades if outcome is _Outcome.FOUND]
        if found:
            # the entry whose own names the answer gives, before one that is only not excluded
            entry, reasons = min(found, key=lambda f: (
                any(":" in reason for reason in f[1]), f[0].id != paired.id))
            return _Outcome.FOUND, entry, "; ".join(reasons)
        best = max(outcome for _, outcome, _ in grades)
        if best is _Outcome.WRONG and self._joins_several(s, paired):
            best = _Outcome.UNSETTLED
        return best, None, ""

    def _joins_several(self, s: StatedEntry, paired: KeyEntry) -> bool:
        """Whether one stated value is those of several entries with the paired one's names, as
        documents that disagree give them: `5.01-5.09 GHz / 4.91-4.99 GHz`."""
        if self._parameter_relation(s, paired) is _Relation.RIVAL or any(
                self._name_relation(s, paired, dim) is _Relation.RIVAL for dim in _DIMS):
            return False
        group = [e for e in self.item.entries if self._twins(e, paired) and not _is_text(e)][:5]
        said = (s.value or "", s.unit)
        return any(_compare((" / ".join(f"{e.value} {e.unit or ''}" for e in some), None), said,
                            True)[0] is _Match.EQUAL
                   for count in range(2, len(group) + 1)
                   for some in itertools.permutations(group, count))

    def of_part(self, s: StatedEntry, paired: KeyEntry | None) -> bool:
        """Whether a value given to another system belongs to the question all the same: the judge
        finds it the `paired` entry's, and the system it names holds a designation of that
        entry's own variant. A question about the 1S31 whose item names the 1S91, of which it is
        a part, has a key of 1S31 values, and an answer that says 1S31 means the asked radar."""
        return paired is not None and s.same and bool(
            _designations(_name_words(normalize_text(s.system or "")))
            & _designations(_name_words(normalize_text(paired.variant or ""))))

    def in_key(self, s: StatedEntry) -> KeyEntry | None:
        """The entry a person says the key holds, when the judge paired it with none and only one
        value can be meant."""
        fitting = [e for e in self.item.entries if _match(e, s)[0] is _Match.EQUAL and all(
            self._name_relation(s, e, dim) > _Relation.UNCLEAR for dim in _DIMS)]
        fitting = [e for e in fitting if _same_parameter(e.parameter, s.parameter)] or fitting
        if fitting and {e.id for e in fitting} <= self.doubles(fitting[0]):
            return fitting[0]
        return None


@dataclass
class _Seen:
    """Stated entries, each kept once however often the answer repeats it."""

    scorer: _Scorer
    by_system: bool = False
    entries: list[StatedEntry] = field(default_factory=list)

    def add(self, entry: StatedEntry) -> bool:
        new = not any(self._repeats(entry, seen) for seen in self.entries)
        if new:
            self.entries.append(entry)
        return new

    def _repeats(self, a: StatedEntry, b: StatedEntry) -> bool:
        if not ((a.key is not None and a.key == b.key)
                or _same_parameter(a.parameter, b.parameter)):
            return False
        if any(self.scorer.read_names(a, dim) != self.scorer.read_names(b, dim) for dim in _DIMS):
            return False
        if self.by_system and normalize_text(a.system or "") != normalize_text(b.system or ""):
            return False
        return _equal((a.value or "", a.unit), (b.value or "", b.unit))


def _covers(scorer: _Scorer, ruled: Settled, entry: StatedEntry | Settled) -> bool:
    return (_same_parameter(ruled.parameter, entry.parameter)
            and _equal((ruled.value, ruled.unit), (entry.value or "", entry.unit))
            and all(scorer.read_names(ruled, dim) == scorer.read_names(entry, dim)
                    for dim in _DIMS))


def _rulings(scorer: _Scorer, settled: Iterable[Settled]) -> list[Settled]:
    """The item's rulings: one covers its value in every notation, for its outcome."""
    item = scorer.item
    out: list[Settled] = []
    for s in settled:
        if s.ruling not in get_args(Ruling):
            raise ValueError(f"unknown ruling: {s.ruling!r}")
        if s.outcome not in get_args(Open):
            raise ValueError(f"unknown outcome: {s.outcome!r}")
        if s.item != item.id:
            continue
        if any(o.outcome == s.outcome and o.ruling != s.ruling and _covers(scorer, o, s)
               for o in out):
            raise ValueError(f"item {item.id!r} has two different rulings on one entry")
        out.append(s)
    return out


def score(item: BenchmarkItem, stated: Iterable[StatedEntry],
          settled: Iterable[Settled]) -> EntryScore:
    """How much of the item's key an answer states, and what it states wrongly. Only a verified
    entry is found; a wrong one counts wherever the answer shows it. A value the answer gives to
    another system counts neither way, unless that system is the part of the asked one its key
    entry is about (`_Scorer.of_part`): it is then checked like any other."""
    if not item.entries:
        raise ValueError(f"item {item.id!r} has no entries to score")
    key = {e.id: e for e in item.entries}
    scorer = _Scorer(item)
    rulings = _rulings(scorer, settled)
    found: set[str] = set()
    wrong, unsettled, listed = _Seen(scorer), _Seen(scorer), _Seen(scorer)
    others = _Seen(scorer, by_system=True)
    seen_ruled = {name: _Seen(scorer) for name in get_args(Open)}
    ruled: list[Ruled] = []
    for_a_person: list[ForAPerson] = []
    for s in stated:
        if _is_blank(s.value):
            continue
        paired = key.get(s.key) if s.key is not None else None
        if not s.own and not scorer.of_part(s, paired):
            others.add(s)
            continue
        if s.key is None and item.answer == "values" and not any(
                _same_parameter(s.parameter, e.parameter) for e in item.entries):
            continue  # only what was asked for counts
        outcome, right, reason = (scorer.check(s, paired) if paired is not None
                                  else (_Outcome.UNSETTLED, None, ""))
        if outcome is not _Outcome.FOUND or reason:  # a person rules on all but the code's yes
            code: Open = ("wrong" if outcome is _Outcome.WRONG
                          else "to_check" if outcome is _Outcome.FOUND else "unsettled")
            ruling = next((r.ruling for r in rulings
                           if r.outcome == code and _covers(scorer, r, s)), None)
            if ruling == "wrong":
                outcome = _Outcome.WRONG
            elif ruling == "in_key" and code == "to_check":
                reason = ""  # confirmed
            elif ruling == "in_key":
                # the entry it was paired with, unless its value is another
                right = (paired if paired is not None and _match(paired, s)[0]
                         else scorer.in_key(s))
                outcome = _Outcome.FOUND if right else outcome
            if ruling is not None and seen_ruled[code].add(s):
                ruled.append(Ruled(s, code, ruling, ruling != "in_key" or right is not None))
            if ruling == "not_a_parameter":
                continue
        if outcome is _Outcome.WRONG:
            wrong.add(s)
        elif outcome is _Outcome.UNSETTLED:
            unsettled.add(s)
        elif right is not None:
            if reason and listed.add(s):
                for_a_person.append(ForAPerson(s, reason))
            if s.verified:
                found |= scorer.doubles(right)
    missing = [i for i in key if i not in found]
    return EntryScore(found=[i for i in key if i in found], missing=missing, wrong=wrong.entries,
                      unsettled=unsettled.entries, others=others.entries,
                      for_a_person=for_a_person, share=len(found) / len(key),
                      complete=not (missing or wrong.entries or unsettled.entries), ruled=ruled)
