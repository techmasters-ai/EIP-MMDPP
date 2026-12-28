"""Does a text state an enum value in the prose the schema maps to it? (pure)

Shared by the docling-graph evidence gate (the Dockerfile copies this file into
that image) and the worker passage gate.
"""

from __future__ import annotations

import re

# The mapping radar_identity.scan_type gives the model; a test holds them equal.
SCAN_TYPE_PHRASES: dict[str, tuple[str, ...]] = {
    "CIRCULAR": ("mechanical rotation", "rotating antenna", "360-degree scan", "rotating dish"),
    "SECTOR": ("sector scan", "limited-arc"),
    "RASTER": ("raster scan", "tv-style scan"),
    "ELECTRONIC": (
        "electronically scanned",
        "phased-array",
        "phased array",
        "aesa",
        "pesa",
        "esa",
        "active electronically scanned array",
        "passive electronically scanned array",
    ),
    "DWELL_AND_SWITCH": ("dwell-and-switch", "step scan"),
    "HELICAL": ("helical scan", "spiral scan"),
}


def _pattern(phrases: tuple[str, ...]) -> re.Pattern[str]:
    """Any phrase as whole words, however hyphenated or spaced, plural allowed."""
    alternatives = "|".join(
        r"[\s\-]+".join(map(re.escape, re.split(r"[\s\-]+", phrase))) for phrase in phrases
    )
    return re.compile(rf"(?<![^\W_])(?:{alternatives})s?(?![^\W_])")


_SCAN_TYPE_PATTERNS = {value: _pattern(phrases) for value, phrases in SCAN_TYPE_PHRASES.items()}


# "no rotating antenna", "is not fitted with a ...". Only these words may stand
# between: "no IFF but a rotating antenna" denies something else.
_BETWEEN = (
    "a|an|the|any|longer|mechanically|use|uses|using|used|have|has|having"
    "|employ|employs|feature|features|fitted|equipped|with"
)
_NEGATION_RE = re.compile(
    r"(?<![^\W_])(?:no|not|without|never|non|нет|без|не)(?![^\W_])"
    rf"(?:[\s\-]+(?:{_BETWEEN})(?![^\W_])){{0,4}}[\s\-]*\Z"
)


def _affirmed(pattern: re.Pattern[str], text: str) -> bool:
    """True iff *pattern* matches somewhere that is not denied."""
    return any(not _NEGATION_RE.search(text, 0, m.start()) for m in pattern.finditer(text))


def scan_type_is_described(value: str, text: str) -> bool:
    """True iff *text* describes scan type *value* in mapped prose."""
    pattern = _SCAN_TYPE_PATTERNS.get(value.strip().upper())
    return pattern is not None and _affirmed(pattern, text.casefold())


def scan_type_is_stated(value: str, text: str) -> bool:
    """True iff *text* says the scan type is *value*.

    The bare word is not enough ("circular polarization"): it must sit next to
    "scan", or the text must use the prose mapped to the value.
    """
    words = [w for w in re.split(r"[\s_\-]+", value.casefold()) if w]
    if not words:
        return False
    name = r"[\s_\-]+".join(map(re.escape, words))
    if words[-1] == "scan":  # CONICAL_SCAN names the scan itself
        named = rf"(?<![^\W_]){name}(?![^\W_])"
    else:
        named = (
            rf"(?<![^\W_]){name}[\s\-]+scan(?:s|ning|ned)?(?![^\W_])"
            rf"|(?<![^\W_])scan(?:ning)?(?:[\s_\-]+(?:type|mode|pattern))?"
            rf"\s*[:=|,\-]?\s*{name}(?![^\W_])"
        )
    return _affirmed(re.compile(named), text.casefold()) or scan_type_is_described(value, text)
