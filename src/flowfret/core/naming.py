"""File-name rules: which category a file belongs to, and how lists are sorted."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .settings import AutoLoadSettings

CONSTRUCTS, SPURIOUS, DIMERS = "Constructs", "Spurious_FRET", "Dimers"
DONOR, ACCEPTOR, BACKGROUND = "Donor", "Acceptor", "Background"
RED_ONLY = "Red_only"  # control of an extra red fluorophore
CATEGORIES = (CONSTRUCTS, SPURIOUS, DIMERS, DONOR, ACCEPTOR, BACKGROUND, RED_ONLY)

SORT_MODES = {
    "name": "By name",
    "construct": "By construct, then prefix, then replicate",
    "paired": "By construct, pairing replicates across prefixes",
    "prefix": "By prefix, then construct",
    "none": "Keep load order",
}


def classify(name: str, rules: AutoLoadSettings) -> tuple[str | None, str]:
    """Category for a file name, plus a remark when the rules leave a doubt."""
    low = name.lower()
    if rules.dimer_prefix and low.startswith(rules.dimer_prefix.lower()):
        return DIMERS, ""
    if not (rules.calib_prefix and low.startswith(rules.calib_prefix.lower())):
        return CONSTRUCTS, ""
    hits = [
        cat
        for cat, toks in (
            (BACKGROUND, rules.background),
            (SPURIOUS, rules.spurious),
            (DONOR, rules.donor),
            (ACCEPTOR, rules.acceptor),
            (RED_ONLY, rules.red),
        )
        if any(t and t.lower() in low for t in toks)
    ]
    if not hits:
        return None, "calibration file of unknown type"
    return hits[0], f"also matches {', '.join(hits[1:])}" if len(hits) > 1 else ""


def split_name(name: str) -> tuple[str, str, int]:
    """'0 Min_VGEMM+PKCa-2' -> ('0 Min', 'VGEMM+PKCa', 2)."""
    prefix, sep, rest = name.partition("_")
    if not sep:
        prefix, rest = "", name
    m = re.fullmatch(r"(.+)[-_](\d+)", rest)
    return (prefix, m[1], int(m[2])) if m else (prefix, rest, 0)


def natural_key(s: str) -> tuple:
    """Sort key that compares numbers as numbers and ignores case."""
    parts = re.split(r"(\d+\.\d+|\d+)", s.lower())
    return tuple((0, float(p), "") if i % 2 else (1, 0.0, p) for i, p in enumerate(parts) if p)


def sort_order(names: Sequence[str], mode: str) -> list[int]:
    if mode == "none":
        return list(range(len(names)))

    def key(i: int):
        prefix, construct, rep = split_name(names[i])
        p, c = natural_key(prefix), natural_key(construct)
        return {"construct": (c, p, rep), "paired": (c, rep, p), "prefix": (p, c, rep)}.get(
            mode, (natural_key(names[i]),)
        )

    return sorted(range(len(names)), key=key)
