"""What each file is: construct, treatment, time, replicate. First guessed from its name."""

from __future__ import annotations

import re
from collections.abc import Sequence

from .naming import natural_key

FIELDS = ("Construct", "Treatment", "Time", "Replicate")
TIME = re.compile(
    r"(?:^|(?<=[\s_\-]))(\d+(?:[.,]\d+)?|o)\s*(sec|s|min|m|hours?|hrs?|h|days?|d)(?=$|[\s_\-])", re.I
)
PAIR = re.compile(r"^([A-Za-z0-9]+-[^\-+_]+\+[A-Za-z0-9]+-[^\-+_]+)")
UNITS = {"s": "s", "m": "min", "h": "h", "d": "d"}


def guess(names: Sequence[str]) -> list[dict[str, str]]:
    """Labels for file names such as ``Ven-A+Cer-B-Drug_2_10 Min``."""
    found, stems = [], []
    for name in names:
        out, rest = {}, name
        if m := TIME.search(rest):
            number = "0" if m[1].lower() == "o" else m[1].replace(",", ".")  # the letter O typed for zero
            out["Time"] = f"{number} {UNITS[m[2][0].lower()]}"
            rest = f"{rest[: m.start()]}_{rest[m.end() :]}"
        rest = re.sub(r"[\s_\-]*_[\s_\-]*", "_", rest).strip("_- ")
        if m := re.fullmatch(r"(.*?)[_\-\s]+0*(\d{1,3})", rest):
            rest, out["Replicate"] = m[1], m[2]
        found.append((out, rest))
        stems.append(rest)
    known = set(stems)
    result = []
    for out, rest in found:
        # "Drug1" beside "Drug": a replicate whose separator was forgotten
        if "Replicate" not in out and (m := re.fullmatch(r"(.*[A-Za-z])(\d)", rest)) and m[1] in known:
            rest, out["Replicate"] = m[1], m[2]
        if m := PAIR.match(rest):
            out["Construct"], treatment = m[1], rest[m.end() :].strip("_- ")
        else:
            out["Construct"], _, treatment = rest.partition("_")
        if treatment:
            out["Treatment"] = treatment
        result.append({k: out[k] for k in FIELDS if out.get(k)})
    return result


def fields(files) -> list[str]:
    """Fields in use: the usual ones first, then those the person added."""
    used = dict.fromkeys(k for f in files for k in f.labels)
    return [k for k in FIELDS if k in used] + [k for k in used if k not in FIELDS]


def fill_in(files) -> None:
    """Guess the labels of files that have none."""
    new = [f for f in files if not f.labels]
    if new:
        for f, labels in zip(files, guess([f.name for f in files]), strict=True):
            if not f.labels:
                f.labels = labels


_SECONDS = {"s": 1, "min": 60, "h": 3600, "d": 86400}


def order_key(value: str) -> tuple:
    """Times by their length, other text with numbers as numbers, blanks last."""
    if not value:
        return (1,)
    if (m := re.fullmatch(r"([\d.]+) (s|min|h|d)", value)) and m[1].count(".") < 2:
        return 0, ((0, float(m[1]) * _SECONDS[m[2]], ""),)
    return 0, natural_key(value)


BY_SET, AUTO, NO_GROUPS = "", "auto", "none"  # group by data set, by the label that fits, not at all
BOTH = "Construct and treatment"


def group_fields(group: str) -> tuple[str, ...]:
    """The labels that make a group."""
    return {BOTH: ("Construct", "Treatment"), NO_GROUPS: (), BY_SET: ()}.get(group, (group,))


def _value(f, field: str) -> str:
    return f.labels.get(field, "") or (f.name if field == "Construct" else "")


def _plain(text: str) -> str:
    """The same for names that differ only in case, spaces or dashes. 1-23 and 12-3 stay apart."""
    text = re.sub(r"(?<=\d)(?:[^\w+]|_)+(?=\d)", "\0", text.lower())
    return re.sub(r"[^\w+\0]|_", "", text).replace("\0", "-") or text


def group_key(f, group: str) -> tuple[str, ...]:
    return tuple(_plain(_value(f, k)) for k in group_fields(group))


def group_name(f, group: str) -> str:
    names = [v for k in group_fields(group) if (v := _value(f, k))]
    if names:
        return " · ".join(names)
    return "All constructs" if group == NO_GROUPS else f"No {group.lower()}"


def groupings(files) -> list[str]:
    """Labels worth grouping by: those that differ between the files."""
    many = [k for k in fields(files) if k != "Replicate" and len({group_key(f, k) for f in files}) > 1]
    return many + [BOTH] * ({"Construct", "Treatment"} <= set(many))


def best_group(files) -> str:
    """Construct, unless all files have the same one: then the next label that differs."""
    return next(iter(groupings(files)), "Construct")


def together(study, files, by: str, descending: bool = False, group: str = "Construct") -> list:
    """Files of all data sets, those of the same group next to each other.

    Groups are ordered by the median of their files, or by name."""
    own = group_fields(group)
    rest = [k for k in fields(files) if k not in (*own, "Replicate")] + ["Replicate"]
    files = sorted(files, key=lambda f: [order_key(f.labels.get(k, "")) for k in rest])
    if by in ("name", ""):
        if not own:
            return sort_files(study, files, "name", descending)
        files.sort(key=lambda f: [order_key(_value(f, k)) for k in own], reverse=descending)
        return by_group(files, group)
    files = sort_files(study, files, by, descending)
    if not own or by in own:
        return by_group(files, group)
    value = {f.uid: sort_value(study, f, by) for f in files}
    found: dict[tuple, list] = {}
    for f in files:
        if value[f.uid] is not None:
            found.setdefault(group_key(f, group), []).append(value[f.uid])
    middle = {k: sorted(v)[(len(v) - 1) // 2] for k, v in found.items()}
    have = [f for f in files if group_key(f, group) in middle]
    have.sort(key=lambda f: middle[group_key(f, group)], reverse=descending)
    return by_group([*have, *(f for f in files if group_key(f, group) not in middle)], group)


def by_group(files, group: str) -> list:
    """Files of the same group next to each other, where its first file is."""
    groups: dict[tuple, list] = {}
    for f in files:
        groups.setdefault(group_key(f, group), []).append(f)
    return [f for g in groups.values() for f in g]


HAND = "hand"  # the order made by dragging
SORTS = {
    "name": "Name",
    "kd": "Kd",
    "range": "Width of the Kd range",
    "cells": "Number of cells",
}


def sort_value(study, f, by: str):
    """What a file is sorted by; None where there is no value."""
    if by == "kd":
        return f.fit.kd if f.fit.kd > 0 else None
    if by == "range":
        lo, hi = f.fit.kd_range
        return None if hi != hi else hi / lo if lo > 0 else float("inf")
    if by == "cells":
        return study.n_cells(f) if f.events and study.ready(f) else f.n_gated
    if by == "name":
        return natural_key(f.name)
    k = order_key(f.labels.get(by, ""))
    return None if k == (1,) else k


def sort_files(study, files, by: str, descending: bool = False) -> list:
    """Files ordered by a key of ``SORTS`` or a label. Files without a value come last."""
    value = {f.uid: sort_value(study, f, by) for f in files}
    have = [f for f in files if value[f.uid] is not None]
    return sorted(have, key=lambda f: value[f.uid], reverse=descending) + [
        f for f in files if value[f.uid] is None
    ]
