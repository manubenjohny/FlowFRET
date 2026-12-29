"""Problems worth knowing before an analysis: controls, detectors, cell numbers, drift."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .experiment import DataFile, Experiment
from .naming import ACCEPTOR, BACKGROUND, CONSTRUCTS, DIMERS, DONOR, SPURIOUS
from .study import Study

LEVELS = ("problem", "warning", "note")
SAMPLE = 200_000  # events looked at per file
FEW, VERY_FEW = 100, 30
SATURATED = 0.02
DRIFT = 0.12
FLUORESCENCE = ("CFP", "YFP", "FRET")


@dataclass
class Finding:
    level: str
    title: str
    detail: str
    files: list[DataFile] = field(default_factory=list)
    data_set: Experiment | None = None


@dataclass
class Scan:
    """What the events of one file show; it does not change unless the gates do."""

    bright: int
    saturated: dict[str, float]
    drift: float  # largest departure of the scatter signal from its median over the run


_scans: dict[tuple, Scan] = {}


def scan(e: Experiment, f: DataFile) -> Scan:
    gates = tuple(None if g is None else g.tobytes() for g in f.gates)
    top = {c: e.channel_max(c) for c in FLUORESCENCE}
    low = {c: e.channel_min(c) for c in FLUORESCENCE}
    key = (f.events.uid, gates, *top.values(), *low.values())
    if key in _scans:
        return _scans[key]
    step = f.n_events // SAMPLE + 1
    keep = slice(None) if f.mask is None else f.mask[::step]
    col = {c: np.asarray(f.events[c][::step][keep], float) for c in FLUORESCENCE}
    size = max(col["CFP"].size, 1)
    bright = int(((col["CFP"] > low["CFP"]) & (col["YFP"] > low["YFP"])).sum()) * step
    saturated = {c: float((v >= top[c]).sum() / size) for c, v in col.items()}
    drift = 0.0
    if "FSCH" in f.events and size >= 2000 and not f.events.pregated:
        v = np.asarray(f.events["FSCH"][::step][keep], float)
        parts = np.array_split(v, 10)  # events are stored in the order of the run
        middle = np.median(v)
        noise = 1.25 * v.std() / np.sqrt(parts[0].size)
        worst = max((abs(np.median(p) - middle) for p in parts), default=0.0)
        drift = float(worst / middle) if middle > 0 and worst > 6 * noise else 0.0
    if len(_scans) > 5000:
        _scans.clear()
    _scans[key] = Scan(bright, saturated, drift)
    return _scans[key]


def _names(files, limit: int = 3) -> str:
    text = ", ".join(f.name for f in files[:limit])
    return text + (f" and {len(files) - limit} more" if len(files) > limit else "")


def _controls(e: Experiment) -> list[Finding]:
    if e.cal.ready() or not e.constructs:
        return []  # values may have been typed, loaded or copied
    n = {c: len([f for f in e.files[c] if f.events]) for c in e.files}
    out = []
    for c, why in ((BACKGROUND, "unstained cells give the background"),
                   (DONOR, "the donor control gives RD1 and RD2"),
                   (ACCEPTOR, "the acceptor control gives RA1")):  # fmt: skip
        if not n[c]:
            out.append(Finding("problem", f"No {c.lower()} file", f"It is needed: {why}. Move a file to that "
                               "category, or copy the calibration of another data set."))  # fmt: skip
    if n[DIMERS] < 2:
        out.append(Finding("problem", f"{n[DIMERS] or 'No'} dimer file{'' if n[DIMERS] == 1 else 's'}",
                           "G and F need at least two dimers with different FRET; three or more are "
                           "better."))  # fmt: skip
    elif n[DIMERS] == 2:
        out.append(Finding("note", "Only two dimer files", "Two points always lie on a line, so an error "
                           "in one of them cannot be noticed."))  # fmt: skip
    if not n[SPURIOUS]:
        out.append(Finding("note", "No spurious FRET control", "FRET between proteins that meet by chance "
                           "is then not subtracted. It can look like weak binding."))  # fmt: skip
    return out


def _detectors(study) -> list[Finding]:
    out, typical = [], {}
    for e in study.sets:
        seen: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        other: dict[tuple, dict[str, list]] = defaultdict(lambda: defaultdict(list))
        dates = defaultdict(list)
        for f in e.all_files():
            if not f.events or f.red_range:
                continue
            for c in FLUORESCENCE:
                if v := f.events.info.get(f"voltage {c}"):
                    seen[c][_plain(v)].append(f)
                for what in ("gain", "range"):
                    missing = "1" if what == "gain" else ""  # no gain noted means 1
                    if v := f.events.info.get(f"{what} {c}", missing):
                        other[c, what][_plain(v)].append(f)
            if d := f.events.info.get("date"):
                dates[d].append(f)
        for c, by in seen.items():
            usual = max(by, key=lambda v: len(by[v]))
            typical.setdefault(id(e), {})[c] = usual
            odd = [f for v, fs in by.items() if v != usual for f in fs]
            if odd:
                values = ", ".join(sorted(v for v in by if v != usual))
                out.append(
                    Finding(
                        "problem",
                        f"{c} detector set differently",
                        f"{_names(odd)}: {values} V, the "
                        f"others {usual} V. One calibration cannot serve both.",
                        odd,
                        e,
                    )
                )
        for (c, what), by in other.items():
            if len(by) > 1:
                usual = max(by, key=lambda v: len(by[v]))
                odd = [f for v, fs in by.items() if v != usual for f in fs]
                values = ", ".join(sorted(v for v in by if v != usual))
                out.append(Finding("problem" if what == "gain" else "warning",
                                   f"{c} {TOLD[what]} differs between files", f"{_names(odd)}: {values}, "
                                   f"the others {usual}. One calibration cannot serve both.",
                                   odd, e))  # fmt: skip
        if len(dates) > 1:
            usual = max(dates, key=lambda d: len(dates[d]))
            odd = [f for d, fs in dates.items() if d != usual for f in fs]
            out.append(Finding("warning", "Files of different days in one data set",
                               f"{_names(odd)}: not from {usual}. Each day needs its own controls: make "
                               "it a data set of its own.", odd, e))  # fmt: skip
    if len(typical) > 1:
        donors = {v.get("CFP") for v in typical.values()}
        if len(donors) > 1:
            out.append(Finding("warning", "CFP detector differs between data sets", "Kd is in units of the "
                               "donor signal, so it cannot be compared between these data sets. Ratios in "
                               "one data set can."))  # fmt: skip
    return out


TOLD = {"gain": "gain", "range": "detector range"}


def _plain(v: str) -> str:
    try:
        return f"{float(v):g}"
    except ValueError:
        return v.strip()


def _cells(e: Experiment) -> list[Finding]:
    out, few, none, full, moving = [], [], [], defaultdict(list), []
    for f in e.all_files():
        if not f.events or f.red_range:
            continue
        s = scan(e, f)
        if f.category == CONSTRUCTS:
            n = min(e.n_cells(f), s.bright) if e.cal.ready() else s.bright
            if n < VERY_FEW:
                none.append(f)
            elif n < FEW:
                few.append(f)
        for c, share in s.saturated.items():
            if share > SATURATED:
                full[c].append(f)
        if s.drift > DRIFT:
            moving.append(f)
    if none:
        out.append(Finding("warning", f"Almost no cells with both proteins in {_count(none, 'construct')}",
                           f"Fewer than {VERY_FEW} usable cells: {_names(none)}.", none, e))  # fmt: skip
    if few:
        out.append(
            Finding(
                "warning",
                f"Few cells with both proteins in {_count(few, 'construct')}",
                f"Fewer than {FEW} usable cells: {_names(few)}. Expect wide intervals.",
                few,
                e,
            )
        )
    for c, files in full.items():
        out.append(Finding("warning", f"{c} detector saturated in {_count(files, 'file')}",
                           f"More than {100 * SATURATED:.0f}% of the cells are at the top: {_names(files)}. "
                           "They are left out, and with them the brightest cells.", files, e))  # fmt: skip
    if moving:
        out.append(
            Finding(
                "warning",
                f"Signal drifts during {_count(moving, 'run')}",
                f"The size signal moves by more than {100 * DRIFT:.0f}% from start to end: "
                f"{_names(moving)}. A clog or air bubble is the usual cause.",
                moving,
                e,
            )
        )
    gated = [
        (f, f.n_gated / f.n_events) for f in e.all_files() if f.events and f.n_events and f.mask is not None
    ]
    if len(gated) >= 3:
        usual = float(np.median([s for _, s in gated]))
        odd = [f for f, s in gated if s < usual / 3]
        if odd:
            out.append(Finding("warning", f"The gates keep few events in {_count(odd, 'file')}",
                               f"Less than a third of the usual {100 * usual:.0f}%: {_names(odd)}. See their "
                               "gates.", odd, e))  # fmt: skip
    if e.cal.ready() and min(e.cal.g, e.cal.f) <= 0:
        out.append(
            Finding("problem", "G and F should be positive", "Check the dimer files and their gates.", [], e)
        )
    return out


def _count(files, word: str) -> str:
    return f"{len(files)} {word}{'s' if len(files) != 1 else ''}"


def _twins(study) -> list[Finding]:
    """The same measurement loaded twice, for example under two names."""
    same = defaultdict(list)
    for f in study.all_files():
        if f.events and f.n_events > 50 and not f.red_range:
            same[f.n_events, f.events["CFP"][:50].tobytes(), f.events["YFP"][:50].tobytes()].append(f)
    return [
        Finding("warning", "The same data twice", f"{_names(files)} hold the same events.", files)
        for files in same.values() if len(files) > 1
    ]  # fmt: skip


def run(study: Study | Experiment) -> list[Finding]:
    """All findings, the most serious first."""
    out = _detectors(study) + _twins(study)
    if files := [f for f in study.all_files() if f.exchanged]:
        out.append(Finding(
            "problem", "Files changed since the analysis",
            f"{_names(files)}: the file holds other values than when the project was saved. "
            "Calibrate and fit again, or put the original file back and reopen the project.", files,
        ))  # fmt: skip
    for e in study.sets:
        for f in _controls(e) + _cells(e):
            f.data_set = e
            out.append(f)
    return sorted(out, key=lambda f: LEVELS.index(f.level))
