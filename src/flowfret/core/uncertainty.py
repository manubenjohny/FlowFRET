"""How far Kd could be off because the calibration is not exact.

The interval of a fit describes the scatter between cells. Here the calibration is made
again in other, equally sensible ways (one control file left out, another way to find the
centre of a dimer, ...). Every file is fitted again with each, and the changes are added
to the interval of the fit as independent errors.
"""

from __future__ import annotations

import copy
import re
from dataclasses import dataclass, replace

import numpy as np

from . import calibration, pipeline
from .experiment import STEPS, Experiment, Progress, no_progress, parallel
from .fitting import FitError, fit_cells
from .fret import Calibration
from .naming import ACCEPTOR, BACKGROUND, DIMERS, DONOR, SPURIOUS
from .settings import FitSettings

RATIOS = ("ra1", "rd1", "g", "f")
SHIFTS = ("bg_cfp", "bg_yfp", "bg_fret", "rd2", "ea_slope", "ed_slope")
Z = 1.96
NAMES = {DIMERS: "dimers (G, F)", BACKGROUND: "background", ACCEPTOR: "acceptor control (RA1)",
         DONOR: "donor control (RD1)", SPURIOUS: "spurious FRET"}  # fmt: skip


@dataclass
class Variant:
    source: str
    weight: float  # share of the squared change that counts
    cal: Calibration


def _twin(exp: Experiment) -> Experiment:
    """The same files with a calibration of its own, not done yet."""
    e = copy.copy(exp)
    e.files = {c: list(v) for c, v in exp.files.items()}
    e.status = dict.fromkeys(STEPS, "")
    e.cal, e.limits = replace(exp.cal, gf_manual=False), copy.copy(exp.limits)
    e.limits_manual, e.rd1_refined, e.spurious_report = True, False, None
    e._counts, e.say = {}, lambda _msg: None
    return e


def _calibrated(e: Experiment) -> Calibration | None:
    try:
        pipeline.calibrate(e)
    except (calibration.CalibrationError, ValueError, np.linalg.LinAlgError):
        return None
    return e.cal if e.cal.ready() else None


def _donor_only(e: Experiment) -> Calibration | None:
    """RD1 straight from the donor control instead of tuned on the non-binding pair."""
    files, e.files[SPURIOUS] = e.files[SPURIOUS], []
    if _calibrated(e) is None:
        return None
    e.files[SPURIOUS] = files
    try:
        calibration.spurious(e, slopes_only=True)
    except calibration.CalibrationError:
        return None
    return e.cal


def variants(exp: Experiment, progress: Progress = no_progress) -> tuple[list[Variant], list[str]]:
    """Other calibrations of a data set, and what could not be tested."""
    base = _calibrated(_twin(exp))
    if base is None:
        return [], ["there are no complete controls, so the error of the calibration is not known"]
    jobs, untested = [], []
    for c, name in NAMES.items():
        files = [f for f in exp.files[c] if f.events is not None]
        if len(files) >= (3 if c == DIMERS else 2):
            for f in files:
                e = _twin(exp)
                e.files[c] = [g for g in files if g is not f]
                jobs.append((name, (len(files) - 1) / len(files), e, _calibrated))
        elif files:
            untested.append(f"{len(files)} {c.replace('_', ' ').lower()} file{'s' if len(files) > 1 else ''}")
    e = _twin(exp)
    e.settings = copy.deepcopy(exp.settings)
    e.settings.calibration.dimer_median = not e.settings.calibration.dimer_median
    jobs.append((NAMES[DIMERS], 1.0, e, _calibrated))
    e = _twin(exp)
    e.settings = copy.deepcopy(exp.settings)
    e.settings.calibration.trim_percent = 50.0
    jobs.append((NAMES[BACKGROUND], 1.0, e, _calibrated))
    if exp.files[SPURIOUS]:
        jobs.append((NAMES[DONOR], 1.0, _twin(exp), _donor_only))
    out = []
    for i, cal in parallel(lambda j: j[3](j[2]), jobs, progress, "Calibration variant"):
        if isinstance(cal, Exception) or cal is None:
            continue
        # Relative to the calibration in use, which may hold typed or copied values
        new = {k: getattr(exp.cal, k) * getattr(cal, k) / getattr(base, k) for k in RATIOS}
        new |= {k: getattr(exp.cal, k) + getattr(cal, k) - getattr(base, k) for k in SHIFTS}
        if all(np.isfinite(v) for v in new.values()) and min(new[k] for k in RATIOS) > 0:
            out.append(Variant(jobs[i][0], jobs[i][1], replace(exp.cal, **new)))
    notes = []
    if untested:
        notes.append(f"differences between preparations are not included for {', '.join(untested)}")
    return out, notes


def _held(value: float, side: str, old: Calibration, new: Calibration) -> float:
    """A plateau measured with one calibration, as another one would show it."""
    if side == "ea":
        return value * new.g / old.g
    return value / (value + (1 - value) * new.f / old.f)


def total_range(exp: Experiment, f, others: list[Variant]) -> None:
    """Fill in ``kd_total`` and ``ka_total`` of a fitted file."""
    r = f.fit
    # The changes must come from the calibration alone, not from settings chosen since the fit
    used = r.record.get("fit_settings")
    s = FitSettings.from_saved(used) if used else exp.settings.fit
    settings = replace(exp.settings, fit=s)
    weak = r.weak
    if not (r.kd > 0 and r.quality) or not others:
        return
    if not np.isfinite(r.ka_ci if weak else r.ci[0]).all():
        exp.say(f"Warning: {f.name}: the fit gives no range of Kd, so the calibration error cannot be added")
        return
    given = r.record.get("given_EAmax", 0) or r.mode != "Free Fit" or weak
    changes: dict[str, float] = {}
    for v in others:
        e = _twin(exp)
        e.cal, e.settings = v.cal, settings
        held = [_held(m, side, exp.cal, v.cal) for m, side in ((r.ea_max, "ea"), (r.ed_max, "ed"))]
        mode = "Kd Only" if weak else r.mode
        try:
            n = fit_cells(e.fit_cells(f, s.max_cells), mode, s, 0.0 if weak else r.kd,
                          *(held if given else (r.ea_max, r.ed_max)), r.n, tuple(held), False)  # fmt: skip
        except (FitError, ValueError, np.linalg.LinAlgError):
            continue
        if weak:
            change = (n.ka if n.kd > 0 else 0.0) - r.ka
        elif n.kd > 0:
            change = np.log(n.kd / r.kd)
        else:
            continue
        changes[v.source] = changes.get(v.source, 0.0) + v.weight * change**2
    if not changes:
        return
    if weak:
        cell = (r.ka_ci[1] - r.ka_ci[0]) / 2 / Z
        half = Z * np.sqrt(cell**2 + sum(changes.values()))
        r.ka_total = np.array([r.ka - half, r.ka + half])
        r.note = re.sub(r": Kd is above [\d,.]+", "", r.note)  # the limit without the calibration
        r.kd_total = np.array([1 / v if v > 0 else np.nan for v in r.ka_total[::-1]])
    else:
        lo, hi = r.ci[0]
        cell = (np.log(hi / lo) / 2 if lo > 0 else (hi - lo) / 2 / r.kd) / Z
        half = Z * np.sqrt(cell**2 + sum(changes.values()))
        r.kd_total = r.kd * np.exp([-half, half])
        r.ka_total = 1 / r.kd_total[::-1]
    whole = cell**2 + sum(changes.values())
    shares = sorted({"scatter of the cells": cell**2, **changes}.items(), key=lambda t: -t[1])
    r.total_from = ", ".join(f"{name} {100 * v / whole:.0f}%" for name, v in shares[:3] if v > 0.05 * whole)


def add_ranges(study, files, progress: Progress = no_progress) -> int:
    """Ranges with the error of the calibration for fitted files; returns how many got one."""
    done = 0
    for k, e in enumerate(study.sets):
        mine = [f for f in files if f in e.files[f.category] and f.events and f.fit.quality and e.cal.ready()
                and not e.fit_outdated(f)]  # fmt: skip
        if not mine:
            continue
        part = lambda a, t, k=k: progress((k + a) / len(study.sets), t)  # noqa: E731
        others, notes = variants(e, lambda a, t, part=part: part(a / 2, t))
        for n in notes:
            e.say(f"Range with calibration error: {n}")
        for f in mine:  # a repeated run starts afresh
            f.fit.kd_total, f.fit.ka_total, f.fit.total_from = np.full(2, np.nan), np.full(2, np.nan), ""
        job = lambda f, e=e, others=others: total_range(e, f, others)  # noqa: E731
        for _, res in parallel(
            job, mine, lambda a, t, part=part: part(0.5 + a / 2, t), "Fitting", pipeline.fit_threads(e, mine)
        ):
            if isinstance(res, Exception):
                raise res
        done += sum(bool(np.isfinite(f.fit.kd_total[0])) for f in mine)
    return done
