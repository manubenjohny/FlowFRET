"""Whole-experiment operations: scan, gate, calibrate and fit every file."""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime
from pathlib import Path

import numpy as np

from .. import __version__
from . import calibration, naming, samples, store
from .experiment import STEP_CATEGORY, DataFile, Experiment, Progress, no_progress, parallel
from .fcs import FCSError, open_fcs
from .fitting import FREE, KD_ONLY, NO_KD, TOGETHER, FitError, FitResult, fit_cells
from .fret import RED_FIELDS
from .gating import GateError, auto_gate, consensus_gates
from .naming import CONSTRUCTS, RED_ONLY
from .plateaus import add_error, shared_plateaus
from .settings import REQUIRED, Settings
from .study import Study


def scan_folder(folder: Path, exp: Experiment) -> list[tuple[Path, str | None, str]]:
    """Files of a folder with their proposed category and any remark.

    Raw .fcs files are preferred; .ffa files are used when there are none.
    """
    entries = [p for p in Path(folder).iterdir() if p.is_file() and not p.name.startswith(".")]
    for ext in (".fcs", ".ffa"):
        found = [p for p in entries if p.suffix.lower() == ext]
        if found:
            break
    order = naming.sort_order([p.stem for p in found], "name")
    rows = [(found[i], *naming.classify(found[i].stem, exp.settings.autoload)) for i in order]
    rank = {c: k for k, c in enumerate(reversed(naming.CATEGORIES))}
    return sorted(rows, key=lambda r: rank.get(r[1], -1))


def scan_sets(folder: Path, exp: Experiment) -> list[tuple[str, list]]:
    """(name, rows) of the data set in a folder, or of one data set per subfolder."""
    if rows := scan_folder(folder, exp):
        return [(Path(folder).name, rows)]
    subs = sorted((p for p in Path(folder).iterdir() if p.is_dir()), key=lambda p: naming.natural_key(p.name))
    return [(p.name, rows) for p in subs if (rows := scan_folder(p, exp))]


def load(exp: Experiment, items, progress: Progress = no_progress):
    new = exp.add(items, progress)
    samples.fill_in(exp.constructs)
    if any(f.category == CONSTRUCTS for f in new):
        exp.sort(CONSTRUCTS, exp.settings.autoload.sort_mode)
    exp.say(f"Loaded {len(new)} files, {sum(f.n_events for f in new):,} events")
    for names in dict.fromkeys(tuple(f.events.names.get(r, "") for r in REQUIRED) for f in new):
        exp.say("Channels: " + ", ".join(f"{r} = {n}" for r, n in zip(REQUIRED, names, strict=True) if n))
    if new and not exp.limits_manual:
        top = exp.limits
        exp.say(f"Upper limits: CFP {top.cfp_max:,.0f}, YFP {top.yfp_max:,.0f}, FRET {top.fret_max:,.0f}")
    return new


def auto_gate_file(exp: Experiment, f) -> list:
    """Gates for one file, each panel seeing what the earlier ones kept."""
    s = exp.settings.gating
    gates: list = [None] * len(s.panels)
    for k in range(len(s.panels)):
        gates[k] = auto_gate(f.events, k, gates, s)
    return gates


def auto_gate_all(exp: Experiment, progress: Progress = no_progress) -> list:
    """Gate every file on its own, then apply one consensus gate to all."""
    files = [f for f in exp.all_files() if f.events and not f.events.pregated and not f.red_range]
    found: dict[int, list] = {}
    half = lambda a, t: progress(a / 2, t)  # noqa: E731
    for i, res in parallel(lambda f: auto_gate_file(exp, f), files, half, "Gating"):
        if isinstance(res, GateError):
            exp.say(f"Warning: {files[i].name}: no automatic gate, {res}")
        elif isinstance(res, Exception):
            raise res
        else:
            found[i] = res
    if not found:
        raise GateError("no file could be gated automatically")
    gates, log = consensus_gates([found[i] for i in sorted(found)], exp.settings.gating)
    for line in log:
        exp.say(line)
    apply_gates(exp, gates, files, lambda a, t: progress(0.5 + a / 2, t))
    exp.say(f"Consensus gate from {len(found)} files applied to {len(files)}")
    return gates


def apply_gates(exp: Experiment, gates: list, files, progress: Progress = no_progress) -> None:
    files = [f for f in files if f.events and not f.events.pregated and not f.red_range]
    for _, res in parallel(lambda f: exp.set_gates(f, gates), files, progress, "Applying gates"):
        if isinstance(res, Exception):
            raise res


def calibrate(exp: Experiment, progress: Progress = no_progress) -> None:
    """Run every calibration step that has files and is not up to date."""
    steps = (
        ("background", calibration.background, "Background"),
        ("red", calibration.red, "Red bleed-through"),
        ("ra", calibration.acceptor, "Acceptor bleed-through"),
        ("rd", calibration.donor, "Donor bleed-through"),
        ("dimers", calibration.dimers, "Dimers"),
    )
    spurious = exp.status["spurious"] != "done" or any(
        exp.status[s] != "done" for s, *_ in steps if s != "red" or exp.has_red()
    )
    # Redoing the spurious step starts from the donor-only RD1 again, so that
    # repeated runs give the same answer instead of drifting.
    redo = {"rd": exp.rd1_refined, "dimers": True} if spurious else {}
    for k, (step, run, label) in enumerate(steps):
        progress(k / 6, f"Calibrating: {label}")
        if step == "red":
            if exp.status[step] == "done" or not (exp.has_red() or exp.files[RED_ONLY]):
                continue
            try:
                run(exp)
            except calibration.CalibrationError as e:  # the FRET calibration does not need it
                exp.say(f"Warning: red bleedthrough is not corrected. {e}")
        elif not exp.files[STEP_CATEGORY[step]]:
            exp.say(f"Warning: no {STEP_CATEGORY[step]} files; {label} step skipped")
        elif exp.status[step] != "done" or redo.get(step):
            run(exp)
    if exp.files["Spurious_FRET"] and spurious:
        progress(0.8, "Calibrating: Spurious FRET")
        before = exp.cal.rd1
        try:
            calibration.spurious(exp)
        except calibration.CalibrationError as e:
            exp.say(f"Warning: spurious FRET correction skipped. {e}")
        else:
            if abs(exp.cal.rd1 - before) > 1e-6 * abs(before) and exp.files["Dimers"]:
                # G and F depend on RD1: refresh them, then the slopes.
                calibration.dimers(exp)
                calibration.spurious(exp, slopes_only=True)
    progress(1.0, "Calibration done")


def _record(exp: Experiment, f, plateaus, kd: float) -> dict:
    """What a result was made with, kept beside it."""
    e = f.events
    return {
        "program": f"FlowFRET {__version__}",
        "fitted": datetime.now().astimezone().isoformat(timespec="seconds"),
        "data_set": exp.name,
        "source": str(f.path),
        "acquired": e.info.get("date", ""),
        "cytometer": e.info.get("cytometer", ""),
        "channels": dict(e.names),
        "events": f.n_events,
        "events_in_gates": f.n_gated,
        "given_EAmax": plateaus[0],
        "given_EDmax": plateaus[1],
        "given_Kd": kd,
        "fit_settings": asdict(exp.settings.fit),
        "calibration": asdict(exp.cal),
        "limits": exp.limits_for(f).to_dict(),
        "dim_cutoff": exp.dim_cutoff(),
        "fit_region": f.region.ea is not None or f.region.ed is not None,
    }


def typical_plateau(files) -> tuple[float, float] | None:
    """Median plateau of the files that show one; None if fewer than two do."""
    good = [f.fit for f in files if f.fit.mode == FREE and f.fit.quality in ("good", "check")]
    if len(good) < 2:
        return None
    return float(np.median([r.ea_max for r in good])), float(np.median([r.ed_max for r in good]))


def fit_file(
    exp: Study | Experiment, f, mode: str, held: tuple[float, float] | None = None, typical=None
) -> FitResult:
    """Fit one file and store the result. ``held`` = (EAmax, EDmax), 0 = estimate."""
    exp = exp.owner(f)
    if not exp.cal.ready():
        raise FitError("its data set is not calibrated")
    old = f.fit
    start = 0.0 if old.quality == "weak" else old.kd  # not from the far end of the range
    ea, ed = held if held is not None else (old.ea_max, old.ed_max)
    limit = exp.settings.fit.max_cells
    total = exp.n_cells(f)
    cells, least = exp.fit_cells(f, limit), exp.dim_cutoff()
    if least and len(cells) and min(cells.nd.min(), cells.na.min()) <= least:
        exp.say(f"Warning: {f.name}: few cells are above the brightness cutoff, so dim ones were used, too")
    f.fit = fit_cells(cells, mode, exp.settings.fit, start, ea, ed, old.n, typical)
    if total > limit:
        f.fit.options += f", even sample of {total:,} cells"
    f.fit_signature = exp.signature(f)
    f.fit.record = _record(exp, f, (ea, ed), old.kd)
    return f.fit


def fit_together(study: Study | Experiment, files, progress: Progress = no_progress) -> int:
    """One EAmax and EDmax from all these files, then Kd of each with that plateau held."""
    o = study.settings.fit
    files = [f for f in files if f.events is not None and study.owner(f).cal.ready()]
    cells, _ = fit_input(study, files, lambda a, t: progress(a / 3, t))
    progress(1 / 3, "Shared plateau")
    s = shared_plateaus([(c, f.fit.n) for c, f in zip(cells, files, strict=True)], o, o.plateaus_vary)
    del cells
    own = {f.uid: v for f, v in zip(files, s.own, strict=True) if v}
    held = {f.uid: (own[f.uid].ea_max, own[f.uid].ed_max) if f.uid in own else (s.ea_max, s.ed_max)
            for f in files}  # fmt: skip
    many = f"{s.used} file{'s' if s.used != 1 else ''}"
    study.say(f"Shared plateau from {many}: EAmax = {s.ea_max:.3f} ± {s.error[0]:.2g}, "
              f"EDmax = {s.ed_max:.3f} ± {s.error[1]:.2g}" + (f"  ({s.note})" if s.note else ""))  # fmt: skip
    if o.plateaus_vary:
        study.say(f"Plateaus of single files differ by about {100 * s.spread:.0f}%")
    elif odd := [f.name for f in files if f.uid in own and own[f.uid].differs]:
        study.say(f"Warning: the cells of {len(odd)} of these files show another plateau, so their Kd may be "
                  f"off: {', '.join(odd)}")  # fmt: skip
    done = fit_all(study, KD_ONLY, files, held, lambda a, t: progress((1 + 2 * a) / 3, t))
    for f in files:
        if f.uid in own and f.fit.mode == KD_ONLY and f.fit.record.get("given_EDmax") == held[f.uid][1]:
            add_error(f.fit, own[f.uid])
            how = "shared plateau that may differ" if o.plateaus_vary else "shared plateau"
            f.fit.options += f", {how}, {many}"
            f.fit.record["shared_plateau"] = {
                "files": s.used, "EAmax": s.ea_max, "EDmax": s.ed_max, "error": list(s.error),
                "spread": s.spread, "may_differ": o.plateaus_vary,
            }  # fmt: skip
    return done


def fit_threads(study: Study | Experiment, files) -> int:
    """Threads that fit these files fastest (measured): one for small files, eight for large."""
    cells = [study.n_cells(f) for f in files]
    return 8 if cells and np.median(cells) > 10_000 else 1


def fit_all(
    exp: Study | Experiment,
    mode: str,
    files=None,
    held: dict[str, tuple[float, float]] | None = None,
    progress: Progress = no_progress,
) -> int:
    """Fit several files at once; returns how many succeeded."""
    if mode == TOGETHER:
        return fit_together(exp, exp.constructs if files is None else files, progress)
    files = [f for f in (exp.constructs if files is None else files) if f.events is not None]
    held = held or {}
    done, n = [], fit_threads(exp, files)
    job = lambda f: fit_file(exp, f, mode, held.get(f.uid))  # noqa: E731
    for i, res in parallel(job, files, progress, "Fitting", n):
        if isinstance(res, Exception):
            exp.owner(files[i]).say(f"Warning: {files[i].name} was not fitted: {res}")
            continue
        done.append(files[i])
    if mode == FREE:
        # Weak binders do not show a plateau; use the one the other constructs have
        typical = typical_plateau(exp.constructs)
        again = [f for f in done if f.fit.weak or f.fit.quality == "unreliable"] if typical else []
        before = [(f.fit, f.fit_signature) for f in again]
        job = lambda f: fit_file(exp, f, mode, (0, 0), typical)  # noqa: E731
        for i, res in parallel(job, again, no_progress, "", n):
            if isinstance(res, Exception) or not (res.weak or before[i][0].weak):
                again[i].fit, again[i].fit_signature = before[i]
        for f in done if typical else []:
            low = max(f.fit.ea_max / typical[0], f.fit.ed_max / typical[1])
            if low < 0.6 and not f.fit.weak:
                more = (f"plateau far below the other constructs ({typical[1]:.2f}). If the complexes "
                        "should give the same FRET, hold the plateau")  # fmt: skip
                f.fit.note = "; ".join(t for t in (f.fit.note, more) if t)
    for f in (f for f in files if f in done):
        res = f.fit
        note = f"  ({res.note})" if res.note else ""
        text = res.kd_text("{:.4g}".format) or NO_KD
        value = text if text == NO_KD else f"Kd {text}" if res.undetected else f"Kd = {text}"
        exp.owner(f).say(f"{f.name}: {value}, EAmax = {res.ea_max:.4g}, EDmax = {res.ed_max:.4g}{note}")
    return len(done)


@dataclass
class Reach:
    """How far the cells of a file go along the binding curve."""

    cells: int
    nd: float  # 95th percentiles of total donor and acceptor
    na: float


def channel_names(study: Study | Experiment) -> list[str]:
    """Channels of the first readable file that are not used for scatter or FRET yet."""
    for f in study.all_files():
        if f.path.suffix.lower() == ".fcs" and f.path.is_file():
            used = {v for k, v in f.events.names.items() if k != "RED"} if f.events else set()
            return [c.name for c in open_fcs(f.path).channels if c.name not in used and c.name != "Time"]
    return []


@dataclass
class Cytometer:
    """Files with the same channels from one cytometer, and what each channel is used for."""

    name: str  # $CYT, may be empty
    channels: list  # of the first file
    roles: dict[str, str]  # role -> channel name
    files: list[Path]

    @property
    def missing(self) -> list[str]:
        return [r for r in REQUIRED if not self.roles.get(r)]


def cytometers(paths, settings: Settings, used: dict[Path, dict] | None = None) -> list[Cytometer]:
    """The kinds of files among ``paths``. ``used`` holds the channels of files that are loaded."""
    kinds: dict[tuple, Cytometer] = {}
    for p in paths:
        try:
            f = open_fcs(p)
        except (FCSError, OSError):
            continue  # loading it will say why
        cyt = f.text.get("$CYT", "")
        now = (used or {}).get(p)
        key = (cyt, tuple(c.name for c in f.channels), tuple(sorted(now.items())) if now else ())
        if key not in kinds:
            names = now or {r: f.channels[i].name for r, i in store.channel_roles(f, settings).items()}
            kinds[key] = Cytometer(cyt, f.channels, names, [])
        kinds[key].files.append(p)
    return list(kinds.values())


def read_again(study: Study | Experiment, files, progress: Progress = no_progress) -> int:
    """Read loaded files with the channels chosen now. Returns how many were read."""
    files = [f for f in files if f.events and not f.events.pregated and f.path.is_file()]
    first = {str(f.path): f for f in reversed(files)}
    n = 0
    for i, res in parallel(lambda f: study.owner(f).read(f.path), list(first.values()), progress, "Reading"):
        base = list(first.values())[i]
        if isinstance(res, Exception):
            study.say(f"Warning: {base.name}: {res}")
            continue
        for f in files:
            if f.path == base.path and f.n_events == res.n and f.events.names != res.names:
                e = study.owner(f)
                f.events = res
                e.apply_gates(f)
                e.touch(f.category)
                f.fit_signature = f.fit_signature and "other channels"  # marks the fit as outdated
                n += 1
    for e in study.sets:
        if not e.limits_manual:
            e.reset_limits()
    return n


def set_red_channel(study: Study | Experiment, name: str, progress: Progress = no_progress) -> int:
    """Use a channel as the red one, or none for "". Returns how many files have it."""
    ch = study.settings.channels
    ch.tokens.pop("RED", None)
    ch.explicit.pop("RED", None)
    if name:
        ch.tokens["RED"], ch.explicit["RED"] = [], name
    files = [f for f in study.all_files() if f.events and not f.events.pregated and f.path.is_file()]
    first = {str(f.path): f for f in reversed(files)}
    keep = lambda f: {r: n for r, n in f.events.names.items() if r != "RED"}  # noqa: E731
    job = lambda f: study.owner(f).read(f.path, keep(f))  # noqa: E731
    for i, res in parallel(job, list(first.values()), progress, "Reading"):
        base = list(first.values())[i]
        if isinstance(res, Exception):
            study.say(f"Warning: {base.name}: {res}")
            continue
        for f in files:
            if f.path == base.path and f.n_events == res.n:
                if store.exchanged(f.events.prints, res):
                    study.owner(f).file_exchanged(f)
                f.events = res
    for e in study.sets:
        if e.status["background"] == "done":
            e.status["background"] = "stale"
        if not name:
            e.red_keep = ""
            e.cal = replace(e.cal, **dict.fromkeys(RED_FIELDS, 0.0))
            e.status["red"] = ""
        elif e.status["red"] == "done":
            e.status["red"] = "stale"
    return sum("RED" in f.events for f in files)


def red_values(study: Study | Experiment, files) -> np.ndarray:
    """Corrected red signal of the cells that are analysed, of several files together."""
    parts = []
    for f in files:
        if f.events and "RED" in f.events:
            e = study.owner(f)
            parts.append(e.red(f, e.cells(f, region=False).index))
    return np.concatenate(parts) if parts else np.empty(0)


def level_edges(values: np.ndarray, n: int) -> list[float]:
    """Inner edges that split cells into ``n`` groups of equal size."""
    return [float(v) for v in np.quantile(values, np.arange(1, n) / n)] if values.size else []


def split_red(study: Study | Experiment, files, edges: list[float]) -> list:
    """Add one entry per red level below each file. All files get the same levels, so that
    the same level means the same amount of red everywhere."""
    edges, out = sorted(edges), []
    bounds = list(zip([None, *edges], [*edges, None], strict=True))
    for f in files:
        if f.red_range or not f.events or "RED" not in f.events:
            continue
        e = study.owner(f)
        lst = e.files[f.category]
        for old in [g for g in lst if g.red_range and g.path == f.path]:
            lst.remove(old)
        at = lst.index(f) + 1
        for k, (lo, hi) in enumerate(bounds, 1):
            text = f"{lo or 0:,.0f} to {hi:,.0f}" if hi is not None else f"above {lo:,.0f}"
            level = DataFile(f.path, f.category, f.events, list(f.gates), region=replace(f.region),
                             mask=f.mask, red_range=(lo, hi), labels=dict(f.labels),
                             tag=f"red {k}/{len(bounds)}: {text}")  # fmt: skip
            level.fit.n = f.fit.n
            lst.insert(at, level)
            at += 1
            out.append(level)
    return out


def fit_input(exp: Study | Experiment, files, progress: Progress = no_progress) -> tuple[list, list[Reach]]:
    """Cells of several files as a fit sees them, and how far they reach."""
    limit = exp.settings.fit.max_cells
    out = [None] * len(files)
    for i, c in parallel(lambda f: exp.owner(f).fit_cells(f, limit), files, progress, "Reading"):
        if isinstance(c, Exception):
            raise c
        out[i] = c
    top = lambda v: float(np.percentile(v, 95)) if v.size else 0.0  # noqa: E731
    return out, [Reach(len(c), top(c.nd), top(c.na)) for c in out]


def far_reaching(reach: list[Reach], kd_from: str) -> list[int]:
    """A first choice of files for a shared plateau: the quarter that goes furthest.

    Files with less than half the usual number of cells are left out.
    """
    if not reach:
        return []
    enough = max(20.0, 0.5 * float(np.median([r.cells for r in reach])))
    far = {"ed": lambda r: r.na, "ea": lambda r: r.nd, "both": lambda r: min(r.na, r.nd)}[kd_from]
    order = sorted((i for i, r in enumerate(reach) if r.cells >= enough), key=lambda i: -far(reach[i]))
    return sorted(order[: min(max(len(reach) // 4, 3), 10)])
