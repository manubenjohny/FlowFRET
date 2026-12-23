"""The state of one analysis: files, gates, calibration, limits and results."""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np

from . import gating, legacy, naming, store
from .fitting import FitResult
from .fret import RED_FIELDS, Calibration, Cells, FitRegion, MaskLimits, compute, count, red_signal
from .naming import ACCEPTOR, BACKGROUND, CATEGORIES, CONSTRUCTS, DIMERS, DONOR, RED_ONLY, SPURIOUS
from .settings import Settings

STEPS = ("background", "red", "ra", "rd", "dimers", "spurious")
STEP_CATEGORY = dict(zip(STEPS, (BACKGROUND, RED_ONLY, ACCEPTOR, DONOR, DIMERS, SPURIOUS), strict=True))
# Steps whose result goes into a later step
LATER = {
    "background": ("red", "ra", "rd", "dimers", "spurious"),
    "red": ("dimers", "spurious"),
    "ra": ("dimers", "spurious"),
    "rd": ("dimers", "spurious"),
    "dimers": ("spurious",),
    "spurious": (),
}
STEP_VALUES = {
    "background": ("bg_cfp", "bg_yfp", "bg_fret", "cut_cfp", "cut_yfp", "cut_fret", "bg_red", "cut_red"),
    "red": ("red_cfp", "red_yfp", "red_fret", "cfp_red", "yfp_red"),
    "ra": ("ra1",),
    "rd": ("rd1", "rd2"),
    "dimers": ("g", "f"),
    "spurious": ("ea_slope", "ed_slope"),
}

Progress = Callable[[float, str], None]


class Cancelled(Exception):
    """Raised by a progress callback to stop a long operation."""


def no_progress(_frac: float, _text: str) -> None:
    pass


@dataclass(eq=False)
class DataFile:
    path: Path
    category: str
    events: store.Events | None = None  # None when the source file is missing
    gates: list = field(default_factory=lambda: [None] * 3)
    fit: FitResult = field(default_factory=FitResult)
    region: FitRegion = field(default_factory=FitRegion)
    fit_signature: str = ""  # settings the fit was made with
    uid: str = field(default_factory=lambda: uuid.uuid4().hex)
    mask: np.ndarray | None = None  # events inside the gates; None = all
    red_range: tuple | None = None  # (low, high) of a red level; None on a side = open
    tag: str = ""  # tells a red level from the file it was taken from
    labels: dict[str, str] = field(default_factory=dict)  # construct, treatment, time, ...

    @property
    def name(self) -> str:
        return f"{self.path.stem} [{self.tag}]" if self.tag else self.path.stem

    @property
    def n_events(self) -> int:
        return self.events.n if self.events else 0

    @property
    def n_gated(self) -> int:
        return self.n_events if self.mask is None else int(np.count_nonzero(self.mask))


class Experiment:
    def __init__(self, settings: Settings | None = None, say: Callable[[str], None] | None = None):
        self.settings = settings or Settings()
        self.say = say or (lambda _msg: None)
        self.name = ""
        self.red_keep = ""  # "positive" or "negative": which cells the red gate keeps
        self.red_cut = 0.0  # its threshold; 0 = from the background files
        self.red_on = [CONSTRUCTS]  # categories it applies to
        self.files: dict[str, list[DataFile]] = {c: [] for c in CATEGORIES}
        self.cal = Calibration()
        self.limits = MaskLimits()
        self.limits_manual = False
        self.rd1_refined = False  # RD1 was replaced by the spurious FRET step
        self.status: dict[str, str] = dict.fromkeys(STEPS, "")  # "", "done" or "stale"
        self.spurious_report = None  # before/after data of the last spurious step
        self._counts: dict[str, tuple[str, int]] = {}
        self.reset_limits()

    # --- files -------------------------------------------------------------
    def all_files(self) -> list[DataFile]:
        return [f for c in CATEGORIES for f in self.files[c]]

    @property
    def constructs(self) -> list[DataFile]:
        return self.files[CONSTRUCTS]

    # The same questions can be put to a Study, which holds several data sets.
    @property
    def sets(self) -> list[Experiment]:
        return [self]

    def owner(self, _f: DataFile) -> Experiment:
        return self

    def ready(self, _f: DataFile) -> bool:
        return self.cal.ready()

    def set_name(self, _f: DataFile) -> str:
        return self.name

    def label(self, f: DataFile) -> str:
        return f.name

    def read(self, path: Path) -> store.Events:
        if path.suffix.lower() == ".ffa":
            return legacy.load_ffa(path)
        events, warnings = store.load_fcs(path, self.settings)
        for w in warnings:
            self.say(f"Warning: {path.name}: {w}")
        return events

    def add(
        self, items: Iterable[tuple[str | Path, str]], progress: Progress = no_progress
    ) -> list[DataFile]:
        """Load files given as (path, category), several at a time.

        Files already loaded in the same category are skipped and unreadable
        ones are reported, without stopping the rest.
        """
        have = {(str(f.path), f.category) for f in self.all_files()}
        todo = []
        for p, cat in items:
            p = Path(os.path.abspath(p))
            if (str(p), cat) not in have:
                have.add((str(p), cat))
                todo.append((p, cat))
        loaded: dict[int, DataFile] = {}
        for i, res in parallel(lambda it: self.read(it[0]), todo, progress, "Loading"):
            path, cat = todo[i]
            if isinstance(res, Exception):
                self.say(f"Warning: {path.name} was not loaded: {res}")
            else:
                loaded[i] = DataFile(path, cat, res, gates=[None] * len(self.settings.gating.panels))
        new = [loaded[i] for i in sorted(loaded)]
        for f in new:
            self.files[f.category].append(f)
        for cat in {f.category for f in new}:
            self.touch(cat)
        return new

    def remove(self, files: Iterable[DataFile]) -> None:
        for f in list(files):
            self.files[f.category].remove(f)
            self.touch(f.category)

    def move(self, f: DataFile, category: str, position: int | None = None) -> None:
        self.files[f.category].remove(f)
        if f.category != category:
            self.touch(f.category)
            self.touch(category)
            f.category = category
        lst = self.files[category]
        lst.insert(len(lst) if position is None else position, f)

    def sort(self, category: str, mode: str) -> None:
        lst = self.files[category]
        lst[:] = [lst[i] for i in naming.sort_order([f.name for f in lst], mode)]

    # --- gates -------------------------------------------------------------
    def set_gates(self, f: DataFile, gates: list) -> None:
        """Store gate polygons and work out which events they keep."""
        panels = self.settings.gating.panels
        gates = [gating.as_polygon(g) for g in gates]
        f.gates = (gates + [None] * len(panels))[: max(len(panels), len(gates))]
        self.apply_gates(f)
        for level in self.files[f.category]:  # red levels follow the file they were taken from
            if level.red_range and level.events is f.events and level is not f:
                level.gates, level.mask = list(f.gates), f.mask
        self.touch(f.category)

    def apply_gates(self, f: DataFile) -> None:
        ok = f.events is not None and not f.events.pregated
        f.mask = gating.gate_mask(f.events, self.settings.gating.panels, f.gates) if ok else None

    def gated(self, f: DataFile, role: str) -> np.ndarray:
        """One channel as float64, gated events only."""
        col = f.events[role]
        return np.asarray(col if f.mask is None else col[f.mask], float)

    # --- calculation -------------------------------------------------------
    def reset_limits(self) -> None:
        """Channel limits from the settings and the background cutoffs."""
        s, c = self.settings.mask, self.cal
        self.limits = MaskLimits(
            max(s.floor, c.cut_cfp), s.saturation,
            max(s.floor, c.cut_yfp), s.saturation,
            max(s.floor, c.cut_fret), s.saturation,
            s.nd_na_max, s.na_nd_max,
        )  # fmt: skip
        self.limits_manual = False

    def cells(self, f: DataFile, region: bool = True, limit: int | None = None) -> Cells:
        """Cells of a file with their FRET values; an even sample of about ``limit``."""
        what = self._selection(f, region)
        every = 1
        if limit and f.events.n > limit:
            every = max(1, -(-count(*what) // limit))
        return compute(*what, every=every)

    def limits_for(self, f: DataFile) -> MaskLimits:
        """Channel limits plus the red gate and the red level of a file."""
        lo, hi = f.red_range or (None, None)
        cut = self.red_cut or self.cal.cut_red
        if f.category in self.red_on and "RED" in (f.events or ()):
            if self.red_keep == "positive":
                lo = cut if lo is None else max(lo, cut)
            elif self.red_keep == "negative":
                hi = cut if hi is None else min(hi, cut)
        return self.limits if lo is hi is None else replace(self.limits, red_min=lo, red_max=hi)

    def has_red(self) -> bool:
        return any("RED" in f.events for f in self.all_files() if f.events)

    def red(self, f: DataFile, rows: np.ndarray) -> np.ndarray:
        """Corrected red signal of some events of a file."""
        value = lambda ch, bg: np.asarray(f.events[ch][rows], float) - bg  # noqa: E731
        c = self.cal
        return red_signal(value("CFP", c.bg_cfp), value("YFP", c.bg_yfp), value("RED", c.bg_red), c)

    def _selection(self, f: DataFile, region: bool = True) -> tuple:
        kd = f.fit.kd if f.fit.kd > 0 else self.settings.fit.default_kd
        return (
            f.events, self.cal, self.limits_for(f), kd, f.fit.n, f.mask, f.region if region else None
        )  # fmt: skip

    def n_cells(self, f: DataFile) -> int:
        """Cells that enter the fit; remembered until something upstream changes."""
        if f.events is None or not self.cal.ready():
            return 0
        key = f"{f.events.uid} {self.signature(f)}"
        if self._counts.get(f.uid, ("", 0))[0] != key:
            self._counts[f.uid] = key, count(*self._selection(f))
        return self._counts[f.uid][1]

    def count_all(self) -> None:
        for _ in parallel(self.n_cells, self.constructs, no_progress, "Counting"):
            pass

    def signature(self, f: DataFile) -> str:
        """Fingerprint of everything upstream of a fit, to spot outdated results."""
        cal = asdict(self.cal)
        cal.pop("gf_manual")
        if not any(cal[k] for k in RED_FIELDS):  # as before there was a red channel
            cal = {k: v for k, v in cal.items() if k not in RED_FIELDS}
        polys = [*f.gates, f.region.ea, f.region.ed]
        blob = json.dumps(
            [cal, self.limits_for(f).to_dict(), [None if p is None else p.tolist() for p in polys]],
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def fit_outdated(self, f: DataFile) -> bool:
        return bool(f.fit_signature) and f.fit_signature != self.signature(f)

    # --- calibration status ------------------------------------------------
    def edit_calibration(self, name: str, value: float) -> None:
        """A value typed by the user. Typed G or F are kept by later automatic
        fits; entering 0 hands them back."""
        self.cal = replace(self.cal, **{name: value})
        if name in ("g", "f"):
            self.cal.gf_manual = value != 0
        if name == "rd1":
            self.rd1_refined = False
        step = next(s for s, names in STEP_VALUES.items() if name in names)
        if name.startswith("cut_") and not self.limits_manual:
            self.reset_limits()
        self.finish(step)

    def finish(self, step: str) -> None:
        self.status[step] = "done"
        self._stale(LATER[step])

    def touch(self, category: str) -> None:
        """The data of a category changed: steps built on it need a rerun."""
        for step, cat in STEP_CATEGORY.items():
            if cat == category:
                self._stale((step, *LATER[step]))

    def _stale(self, steps: Iterable[str]) -> None:
        for s in steps:
            if self.status[s] == "done":
                self.status[s] = "stale"


def parallel(fn, items: list, progress: Progress, verb: str, threads: int = 8):
    """Run ``fn`` over items on a few threads; yields (index, result or exception).

    NumPy releases the interpreter lock, so threads speed this up without
    copying event data between processes. Many short steps are faster on one thread: they
    hold the lock most of the time.
    """
    if not items:
        return
    workers = min(threads, os.cpu_count() or 1, len(items))
    with ThreadPoolExecutor(workers) as pool:
        futures = {pool.submit(fn, it): i for i, it in enumerate(items)}
        try:
            for done, fut in enumerate(as_completed(futures), 1):
                err = fut.exception()
                yield futures[fut], err if err is not None else fut.result()
                progress(done / len(items), f"{verb} {done} of {len(items)}")
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
