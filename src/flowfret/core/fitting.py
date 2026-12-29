"""Binding-curve fits for Kd, EAmax and EDmax."""

from __future__ import annotations

import contextlib
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .binding import MODELS
from .fret import Cells
from .settings import FitSettings
from .stats import bin_index, count2d, nlinfit, prctile, smooth3

FREE, KD_ONLY, EMAX_ONLY = "Free Fit", "Kd Only", "Emax Only"
KD_FROM = {"ed": "Kd from ED", "ea": "Kd from EA", "both": "Kd from EA and ED"}
MODES = (FREE, KD_ONLY, EMAX_ONLY)
TOGETHER = "Shared Plateau"  # one plateau for all files, then Kd Only with it
QUALITY = ("good", "weak", "check", "unreliable")
WEAK_NOTE, NONE_NOTE = "weak binding", "no binding detected"
NO_KD = "no Kd"  # shown for a fit that gives neither a value nor a limit
WEAK = 0.25  # occupancy at the highest concentrations below which binding counts as weak


class FitError(ValueError):
    """The fit cannot be done; the message says why."""


@dataclass
class FitResult:
    kd: float = 0.0
    ea_max: float = 0.0
    ed_max: float = 0.0
    n: float = 1.0  # donors per acceptor
    # 95% intervals, rows Kd / EAmax / EDmax
    ci: np.ndarray = field(default_factory=lambda: np.full((3, 2), np.nan))
    # 95% interval of Ka = 1/Kd. It may reach zero, where the one of Kd has no upper end
    ka_ci: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))
    mode: str = ""
    model: str = "1:1"
    options: str = ""
    n_cells: int = 0
    note: str = ""
    quality: str = ""  # one of QUALITY, only used inside the program; empty for typed values and held Kd
    plateau_effect: float = np.nan  # held plateaus: change of Kd if they were 10% higher
    # 95% range of Kd and Ka with the error of the calibration, and what adds most to it
    kd_total: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))
    ka_total: np.ndarray = field(default_factory=lambda: np.full(2, np.nan))
    total_from: str = ""
    record: dict = field(default_factory=dict)  # everything the result was made with

    @property
    def ka(self) -> float:
        return 1 / self.kd if self.kd > 0 else np.nan

    @property
    def undetected(self) -> bool:
        """Binding cannot be told from none: Ka has an upper limit and Kd a lower one."""
        return self.weak and not self.ka_range[0] > 0

    @property
    def kd_above(self) -> float:
        """What Kd must exceed without detectable binding. NaN if the FRET lies below zero:
        then not even a limit is known."""
        lo = self.kd_total[0] if self.has_total else self.ci[0][0]
        end = float(lo) if self.undetected and self.kd else np.nan
        return end if np.isfinite(end) and end > 0 else np.nan

    @property
    def has_total(self) -> bool:
        """The error of the calibration was added to the range."""
        return bool(np.isfinite(self.kd_total[0]) or np.isfinite(self.ka_total).all())

    @property
    def ka_range(self) -> tuple[float, float]:
        """95% range of Ka, with the error of the calibration once that was added."""
        lo, hi = self.ka_total if np.isfinite(self.ka_total).all() else self.ka_ci
        return float(lo), float(hi)

    def kd_text(self, number: Callable[[float], str]) -> str:
        """Kd as lists show it: 7,997 or > 150,000 or no Kd; empty before the fit."""
        if not self.kd:
            return ""
        if not self.undetected:
            return number(self.kd) if np.isfinite(self.kd) else NO_KD
        return f"> {number(self.kd_above)}" if np.isfinite(self.kd_above) else NO_KD

    @property
    def weak(self) -> bool:
        """So little is bound that Ka was fitted with a held plateau."""
        return self.note.startswith((WEAK_NOTE, NONE_NOTE))

    @property
    def kd_range(self) -> tuple[float, float]:
        """95% range of Kd, with the error of the calibration once that was added.
        NaN if it is unknown or, without detectable binding, has no upper end."""
        lo, hi = self.kd_total if self.has_total else self.ci[0]
        if self.undetected or not (np.isfinite([lo, hi]).all() and hi > lo):
            return np.nan, np.nan
        return max(float(lo), 0.0), float(hi)


def options_label(o: FitSettings) -> str:
    names = {
        "log_kd": "log Kd",
        "clean_cells": "clean cells",
    }
    on = [] if o.kd_from == "ed" else [KD_FROM[o.kd_from]]
    on += [v for k, v in names.items() if getattr(o, k)]
    if o.weights != "density":
        on.append(f"{o.weights} weights")
    if o.model != "1:1":
        on.append(f"model {o.model}")
    return ", ".join(on) or "classic"


def fit_mask(c: Cells, o: FitSettings) -> np.ndarray:
    """Cells that are fitted. Without FRET, noise puts half of the cells below zero. Leaving out only
    those would look like binding, so weights by brightness come with every cell."""
    ok = (c.nd > 0) & (c.na > 0) & np.isfinite(c.ea) & np.isfinite(c.ed)
    if o.clean_cells:
        inside = lambda e: (e > o.e_min) & (e < o.e_max)  # noqa: E731
        return ok & inside(c.ea) & inside(c.ed)
    return ok if o.weights == "brightness" else ok & (c.ed > 0)  # as in the MATLAB program


def start_emax(ea: np.ndarray, ed: np.ndarray, o: FitSettings) -> float:
    """Starting plateau: median of the top cells, from the higher of the two curves."""
    best = 0.0
    for e in (ea, ed):
        e = e[np.isfinite(e)]
        if e.size >= 10:
            best = max(best, float(np.median(e[e >= prctile(e, o.emax_percentile)])))
    return best if best > 0.01 else o.default_emax


def safe_log10(x: np.ndarray) -> np.ndarray:
    pos = x[x > 0]
    eps = np.finfo(float).eps
    floor = max(eps, pos.min() * 1e-3) if pos.size else eps
    return np.log10(np.where(x > 0, x, floor))


def density_weights(x: np.ndarray, y: np.ndarray, bins: int) -> np.ndarray:
    """Weight of each cell = smoothed density of the cloud there, mean 1."""
    w = np.ones(x.size)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return w
    x, y = x[ok], y[ok]
    ix, iy = bin_index(x, x.min(), x.max(), bins), bin_index(y, y.min(), y.max(), bins)
    v = smooth3(count2d(ix, iy, bins, bins))[ix, iy]
    w[ok] = v / v[v > 0].mean()
    return w


def balanced_weights(x: np.ndarray, y: np.ndarray, bins: int) -> np.ndarray:
    """Follow the ridge of the cloud, with every concentration bin counting equally."""
    w = np.ones(x.size)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 20:
        return w
    x, y = x[ok], y[ok]
    ix = bin_index(x, *prctile(x, [0.5, 99.5]), bins)
    iy = bin_index(y, *prctile(y, [0.5, 99.5]), bins)
    raw = count2d(ix, iy, bins, bins)
    smooth = smooth3(raw)
    ridge = smooth.max(axis=1)
    ridge[ridge <= 0] = 1
    per_bin = np.maximum(raw.sum(axis=1), max(10, 0.25 * x.size / bins))
    v = smooth[ix, iy] / ridge[ix] / per_bin[ix]
    w[ok] = v / v[v > 0].mean()
    return w


def precision_weights(x: np.ndarray, e: np.ndarray, bins: int = 20) -> np.ndarray:
    """1 / variance of E at each brightness. A weight that depended on E itself, such as the
    density of the cloud, would pull small values of E towards the ridge."""
    order = np.argsort(x)
    w = np.ones(x.size)
    parts = [k for k in np.array_split(order, max(1, min(bins, x.size // 15)))]
    scale = np.array([_robust_scale(e[k]) for k in parts])
    for k, s in zip(parts, scale, strict=True):
        w[k] = 1 / max(s, 0.2 * np.median(scale)) ** 2
    return w / w.mean()


def _robust_scale(r: np.ndarray) -> float:
    r = r[np.isfinite(r)]
    if r.size < 5:
        return 1.0
    s = 1.4826 * np.median(np.abs(r - np.median(r)))
    if not s > 0:
        s = r.std(ddof=1)
    return float(s) if s > 0 else 1.0


class _Problem:
    """Weighted E_D and E_A observations of one file under one binding model."""

    def __init__(self, c: Cells, n: float, o: FitSettings):
        self.nd, self.na, self.ea, self.ed = c.nd, c.na, c.ea, c.ed
        self.n, self.model, self.log = n, MODELS.get(o.model, MODELS["1:1"]), o.log_kd
        ld = safe_log10(c.nd)
        self.found = o.weights == "brightness"  # intervals from the scatter found, not as in MATLAB
        if self.found:
            self.wd, self.wa = precision_weights(c.nd, c.ed), precision_weights(c.na, c.ea)
        elif o.weights == "balanced":
            self.wd = balanced_weights(safe_log10(c.na), c.ed, o.density_bins)
            self.wa = balanced_weights(ld, c.ea, o.density_bins)
        else:
            self.wd = density_weights(ld, c.ed, o.density_bins)
            self.wa = density_weights(ld, c.ea, o.density_bins)

    # The fit parameter is Kd itself or log10 Kd.
    def to_par(self, kd):
        return np.log10(max(kd, np.finfo(float).tiny)) if self.log else kd

    def to_kd(self, p):
        return 10.0 ** np.clip(p, -6, 12) if self.log else p

    def _terms(self, p):
        kd = self.to_kd(p)
        with np.errstate(all="ignore"):
            f = self.model.fractions(self.nd, self.na, kd, self.n)
            d = self.model.slopes(self.nd, self.na, kd, self.n)
        k = kd * np.log(10) if self.log else 1.0
        return f, (d[0] * k, d[1] * k)

    def fit_curve(self, side, kd, emax, free_emax, weight, ci):
        """Kd, and optionally the plateau, from the E_D or the E_A curve alone."""
        k = 0 if side == "ed" else 1
        sw, e_seen = (np.sqrt(self.wa), self.ea) if k else (np.sqrt(self.wd), self.ed)

        def model(b):
            f, g = (v[k] for v in self._terms(b[0]))
            e = b[1] if free_emax else emax
            cols = [sw * e * g] + ([sw * f] if free_emax else [])
            return sw * e * f, np.column_stack(cols)

        start = [self.to_par(kd)] + ([emax] if free_emax else [])
        b, c = nlinfit(model, sw * e_seen, start, weight, int(self.found))
        ci[0] = np.sort(10.0 ** c[0]) if self.log else c[0]
        if free_emax:
            ci[2 - k] = c[1]
        return float(self.to_kd(b[0])), float(b[1]) if free_emax else emax

    def fit_ka(self, kd_from: str, ea_max: float, ed_max: float):
        """Ka with held plateaus: (Ka, 95% interval).

        E is nearly proportional to Ka when little is bound, so this fit is well behaved
        down to no binding at all. Below zero the curves go on as straight lines, which
        keeps the interval honest when the scatter happens to be negative.
        """
        size = float(np.median(self.nd + self.na))
        least = 1e-6 / size

        def shape(ka):
            """Bound share of donor and acceptor, and the slopes with Ka."""
            k = 1 / max(ka, least)
            with np.errstate(all="ignore"):
                f = self.model.fractions(self.nd, self.na, k, self.n)
                g = [-(k**2) * s for s in self.model.slopes(self.nd, self.na, k, self.n)]
            if ka < least:
                f = [v + (ka - least) * s for v, s in zip(f, g, strict=True)]
            return f, g

        used = [i for i, side in enumerate(("ed", "ea")) if kd_from in (side, "both")]
        seen, top = (self.ed, self.ea), (ed_max, ea_max)
        root = [np.sqrt(w) for w in (self.wd, self.wa)]
        if len(used) == 2:  # each curve by its own noise
            f, _ = shape(1 / size)
            for i in used:
                x = root[i] * f[i]
                y = root[i] * seen[i]
                root[i] = root[i] / _robust_scale(y - x * (x @ y) / max(x @ x, np.finfo(float).tiny))

        def model(b):
            f, g = shape(b[0] / size)
            return (np.concatenate([root[i] * top[i] * f[i] for i in used]),
                    np.concatenate([root[i] * top[i] * g[i] / size for i in used])[:, None])  # fmt: skip

        y = np.concatenate([root[i] * seen[i] for i in used])
        b, c = nlinfit(model, y, [0.1], "bisquare", len(used) * self.found)
        return float(b[0]) / size, c[0] / size

    def occupancy(self, ka: float) -> float:
        """Bound share that the cells with the highest concentrations reach."""
        if not ka > 0:
            return 0.0
        with np.errstate(all="ignore"):
            f = self.model.fractions(self.nd, self.na, 1 / ka, self.n)
        return max(float(prctile(v[np.isfinite(v)], 95)) for v in f)

    def fit_plateau(self, kd, side):
        """EDmax or EAmax at a fixed Kd: an ordinary linear fit."""
        (fd, fa), _ = self._terms(self.to_par(kd))
        f, y, w = (fd, self.ed, self.wd) if side == "ed" else (fa, self.ea, self.wa)
        sw = np.sqrt(w)
        x = (sw * f)[:, None]
        slope = float(x[:, 0] @ (sw * y) / (x[:, 0] @ x[:, 0]))
        b, c = nlinfit(lambda b: (x[:, 0] * b[0], x), sw * y, [slope], None, int(self.found))
        return float(b[0]), c[0]

    def scan(self, kd, ea, ed, free):
        """Coarse Kd scan that seeds the joint fit."""
        conc = np.concatenate([self.nd, self.na])
        conc = conc[np.isfinite(conc) & (conc > 0)]
        if conc.size < 5:
            return kd, ea, ed
        lo, hi = np.log10(prctile(conc, [1, 99]))
        tiny = np.finfo(float).tiny

        def spread(w, e):
            return max(float(w @ (e - (w @ e) / w.sum()) ** 2), tiny)

        vd, va = spread(self.wd, self.ed), spread(self.wa, self.ea)
        good, anyfit = (np.inf, None), (np.inf, None)
        for k in [*np.logspace(lo - 1, hi + 1, 30), kd]:
            fd, fa = self.model.fractions(self.nd, self.na, k, self.n)
            pd, pa = ed, ea
            if free:
                pd = (self.wd * fd) @ self.ed / max(self.wd @ fd**2, tiny)
                pa = (self.wa * fa) @ self.ea / max(self.wa @ fa**2, tiny)
            cost = self.wd @ (self.ed - pd * fd) ** 2 / vd + self.wa @ (self.ea - pa * fa) ** 2 / va
            if not np.isfinite(cost):
                continue
            if cost < anyfit[0]:
                anyfit = (cost, (k, np.clip(pa, 0.01, 1), np.clip(pd, 0.01, 1)))
            if 0 < pd <= 1 and 0 < pa <= 1 and cost < good[0]:
                good = (cost, (k, pa, pd))
        return tuple(float(v) for v in (good[1] or anyfit[1] or (kd, ea, ed)))

    def fit_joint(self, kd, ea, ed, free, ci):
        """One Kd for both curves, each scaled by its own noise."""
        kd, ea, ed = self.scan(kd, ea, ed, free)
        (fd, fa), _ = self._terms(self.to_par(kd))
        sd, sa = np.sqrt(self.wd), np.sqrt(self.wa)
        sd = sd / _robust_scale(sd * (self.ed - ed * fd))
        sa = sa / _robust_scale(sa * (self.ea - ea * fa))
        zero = np.zeros(self.ed.size)

        def model(b):
            (fd, fa), (gd, ga) = self._terms(b[0])
            pa, pd = (b[1], b[2]) if free else (ea, ed)
            cols = [np.concatenate([sd * pd * gd, sa * pa * ga])]
            if free:
                cols += [np.concatenate([zero, sa * fa]), np.concatenate([sd * fd, zero])]
            return np.concatenate([sd * pd * fd, sa * pa * fa]), np.column_stack(cols)

        y = np.concatenate([sd * self.ed, sa * self.ea])
        start = [self.to_par(kd)] + ([ea, ed] if free else [])
        b, c = nlinfit(model, y, start, "bisquare", 2 * self.found)
        ci[: len(b)] = c
        if self.log:
            ci[0] = np.sort(10.0 ** c[0])
        return float(self.to_kd(b[0])), *((float(b[1]), float(b[2])) if free else (ea, ed))


def fit_cells(
    cells: Cells,
    mode: str,
    o: FitSettings,
    kd: float = 0.0,
    ea_max: float = 0.0,
    ed_max: float = 0.0,
    n: float = 1.0,
    typical: tuple[float, float] | None = None,
    judge: bool = True,
) -> FitResult:
    """Fit one file. Values of zero or below are replaced by data-driven starts.

    ``Free Fit`` frees Kd and both plateaus, ``Kd Only`` holds the plateaus and
    ``Emax Only`` holds Kd. ``typical`` is the plateau (EAmax, EDmax) of similar complexes.
    It is used where the file cannot show a plateau of its own because little is bound.
    Without ``judge`` the quality is left out, which takes half the time.
    """
    if mode not in MODES:
        raise ValueError(f"unknown fit mode {mode!r}")
    c = cells.take(fit_mask(cells, o))
    positive = int(((cells.nd > 0) & (cells.na > 0)).sum())
    if len(c) < 5 and positive >= min(5, len(cells)):
        raise FitError(f"only {len(c)} cells to fit")
    if len(c) < 5:
        raise FitError(
            f"only {positive} of {len(cells)} cells have positive concentrations. E_D is above 1, "
            "which points to the calibration: check RD1, G, F and the spurious FRET step"
        )
    kd = kd if kd > 0 else o.default_kd
    given = (ea_max > 0, ed_max > 0)
    if ea_max <= 0 or ed_max <= 0:
        start = start_emax(c.ea, c.ed, o)
        ea_max, ed_max = (ea_max if ea_max > 0 else start), (ed_max if ed_max > 0 else start)

    p = _Problem(c, n, o)
    ci = np.array([[kd, kd], [ea_max, ea_max], [ed_max, ed_max]], float)
    free = mode == FREE
    if mode == EMAX_ONLY:
        ed_max, ci[2] = p.fit_plateau(kd, "ed")
        ea_max, ci[1] = p.fit_plateau(kd, "ea")
    elif o.kd_from == "both":
        kd, ea_max, ed_max = p.fit_joint(kd, ea_max, ed_max, free, ci)
    else:
        weight = "logistic" if free else "bisquare"
        if o.kd_from == "ea":
            kd, ea_max = p.fit_curve("ea", kd, ea_max, free, weight, ci)
        else:
            kd, ed_max = p.fit_curve("ed", kd, ed_max, free, weight, ci)
        if free and o.kd_from == "ea":
            ed_max, ci[2] = p.fit_plateau(kd, "ed")
        elif free:
            ea_max, ci[1] = p.fit_plateau(kd, "ea")

    notes = []
    if free and max(ea_max, ed_max) > 1:
        notes.append("plateau above 1: Kd and Emax are not pinned down separately")
    if mode != EMAX_ONLY:
        lo = min(prctile(c.nd, 1), prctile(c.na, 1))
        hi = max(prctile(c.nd, 99), prctile(c.na, 99))
        if not kd > 0 or kd < 0.2 * lo:
            notes.append(f"Kd below measurable range (lowest concentration sampled: {lo:.3g})")
        elif kd > 5 * hi:
            notes.append(f"Kd above measurable range (highest concentration sampled: {hi:.3g})")
    quality, effect = "", np.nan
    if mode == KD_ONLY and judge:
        with contextlib.suppress(np.linalg.LinAlgError, ValueError):
            effect = _kd_from(p, o.kd_from, kd, 1.1 * ea_max, 1.1 * ed_max) / kd - 1
    if mode != EMAX_ONLY and judge:
        reasons, quality = _judge(p, o.kd_from, kd, (ea_max, ed_max), free, ci[0])
        quality = "unreliable" if notes else quality
        notes += reasons
    ka_ci = _reciprocal(kd, ci[0], o.log_kd)
    if mode == KD_ONLY or (mode == FREE and quality != "good"):
        typical = typical or (o.default_emax, o.default_emax)
        if mode == KD_ONLY:
            assumed = [
                v if g else max(v, t) for v, g, t in zip((ea_max, ed_max), given, typical, strict=True)
            ]
        else:
            assumed, given = list(typical), (False, False)
        # The rule E_D > 0 keeps only the upward half of the scatter around zero, which looks
        # like binding. Here every cell counts.
        every = cells.take((cells.nd > 0) & (cells.na > 0) & np.isfinite(cells.ea) & np.isfinite(cells.ed))
        weak = _weak(every, n, o, assumed)
        if weak:
            ka, ka_ci, quality, notes, effect = weak
            kd, (ea_max, ed_max) = 1 / ka, assumed
            ci = np.array([[1 / v if v > 0 else np.nan for v in ka_ci[::-1]],
                           [ea_max] * 2, [ed_max] * 2])  # fmt: skip
            c = every
            if not all(given):
                notes.append(f"the plateau cannot be seen here, so EAmax {ea_max:.2f} and EDmax {ed_max:.2f} "
                             "were assumed")  # fmt: skip
    return FitResult(
        kd,
        ea_max,
        ed_max,
        n,
        ci,
        ka_ci,
        mode,
        p.model.name,
        options_label(o),
        len(c),
        "; ".join(notes),
        quality,
        effect,
    )


def _kd_from(p: _Problem, kd_from: str, kd, ea_max, ed_max) -> float:
    """Kd for other held plateaus."""
    unused = np.zeros((3, 2))
    if kd_from == "both":
        return p.fit_joint(kd, ea_max, ed_max, False, unused)[0]
    top = ea_max if kd_from == "ea" else ed_max
    return p.fit_curve(kd_from, kd, top, False, "bisquare", unused)[0]


def _judge(p: _Problem, kd_from: str, kd, plateaus, free: bool, interval) -> tuple[list[str], str]:
    """Reasons to doubt a Kd. The two signs used here are the ones that told right from
    wrong fits in simulations; see "Range of Kd" in docs/methods.md."""
    ea_max, ed_max = plateaus
    reasons, grade = [], 0
    lo, hi = interval
    wide = hi / lo if lo > 0 and np.isfinite(hi) else np.inf
    if wide > 1.5:
        grade = 2 if wide > 3 else 1
        reasons.append(f"Kd is uncertain {f'{wide:.1f}-fold' if wide < 100 else 'without limit'}")
    others = []
    for side, top in (("ed", ed_max), ("ea", ea_max)):
        if side != kd_from:
            try:
                k, _ = p.fit_curve(side, kd, top, free, "logistic" if free else "bisquare", np.zeros((3, 2)))
            except (np.linalg.LinAlgError, ValueError):
                k = np.nan
            others.append((side, k))
    pair = others if kd_from == "both" else [(kd_from, kd), *others]
    a, b = (max(k, np.finfo(float).tiny) if np.isfinite(k) else np.nan for _, k in pair)
    apart = max(a / b, b / a) if a == a and b == b else np.inf
    if apart > 1.25:
        grade = max(grade, 2 if apart > 2 else 1)
        text = f"{apart:.1f}-fold apart" if apart < 100 else "far apart"
        reasons.append(f"E_A and E_D give Kd values {text}")
    return reasons, ("good", "check", "unreliable")[grade]


def _reciprocal(kd: float, interval, log: bool) -> np.ndarray:
    """The interval of Ka that belongs to one of Kd."""
    lo, hi = interval
    if not (kd > 0 and np.isfinite([lo, hi]).all() and hi > lo):
        return np.full(2, np.nan)
    if log:
        return np.array([1 / hi, 1 / lo])
    half = (hi - lo) / 2 / kd**2
    return np.array([1 / kd - half, 1 / kd + half])


def _weak(c: Cells, n: float, o: FitSettings, plateaus):
    """Ka, its interval, quality and notes if hardly anything is bound; otherwise None.

    Kd has no upper end then, and its relative error is huge, but that little binds is
    itself a clear result. It is judged by how well the bound share is known.
    """
    if len(c) < 20:
        return None
    p, kd_from = _Problem(c, n, o), o.kd_from
    p.wd, p.wa = precision_weights(c.nd, c.ed), precision_weights(c.na, c.ea)
    try:
        ka, ci = p.fit_ka(kd_from, *plateaus)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not np.isfinite([ka, *ci]).all() or p.occupancy(ka) >= WEAK:
        return None
    other = {"ed": "ea", "ea": "ed"}
    pair = [ka] if kd_from != "both" else []
    for side in ("ed", "ea") if kd_from == "both" else (other[kd_from],):
        with contextlib.suppress(np.linalg.LinAlgError, ValueError):
            pair.append(p.fit_ka(side, *plateaus)[0])
    apart = abs(p.occupancy(pair[0]) - p.occupancy(pair[1])) if len(pair) == 2 else np.inf
    sure = p.occupancy(ci[1]) - p.occupancy(ci[0])
    top = f"{100 * p.occupancy(ka):.0f}%"
    limit = f"Kd is above {1 / ci[1]:,.0f}" if ci[1] > 0 else "E lies below zero"
    if ci[0] > 0:
        notes = [f"{WEAK_NOTE}: at most about {top} is bound at the highest concentrations"]
    else:
        notes = [f"{NONE_NOTE}: {limit}"]
    quality = "weak"
    if sure > WEAK or not ci[1] > 0:
        quality = "unreliable"
        notes.append("too few bright cells to tell weak binding from none" if ci[1] > 0
                     else "check the calibration")  # fmt: skip
    elif apart > 0.1:
        quality = "check"
        notes.append("E_A and E_D do not agree on how much is bound")
    with contextlib.suppress(np.linalg.LinAlgError, ValueError):
        more = p.fit_ka(kd_from, *(1.1 * v for v in plateaus))[0]
        effect = ka / more - 1 if ka > 0 and more > 0 and ci[0] > 0 else np.nan
        # Nothing bound at best: a Kd far beyond the limit stands for it
        return max(ka, 1e-3 * abs(ci[1])), ci, quality, notes, effect
    return None
