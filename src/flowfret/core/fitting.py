"""Binding-curve fits for Kd, EAmax and EDmax."""

from __future__ import annotations

import contextlib
from dataclasses import dataclass, field, replace

import numpy as np

from .binding import MODELS
from .fret import Cells
from .settings import FitSettings
from .stats import bin_index, count2d, nlinfit, prctile, smooth3

FREE, KD_ONLY, EMAX_ONLY = "Free Fit", "Kd Only", "Emax Only"
KD_FROM = {"ed": "Kd from ED", "ea": "Kd from EA", "both": "Kd from EA and ED"}
MODES = (FREE, KD_ONLY, EMAX_ONLY)
QUALITY = ("good", "check", "unreliable")
EMAX_FLOOR = 0.04  # both plateaus below this: treated as a non-binder
EMAX_ASSUMED = 0.05  # plateau assumed when refitting Kd of a non-binder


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
    mode: str = ""
    model: str = "1:1"
    options: str = ""
    n_cells: int = 0
    note: str = ""
    quality: str = ""  # one of QUALITY; empty for typed values and held Kd
    plateau_effect: float = np.nan  # held plateaus: change of Kd if they were 10% higher
    record: dict = field(default_factory=dict)  # everything the result was made with


def options_label(o: FitSettings) -> str:
    names = {
        "log_kd": "log Kd",
        "balanced_weights": "balanced weights",
        "clean_cells": "clean cells",
    }
    on = [] if o.kd_from == "ed" else [KD_FROM[o.kd_from]]
    on += [v for k, v in names.items() if getattr(o, k)]
    if o.model != "1:1":
        on.append(f"model {o.model}")
    return ", ".join(on) or "classic"


def fit_mask(c: Cells, o: FitSettings) -> np.ndarray:
    if not o.clean_cells:
        return c.ed > 0
    inside = lambda e: (e > o.e_min) & (e < o.e_max)  # noqa: E731
    return (c.nd > 0) & (c.na > 0) & inside(c.ea) & inside(c.ed)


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
        if o.balanced_weights:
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
        b, c = nlinfit(model, sw * e_seen, start, weight)
        ci[0] = np.sort(10.0 ** c[0]) if self.log else c[0]
        if free_emax:
            ci[2 - k] = c[1]
        return float(self.to_kd(b[0])), float(b[1]) if free_emax else emax

    def fit_plateau(self, kd, side):
        """EDmax or EAmax at a fixed Kd: an ordinary linear fit."""
        (fd, fa), _ = self._terms(self.to_par(kd))
        f, y, w = (fd, self.ed, self.wd) if side == "ed" else (fa, self.ea, self.wa)
        sw = np.sqrt(w)
        x = (sw * f)[:, None]
        slope = float(x[:, 0] @ (sw * y) / (x[:, 0] @ x[:, 0]))
        b, c = nlinfit(lambda b: (x[:, 0] * b[0], x), sw * y, [slope])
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
        b, c = nlinfit(model, y, [self.to_par(kd)] + ([ea, ed] if free else []), "bisquare")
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
) -> FitResult:
    """Fit one file. Values of zero or below are replaced by data-driven starts.

    ``Free Fit`` frees Kd and both plateaus, ``Kd Only`` holds the plateaus and
    ``Emax Only`` holds Kd.
    """
    if mode not in MODES:
        raise ValueError(f"unknown fit mode {mode!r}")
    c = cells.take(fit_mask(cells, o))
    if len(c) < 5:
        raise FitError(f"only {len(c)} cells to fit")
    positive = int(((c.nd > 0) & (c.na > 0)).sum())
    if positive < 5:
        raise FitError(
            f"only {positive} of {len(c)} cells have positive concentrations. E_D is above 1, "
            "which points to the calibration: check RD1, G, F and the spurious FRET step"
        )
    kd = kd if kd > 0 else o.default_kd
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
    if abs(ea_max) < EMAX_FLOOR and abs(ed_max) < EMAX_FLOOR:
        kd = _refit_non_binder(p, "ea" if o.kd_from == "ea" else "ed", kd, ea_max, ed_max, ci)
        notes.append(f"non-binder: Kd refitted assuming Emax = {EMAX_ASSUMED}")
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
    if mode == KD_ONLY:
        with contextlib.suppress(np.linalg.LinAlgError, ValueError):
            effect = _kd_from(p, o.kd_from, kd, 1.1 * ea_max, 1.1 * ed_max) / kd - 1
    if mode != EMAX_ONLY:
        reasons, quality = _judge(p, o.kd_from, kd, (ea_max, ed_max), free, ci[0])
        quality = "unreliable" if notes else quality
        notes += reasons
    return FitResult(
        kd,
        ea_max,
        ed_max,
        n,
        ci,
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
    wrong fits in simulations; see "Quality of a fit" in docs/methods.md."""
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
    return reasons, QUALITY[grade]


def _refit_non_binder(p: _Problem, side, kd, ea_max, ed_max, ci) -> float:
    """Kd the data would have if the construct were a barely detectable binder."""
    was_log, p.log = p.log, False
    try:
        new, _ = p.fit_curve(side, max(kd, 100.0), EMAX_ASSUMED, False, "bisquare", ci)
    except np.linalg.LinAlgError:
        new = np.nan
    finally:
        p.log = was_log
    if not (np.isfinite(new) and new > 0):
        new = max(kd, 1.0) * EMAX_ASSUMED / max(min(abs(ea_max), abs(ed_max)), 0.001)
        ci[0] = new
    return new


@dataclass
class Plateaus:
    """EAmax and EDmax shared by several files."""

    ea_max: float
    ed_max: float
    used: int  # files with enough cells
    error: tuple[float, float]  # standard errors, from leaving out one file at a time
    pull: list[float]  # per file: relative change of the plateau without it; NaN if not used
    note: str = ""


def shared_plateaus(files: list[tuple[Cells, float]], o: FitSettings) -> Plateaus:
    """One EAmax and one EDmax for several files, each file with its own Kd.

    A file that covers only the start of its curve cannot tell plateau and Kd apart.
    Files of the same construct share the plateau, so together they can. ``files``
    holds the cells and nD/nA of each file.
    """
    use_d, use_a = o.kd_from != "ea", o.kd_from != "ed"
    tiny = np.finfo(float).tiny
    sums = [_curve_sums(c, n, o) for c, n in files]
    good = [i for i, v in enumerate(sums) if v is not None]
    if not good:
        raise FitError("none of these files has enough cells")

    def misfit(i, ed, ea):
        """Of one file at its best Kd, for plateaus given as arrays."""
        s, yd, ya, vd, va = sums[i]
        out = 0.0
        if use_d:
            out = out + (yd - 2 * ed[..., None] * s[0] + ed[..., None] ** 2 * s[1]) / vd
        if use_a:
            out = out + (ya - 2 * ea[..., None] * s[2] + ea[..., None] ** 2 * s[3]) / va
        return out.min(axis=-1)

    def other(ed, ea, members):
        """The plateau of the curve that did not decide, at the Kd values found."""
        top = bottom = 0.0
        for i in members:
            s, _, _, vd, va = sums[i]
            (y, q, e), (y2, q2, v2) = ((s[0], s[1], ed), (s[2], s[3], va)) if use_d else (
                (s[2], s[3], ea), (s[0], s[1], vd))  # fmt: skip
            k = np.argmin(e * e * q - 2 * e * y)
            top, bottom = top + y2[k] / v2, bottom + q2[k] / v2
        return float(np.clip(top / max(bottom, tiny), 0.005, 1))

    def complete(ed, ea, members):
        if use_d and use_a:
            return ea, ed
        return (other(ed, ea, members), ed) if use_d else (ea, other(ed, ea, members))

    one = np.zeros(1)
    d = a = np.linspace(0.01, 1, 45)
    for _ in range(4):  # finer grids around the best point
        gd, ga = np.meshgrid(d if use_d else one, a if use_a else one, indexing="ij")
        at = np.unravel_index(np.argmin(sum(misfit(i, gd, ga) for i in good)), gd.shape)
        ed, ea = float(gd[at]), float(ga[at])
        d, a = (np.clip(np.linspace(v - 1.5 * (g[1] - g[0]), v + 1.5 * (g[1] - g[0]), 25), 0.005, 1)
                for v, g in ((ed, d), (ea, a)))  # fmt: skip
    ea_max, ed_max = complete(ed, ea, good)

    # Leave out one file at a time, on a grid around the result
    around = np.linspace(0.5, 1.5, 81)
    gd, ga = np.meshgrid(np.clip(ed * around, 0, 1) if use_d else one,
                         np.clip(ea * around, 0, 1) if use_a else one, indexing="ij")  # fmt: skip
    pull, error = [np.nan] * len(files), (np.nan, np.nan)
    if len(good) > 1:
        parts = {i: misfit(i, gd, ga) for i in good}
        total, rest = sum(parts.values()), []
        for i in good:
            at = np.unravel_index(np.argmin(total - parts[i]), gd.shape)
            rest.append(complete(float(gd[at]), float(ga[at]), [j for j in good if j != i]))
            now = (ea_max, ed_max)
            pull[i] = max(((v - w) / w for v, w in zip(rest[-1], now, strict=True)), key=abs)
        m = len(good)
        error = tuple(float(v) for v in np.std(rest, axis=0) * np.sqrt(m - 1))
    notes = []
    if max(ea_max, ed_max) > 0.97:
        notes.append("these files do not reach far enough along the curve to show a plateau")
    if len(good) < 3:
        notes.append("use three files or more to see how far they agree")
    return Plateaus(ea_max, ed_max, len(good), error, pull, "; ".join(notes))


def plateau_range(files: list[tuple[Cells, float]], o: FitSettings) -> tuple[float, float]:
    """Lowest and highest EDmax that other, equally sensible ways of fitting give.

    The standard error of one way does not show this, and Kd scales with the plateau.
    """
    out = []
    for kd_from in ("ed", "ea"):
        for balanced in (False, True):
            s = shared_plateaus(files, replace(o, kd_from=kd_from, balanced_weights=balanced))
            out.append(s.ed_max)
    return min(out), max(out)


def _curve_sums(cells: Cells, n: float, o: FitSettings):
    """Weighted sums of one file over a range of Kd: all that a fit of plateaus needs."""
    c = cells.take(fit_mask(cells, o))
    c = c.take((c.nd > 0) & (c.na > 0))
    if len(c) < 20:
        return None
    p, tiny = _Problem(c, n, o), np.finfo(float).tiny
    lo, hi = np.log10(prctile(np.concatenate([c.nd, c.na]), [1, 99]))
    rows = []
    for k in np.logspace(lo - 1.5, hi + 2, 160):
        fd, fa = p.model.fractions(c.nd, c.na, k, n)
        rows.append((p.wd @ (fd * c.ed), p.wd @ fd**2, p.wa @ (fa * c.ea), p.wa @ fa**2))
    s = np.array(rows).T
    yd, ya = p.wd @ c.ed**2, p.wa @ c.ea**2
    # Noise of each curve, from the best fit of this file alone
    vd = max(float((yd - s[0] ** 2 / np.maximum(s[1], tiny)).min()) / len(c), tiny)
    va = max(float((ya - s[2] ** 2 / np.maximum(s[3], tiny)).min()) / len(c), tiny)
    return s, yd, ya, vd, va
