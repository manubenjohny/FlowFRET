"""EAmax and EDmax of several files together, for files that cannot show a plateau alone.

A file that covers only the start of its curve cannot tell plateau and Kd apart. For every
file the misfit is therefore calculated over a whole range of Kd and plateau heights, and
the files are combined there. A file counts as much as its cells say about the plateau.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .binding import MODELS
from .fitting import FitError, FitResult
from .fret import Cells
from .settings import FitSettings
from .stats import prctile

SCALE = np.linspace(-1.6, 1.2, 113)  # log height of a plateau relative to the present estimate
MAX_CELLS = 3000  # per file; more cells do not make the plateau better known
FULL_WEIGHT = 1500  # cells beyond this number add no certainty: other errors dominate then
START = 0.35
USUAL_SPREAD = 0.15  # expected log difference between the plateaus of files
ODD, ODD_SPREAD = 0.15, 0.7  # share of files that may differ freely, and by how much


@dataclass
class OwnPlateau:
    """What the group fit says about one file."""

    ea_max: float
    ed_max: float
    kd_low: float  # 95% range of Kd relative to Kd, with the error of the plateau
    kd_high: float
    error: float  # standard error of log plateau
    differs: bool  # its own cells do not fit the shared plateau


@dataclass
class Plateaus:
    """EAmax and EDmax shared by several files."""

    ea_max: float
    ed_max: float
    used: int  # files with enough cells
    error: tuple[float, float]  # standard errors, from leaving out one file at a time
    pull: list[float]  # per file: relative change of the plateau without it; NaN if not used
    note: str = ""
    spread: float = 0.0  # log difference between the plateaus of files, if they may differ
    own: list[OwnPlateau | None] = field(default_factory=list)


def _noise(x: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Scatter of E at the brightness of each cell."""
    out = np.empty(x.size)
    parts = np.array_split(np.argsort(x), max(1, min(12, x.size // 25)))
    size = [1.4826 * np.median(np.abs(r[k] - np.median(r[k]))) for k in parts]
    least = max(0.2 * float(np.median(size)), 1e-4)
    for k, s in zip(parts, size, strict=True):
        out[k] = max(s, least)
    return out


class _File:
    """Weighted sums of one file over a range of Kd: all that the plateaus need."""

    def __init__(self, c: Cells, n: float, o: FitSettings):
        ok = np.flatnonzero((c.nd > 0) & (c.na > 0) & np.isfinite(c.ea) & np.isfinite(c.ed))
        self.enough = ok.size >= 20
        if not self.enough:
            return
        c = c.take(ok[:: max(1, ok.size // MAX_CELLS)])
        self.c, self.n, self.model = c, n, MODELS.get(o.model, MODELS["1:1"])
        lo, hi = np.log(prctile(np.concatenate([c.nd, c.na]), [1, 99]))
        self.log_kd = np.linspace(lo - 2.5, hi + 4.5, 220)
        # Both curves come from the same signals, so they are not two independent measurements
        self.trust = 0.5 * min(1.0, FULL_WEIGHT / len(c))
        self._sum([None, None])

    def _sum(self, tops) -> None:
        """Sums with weights from the scatter around the best curve. ``tops``: its plateaus, or
        None for those of this file alone."""
        c = self.c
        with np.errstate(all="ignore"):
            f = [self.model.fractions(c.nd, c.na, k, self.n) for k in np.exp(self.log_kd)]
        self.sums = []
        for i, (e, x) in enumerate(((c.ed, c.nd), (c.ea, c.na))):
            share = np.nan_to_num(np.array([v[i] for v in f]))
            square = share * share
            w = 1 / _noise(x, e) ** 2
            for _ in range(3):
                a, b = share @ (w * e), np.maximum(square @ w, np.finfo(float).tiny)
                top = np.clip(a / b, 0.01, 1) if tops[i] is None else np.full(a.size, tops[i])
                best = int(np.argmin(b * top**2 - 2 * a * top))
                r = e - top[best] * share[best]
                sd = _noise(x, r)
                w = np.clip(1 - (r / (4.685 * sd)) ** 2, 0, None) ** 2 / sd**2
            self.sums.append((share @ (w * e), np.maximum(square @ w, np.finfo(float).tiny)))

    def misfit(self, tops, use) -> np.ndarray:
        """Half the misfit for every Kd (rows) and height (columns), 0 at the best."""
        t, out = np.exp(SCALE)[None], 0.0
        for (a, b), top, on in zip(self.sums, tops, use, strict=True):
            if on:
                out = out + 0.5 * (b[:, None] * (top * t) ** 2 - 2 * a[:, None] * top * t)
        out = out * self.trust * 2 / sum(use)
        out[:, max(tops) * t[0] > 1.0001] = np.inf  # E cannot exceed 1
        return out - out.min()


def _lowest(y: np.ndarray) -> float:
    """Position of the minimum of a curve over SCALE, between its points."""
    i = int(np.argmin(y))
    if 0 < i < y.size - 1 and np.isfinite(y[i - 1 : i + 2]).all():
        a, b, c = y[i - 1 : i + 2]
        if a - 2 * b + c > 0:
            return float(SCALE[i] + 0.5 * (a - c) / (a - 2 * b + c) * (SCALE[1] - SCALE[0]))
    return float(SCALE[i])


def _shared(files: list[_File], use, tops=(START, START)):
    """(EDmax, EAmax) that fit all files best, each with its own Kd."""
    for _ in range(6):
        total = sum(f.misfit(tops, use).min(axis=0) for f in files)
        s = _lowest(total)
        up = down = np.zeros(2)
        for f in files:  # the ratio of the two plateaus, at the Kd values found
            now = [v * np.exp(s) for v in tops]
            k = np.argmin(sum(b * v**2 - 2 * a * v for (a, b), v, on in zip(f.sums, now, use, strict=True)
                              if on))  # fmt: skip
            up = up + f.trust * np.array([a[k] for a, _ in f.sums])
            down = down + f.trust * np.array([b[k] for _, b in f.sums])
        new = np.clip(up / down, 0.005, 1)
        done = np.allclose(new, tops, rtol=1e-3)
        tops = tuple(float(v) for v in new)
        if done:
            break
    return tops


def _prior(middle: float, spread: float, odd: float) -> np.ndarray:
    p = (1 - odd) * np.exp(-0.5 * ((SCALE - middle) / spread) ** 2) / spread
    return p + odd * np.exp(-0.5 * ((SCALE - middle) / ODD_SPREAD) ** 2) / ODD_SPREAD


def _spread(likely: np.ndarray) -> tuple[float, float]:
    """Middle and spread of the log plateaus of all files that explain the files best."""
    middles, best = np.linspace(-0.5, 0.5, 201), (-np.inf, 0.0, 0.0)
    for spread in np.geomspace(0.03, 0.8, 18):
        prior = np.array([_prior(m, spread, ODD) for m in middles]).T
        v = np.log(np.maximum(likely @ prior, 1e-300)).sum(axis=0) - spread / USUAL_SPREAD
        i = int(np.argmax(v))
        if v[i] > best[0]:
            best = (float(v[i]), float(middles[i]), float(spread))
    return best[1:]


def _own(f: _File, tops, use, prior: np.ndarray) -> tuple[OwnPlateau, float]:
    m = f.misfit(tops, use)
    p = np.exp(-m) * prior
    p /= p.sum()
    height = p.sum(axis=0)
    s = float(height @ SCALE)
    error = float(np.sqrt(height @ (SCALE - s) ** 2))
    kd = p.sum(axis=1)
    lo, mid, hi = np.interp([0.025, 0.5, 0.975], np.cumsum(kd) - kd / 2, f.log_kd)
    ed, ea = (float(min(v * np.exp(s), 1.0)) for v in tops)
    alone = m.min(axis=0)
    here = float(np.interp(0, SCALE, np.minimum(alone, 1e6)))
    differs = here > 5 and abs(_lowest(alone)) > 0.15
    return OwnPlateau(ea, ed, float(np.exp(lo - mid)), float(np.exp(hi - mid)), error, differs), s


def shared_plateaus(files: list[tuple[Cells, float]], o: FitSettings, vary: bool = False) -> Plateaus:
    """One EAmax and one EDmax for several files, each file with its own Kd.

    ``files`` holds the cells and nD/nA of each file. With ``vary`` the plateau of a file may
    differ from the shared one as far as its own cells show it; a file that says little about
    its plateau stays at the shared value.
    """
    use = (o.kd_from != "ea", o.kd_from != "ed")
    data = [_File(c, n, o) for c, n in files]
    good = [i for i, f in enumerate(data) if f.enough]
    if not good:
        raise FitError("none of these files has enough cells")
    used = [data[i] for i in good]
    tops = _shared(used, use)
    for f in used:  # weights again, now that the plateau is better known
        own, _ = _own(f, tops, use, _prior(0, USUAL_SPREAD, ODD))
        f._sum([own.ed_max, own.ea_max])
    tops = _shared(used, use, tops)

    # Leave out one file at a time
    parts = [f.misfit(tops, use).min(axis=0) for f in used]
    total = np.sum(parts, axis=0)
    now = _lowest(total)
    pull, moved = [np.nan] * len(files), []
    if len(good) > 1:
        for i, part in zip(good, parts, strict=True):
            rest = np.sum([q for q in parts if q is not part], axis=0)
            moved.append(_lowest(rest) - now)
            pull[i] = float(np.exp(moved[-1]) - 1)
    weight = np.exp(-(total - total.min()))
    weight /= weight.sum()
    error = float(np.sqrt(weight @ (SCALE - weight @ SCALE) ** 2))
    if moved:
        error = float(np.hypot(error, np.std(moved) * np.sqrt(len(good) - 1)))

    spread, middle = 0.0, 0.0
    if vary:
        middle, spread = _spread(np.array([np.exp(-f.misfit(tops, use)).mean(axis=0) for f in used]))
        prior = _prior(middle, spread, ODD)
    else:
        prior = _prior(0, max(error, 0.02), 0)
    own: list[OwnPlateau | None] = [None] * len(files)
    for i, f in zip(good, used, strict=True):
        own[i], _ = _own(f, tops, use, prior)
        if not vary:
            own[i] = replace(own[i], ed_max=tops[0], ea_max=tops[1])
    notes = []
    if error > 0.25 or max(tops) > 0.97:
        notes.append("these files do not reach far enough along the curve to show a plateau")
    if len(good) < 3:
        notes.append("use three files or more to see how far they agree")
    ed, ea = (float(min(v * np.exp(middle), 1.0)) for v in tops)
    return Plateaus(ea, ed, len(good), (ea * error, ed * error), pull, "; ".join(notes), spread, own)


def plateau_range(files: list[tuple[Cells, float]], o: FitSettings) -> tuple[float, float]:
    """EDmax if the E_D or the E_A curves alone decide. Kd scales with the plateau."""
    out = [shared_plateaus(files, replace(o, kd_from=k)).ed_max for k in ("ed", "ea")]
    return min(out), max(out)


def add_error(r: FitResult, own: OwnPlateau) -> None:
    """Widen the range of Kd by the error of the plateau that was held."""
    if r.weak:  # only Ka times the plateau is measured then
        for k, side in ((0, -1), (1, 1)):
            if r.ka_ci[k] > 0 and r.ka > 0:
                r.ka_ci[k] = r.ka * np.exp(side * np.hypot(np.log(r.ka_ci[k] / r.ka), 1.96 * own.error))
        r.ci[0] = [1 / v if v > 0 else np.nan for v in r.ka_ci[::-1]]
    elif r.kd > 0:
        r.ci[0] = r.kd * own.kd_low, r.kd * own.kd_high
        r.ka_ci = 1 / r.ci[0][::-1]
