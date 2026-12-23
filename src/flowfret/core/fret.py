"""Three-cube FRET: from raw channels to efficiencies and concentrations.

This is the only place the FRET equations are written. Work happens on the
cells that pass the gates and channel limits, so memory use follows the cells
kept rather than the size of the file.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass

import numpy as np

from .blocks import map_blocks
from .store import Events


@dataclass
class Calibration:
    bg_cfp: float = 0.0
    bg_yfp: float = 0.0
    bg_fret: float = 0.0
    cut_cfp: float = 0.0
    cut_yfp: float = 0.0
    cut_fret: float = 0.0
    ra1: float = 0.0
    rd1: float = 0.0
    rd2: float = 0.0
    g: float = 0.0
    f: float = 0.0
    ea_slope: float = 0.0
    ed_slope: float = 0.0
    gf_manual: bool = False  # G and F typed by the user: automatic fits keep them
    # An extra red fluorophore. Leaks are per unit of signal in the channel of origin.
    bg_red: float = 0.0
    cut_red: float = 0.0
    red_cfp: float = 0.0  # red leaking into CFP, YFP and FRET
    red_yfp: float = 0.0
    red_fret: float = 0.0
    cfp_red: float = 0.0  # CFP and YFP leaking into red
    yfp_red: float = 0.0

    def ready(self) -> bool:
        return bool(self.ra1 and self.rd1 and self.g and self.f)

    def red_leaks(self) -> bool:
        return bool(self.red_cfp or self.red_yfp or self.red_fret)


@dataclass
class MaskLimits:
    cfp_min: float = 300.0
    cfp_max: float = 2.5e5
    yfp_min: float = 300.0
    yfp_max: float = 2.5e5
    fret_min: float = 300.0
    fret_max: float = 2.5e5
    nd_na_max: float = 5.0
    na_nd_max: float = 5.0
    red_min: float | None = None  # on the corrected red signal; None = no limit
    red_max: float | None = None

    def to_dict(self) -> dict[str, float]:
        return {k: v for k, v in asdict(self).items() if v is not None}


RED_FIELDS = ("bg_red", "cut_red", "red_cfp", "red_yfp", "red_fret", "cfp_red", "yfp_red")


def red_signal(c, y, r, cal: Calibration) -> np.ndarray:
    """Red without what leaks in from CFP and YFP, on background-subtracted signals.

    Solves C = C0 + a R0, Y = Y0 + b R0, R = R0 + p C0 + q Y0 for R0.
    """
    loop = 1 - cal.cfp_red * cal.red_cfp - cal.yfp_red * cal.red_yfp
    return (r - cal.cfp_red * c - cal.yfp_red * y) / loop


@dataclass
class FitRegion:
    """Optional polygons (n x 2) limiting the fit, drawn on the two FRET plots."""

    ea: np.ndarray | None = None  # on Dfree / E_A
    ed: np.ndarray | None = None  # on Afree / E_D


@dataclass
class Cells:
    """Values for the cells of one file inside the gates and channel limits."""

    index: np.ndarray  # row in the source file
    cfp_direct: np.ndarray
    yfp_direct: np.ndarray
    yfp_fret: np.ndarray
    ea: np.ndarray  # corrected for spurious FRET
    ed: np.ndarray
    nd: np.ndarray
    na: np.ndarray
    dfree: np.ndarray
    afree: np.ndarray

    def __len__(self) -> int:
        return self.index.size

    def take(self, sel: np.ndarray | slice) -> Cells:
        return Cells(*(getattr(self, k)[sel] for k in CELL_COLUMNS))


CELL_COLUMNS = (
    "index", "cfp_direct", "yfp_direct", "yfp_fret", "ea", "ed", "nd", "na", "dfree", "afree",
)  # fmt: skip


def _select(events: Events, cal: Calibration, mask: MaskLimits, gate, s: slice):
    c = events["CFP"][s].astype(float) - cal.bg_cfp
    y = events["YFP"][s].astype(float) - cal.bg_yfp
    f = events["FRET"][s].astype(float) - cal.bg_fret
    r = None
    limited = mask.red_min is not None or mask.red_max is not None
    if "RED" in events and (limited or cal.red_leaks()):
        r = red_signal(c, y, events["RED"][s].astype(float) - cal.bg_red, cal)
        c, y, f = c - cal.red_cfp * r, y - cal.red_yfp * r, f - cal.red_fret * r
    ok = (
        (c > mask.cfp_min) & (c < mask.cfp_max)
        & (y > mask.yfp_min) & (y < mask.yfp_max)
        & (f > mask.fret_min) & (f < mask.fret_max)
    )  # fmt: skip
    if r is not None and mask.red_min is not None:
        ok &= r >= mask.red_min
    if r is not None and mask.red_max is not None:
        ok &= r < mask.red_max
    if gate is not None:
        ok &= gate[s]
    k = np.flatnonzero(ok)
    return k + s.start, c[k], y[k], f[k]


def select_cells(
    events: Events, cal: Calibration, mask: MaskLimits, gate: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rows inside gate and channel limits, with background-subtracted CFP, YFP, FRET."""
    parts = list(map_blocks(lambda s: _select(events, cal, mask, gate, s), events.n))
    if not parts:
        e = np.empty(0)
        return e.astype(np.intp), e, e, e
    return tuple(np.concatenate(p) for p in zip(*parts, strict=True))


def free_concentrations(nd, na, kd, n=1.0):
    """Free donor and acceptor for total nd, na and stoichiometry n = donors per acceptor."""
    with np.errstate(all="ignore"):
        if n == 1:
            s = nd + na + kd
            bound = 2 * nd * na / (s + np.sqrt(np.maximum(s * s - 4 * nd * na, 0)))
            return nd - bound, na - bound
        if n > 1:
            b = nd - kd - na * n
            dfree = (b + np.sqrt(b * b + 4 * kd * nd)) / 2
            return dfree, na - (nd - dfree) / n
        b = na - kd - nd / n
        afree = (b + np.sqrt(b * b + 4 * kd * na)) / 2
        return nd - (na - afree) * n, afree


def compute_channels(index, cfp, yfp, fret, cal: Calibration, kd: float, n: float = 1.0) -> Cells:
    """The FRET equations, on background-subtracted intensities."""
    with np.errstate(all="ignore"):
        cfp_direct = cal.rd1 * cfp
        yfp_direct = cal.ra1 * (yfp - cal.rd2 * cfp)
        yfp_fret = fret - cal.ra1 * yfp + (cal.ra1 * cal.rd2 - cal.rd1) * cfp
        ea = yfp_fret / yfp_direct * cal.g
        ed = yfp_fret / (yfp_fret + cfp_direct * cal.f)
        nd = cfp_direct / (1 - ed)
        na = yfp_direct / (cal.g * cal.f) if cal.g * cal.f else np.full_like(yfp_direct, np.inf)
        ea = ea - nd * cal.ea_slope
        ed = ed - na * cal.ed_slope
        dfree, afree = free_concentrations(nd, na, max(kd, np.finfo(float).eps), n)
    return Cells(index, cfp_direct, yfp_direct, yfp_fret, ea, ed, nd, na, dfree, afree)


def ratio_ok(c: Cells, mask: MaskLimits) -> np.ndarray:
    with np.errstate(all="ignore"):
        return (c.nd / c.na < mask.nd_na_max) & (c.na / c.nd < mask.na_nd_max)


def _block_cells(events, cal, mask, kd, n, gate, region) -> Callable[[slice], Cells]:
    from .gating import inside

    def cells(s: slice) -> Cells:
        c = compute_channels(*_select(events, cal, mask, gate, s), cal, kd, n)
        ok = ratio_ok(c, mask)
        if region is not None and region.ea is not None:
            ok &= inside(c.dfree, c.ea, region.ea)
        if region is not None and region.ed is not None:
            ok &= inside(c.afree, c.ed, region.ed)
        return c.take(ok)

    return cells


def compute(
    events: Events,
    cal: Calibration,
    mask: MaskLimits,
    kd: float,
    n: float = 1.0,
    gate: np.ndarray | None = None,
    region: FitRegion | None = None,
    every: int = 1,
) -> Cells:
    """All FRET values for the cells of one file that pass every selection.

    ``every`` keeps only each k-th of them, for files with millions of cells.
    """
    cells = _block_cells(events, cal, mask, kd, n, gate, region)
    if not events.n:
        return cells(slice(0, 0))
    thin = slice(None, None, every)
    parts = list(map_blocks(lambda s: cells(s).take(thin), events.n))
    return Cells(*(np.concatenate([getattr(p, k) for p in parts]) for k in CELL_COLUMNS))


def count(events, cal, mask, kd, n=1.0, gate=None, region=None) -> int:
    """How many cells ``compute`` returns, without keeping them."""
    cells = _block_cells(events, cal, mask, kd, n, gate, region)
    return sum(map_blocks(lambda s: len(cells(s)), events.n))
