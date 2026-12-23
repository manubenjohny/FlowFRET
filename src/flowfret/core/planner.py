"""How many cells, and how bright, an experiment needs: simulated fits of planned data."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .binding import MODELS
from .experiment import Progress, no_progress, parallel
from .fitting import FREE, KD_ONLY, FitError, fit_cells
from .fret import Cells
from .settings import FitSettings
from .stats import mad_sigma


@dataclass
class Noise:
    """Concentrations and scatter of E that a measurement can be expected to have."""

    nd: np.ndarray
    na: np.ndarray
    at: tuple[np.ndarray, np.ndarray]  # brightness of donor and acceptor
    sd: tuple[np.ndarray, np.ndarray]  # scatter of E_D and E_A there
    source: str = ""

    def scatter(self, side: int, x: np.ndarray) -> np.ndarray:
        """Dimmer than any cell seen: it grows as 1/brightness. Brighter: it stays."""
        at, sd = self.at[side], self.sd[side]
        return np.interp(np.log(x), np.log(at), sd) * np.maximum(at[0] / x, 1)


def typical_noise() -> Noise:
    rng = np.random.default_rng(1)
    nd, na = np.exp(rng.normal(8.5, 1.0, (2, 5000)))
    at = np.geomspace(300, 1e5, 12)
    return Noise(nd, na, (at, at), (0.02 * (1 + 3000 / at), 0.03 * (1 + 3000 / at)), "typical values")


def noise_of(cells: Cells, fit, name: str) -> Noise:
    """Taken from a fitted file."""
    c = cells.take((cells.nd > 0) & (cells.na > 0) & np.isfinite(cells.ea) & np.isfinite(cells.ed))
    if len(c) < 60 or not fit.kd > 0:
        raise FitError("this file has too few cells, or no fit yet")
    fd, fa = MODELS.get(fit.model, MODELS["1:1"]).fractions(c.nd, c.na, fit.kd, fit.n)
    at, sd = [], []
    for x, r in ((c.nd, c.ed - fit.ed_max * fd), (c.na, c.ea - fit.ea_max * fa)):
        parts = np.array_split(np.argsort(x), min(10, len(c) // 20))
        at.append(np.array([np.median(x[k]) for k in parts]))
        sd.append(np.array([max(mad_sigma(r[k] - np.median(r[k]), 0), 1e-3) for k in parts]))
    return Noise(c.nd, c.na, tuple(at), tuple(sd), name)


def simulate(rng, noise: Noise, n: int, kd: float, emax: float, brighter: float = 1.0) -> Cells:
    i = rng.integers(0, noise.nd.size, n)
    nd, na = noise.nd[i] * brighter, noise.na[i] * brighter
    fd, fa = MODELS["1:1"].fractions(nd, na, kd, 1.0)
    ed = emax * fd + rng.normal(0, 1, n) * noise.scatter(0, nd)
    ea = emax * fa + rng.normal(0, 1, n) * noise.scatter(1, na)
    return Cells(i, nd, na, nd, ea, ed, nd, na, nd, na)


@dataclass
class Plan:
    cells: int
    brighter: float
    held: float  # typical error of Kd as a factor, plateaus held at the right value
    free: float  # the same with free plateaus
    detected: float  # share of repeats that tell the binding from none
    reached: float  # occupancy at the 95th percentile of the brighter partner


def plan(noise: Noise, kd: float, emax: float, counts, factors, o: FitSettings, repeats: int = 12,
         progress: Progress = no_progress) -> list[Plan]:  # fmt: skip
    """Expected precision for every combination of cell number and brightness."""
    cases = [(n, b) for b in factors for n in counts]
    top = max(np.percentile(noise.nd, 95), np.percentile(noise.na, 95))

    def one(case) -> Plan:
        n, b = case
        errors: dict[str, list[float]] = {KD_ONLY: [], FREE: []}
        seen = 0
        for k in range(repeats):
            c = simulate(np.random.default_rng([k, n, round(100 * b)]), noise, n, kd, emax, b)
            for mode in errors:
                try:
                    r = fit_cells(c, mode, o, kd, *((emax, emax) if mode == KD_ONLY else (0, 0)),
                                  typical=(emax, emax), judge=False)  # fmt: skip
                except (FitError, np.linalg.LinAlgError):
                    errors[mode].append(np.inf)
                    continue
                # A free fit that had to assume the plateau did not measure Kd by itself
                failed = not r.kd > 0 or r.undetected or (mode == FREE and r.weak)
                errors[mode].append(np.inf if failed else abs(np.log(r.kd / kd)))
                seen += mode == KD_ONLY and r.ka_ci[0] > 0
        size = {m: float(np.exp(np.sort(v)[int(0.68 * len(v))])) for m, v in errors.items()}
        return Plan(n, b, size[KD_ONLY], size[FREE], seen / repeats, b * top / (b * top + kd))

    out = [None] * len(cases)
    for i, res in parallel(one, cases, progress, "Simulating", 1):
        if isinstance(res, Exception):
            raise res
        out[i] = res
    return out
