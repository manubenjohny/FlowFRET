"""How close fits come to a known Kd, and how often the 95% range holds it.

Usage: python tools/simulate_fits.py [--files 20] [--check]

Cells follow from binding theory and are turned into detector signals with background noise and a
scatter in proportion to the signal. They pass the FRET equations and the cutoffs like measured cells.
"background off" makes the FRET background wrong on purpose. --check ends with an error if the default
settings are further off than the documentation says (docs/methods.md).
"""

from __future__ import annotations

import argparse
import itertools
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from flowfret.core.example import Truth, signals
from flowfret.core.fitting import FREE, KD_ONLY, FitError, fit_cells
from flowfret.core.fret import Calibration, compute_channels
from flowfret.core.settings import FitSettings

NOISE = np.array([32.0, 20.0, 45.0])  # CFP, YFP and FRET of cells without fluorophores
SCATTER = 0.08  # of every signal, in proportion to it
CELLS = 3000
CUT_FRET = 115.0  # 99.5th percentile of the unstained cells
KDS = (3000.0, 10_000.0, 30_000.0)
OFFSETS = (0.0, -40.0, 40.0)
MODES = ((FREE, "ed"), (FREE, "both"), (KD_ONLY, "ed"), (KD_ONLY, "ea"))
WEIGHTS = ("brightness", "density", "balanced")


def cells(rng, kd: float, offset: float):
    t = Truth(kd=kd)
    nd, na = np.exp(rng.normal(9.0, 1.1, (2, CELLS)))
    s = nd + na + kd
    e_d = t.emax * (s - np.sqrt(s * s - 4 * nd * na)) / 2 / nd
    x = signals(rng, t, nd, na, e_d, NOISE, SCATTER) - np.array(t.bg[:3]) + (0, 0, offset)
    x = x[((x > 300) & (x < 2.5e5)).all(axis=1)]
    cal = Calibration(ra1=t.ra1, rd1=t.rd1, rd2=t.rd2, g=t.g, f=t.f)
    return compute_channels(np.arange(len(x)), *x.T, cal, kd), t


def case(job) -> tuple[float, float]:
    """(typical error of Kd, share of files whose range holds the true Kd)"""
    kd, offset, (mode, curve), weights, files = job
    o, found = FitSettings(kd_from=curve, weights=weights), []
    for k in range(files):
        c, t = cells(np.random.default_rng([k, int(kd)]), kd, offset)
        if weights == "brightness":
            least = CUT_FRET / t.f / o.dim_error
            c = c.take((c.nd > least) & (c.na > least))
        held = (t.emax, t.emax) if mode == KD_ONLY else (0, 0)
        try:
            r = fit_cells(c, mode, o, 0, *held, typical=(t.emax, t.emax), judge=False)
        except (FitError, np.linalg.LinAlgError):
            continue
        found.append((r.kd, *r.ci[0]))
    v = np.array(found)
    return float(np.median(v[:, 0]) / kd - 1), float(np.mean((v[:, 1] < kd) & (v[:, 2] > kd)))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--files", type=int, default=20, help="simulated files for each case")
    p.add_argument("--check", action="store_true", help="end with an error if the default is too far off")
    a = p.parse_args()
    jobs = [(*j, a.files) for j in itertools.product(KDS, OFFSETS, MODES, WEIGHTS)]
    with ProcessPoolExecutor() as pool:
        results = dict(zip(jobs, pool.map(case, jobs), strict=True))
    bad = []
    print("Error of Kd (share of files whose 95% range holds the true Kd)\n")
    print(f"{'true Kd':>8s} {'background off':>15s} {'fit':22s}" + "".join(f"{w:>14s}" for w in WEIGHTS))
    for kd, offset, m in itertools.product(KDS, OFFSETS, MODES):
        row = [results[kd, offset, m, w, a.files] for w in WEIGHTS]
        text = "".join(f"{100 * e:+7.0f}% ({100 * s:3.0f}%)" for e, s in row)
        print(f"{kd:8,.0f} {offset:+15.0f} {m[0] + ', ' + m[1].upper():22s}{text}")
        error, share = row[0]
        if abs(error) > (0.05 if not offset else 0.16) or (not offset and share < 0.8):
            bad.append((kd, offset, *m))
    if a.check and bad:
        print("\nToo far off:", *bad, sep="\n  ")
    return int(a.check and bool(bad))


if __name__ == "__main__":
    sys.exit(main())
