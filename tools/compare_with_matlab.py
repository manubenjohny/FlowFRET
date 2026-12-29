"""Compare the engine with reference values recorded from the MATLAB program.

Usage: python tools/compare_with_matlab.py ref.json

``ref.json`` comes from tools/record_matlab_reference.m. Each step gets the
inputs MATLAB used, so differences do not add up from one step to the next. Ends with an error if a
difference is larger than allowed.
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from flowfret.core import calibration, pipeline
from flowfret.core.experiment import Experiment
from flowfret.core.fitting import fit_cells
from flowfret.core.fret import Calibration
from flowfret.core.settings import Settings

worst: dict[str, float] = {}
# Largest relative difference that still counts as the same result
ALLOWED = {
    "cells in gates": 0.0, "background": 1e-9, "RA1, RD1, RD2": 1e-6, "G, F": 1e-3, "spurious FRET": 1e-6,
    "Kd, EAmax, EDmax": 1e-3, "95% intervals": 1e-3,
}  # fmt: skip


def check(group, label, got, want, show=True):
    got, want = np.atleast_1d(np.asarray(got, float)), np.atleast_1d(np.asarray(want, float))
    rel = float(np.max(np.abs(got - want) / np.maximum(np.abs(want), 1e-12)))
    worst[group] = max(worst.get(group, 0), rel)
    if show:
        fmt = lambda v: " ".join(f"{x:.6g}" for x in v)  # noqa: E731
        print(f"  {label:34s} {fmt(got):>32s} | {fmt(want):>32s} | {rel:.1e}")


def cal_from(p):
    b = p["BG"]
    return Calibration(
        b["CFP"], b["YFP"], b["FRET"], b["CFP_CUTOFF"], b["YFP_CUTOFF"], b["FRET_CUTOFF"],
        p["RA1"], p["RD1"], p["RD2"], p["gRatio"], p["fRatio"], p["EASlope"], p["EDSlope"],
    )  # fmt: skip


def main(path: Path) -> int:
    ref = json.loads(path.read_text())
    s = Settings()
    s.mask.floor = ref["settings"]["Mask"]["GlobalFloor"]
    exp = Experiment(s)
    exp.add([((path.parent / f).resolve(), t) for f, t in zip(ref["files"], ref["tags"], strict=True)])
    gates = [np.column_stack([np.ravel(c["X"]), np.ravel(c["Y"])]) for c in ref["consensus"]]
    print("step: value | here | MATLAB | relative difference")
    pipeline.apply_gates(exp, gates, exp.all_files())
    for cat, n in ref["nkept"].items():
        check("cells in gates", f"gated cells {cat}", [f.n_gated for f in exp.files[cat]], n)

    calibration.background(exp)
    b = ref["BG"]
    check("background", "background", [exp.cal.bg_cfp, exp.cal.bg_yfp, exp.cal.bg_fret],
          [b["CFP"], b["YFP"], b["FRET"]])  # fmt: skip
    check("background", "cutoffs", [exp.cal.cut_cfp, exp.cal.cut_yfp, exp.cal.cut_fret],
          [b["CFP_CUTOFF"], b["YFP_CUTOFF"], b["FRET_CUTOFF"]])  # fmt: skip
    for key, r in ref["cal"].items():
        s.calibration.robust_ratio, s.calibration.dimer_median = key[1] == "1", key[3] == "1"
        calibration.acceptor(exp)
        calibration.donor(exp)
        c = exp.cal
        check("RA1, RD1, RD2", f"RA1 RD1 RD2 {key}", [c.ra1, c.rd1, c.rd2], [r["RA1"], r["RD1"], r["RD2"]])
        exp.cal = cal_from(r["in"])
        calibration.dimers(exp)
        check("G, F", f"G F {key}", [exp.cal.g, exp.cal.f], [r["out"]["gRatio"], r["out"]["fRatio"]])
    s.calibration.robust_ratio = s.calibration.dimer_median = True
    exp.cal = cal_from(ref["spur"]["in"])
    calibration.spurious(exp)
    r = ref["spur"]
    check("spurious FRET", "RD1", exp.cal.rd1, r["RD1"])
    check("spurious FRET", "slopes", [exp.cal.ea_slope, exp.cal.ed_slope], [r["EASlope"], r["EDSlope"]])

    exp.cal = cal_from(ref["final"])
    t_here = t_ref = 0.0
    for r in ref["fit"]:
        joint, log_kd, balanced, clean = map(bool, r["opt"])
        o = replace(s.fit, kd_from="both" if joint else "ed", log_kd=log_kd, clean_cells=clean,
                    weights="balanced" if balanced else "density")  # fmt: skip
        f = exp.constructs[r["i"] - 1]
        t = time.perf_counter()
        got = fit_cells(exp.cells(f), r["mode"], o)
        t_here, t_ref = t_here + time.perf_counter() - t, t_ref + r["t"]
        tag = f"{r['i']} {r['mode']} {''.join(map(str, r['opt']))}"
        check("Kd, EAmax, EDmax", tag, [got.kd, got.ea_max, got.ed_max], r["out"])
        ci = np.array(r["CI"], float)
        check("95% intervals", tag + " CI", got.ci.ravel(), ci.ravel(), show=False)
    print(f"\nfits: {t_here:.1f} s here, {t_ref:.1f} s in MATLAB\n\nlargest relative difference")
    for k, v in worst.items():
        print(f"  {k:20s} {v:.1e}  {'ok' if v <= ALLOWED[k] else f'TOO LARGE, allowed {ALLOWED[k]:.0e}'}")
    return int(any(not v <= ALLOWED[k] for k, v in worst.items()))


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
