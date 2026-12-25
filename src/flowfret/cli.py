"""Command line: open the window, or run an analysis without one."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from . import __version__

# The matrices here are tiny. Without this, OpenBLAS reserves memory for every
# processor core before the first file is opened. Must be set before NumPy loads.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")


def _run(a) -> int:
    from .core import binding, export, pipeline, project
    from .core.experiment import Experiment
    from .core.fitting import FREE, KD_ONLY, TOGETHER
    from .core.naming import CONSTRUCTS
    from .core.settings import Settings, config_dir

    start = time.perf_counter()
    for msg in binding.load_plugins(config_dir() / "plugins"):
        print(msg, file=sys.stderr)
    settings = Settings.load(a.settings)
    exp = Experiment(settings, lambda m: print(m, file=sys.stderr))
    exp.name = a.folder.resolve().name
    rows = pipeline.scan_folder(a.folder, exp)
    for p, cat, remark in rows:
        if remark:
            exp.say(f"Warning: {p.name}: {remark}" + ("" if cat else "; skipped"))
    pipeline.load(exp, [(p, cat) for p, cat, _ in rows if cat])
    if not exp.constructs:
        print(f"No {CONSTRUCTS} files found in {a.folder}", file=sys.stderr)
        return 1
    if a.gates:
        pipeline.apply_gates(exp, project.load_gates(a.gates), exp.all_files())
        for c in exp.files:
            exp.touch(c)
    elif not a.no_gates:
        pipeline.auto_gate_all(exp)
    if a.calibration:
        project.load_calibration(exp, a.calibration)
    else:
        pipeline.calibrate(exp)
    if not exp.cal.ready():
        print("Calibration is incomplete; nothing was fitted.", file=sys.stderr)
        return 1
    mode = {"free": FREE, "shared": TOGETHER, "kd": KD_ONLY}[a.mode]
    good = pipeline.fit_all(exp, mode)
    out = a.out or a.folder / "flowfret-results"
    out.mkdir(parents=True, exist_ok=True)
    header, table = export.summary(exp, exp.constructs)
    export.write_table(out / "summary.csv", header, table)
    export.write_table(out / "parameters.csv", *export.parameters(exp))
    project.save(exp, out / "analysis.ffproj", a.embed)
    if a.cells:
        export.write_cells(exp, exp.constructs, out / "cells.csv")
    if a.figures:
        for side in export.SIDES:
            fig = export.figure_all(exp, exp.constructs, side, "Density dots", (0, 1.2e5), (-0.1, 0.8))
            export.save_figure(fig, out / f"figure_{side}.pdf")
    print(
        f"Fitted {good} of {len(exp.constructs)} files in {time.perf_counter() - start:.1f} s. Results: {out}"
    )
    return 0


def _info(a) -> int:
    from .core.fcs import map_channels, open_fcs
    from .core.settings import Settings

    s = Settings.load(a.settings)
    for path in a.files:
        f = open_fcs(path)
        roles = map_channels(f.channels, s.channels.tokens, s.channels.explicit)
        by_index: dict[int, list[str]] = {}
        for role, k in roles.items():
            by_index.setdefault(k, []).append(role)
        print(f"{f.path.name}: {f.version}, {f.n_events:,} events, {f.text.get('$CYT', '')}")
        for c in f.channels:
            used = ", ".join(by_index.get(c.index, []))
            print(f"  {c.name:20s} {c.label:20s} {f'-> {used}' if used else ''}".rstrip())
        for w in f.warnings:
            print(f"  Warning: {w}")
    return 0


def _settings(a) -> int:
    from .core.settings import Settings

    text = json.dumps(Settings.load(a.settings).to_dict(), indent=2)
    if a.out:
        a.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser("flowfret", description="Flow-cytometry FRET binding analysis")
    p.add_argument("--version", action="version", version=f"FlowFRET {__version__}")
    sub = p.add_subparsers(dest="command")
    g = sub.add_parser("gui", help="open the window (default)")
    g.add_argument("project", nargs="?", type=Path)
    r = sub.add_parser("run", help="analyse a folder without a window")
    r.add_argument("folder", type=Path)
    r.add_argument("--out", type=Path, help="result folder (default: FOLDER/flowfret-results)")
    r.add_argument("--mode", choices=("free", "shared", "kd"), default="free",
                   help="fit Kd and plateaus, one plateau for all files and then Kd, or Kd with "
                   "data-based plateaus")  # fmt: skip
    r.add_argument("--gates", type=Path, help="gate file to use instead of automatic gates")
    r.add_argument("--no-gates", action="store_true", help="analyse all events")
    r.add_argument("--calibration", type=Path, help="calibration file instead of the controls")
    r.add_argument("--cells", action="store_true", help="also write a table of every cell")
    r.add_argument("--figures", action="store_true", help="also write PDF figures")
    r.add_argument("--embed", action="store_true", help="store the events in the project file")
    i = sub.add_parser("info", help="list the channels of FCS files and how they are used")
    i.add_argument("files", nargs="+", type=Path)
    s = sub.add_parser("settings", help="print the settings, as a start for a profile")
    s.add_argument("--out", type=Path)
    for q in (r, i, s):
        q.add_argument("--settings", type=Path, help="settings profile (.json)")
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 1 and argv[0].lower().endswith(".ffproj"):
        argv = ["gui", *argv]  # a project opened by double click
    a = p.parse_args(argv)
    if a.command in (None, "gui"):
        from .gui.app import start

        return start(getattr(a, "project", None))
    try:
        return {"run": _run, "info": _info, "settings": _settings}[a.command](a)
    except (OSError, ValueError) as e:
        print(f"Error: {e}", file=sys.stderr)
        return 1
