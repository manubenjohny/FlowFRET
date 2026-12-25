"""Kd or Ka of every construct with its 95% range, as numbers and as a figure."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .experiment import DataFile
from .export import scientific, shared_start, short, thin_axes

TITLES = {"kd": "$K_d$ (a.u.)", "ka": "$K_a$ (1/a.u.)"}
COLOR, PALE = "#1f6cb8", "#bcd3ea"


@dataclass
class Value:
    file: DataFile
    name: str
    value: float  # the limit itself where only a limit is known
    lo: float
    hi: float
    limit: bool = False  # Kd is above, or Ka below, the value
    group: str = ""  # the data set, where there are several


def values(study, files: Sequence[DataFile], what: str = "kd") -> list[Value]:
    """One entry per fitted file, in the order of ``files``."""
    out = []
    files = [f for f in files if f.fit.kd > 0]
    skip = shared_start([f.name for f in files])
    for f in files:
        r, nan = f.fit, float("nan")
        name, group = f.name[skip:], study.set_name(f) if getattr(study, "many", False) else ""
        if r.undetected:
            end = r.ci[0][0] if what == "kd" else r.ka_ci[1]
            if np.isfinite(end) and end > 0:
                out.append(Value(f, name, float(end), nan, nan, True, group))
        elif what == "kd":
            out.append(Value(f, name, r.kd, *r.kd_range, group=group))
        else:
            lo, hi = r.ka_total if np.isfinite(r.ka_total[0]) else r.ka_ci
            known = np.isfinite([lo, hi]).all() and hi > lo
            lo, hi = (max(float(lo), 0.0), float(hi)) if known else (nan, nan)
            out.append(Value(f, name, r.ka, lo, hi, group=group))
    return out


def places(rows: Sequence[Value]) -> tuple[np.ndarray, list[tuple[int, str]], int]:
    """Where every row stands, the headings of the data sets, and the number of lines."""
    y, heads, k, before = [], [], 0, ""
    for r in rows:
        if r.group != before:
            heads.append((k, r.group))
            before, k = r.group, k + 1
        y.append(k)
        k += 1
    return np.array(y, float), heads, k


def limits(rows: Sequence[Value], log: bool) -> tuple[float, float]:
    """Ends of the value axis that hold every value and range."""
    known = [r for r in rows if not r.limit]
    if not log and known:
        rows = known  # a limit may be far away and is drawn at the edge
    v = np.array([[r.value, r.lo, r.hi] for r in rows], float).ravel()
    v = v[np.isfinite(v) & (v > 0)]
    if not v.size:
        return (0.1, 1.0) if log else (0.0, 1.0)
    if not log:
        return 0.0, float(v.max()) * 1.06
    # A range that reaches almost to zero must not push everything else to one side
    low = max(v.min(), min(r.value for r in rows) / 30)
    return float(low) / 1.3, float(v.max()) * 1.3


def number(v: float, what: str) -> str:
    if what == "ka":
        return scientific(v)
    return f"{v:,.0f}" if v >= 1000 else f"{v:.4g}"


def limit_text(r: Value, what: str) -> str:
    return f"{'>' if what == 'kd' else '<'} {number(r.value, what)}"


def figure(rows: Sequence[Value], what: str, bars: bool, log: bool):
    """Constructs from top to bottom. Limits are open triangles that point away from the known side."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

    names = [short(r.name, 44) for r in rows]
    left = 0.6 + 0.15 * max(map(len, names), default=0)
    y, heads, lines = places(rows)
    height = 0.5 * max(lines, 2)
    fw, fh = left + 8.5, height + 1.8
    fig = Figure(figsize=(fw / 2.54, fh / 2.54), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([left / fw, 1.4 / fh, 8 / fw, height / fh])
    v, lo, hi = (np.array([getattr(r, k) for r in rows], float) for k in ("value", "lo", "hi"))
    limit = np.array([r.limit for r in rows], bool)
    x0, x1 = limits(rows, log)
    v = np.where(limit, np.minimum(v, x1 if log else 0.985 * x1), v)
    if bars:
        ax.barh(y, v, height=0.66, color=np.where(limit, PALE, COLOR))
    ranged = np.isfinite(lo)
    ax.hlines(y[ranged], np.maximum(lo[ranged], x0), hi[ranged], color="#222222" if bars else COLOR, lw=1.3)
    if not bars:
        ax.plot(v[~limit], y[~limit], "o", ms=4.5, color=COLOR)
    ax.plot(v[limit], y[limit], ">" if what == "kd" else "<", ms=5, mfc="white", mec=COLOR)
    side = -1 if what == "kd" else 1
    for k in np.flatnonzero(limit):
        ax.annotate(limit_text(rows[k], what), (v[k], y[k]), (6 * side, 0), textcoords="offset points",
                    ha="right" if side < 0 else "left", va="center", fontsize=7)  # fmt: skip
    ax.set_yticks(y, names, fontsize=7)
    ax.set_ylim(lines - 0.4, -0.6)
    for k, text in heads:
        ax.annotate(short(text, 60), (0, k), (5, 0), xycoords=("axes fraction", "data"),
                    textcoords="offset points", va="center", fontsize=7, weight="bold")  # fmt: skip
    if log:
        ax.set_xscale("log")
        near = x1 / x0 < 30  # a short axis needs more numbers than the powers of ten
        ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5) if near else (1,)))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: number(v, what)))
        ax.xaxis.set_minor_formatter(NullFormatter())
    else:
        ax.xaxis.set_major_locator(MaxNLocator(5))
        if what == "kd":
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlim(x0, x1)
    ax.set_xlabel(f"{TITLES[what]} with 95% range", fontsize=8)
    ax.tick_params(axis="x", labelsize=7, length=3)
    ax.tick_params(axis="y", length=0)
    ax.xaxis.get_offset_text().set_fontsize(7)
    thin_axes(ax)
    return fig
