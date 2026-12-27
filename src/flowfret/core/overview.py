"""Kd or Ka of every construct with its 95% range, as numbers and as a figure."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import groupby, zip_longest

import numpy as np

from .experiment import DataFile
from .export import font_settings, scientific, shared_start, short, thin_axes
from .samples import NO_GROUPS

TITLES = {"kd": "$K_d$ (a.u.)", "ka": "$K_a$ (1/a.u.)"}
# The same as Panelwise writes labels: an italic K, the subscript in braces
PANELWISE_TITLES = {"kd": "\U0001d612_{d} (a.u.)", "ka": "\U0001d612_{a} (1/a.u.)"}
COLOR, PALE = "#1f6cb8", "#bcd3ea"


@dataclass
class Value:
    file: DataFile
    name: str
    value: float  # the limit itself where only a limit is known; NaN without a usable Kd
    lo: float
    hi: float
    limit: bool = False  # Kd is above, or Ka below, the value
    group: str = ""  # heading it stands under: the data set or the label files are grouped by

    def missing(self, what: str) -> str:
        """Stands in the row instead of a value."""
        if np.isfinite(self.value):
            return ""
        return f"no {what.capitalize()}" if self.file.fit.kd else "not fitted"


def heading(study, f: DataFile) -> str:
    """Name of the group of a file, or "" where there are no groups."""
    if getattr(study, "together", False):
        return "" if study.grouping == NO_GROUPS else study.group_name(f)
    return study.set_name(f) if getattr(study, "many", False) else ""


def values(study, files: Sequence[DataFile], what: str = "kd") -> list[Value]:
    """One entry per file, in the order of ``files``. Files without a usable Kd have the value NaN."""
    out = []
    skip = shared_start([f.name for f in files])
    many, joined = getattr(study, "many", False), getattr(study, "together", False)
    sets = study.short_sets() if many and joined else {}
    for f in files:
        r, nan = f.fit, float("nan")
        name, group = f.name[skip:], heading(study, f)
        if sets:  # the heading does not tell the day
            name = f"{name} · {sets[study.set_name(f)]}"
        end = (r.ci[0][0] if what == "kd" else r.ka_ci[1]) if r.kd > 0 and r.undetected else nan
        if np.isfinite(end) and end > 0:
            out.append(Value(f, name, float(end), nan, nan, True, group))
        elif not (r.kd > 0 and np.isfinite(r.kd)) or r.undetected:
            out.append(Value(f, name, nan, nan, nan, group=group))
        elif what == "kd":
            out.append(Value(f, name, r.kd, *r.kd_range, group=group))
        else:
            lo, hi = r.ka_total if np.isfinite(r.ka_total[0]) else r.ka_ci
            known = np.isfinite([lo, hi]).all() and hi > lo
            lo, hi = (max(float(lo), 0.0), float(hi)) if known else (nan, nan)
            out.append(Value(f, name, r.ka, lo, hi, group=group))
    return out


APART, COMPACT, LINE = "", "compact", "line"  # files on lines of their own, close together, on one line
CLOSE, GAP = 0.45, 0.5  # compact: distance of the files of a group, and extra space between groups


def columns(rows: Sequence[Value], what: str) -> tuple[list[str], list[list[str]], int]:
    """The values as a table with a column per group, one below the other: (names, rows, files left out).

    This is what Prism calls a column table. A limit is not a measured value and is left out, like
    files without a usable Kd. Without groups the files are the rows, named in the first column.
    """
    known = [r for r in rows if np.isfinite(r.value) and not r.limit]
    out = len(rows) - len(known)
    text = [f"{float(f'{r.value:.6g}'):.15g}" for r in known]  # 1653950 rather than 1.65395e+06
    if not any(r.group for r in rows):
        return ["File", what.capitalize()], [[r.name, t] for r, t in zip(known, text, strict=True)], out
    parts: dict[str, list[str]] = {r.group: [] for r in rows}  # an empty group keeps its column
    for r, t in zip(known, text, strict=True):
        parts[r.group].append(t)
    return list(parts), [list(row) for row in zip_longest(*parts.values(), fillvalue="")], out


def table(rows: Sequence[Value], what: str, log: bool) -> dict:
    """The measured values as Panelwise takes them for a bar graph of its own.

    A column per group, or per file where there are no groups. Limits and files without a usable
    Kd are left out, as in ``columns``; a group without any value keeps its empty column.
    """
    known = [r for r in rows if np.isfinite(r.value) and not r.limit]
    grouped = any(r.group for r in rows)
    parts: dict[str, list[float]] = {r.group or "Other": [] for r in rows} if grouped else {}
    for r in known:
        parts.setdefault((r.group or "Other") if grouped else r.name, []).append(float(f"{r.value:.6g}"))
    return {
        "title": f"{what.capitalize()} values",
        "yTitle": PANELWISE_TITLES[what],
        "log": bool(log),
        "columns": [{"name": name, "values": v} for name, v in parts.items()],
        "leftOut": len(rows) - len(known),
    }


def places(rows: Sequence[Value], layout: str = APART) -> tuple[np.ndarray, list, float]:
    """Where every row stands, the headings of the groups, and the number of lines.

    Compact: the files of a group stand close together, and its heading beside their middle.
    Line: they share one line.
    """
    y, heads, k, before = [], [], 0, ""
    if layout and any(r.group for r in rows):
        at, step = 0.0, 0.0 if layout == LINE else CLOSE
        for group, part in groupby(rows, key=lambda r: r.group):
            here = [at + step * i for i in range(len(list(part)))]
            heads.append(((here[0] + here[-1]) / 2, group))
            y += here
            at = here[-1] + CLOSE + GAP
        return np.array(y), heads, at - GAP - CLOSE + 1
    for r in rows:
        if r.group != before:
            heads.append((k, r.group))
            before, k = r.group, k + 1
        y.append(k)
        k += 1
    return np.array(y, float), heads, k


def missing(rows: Sequence[Value], y, what: str, layout: str = APART) -> list[tuple[float, str]]:
    """What stands in place of the values that do not exist, and where. Compact: once per group."""
    notes = [(r.group, float(k), text) for r, k in zip(rows, y, strict=True) if (text := r.missing(what))]
    if not layout:
        return [(k, text) for _, k, text in notes]
    out = []
    for _, part in groupby(notes, key=lambda n: n[0]):
        _, at, texts = zip(*part, strict=True)
        many = (f"{n} × {t}" if n > 1 else t for t, n in Counter(texts).items())
        out.append((sum(at) / len(at), ", ".join(many)))
    return out


def limits(rows: Sequence[Value], log: bool) -> tuple[float, float]:
    """Ends of the value axis that hold every value and range."""
    known = [r for r in rows if not r.limit and np.isfinite(r.value)]
    if not log and known:
        rows = known  # a limit may be far away and is drawn at the edge
    v = np.array([[r.value, r.lo, r.hi] for r in rows], float).ravel()
    v = v[np.isfinite(v) & (v > 0)]
    if not v.size:
        return (0.1, 1.0) if log else (0.0, 1.0)
    if not log:
        return 0.0, float(v.max()) * 1.06
    # A range that reaches almost to zero must not push everything else to one side
    low = max(v.min(), min(r.value for r in rows if np.isfinite(r.value)) / 30)
    return float(low) / 1.3, float(v.max()) * 1.3


def number(v: float, what: str) -> str:
    if what == "ka":
        return scientific(v)
    return f"{v:,.0f}" if v >= 1000 else f"{v:.4g}"


def limit_text(r: Value, what: str) -> str:
    return f"{'>' if what == 'kd' else '<'} {number(r.value, what)}"


def labels(rows: Sequence[Value], y, heads, what: str, layout: str) -> list[str]:
    """Names at the left. On one line they also say how many files have no value: beside the dots
    there is no room for it."""
    if not (layout and heads):
        return [r.name for r in rows]
    notes = missing(rows, y, what, layout) if layout == LINE else ()
    none = {round(k, 3): text for k, text in notes}
    return [f"{short(t, 30)} ({none[round(k, 3)]})" if round(k, 3) in none else t for k, t in heads]


def medians(rows: Sequence[Value], y) -> dict[str, tuple[float, float, int]]:
    """Of every group: its line, the median of its values and how many there are. A limit counts
    with its number; files without a value are left out. One odd file moves a mean of Kd far away."""
    found: dict[str, list] = {}
    for r, k in zip(rows, y, strict=True):
        if np.isfinite(r.value):
            found.setdefault(r.group, []).append((float(k), r.value))
    return {g: (v[0][0], float(np.median([x for _, x in v])), len(v)) for g, v in found.items()}


def label_limits(rows: Sequence[Value], layout: str) -> list[int]:
    """Rows whose limit gets a number. Several on one line would cover each other."""
    many = Counter(r.group for r in rows if r.limit)
    return [i for i, r in enumerate(rows) if r.limit and (layout != LINE or many[r.group] == 1)]


def figure(rows: Sequence[Value], what: str, bars: bool, log: bool, layout: str = APART, font: str = ""):
    """The plot as a figure, in the font given or the standard one."""
    import matplotlib

    with matplotlib.rc_context(font_settings(font)):
        fig = _figure(rows, what, bars, log, layout)
    fig.font = font
    return fig


def _figure(rows: Sequence[Value], what: str, bars: bool, log: bool, layout: str):
    """Constructs from top to bottom. Limits are open triangles that point away from the known side."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import FuncFormatter, LogLocator, MaxNLocator, NullFormatter

    y, heads, lines = places(rows, layout)
    compact = bool(layout and heads)
    line = compact and layout == LINE
    names = [short(t, 44) for t in labels(rows, y, heads, what, layout)]
    left = 0.6 + 0.15 * max(map(len, names), default=0)
    height = 0.5 * max(lines, 2)
    fw, fh = left + 8.5, height + 1.8
    fig = Figure(figsize=(fw / 2.54, fh / 2.54), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    ax = fig.add_axes([left / fw, 1.4 / fh, 8 / fw, height / fh])
    v, lo, hi = (np.array([getattr(r, k) for r in rows], float) for k in ("value", "lo", "hi"))
    limit = np.array([r.limit for r in rows], bool)
    x0, x1 = limits(rows, log)
    v = np.where(limit, np.minimum(v, x1 if log else 0.985 * x1), v)
    if bars and line:
        at, middle, _ = zip(*medians(rows, y).values(), strict=True) if np.isfinite(v).any() else ((), (), ())
        ax.barh(at, np.subtract(middle, x0), left=x0, height=0.62, color=PALE)
    elif bars:
        ax.barh(y, np.nan_to_num(v), height=0.36 if compact else 0.66, color=np.where(limit, PALE, COLOR))
    ranged = np.isfinite(lo)
    ax.hlines(
        y[ranged],
        np.maximum(lo[ranged], x0),
        hi[ranged],
        color="#222222" if bars and not line else COLOR,
        lw=1.3,
    )
    if line or not bars:
        ax.plot(v[~limit], y[~limit], "o", ms=3.5 if compact and not line else 4.5, color=COLOR,
                mec="white", mew=0.4)  # fmt: skip
    ax.plot(v[limit], y[limit], ">" if what == "kd" else "<", ms=5, mfc="white", mec=COLOR)
    for k, text in () if line else missing(rows, y, what, layout):
        ax.annotate(text, (0, k), (5, 0), xycoords=("axes fraction", "data"),
                    textcoords="offset points", va="center", fontsize=6, color="#666666")  # fmt: skip
    side = -1 if what == "kd" else 1
    for k in label_limits(rows, layout):
        ax.annotate(limit_text(rows[k], what), (v[k], y[k]), (6 * side, 0), textcoords="offset points",
                    ha="right" if side < 0 else "left", va="center", fontsize=7)  # fmt: skip
    ax.set_yticks([k for k, _ in heads] if compact else y, names, fontsize=7)
    ax.set_ylim(lines - 0.4, -0.6)
    for k, text in () if compact else heads:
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
