"""Tables and publication figures."""

from __future__ import annotations

import csv
import math
import os
import re
from collections.abc import Sequence
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from . import render, samples
from .binding import MODELS
from .experiment import DataFile, Experiment
from .fitting import FitResult
from .fret import CELL_COLUMNS, RED_FIELDS
from .settings import FigureSettings, PlotSettings
from .study import Study

SUMMARY = (
    "Data_set", "File", "Kd", "Kd_lo", "Kd_hi", "Ka", "Ka_lo", "Ka_hi", "Kd_total_lo", "Kd_total_hi",
    "EAmax", "EAmax_lo", "EAmax_hi", "EDmax", "EDmax_lo", "EDmax_hi", "nD_nA", "Cells", "Fit", "Model",
    "Options", "Outdated",
)  # fmt: skip


def summary(exp: Study | Experiment, files: Sequence[DataFile]) -> tuple[list[str], list[list]]:
    """One row per file. Values are numbers or text; unknown numbers are NaN.

    Without detectable binding Kd is unknown and Kd_lo is the value it must exceed.
    The labels of the sample table follow the file name.
    """
    rows = []
    labels = samples.fields(files)
    for f in files:
        r = f.fit
        cells = exp.n_cells(f) if f.events is not None and exp.ready(f) else math.nan
        values = []
        kd = math.nan if r.undetected else float(r.kd)
        for v, ci in zip((kd, r.ea_max, r.ed_max), r.ci, strict=True):
            values += [float(v), float(ci[0]), float(ci[1])]
        values[3:3] = [r.ka, *map(float, r.ka_ci), *map(float, r.kd_total)]
        outdated = "yes" if exp.fit_outdated(f) else ""
        rows.append(
            [
                exp.set_name(f),
                f.name,
                *(f.labels.get(k, "") for k in labels),
                *values,
                r.n,
                cells,
                r.mode,
                r.model,
                r.options,
                outdated,
            ]
        )
    return [*SUMMARY[:2], *labels, *SUMMARY[2:]], rows


def scientific(v: float) -> str:
    """1.25e-05 as people write it."""
    if not np.isfinite(v):
        return ""
    if v == 0 or 0.01 <= abs(v) < 1e4:
        return f"{v:.3g}"
    digits, power = f"{v:.2e}".split("e")
    raised = str(int(power)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{digits} × 10{raised}"


def cell_text(v) -> str:
    if isinstance(v, str):
        return v
    return "" if not math.isfinite(v) else f"{v:.6g}"


def to_tsv(header, rows) -> str:
    return "\n".join("\t".join(map(cell_text, r)) for r in [header, *rows])


def write_table(path: str | Path, header, rows) -> None:
    """CSV, or tab-separated text for .tsv and .txt. The BOM makes Excel read UTF-8."""
    path = Path(path)
    delimiter = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=delimiter)
        w.writerow(header)
        w.writerows([cell_text(v) for v in r] for r in rows)


def parameters(exp: Study | Experiment) -> tuple[list[str], list[list]]:
    """Calibration and channel limits, one column per data set."""

    def column(e: Experiment) -> dict[str, float]:
        cal = {k: float(v) for k, v in asdict(e.cal).items()}
        return cal | {f"limit_{k}": v for k, v in e.limits.to_dict().items()}

    columns = [column(e) for e in exp.sets]
    if not any(c[k] for c in columns for k in RED_FIELDS):
        columns = [{k: v for k, v in c.items() if k not in RED_FIELDS} for c in columns]
    header = ["parameter", *(e.name or "value" for e in exp.sets)]
    return header, [[k, *(c[k] for c in columns)] for k in columns[0]]


def write_cells(exp: Study | Experiment, files: Sequence[DataFile], path: str | Path) -> int:
    """Every analysed cell of the given files, plus ``<name>_parameters`` beside it.

    ``event`` is the row number in the source file, from 0.
    """
    path = Path(path)
    delimiter = "\t" if path.suffix.lower() in (".tsv", ".txt") else ","
    total = 0
    with open(path, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.writer(fh, delimiter=delimiter)
        red = any(f.events and "RED" in f.events for f in files)
        w.writerow(["data_set", "file", "event", *CELL_COLUMNS[1:], *(["red"] if red else [])])
        for f in files:
            c = exp.cells(f)
            total += len(c)
            for a in range(0, len(c), 100_000):
                cols = [getattr(c, k)[a : a + 100_000].tolist() for k in CELL_COLUMNS]
                if red:
                    rows = c.index[a : a + 100_000]
                    seen = "RED" in f.events
                    cols.append((exp.owner(f).red(f, rows) if seen else np.full(rows.size, np.nan)).tolist())
                w.writerows(
                    [exp.set_name(f), f.name, i, *(f"{v:.6g}" for v in r)]
                    for i, *r in zip(*cols, strict=True)
                )
    side = path.with_name(f"{path.stem}_parameters{path.suffix}")
    write_table(side, *parameters(exp))
    return total


# --- figures ----------------------------------------------------------------
ON_SCREEN = "As on screen"
STYLES: dict[str, dict] = {  # name -> changes to the plot settings
    ON_SCREEN: {},
    "Black dots": {"style": "dots", "opacity": 1.0},
    "Transparent dots": {"style": "dots"},
    "Binned medians": {"style": "dots", "opacity": 0.0, "medians": True},
    "Density dots": {"style": "density"},
    "X-normalised density dots": {"style": "density", "norm_x": True},
    "Filled contours": {"style": "contours"},
    "X-normalised contours": {"style": "contours", "norm_x": True},
    "Density dots + contour lines": {"style": "density", "lines": True},
    "Binned medians + X-normalised contours": {
        "style": "dots", "opacity": 0.0, "medians": True, "lines": True, "norm_x": True},
}  # fmt: skip


def look_of(plot: PlotSettings, style: str | PlotSettings) -> PlotSettings:
    """Plot settings for a named style; only "As on screen" keeps overlays and the log axis."""
    if isinstance(style, PlotSettings):
        return style
    if style == ON_SCREEN:
        return plot
    plain = {"norm_x": False, "lines": False, "medians": False, "log_x": False}
    return replace(plot, **{**plain, **STYLES[style]})


SIDES = {
    "ea": (r"$D_\mathrm{free}$ (a.u.)", r"$E_\mathrm{A}$"),
    "ed": (r"$A_\mathrm{free}$ (a.u.)", r"$E_\mathrm{D}$"),
}
FIT_COLOR = FigureSettings.fit_color
FONTS = ("Arial", "Helvetica", "Times New Roman", "DejaVu Sans")
DOT = 0.3  # size of a dot in a figure to its size on screen
MAX_PIXELS = 150e6  # of a PNG or TIFF: 0.6 GB while it is written
DRAW_LIMIT = 1_000_000


def binned(x, y, kd) -> tuple[np.ndarray, np.ndarray]:
    """Median of the cells between evenly spaced occupancies of a 1:1 curve."""
    f = np.arange(0.015, 1.0, 0.03)
    edges = np.concatenate([[0], kd * f / (1 - f)])
    ok = np.isfinite(x) & np.isfinite(y) & (x >= 0) & (y >= -0.04)
    x, y = x[ok], y[ok]
    where = np.digitize(x, edges) - 1
    pts = [
        (np.median(x[where == k]), np.median(y[where == k]))
        for k in range(len(edges) - 1)
        if (where == k).any()
    ]
    return tuple(np.array(pts).T) if pts else (np.empty(0), np.empty(0))


def fit_curve(r: FitResult, side: str, x: np.ndarray) -> np.ndarray | None:
    """A fitted curve against free partner, or None without a fit."""
    top = r.ea_max if side == "ea" else r.ed_max
    if not (r.kd > 0 and top > 0):
        return None
    ed, ea = MODELS.get(r.model, MODELS["1:1"]).curves(x, r.kd, r.n)
    return top * (ea if side == "ea" else ed)


def kd_band(r: FitResult, side: str, x: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The curves for the ends of the 95% range of Kd, with the plateaus as fitted."""
    lo, hi = r.kd_range
    if not (r.kd > 0 and hi == hi):
        return None
    curves = [fit_curve(replace(r, kd=max(k, 1e-3 * r.kd)), side, x) for k in (lo, hi)]
    return None if curves[0] is None else (curves[0], curves[1])


def fonts() -> list[str]:
    """The fonts for figures that this computer has."""
    from matplotlib import font_manager

    have = {f.name for f in font_manager.fontManager.ttflist}
    return [f for f in FONTS if f in have]


def font_settings(name: str) -> dict:
    """matplotlib settings that write text and symbols such as E_A in one font."""
    if name == "DejaVu Sans" or name not in fonts():
        return {}
    symbols = {"mathtext.rm": name, "mathtext.it": f"{name}:italic", "mathtext.bf": f"{name}:bold"}
    return {"font.family": name, "mathtext.fontset": "custom", **symbols}


def thin_axes(ax, look: FigureSettings | None = None) -> None:
    """Left and bottom axis with thin lines. Call it last: it styles the ticks in use."""
    from matplotlib.markers import MarkerStyle

    look = look or FigureSettings()
    ends = {"capstyle": "round", "joinstyle": "round"} if look.round_ends else {}
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ax.spines.values():
        spine.set(linewidth=look.axis_line, **ends)
    ax.tick_params(which="both", width=look.axis_line)
    if not look.round_ends:
        return
    for axis in (ax.xaxis, ax.yaxis):
        for tick in axis.get_major_ticks(len(axis.get_majorticklocs())):
            line = tick.tick1line
            line.set_marker(MarkerStyle(line.get_marker(), capstyle="round"))


def draw(ax, exp, f: DataFile, side: str, style: str | PlotSettings, xlim, ylim,
         dpi: float = 0, figure: FigureSettings | None = None, dot: float = DOT,
         limit: int = DRAW_LIMIT) -> None:  # fmt: skip
    """One file. The cells are a picture; lines, medians and text stay vectors."""
    from matplotlib.collections import LineCollection
    from matplotlib.ticker import FuncFormatter, MaxNLocator, MultipleLocator

    look, figure = look_of(exp.settings.plot, style), figure or FigureSettings()
    dpi = dpi or figure.dpi
    c = exp.cells(f, limit=limit)
    x, y = (c.dfree, c.ea) if side == "ea" else (c.afree, c.ed)
    scaled = np.log10 if look.log_x else np.asarray
    if look.log_x:
        first = xlim[0] if xlim[0] > 0 else xlim[1] / 1e4
        xlim = (float(np.log10(first)), float(np.log10(xlim[1])))
    wide, high = ax.get_position().size * ax.figure.get_size_inches()
    w, h = round(wide * dpi), round(high * dpi)
    with np.errstate(all="ignore"):
        counts = render.count_pixels(scaled(x), y, xlim, ylim, w, h)
    picture = render.paint([counts], [(25, 25, 25)], look, dpi / 72 * dot)
    ax.imshow(picture, extent=(*xlim, *ylim), origin="lower", aspect="auto", interpolation="none")
    if look.lines:
        lines = render.contour_lines(counts, xlim, ylim, look.norm_x)
        ax.add_collection(LineCollection(lines, colors="#333333", linewidths=0.5))
    if look.medians:
        kd = f.fit.kd if f.fit.kd > 0 else exp.settings.fit.default_kd
        mx, my = binned(x, y, kd)
        with np.errstate(all="ignore"):
            ax.plot(scaled(mx), my, "o", ms=3, mfc="#ffffff", mec="#191919", mew=0.8)
    grid = np.linspace(xlim[0] if look.log_x else max(xlim[0], 0), xlim[1], 500)
    ys = fit_curve(f.fit, side, 10**grid if look.log_x else grid)
    band = kd_band(f.fit, side, 10**grid if look.log_x else grid) if look.kd_band else None
    if band is not None:
        ax.fill_between(grid, *band, color=figure.fit_color, alpha=0.22, lw=0)
    if ys is not None and figure.fit_line > 0:
        ends = "round" if figure.round_ends else "butt"
        ax.plot(grid, ys, color=figure.fit_color, lw=figure.fit_line, solid_capstyle=ends)
    ax.set(xlim=xlim, ylim=ylim)
    fits = int(wide * 2.54 / (1.3 * figure.number_size / 7))  # numbers side by side
    ax.xaxis.set_major_locator(MaxNLocator(min(max(fits, 2), 6), integer=look.log_x))
    for axis, step, (a, b) in ((ax.xaxis, figure.x_step, xlim), (ax.yaxis, figure.y_step, ylim)):
        if step > 0 and 1 <= (b - a) / step <= 40 and not (look.log_x and axis is ax.xaxis):
            axis.set_major_locator(MultipleLocator(step))
    text = (lambda v, _: f"$10^{{{v:g}}}$") if look.log_x else (lambda v, _: f"{v:,.0f}")
    ax.xaxis.set_major_formatter(FuncFormatter(text))
    ax.set_xlabel(SIDES[side][0], fontsize=figure.label_size)
    ax.set_ylabel(SIDES[side][1], fontsize=figure.label_size)
    ax.tick_params(direction="out", labelsize=figure.number_size, length=figure.tick_length)
    thin_axes(ax, figure)


def _grid(cols: int, rows: int, look: FigureSettings, title: str = ""):
    """Figure with axes of a fixed physical size; returns (figure, axes row by row)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    w, h = look.width, look.height
    k = max(look.label_size / 8, look.number_size / 7)  # larger text needs more room
    left, right, dx, bottom, dy = (k * v for v in (1.8, 0.8, 2.0, 1.4, 1.8))
    top = k * (1.8 if title else 0.9)
    fw = left + cols * w + (cols - 1) * dx + right
    fh = bottom + rows * h + (rows - 1) * dy + top
    fig = Figure(figsize=(fw / 2.54, fh / 2.54), dpi=150, facecolor="white")
    FigureCanvasAgg(fig)
    if title:
        fig.text(
            0.5,
            1 - 0.6 * k / fh,
            title,
            ha="center",
            va="center",
            fontsize=look.label_size + 1,
            weight="bold",
        )
    axes = [
        fig.add_axes([(left + c * (w + dx)) / fw, 1 - (top + (r + 1) * h + r * dy) / fh, w / fw, h / fh])
        for r in range(rows)
        for c in range(cols)
    ]
    return fig, axes


def short(name: str, limit: int = 34) -> str:
    """Keep both ends of a long name: replicates differ at the end."""
    return name if len(name) <= limit else f"{name[: limit // 2 - 1]}…{name[-(limit // 2) :]}"


def shared_start(names: list[str]) -> int:
    """Length of a long beginning that all names have, up to a separator. Lists leave it
    out, because the part that tells the files apart would not fit."""
    if len(names) < 2:
        return 0
    start = os.path.commonprefix(names)
    cut = max(start.rfind(c) for c in "-_ ") + 1
    return cut if cut >= 10 and all(len(n) > cut for n in names) else 0


def file_name(name: str) -> str:
    """A name without the characters that file names cannot have."""
    return re.sub(r'[<>:"/\\|?*]', "_", name)


def for_programs(look: FigureSettings) -> FigureSettings:
    """The same with a font other programs have. DejaVu Sans comes with FlowFRET and is rarely installed."""
    other = look.font == "DejaVu Sans" and "Arial" in fonts()
    return replace(look, font="Arial") if other else look


def figure_file(exp, f: DataFile, style: str | PlotSettings, xlim, ylim, figure=None, sides=tuple(SIDES),
                **options):  # fmt: skip
    """E_A and E_D of one file side by side, or one of them. Sizes and lines are in the settings
    under "figure"."""
    import matplotlib

    look = figure or exp.settings.figure
    with matplotlib.rc_context(font_settings(look.font)):
        fig, axes = _grid(len(sides), 1, look)
        for ax, side in zip(axes, sides, strict=True):
            draw(ax, exp, f, side, style, xlim, ylim, figure=look, **options)
        if look.names:
            axes[0].set_title(
                short(exp.label(f), 60 if len(sides) > 1 else 34), fontsize=look.label_size, loc="left"
            )
    fig.font, fig.quality = look.font, look.dpi
    return fig


def figure_all(exp, files: Sequence[DataFile], side: str, style: str | PlotSettings, xlim, ylim,
               progress=None, figure: FigureSettings | None = None, total: int = 0, **options):  # fmt: skip
    """One panel per file. ``total`` stands in the title when only some of them are drawn."""
    import matplotlib

    look = figure or exp.settings.figure
    n = len(files)
    cols = n if n <= 3 else math.ceil(math.sqrt(n))
    with matplotlib.rc_context(font_settings(look.font)):
        title = f"{SIDES[side][1]} – {total or n} files" if look.names else ""
        fig, axes = _grid(cols, math.ceil(n / cols), look, title)
        for k, f in enumerate(files):
            if progress:
                progress(k / n, f"Drawing {k + 1} of {n}")
            draw(axes[k], exp, f, side, style, xlim, ylim, figure=look, **options)
            folder = f"\n{short(exp.set_name(f))}" if getattr(exp, "many", False) else ""
            if look.names:
                axes[k].set_title(short(f.name) + folder, fontsize=look.number_size)
        for ax in axes[n:]:
            ax.remove()
    fig.font, fig.quality = look.font, look.dpi
    return fig


def pixels(fig, dpi: float) -> np.ndarray:
    """A figure as an RGBA picture, for the screen."""
    import matplotlib

    with matplotlib.rc_context(font_settings(getattr(fig, "font", ""))):
        fig.set_dpi(dpi)
        fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())


def save_figure(fig, path: str | Path) -> None:
    """PDF, SVG, PNG or TIFF by file ending. Every format is compressed without loss."""
    import matplotlib

    dpi = min(getattr(fig, "quality", 600), math.sqrt(MAX_PIXELS / math.prod(fig.get_size_inches())))
    options = (
        {"pil_kwargs": {"compression": "tiff_lzw"}} if Path(path).suffix.lower() in (".tif", ".tiff") else {}
    )

    # Text stays editable in Illustrator and Inkscape
    with matplotlib.rc_context(
        {"pdf.fonttype": 42, "svg.fonttype": "none"} | font_settings(getattr(fig, "font", ""))
    ):
        fig.savefig(path, dpi=dpi, **options)
