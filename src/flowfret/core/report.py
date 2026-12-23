"""A PDF report of a whole analysis: data, gates, calibration, fits and settings."""

from __future__ import annotations

import textwrap
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from .. import __version__
from . import calibration, export, render
from .experiment import Experiment, Progress, no_progress
from .fitting import QUALITY
from .naming import ACCEPTOR, CATEGORIES, DONOR
from .settings import PlotSettings
from .stats import prctile
from .study import Study

A4 = (8.27, 11.69)
DPI = 220
COLORS = {
    "good": "#2e7d4f",
    "weak": "#4a5f7a",
    "no binding": "#4a5f7a",
    "check": "#b26a00",
    "unreliable": "#b3261e",
}
PER_PAGE = 5  # constructs


def write(
    study: Study | Experiment, path: str | Path, title: str = "", progress: Progress = no_progress
) -> Path:
    import matplotlib
    from matplotlib.backends.backend_pdf import PdfPages

    path = Path(path)
    files = [f for f in study.constructs if f.events is not None and study.ready(f)]
    with matplotlib.rc_context({"pdf.fonttype": 42, "font.size": 8}), PdfPages(path) as pdf:
        pages = _Pages(pdf)
        progress(0.02, "Writing the summary")
        _cover(pages, study, title or path.stem)
        _results(pages, study)
        for k, e in enumerate(study.sets):
            progress(0.05 + 0.15 * k / len(study.sets), f"Drawing the calibration {e.name}")
            if e.all_files():
                _calibration(pages, e)
        for k in range(0, len(files), PER_PAGE):
            progress(0.2 + 0.75 * k / max(len(files), 1), f"Drawing file {k + 1} of {len(files)}")
            _curves(pages, study, files[k : k + PER_PAGE])
        _settings(pages, study)
        info = pdf.infodict()
        info["Title"], info["Creator"] = title or path.stem, f"FlowFRET {__version__}"
    progress(1.0, "Done")
    return path


class _Pages:
    def __init__(self, pdf):
        self.pdf, self.n = pdf, 0

    def new(self, heading: str):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        fig = Figure(figsize=A4, facecolor="white")
        FigureCanvasAgg(fig)
        fig.text(0.08, 0.955, heading, fontsize=14, weight="bold", va="top")
        return fig

    def add(self, fig) -> None:
        self.n += 1
        fig.text(0.92, 0.025, str(self.n), ha="right", fontsize=7, color="#666666")
        fig.text(0.08, 0.025, f"FlowFRET {__version__}", fontsize=7, color="#666666")
        self.pdf.savefig(fig, dpi=DPI)

    def table(self, heading: str, header, rows, widths, colors=None) -> None:
        """Rows over as many pages as needed. ``colors``: text colour per (row, column)."""
        edges = 0.08 + 0.84 * np.concatenate([[0], np.cumsum(widths)]) / sum(widths)
        size = 55
        for a in range(0, max(len(rows), 1), size):
            fig = self.new(heading + (" (continued)" if a else ""))
            y = 0.905
            for x, text in zip(edges, header, strict=False):
                fig.text(x, y, text, fontsize=7.5, weight="bold", va="center")
            _rule(fig, y - 0.008)
            for r, row in enumerate(rows[a : a + size], a):
                y -= 0.0152
                for c, (x, text) in enumerate(zip(edges, row, strict=False)):
                    color = (colors or {}).get((r, c), "#222222")
                    fig.text(x, y, str(text), fontsize=7, va="center", color=color)
            self.add(fig)


def _rule(fig, y: float) -> None:
    from matplotlib.lines import Line2D

    fig.add_artist(Line2D([0.08, 0.92], [y, y], color="#999999", lw=0.6))


def _number(v: float, digits: int = 3) -> str:
    if not np.isfinite(v):
        return ""
    return f"{v:,.0f}" if abs(v) >= 1000 else f"{v:.{digits}g}"


def _kd(t) -> str:
    if t.undetected and t.kd:
        return f"> {_number(t.ci[0][0])}"
    return _number(t.kd) if t.kd else "–"


def _cover(pages: _Pages, study, title: str) -> None:
    fig = pages.new(title)
    fits = [f.fit for f in study.constructs if f.fit.kd]
    grades = Counter(r.quality for r in fits if r.quality)
    lines = [
        f"Report made {datetime.now():%d %B %Y, %H:%M} with FlowFRET {__version__}",
        f"{len(study.sets)} data set{'s' if len(study.sets) != 1 else ''}, {len(study.all_files())} files, "
        f"{len(study.constructs)} constructs, {len(fits)} with a Kd",
    ]
    y = 0.915
    for t in lines:
        fig.text(0.08, y, t, fontsize=9, color="#444444")
        y -= 0.02
    y -= 0.01
    texts = ("The two curves agree and Kd is well determined",
             "Little or no binding, which is a result: use Ka and its limits",
             "Look at the plot before using this Kd",
             "Do not use this Kd as it is")  # fmt: skip
    for q, text in zip(QUALITY, texts, strict=True):
        fig.text(0.08, y, f"{grades.get(q, 0)} {q}", fontsize=10, color=COLORS[q], weight="bold")
        fig.text(0.27, y, text, fontsize=9)
        y -= 0.022
    outdated = sum(study.fit_outdated(f) for f in study.constructs)
    if outdated:
        fig.text(0.08, y, f"{outdated} results are outdated: gates, limits or calibration changed after "
                 "the fit.", fontsize=9, color=COLORS["unreliable"])  # fmt: skip
        y -= 0.022
    held = sum(r.mode == "Kd Only" for r in fits)
    if held:
        fig.text(0.08, y, f"{held} Kd values were fitted with held plateaus. The quality "
                 "assumes that those are right; Kd changes with them.", fontsize=9)  # fmt: skip
        y -= 0.022
    y -= 0.02
    fig.text(0.08, y, "Data sets", fontsize=11, weight="bold")
    for e in study.sets:
        files = e.all_files()
        if not files:
            continue
        y -= 0.026
        dates = sorted({f.events.info.get("date", "") for f in files if f.events} - {""})
        when = f", acquired {', '.join(dates[:3])}" if dates else ""
        fig.text(0.08, y, f"{e.name or 'Data set'}{when}", fontsize=9, weight="bold")
        parts = [f"{len(e.files[c])} {c.replace('_', ' ')}" for c in CATEGORIES if e.files[c]]
        fig.text(0.08, y - 0.015, ", ".join(parts), fontsize=8)
        y -= 0.02
        if y < 0.1:
            break
    pages.add(fig)


def _results(pages: _Pages, study) -> None:
    rows, colors, ranges = [], {}, set()
    names = [study.label(f) for f in study.constructs]
    skip = export.shared_start(names)
    for r, f in enumerate(study.constructs):
        t = f.fit
        total = bool(np.isfinite(t.kd_total[0]))
        lo, hi = t.kd_total if total else t.ci[0]
        interval = f"{_number(lo)} to {_number(hi)}" if np.isfinite([lo, hi]).all() and hi > lo else ""
        ranges |= {total} if interval else set()
        ka = [export.scientific(v) for v in (t.ka, *(t.ka_total if total else t.ka_ci))]
        name = export.short(names[r][skip:], 30)
        cells = f"{study.n_cells(f):,}" if f.events and study.ready(f) else ""
        rows.append([name, _kd(t), interval, ka[0] if t.kd else "", f"{ka[1]} to {ka[2]}" if ka[1] else "",
                     _number(t.ea_max), _number(t.ed_max), cells,
                     t.verdict if t.quality else t.mode])  # fmt: skip
        if t.quality:
            colors[r, 8] = COLORS[t.quality]
    kind = "with calibration" if ranges == {True} else "95% interval"
    header = ["Construct", "$K_d$ (a.u.)", kind, "$K_a$ (1/a.u.)", kind, r"$E_\mathrm{A,max}$",
              r"$E_\mathrm{D,max}$", "Cells", "Result"]  # fmt: skip
    title = f"Results: {export.short(names[0][:skip], 44)}…" if skip else "Results"
    pages.table(title, header, rows, (34, 10, 18, 13, 26, 8, 8, 7, 12), colors)
    notes = [(study.label(f), f.fit.note) for f in study.constructs if f.fit.note]
    _text(pages, "Remarks on fits", [f"{export.short(n, 60)}: {t}" for n, t in notes])


def _cloud(ax, x, y, look: PlotSettings, xlabel: str, ylabel: str) -> None:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = np.asarray(x[ok], float), np.asarray(y[ok], float)
    if x.size < 5:
        ax.set_axis_off()
        return
    lims = [(min(0.0, float(prctile(v, 0.5))), float(prctile(v, 99.5)) * 1.1 or 1.0) for v in (x, y)]
    box = ax.get_position()
    w, h = round(box.width * A4[0] * DPI), round(box.height * A4[1] * DPI)
    counts = render.count_pixels(x, y, *lims, w, h)
    ax.imshow(render.paint([counts], [(25, 25, 25)], look, DPI / 72 * 0.5),
              extent=(*lims[0], *lims[1]), origin="lower", aspect="auto", interpolation="none")  # fmt: skip
    ax.set(xlim=lims[0], ylim=lims[1])
    ax.set_xlabel(xlabel, fontsize=7.5)
    ax.set_ylabel(ylabel, fontsize=7.5)
    ax.tick_params(labelsize=6)
    ax.ticklabel_format(style="sci", scilimits=(-2, 4))
    for t in (ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()):
        t.set_fontsize(6)
    ax.spines[["top", "right"]].set_visible(False)


def _calibration(pages: _Pages, e: Experiment) -> None:
    fig = pages.new(f"Gates and calibration{f': {e.name}' if e.name else ''}")
    look = PlotSettings(style="density", colormap="jet", dot_size=2)
    plain = PlotSettings(style="dots", opacity=0.3, dot_size=2)
    spots = lambda row, n: [fig.add_axes([0.1 + k * 0.295, 0.735 - row * 0.235, 0.215, 0.145])  # noqa: E731
                            for k in range(n)]  # fmt: skip
    shown = next((f for f in e.all_files()[::1] if f.events and not f.events.pregated), None)
    panels = e.settings.gating.panels[:3]
    if shown:
        fig.text(0.08, 0.905, f"Gates, shown on {export.short(shown.name, 70)}: {shown.n_gated:,} of "
                 f"{shown.n_events:,} events kept", fontsize=8.5)  # fmt: skip
        step = max(1, shown.n_events // 100_000)
        for ax, (a, b), k in zip(spots(0, len(panels)), panels, range(3), strict=False):
            _cloud(ax, shown.events[a][::step], shown.events[b][::step], look, a, b)
            gate = shown.gates[k] if k < len(shown.gates) else None
            if gate is not None:
                ring = np.vstack([gate, gate[:1]])
                ax.plot(ring[:, 0], ring[:, 1], color="black", lw=1.2)
    axes, c = spots(1, 3), e.cal
    fig.text(0.08, 0.67, "Controls", fontsize=8.5)
    for ax, category, x, y, slope, name in (
        (axes[0], ACCEPTOR, "YFP", "FRET", c.ra1, "$R_{A1}$"),
        (axes[1], DONOR, "CFP", "FRET", c.rd1, "$R_{D1}$"),
    ):
        files = [f for f in e.files[category] if f.events is not None]
        if not files:
            ax.set_axis_off()
            continue
        bg = {"CFP": c.bg_cfp, "YFP": c.bg_yfp, "FRET": c.bg_fret}
        xs, ys = (np.concatenate([e.gated(f, ch) for f in files]) - bg[ch] for ch in (x, y))
        step = max(1, xs.size // 100_000)
        _cloud(ax, xs[::step], ys[::step], plain, x, y)
        if slope and ax.axison:
            top = ax.get_xlim()[1]
            lim = ax.get_ylim()
            ax.plot([0, top], [0, slope * top], color=export.FIT_COLOR, lw=1.2)
            ax.set_ylim(lim)
        ax.set_title(f"{category}: {name} = {slope:.4g}", fontsize=7.5)
    _dimers(axes[2], e)
    rows = [[k, *map(_number5, v)] for k, *v in _calibration_rows(e)]
    y = 0.4
    fig.text(0.08, y, "Calibration values", fontsize=8.5)
    for k, row in enumerate(rows):
        fig.text(0.08 + 0.42 * (k % 2), y - 0.02 - 0.017 * (k // 2), row[0], fontsize=8, color="#555555")
        fig.text(0.3 + 0.42 * (k % 2), y - 0.02 - 0.017 * (k // 2), row[1], fontsize=8)
    pages.add(fig)


def _number5(v: float) -> str:
    return f"{v:.5g}"


def _calibration_rows(e: Experiment) -> list[tuple[str, float]]:
    _, rows = export.parameters(e)
    return [(_label(k), v) for k, v in rows if k != "gf_manual"]


def _label(name: str) -> str:
    """``bg_cfp`` as "Background CFP"."""
    words = {"bg": "background", "cut": "cutoff", "ea": "EA", "ed": "ED"}
    upper = ("cfp", "yfp", "fret", "ra1", "rd1", "rd2", "g", "f")
    if name.startswith("limit_n"):
        return "Limit ND/NA max" if "nd_na" in name else "Limit NA/ND max"
    text = " ".join(w.upper() if w in upper else words.get(w, w) for w in name.split("_"))
    return text[0].upper() + text[1:]


def _dimers(ax, e: Experiment) -> None:
    try:
        clouds = [d for d in calibration.dimer_clouds(e) if d.x.size >= 5] if e.cal.g else []
    except calibration.CalibrationError:
        clouds = []
    if not clouds:
        ax.set_axis_off()
        return
    s = e.settings.calibration
    pts = [calibration.cloud_center(d, d.intensity >= prctile(d.intensity, s.dimer_min_percentile),
                                    s.dimer_median) for d in clouds]  # fmt: skip
    x, y = np.array(pts).T
    ax.plot(x, y, "o", ms=4, color="#333333")
    grid = np.array([min(0.0, x.min()), x.max() * 1.1])
    ax.plot(grid, grid / e.cal.g - e.cal.f, color=export.FIT_COLOR, lw=1.2)
    ax.set_xlabel("YFP direct / CFP direct", fontsize=7.5)
    ax.set_ylabel("YFP FRET / CFP direct", fontsize=7.5)
    ax.set_title(f"Dimers: G = {e.cal.g:.4g}, F = {e.cal.f:.4g}", fontsize=7.5)
    ax.tick_params(labelsize=6)
    ax.spines[["top", "right"]].set_visible(False)


def _curves(pages: _Pages, study, files) -> None:
    fig = pages.new("Binding curves")
    for r, f in enumerate(files):
        c = study.cells(f, limit=export.DRAW_LIMIT)
        y = 0.79 - r * 0.172
        t = f.fit
        fig.text(0.08, y + 0.122, export.short(study.label(f), 70), fontsize=8.5, weight="bold")
        value = f"$K_d$ {'' if t.undetected else '= '}{_kd(t)}" if t.kd else "not fitted"
        mark = f"{value}   {t.verdict}"
        fig.text(0.92, y + 0.122, mark, fontsize=8.5, ha="right",
                 color=COLORS.get(t.quality, "#222222"))  # fmt: skip
        for k, (side, x) in enumerate((("ea", c.dfree), ("ed", c.afree))):
            ax = fig.add_axes([0.12 + k * 0.44, y, 0.36, 0.108])
            x = x[np.isfinite(x)]
            top = float(prctile(x, 99.5)) * 1.1 if x.size else 1.0
            export.draw(ax, study, f, side, "Density dots", (0, top or 1.0), (-0.1, 0.8), dpi=DPI)
    pages.add(fig)


def _settings(pages: _Pages, study) -> None:
    lines = []
    for section, values in study.settings.to_dict().items():
        if section in ("plot", "storage"):
            continue
        lines.append(section.upper())
        lines += [f"    {k}: {v}" for k, v in values.items()]
    _text(pages, "Settings", lines)
    warnings = [t for t in getattr(study, "log", []) if "Warning: " in t]
    _text(pages, "Warnings in the log", warnings[-200:])


def _text(pages: _Pages, heading: str, lines: list[str]) -> None:
    out = []
    for t in lines:
        pad = " " * (len(t) - len(t.lstrip()) + 4)
        out += textwrap.wrap(t, 118, subsequent_indent=pad, break_long_words=True) or [""]
    for a in range(0, len(out), 62):
        fig = pages.new(heading + (" (continued)" if a else ""))
        # Dollar signs in names would start a formula
        text = "\n".join(out[a : a + 62]).replace("$", r"\$")
        fig.text(0.08, 0.915, text, fontsize=7.5, va="top", linespacing=1.45)
        pages.add(fig)
