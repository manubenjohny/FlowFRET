"""Calibration from single-colour, dimer and non-binding (spurious) controls."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy import optimize

from .experiment import Experiment
from .fret import Calibration, compute_channels, ratio_ok, select_cells
from .naming import ACCEPTOR, BACKGROUND, DIMERS, DONOR, RED_ONLY, SPURIOUS
from .stats import prctile, robust_line, trimmean

KD_NON_BINDING = 1e10  # makes free and total concentration equal


class CalibrationError(ValueError):
    """A calibration step cannot run; the message says why."""


def _files(exp: Experiment, category: str, label: str):
    files = [f for f in exp.files[category] if f.events is not None]
    if not files:
        raise CalibrationError(f"Add at least one {label} file first.")
    return files


def background(exp: Experiment) -> None:
    files = _files(exp, BACKGROUND, "Background")
    s, out = exp.settings.calibration, {}
    for ch in ("CFP", "YFP", "FRET"):
        v = np.concatenate([exp.gated(f, ch) for f in files])
        if v.size < 10:
            raise CalibrationError("The background files hold almost no cells after gating.")
        bg = trimmean(v, s.trim_percent)
        out[f"bg_{ch.lower()}"] = bg
        out[f"cut_{ch.lower()}"] = float(prctile(v, s.cutoff_percentile)) - bg
    with_red = [f for f in files if "RED" in f.events]
    if with_red:
        v = np.concatenate([exp.gated(f, "RED") for f in with_red])
        bg = trimmean(v, s.trim_percent)
        exp.cal = replace(exp.cal, bg_red=bg, cut_red=float(prctile(v, s.cutoff_percentile)) - bg)
        exp.say(f"Background: red {bg:.4g}, cutoff {exp.cal.cut_red:.4g}")
    exp.cal = replace(exp.cal, **out)
    if not exp.limits_manual:
        for ch in ("cfp", "yfp", "fret"):
            setattr(exp.limits, f"{ch}_min", max(exp.channel_min(ch.upper()), out[f"cut_{ch}"]))
    exp.finish("background")
    exp.say(
        "Background: CFP {bg_cfp:.4g}, YFP {bg_yfp:.4g}, FRET {bg_fret:.4g}; "
        "cutoffs {cut_cfp:.4g}, {cut_yfp:.4g}, {cut_fret:.4g}".format(**out)
    )


def _line_with_outlier_pass(x, y) -> float:
    """Straight line through all cells, refitted without the largest residuals."""
    for _ in range(2):
        dx = x - x.mean()
        slope = float(dx @ (y - y.mean()) / (dx @ dx))
        r = y - y.mean() - slope * dx
        keep = np.abs(r) <= 1.5 * r.std(ddof=1)
        x, y = x[keep], y[keep]
    return slope


def ratio(exp: Experiment, x, y, classic, x_min, x_max, y_max, name) -> float:
    """Slope of y against x for a single-colour control.

    The default uses expressing cells only and fits y/x against 1/x, so each
    cell counts by its relative error and a background offset cannot tilt it.
    """
    if exp.settings.calibration.robust_ratio:
        ok = np.isfinite(x) & np.isfinite(y) & (x > x_min) & (x < 0.8 * x_max)
        if ok.sum() >= 5:
            r0 = np.median(y[ok] / x[ok])
            if r0 > 0:
                ok &= x * r0 < 0.8 * y_max
        n = int(ok.sum())
        if n >= 20:
            slope, offset = robust_line(1 / x[ok], y[ok] / x[ok])
            if not np.isfinite(slope):
                slope = float(np.median(y[ok] / x[ok]))
            exp.say(f"{name} = {slope:.4g} from {n} expressing cells (offset {offset:.3g})")
            if n < 200:
                exp.say(f"Warning: {name} rests on only {n} expressing cells. Check that control.")
            return slope
        exp.say(
            f"Warning: {name}: only {n} cells above {x_min:.0f}, too few for the robust fit. "
            "Using a line through all cells; treat this value as unreliable."
        )
    if classic.sum() < 3:
        raise CalibrationError(f"{name}: no usable cells in the control file.")
    slope = _line_with_outlier_pass(x[classic], y[classic])
    exp.say(f"{name} = {slope:.4g} (line through all cells)")
    return slope


def _leak(exp: Experiment, files, x_channel: str, y_channel: str) -> tuple[float, int]:
    """Signal in one channel per unit of another, from bright cells of a control."""
    cal = exp.cal
    bg = {"CFP": cal.bg_cfp, "YFP": cal.bg_yfp, "FRET": cal.bg_fret, "RED": cal.bg_red}
    cut = {"CFP": cal.cut_cfp, "YFP": cal.cut_yfp, "RED": cal.cut_red}
    x, y = (np.concatenate([exp.gated(f, ch) for f in files]) - bg[ch] for ch in (x_channel, y_channel))
    ok = x > max(exp.channel_min(x_channel), cut[x_channel])
    ok &= (x < 0.8 * exp.channel_max(x_channel)) & (y < 0.8 * exp.channel_max(y_channel))
    n = int(ok.sum())
    if n < 20:
        return np.nan, n
    slope = robust_line(1 / x[ok], y[ok] / x[ok])[0]
    return float(slope if np.isfinite(slope) else np.median(y[ok] / x[ok])), n


def red(exp: Experiment) -> None:
    """How much red leaks into CFP, YFP and FRET, and how much CFP and YFP into red."""
    usable = lambda c: [f for f in exp.files[c] if f.events is not None and "RED" in f.events]  # noqa: E731
    out: dict[str, float] = {}
    if files := usable(RED_ONLY):
        for ch in ("CFP", "YFP", "FRET"):
            v, n = _leak(exp, files, "RED", ch)
            if not np.isfinite(v):
                raise CalibrationError(f"Only {n} cells of the red-only control are bright enough in red.")
            out[f"red_{ch.lower()}"] = max(v, 0.0)
        if n < 200:
            exp.say(f"Warning: the red correction rests on only {n} red cells. Check that control.")
    elif exp.files[RED_ONLY]:
        raise CalibrationError(
            "The red-only files have no red channel. Choose it under Analysis > Red channel."
        )
    elif not exp.cal.red_leaks():
        exp.say(
            "Warning: there is no red-only control, so red leaking into CFP, YFP and FRET is not corrected."
        )
    if files := usable(ACCEPTOR):
        v, _ = _leak(exp, files, "YFP", "RED")
        out["yfp_red"] = max(v, 0.0) if np.isfinite(v) else 0.0
    if files := usable(DONOR):
        v, _ = _leak(exp, files, "CFP", "RED")
        # The donor also shows in YFP; that part is already in the YFP term
        through, _ = _leak(exp, files, "CFP", "YFP")
        v -= out.get("yfp_red", exp.cal.yfp_red) * through
        out["cfp_red"] = max(v, 0.0) if np.isfinite(v) else 0.0
    if not out:
        raise CalibrationError("No control file has a red channel.")
    exp.cal = replace(exp.cal, **out)
    exp.finish("red")
    c = exp.cal
    exp.say(
        f"Red leaks into CFP {c.red_cfp:.3g}, YFP {c.red_yfp:.3g}, FRET {c.red_fret:.3g}; "
        f"into red leak CFP {c.cfp_red:.3g}, YFP {c.yfp_red:.3g}"
    )


def _pool(exp: Experiment, files):
    c = exp.cal
    return tuple(
        np.concatenate([exp.gated(f, ch) for f in files]) - bg
        for ch, bg in (("CFP", c.bg_cfp), ("YFP", c.bg_yfp), ("FRET", c.bg_fret))
    )


def acceptor(exp: Experiment) -> None:
    """RA1: acceptor signal leaking into the FRET channel."""
    _, y, f = _pool(exp, _files(exp, ACCEPTOR, "Acceptor"))
    m = exp.limits
    ok = (y < m.yfp_max) & (f < m.fret_max)
    exp.cal = replace(exp.cal, ra1=ratio(exp, y, f, ok, m.yfp_min, m.yfp_max, m.fret_max, "RA1"))
    exp.finish("ra")


def donor(exp: Experiment) -> None:
    """RD1 and RD2: donor signal leaking into the FRET and YFP channels."""
    c, y, f = _pool(exp, _files(exp, DONOR, "Donor"))
    m = exp.limits
    ok = (c < m.cfp_max) & (y < m.yfp_max) & (f < m.fret_max)
    rd1 = ratio(exp, c, f, ok, m.cfp_min, m.cfp_max, m.fret_max, "RD1")
    rd2 = ratio(exp, c, y, ok, m.cfp_min, m.cfp_max, m.yfp_max, "RD2")
    exp.cal = replace(exp.cal, rd1=rd1, rd2=rd2)
    exp.rd1_refined = False
    exp.finish("rd")


@dataclass
class DimerCloud:
    """One dimer file in the plane where all dimers fall on one line."""

    name: str
    x: np.ndarray  # YFP direct / CFP direct
    y: np.ndarray  # YFP FRET / CFP direct
    intensity: np.ndarray


def dimer_clouds(exp: Experiment) -> list[DimerCloud]:
    out = []
    for f in _files(exp, DIMERS, "Dimers"):
        c = compute_channels(*select_cells(f.events, exp.cal, exp.limits_for(f), f.mask), exp.cal, 1.0)
        with np.errstate(all="ignore"):
            x, y = c.yfp_direct / c.cfp_direct, c.yfp_fret / c.cfp_direct
        ok = np.isfinite(x) & np.isfinite(y) & (c.cfp_direct != 0)
        out.append(DimerCloud(f.name, x[ok], y[ok], (c.yfp_direct + c.cfp_direct)[ok]))
    return out


def density_mode(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    n, ex, ey = np.histogram2d(x, y, bins=50)
    i, j = np.unravel_index(n.argmax(), n.shape)
    return (ex[i] + ex[i + 1]) / 2, (ey[j] + ey[j + 1]) / 2


def cloud_center(c: DimerCloud, keep: np.ndarray, median: bool) -> tuple[float, float]:
    if keep.sum() < 5:
        keep = np.ones(c.x.size, bool)
        median = True
    if median:
        return float(np.median(c.x[keep])), float(np.median(c.y[keep]))
    return density_mode(c.x[keep], c.y[keep])


def gf_from_centers(centers) -> tuple[float, float]:
    """G and F from the line y = x / G - F through the dimer centres."""
    pts = np.asarray(centers, float)
    if len(pts) < 2 or not np.isfinite(pts).all():
        raise CalibrationError("G and F need at least two dimer files with enough cells.")
    a, b = robust_line(pts[:, 0], pts[:, 1], "fair")
    if not np.isfinite(b) or b == 0:
        raise CalibrationError("The dimer files do not define a line; G and F were not set.")
    return 1 / b, -a


def dimers(exp: Experiment) -> None:
    s = exp.settings.calibration
    centers, other = [], []
    for c in dimer_clouds(exp):
        if c.x.size < 5:
            exp.say(f"Warning: dimer {c.name} has too few cells and was left out.")
            continue
        keep = c.intensity >= prctile(c.intensity, s.dimer_min_percentile)
        centers.append(cloud_center(c, keep, s.dimer_median))
        other.append(cloud_center(c, keep, not s.dimer_median))
    g, f = gf_from_centers(centers)
    g2, _ = gf_from_centers(other)
    if abs(g2 / g - 1) > 0.15:
        used, alt = ("median", "density peak")[:: 1 if s.dimer_median else -1]
        exp.say(
            f"Warning: G depends on how the dimer centres are found: {g:.4g} by {used}, "
            f"{g2:.4g} by {alt}. Check the dimer plot in the G/F window."
        )
    if exp.cal.gf_manual:
        exp.say(
            f"Dimers: kept the manual G = {exp.cal.g:.4g} and F = {exp.cal.f:.4g} "
            f"(the fit gives {g:.4g} and {f:.4g})"
        )
    else:
        exp.cal = replace(exp.cal, g=g, f=f)
        exp.say(f"Dimers: G = {g:.4g}, F = {f:.4g} from {len(centers)} files")
        if g <= 0 or f <= 0:
            exp.say("Warning: G and F should both be positive. Check the dimer files.")
    exp.finish("dimers")


@dataclass
class SpuriousReport:
    """Cells before and after the correction, for the check figure."""

    old: Calibration
    new: Calibration
    before: dict[str, np.ndarray] = field(default_factory=dict)
    after: dict[str, np.ndarray] = field(default_factory=dict)


def _thin(cells, exp: Experiment):
    """An even sample of very large controls; the search below visits them many times."""
    step = -(-cells[0].size // exp.settings.fit.max_cells) or 1
    return tuple(c[::step] for c in cells)


def _shared_slope(pairs) -> float:
    """One slope for all files, each with its own level."""
    xs, ys = [], []
    for x, y in pairs:
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() >= 5:
            xs.append(x[ok] - np.median(x[ok]))
            ys.append(y[ok] - np.median(y[ok]))
    if not xs:
        return 0.0
    return robust_line(np.concatenate(xs), np.concatenate(ys), "fair", intercept=False)[1]


def spurious(exp: Experiment, slopes_only: bool = False) -> SpuriousReport:
    """Use non-interacting pairs to remove apparent FRET.

    RD1 is tuned until E_D extrapolates to zero without acceptor; the slopes
    left over in E_A and E_D, shared with the dimers, become the corrections.
    """
    files = _files(exp, SPURIOUS, "Spurious_FRET")
    if not exp.cal.ready():
        raise CalibrationError("Run Background, RA, RD and Dimers first: this step needs RA1, RD1, G and F.")
    old = exp.cal
    picked = [_thin(select_cells(f.events, old, exp.limits_for(f), f.mask), exp) for f in files]

    def cells(sel, cal):
        c = compute_channels(*sel, cal, KD_NON_BINDING)
        return c.take(ratio_ok(c, exp.limits))

    def pool(cal):
        parts = [cells(p, cal) for p in picked]
        return {k: np.concatenate([getattr(c, k) for c in parts]) for k in ("dfree", "afree", "ea", "ed")}

    flat = replace(old, ea_slope=0.0, ed_slope=0.0)
    report = SpuriousReport(old, old, before=pool(old))
    n_cells = report.before["ea"].size
    if n_cells < 20:
        raise CalibrationError(f"Only {n_cells} usable cells in the Spurious_FRET files.")

    rd1 = old.rd1
    if not slopes_only:

        def intercept(r):
            p = pool(replace(flat, rd1=float(r)))
            return robust_line(p["afree"], p["ed"], "fair")[0]

        for lo, hi in ((0.2, 3.0), (0.05, 20.0)):
            lo, hi = lo * old.rd1, hi * old.rd1
            a, b = intercept(lo), intercept(hi)
            if np.isfinite(a) and np.isfinite(b) and a * b < 0:
                rd1 = optimize.brentq(intercept, lo, hi, xtol=1e-9 * old.rd1)
            else:

                def size(r):
                    v = abs(intercept(r))
                    return v if np.isfinite(v) else 1e6

                rd1 = optimize.minimize_scalar(size, bounds=(lo, hi), method="bounded").x
            rail = 0.01 * (hi - lo)
            if lo + rail < rd1 < hi - rail:
                break
        else:
            raise CalibrationError(
                f"The RD1 search ({lo:.4g} to {hi:.4g}) ended at the edge of its range, so no "
                f"valid RD1 was found. RD1 stays at {old.rd1:.4g}. Check that the Spurious_FRET "
                f"files are the right samples ({n_cells} cells were used)."
            )

    flat = replace(flat, rd1=float(rd1))
    report.after = pool(flat)
    dims = [f for f in exp.files[DIMERS] if f.events is not None]
    sets = [cells(p, flat) for p in picked]
    sets += [cells(_thin(select_cells(f.events, flat, exp.limits_for(f), f.mask), exp), flat) for f in dims]
    sets = [c for c in sets if len(c) >= 10]
    exp.cal = replace(
        flat,
        ea_slope=_shared_slope([(c.dfree, c.ea) for c in sets]),
        ed_slope=_shared_slope([(c.afree, c.ed) for c in sets]),
    )
    report.new = exp.cal
    if slopes_only and exp.spurious_report:  # show the state before the whole correction
        report.old, report.before = exp.spurious_report.old, exp.spurious_report.before
    exp.spurious_report = report
    exp.finish("spurious")
    if not slopes_only and abs(rd1 / old.rd1 - 1) > 1e-6:
        exp.rd1_refined = True
        if exp.status["dimers"] == "done":  # G and F were made with the old RD1
            exp.status["dimers"] = "stale"
    exp.say(
        f"Spurious FRET: RD1 {old.rd1:.4g} -> {rd1:.4g}, E_A slope {exp.cal.ea_slope:.3g}, "
        f"E_D slope {exp.cal.ed_slope:.3g} ({len(files)} spurious and {len(dims)} dimer files)"
    )
    if abs(rd1 / old.rd1 - 1) > 0.05:
        exp.say(
            f"Warning: RD1 from the donor-only and spurious samples differ by "
            f"{100 * abs(rd1 / old.rd1 - 1):.0f}%. Too few expressing donor-only cells is the "
            "usual cause."
        )
    return report
