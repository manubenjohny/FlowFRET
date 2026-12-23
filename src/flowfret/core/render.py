"""Pictures of event clouds, shared by the plots on screen and exported figures.

Events are counted per pixel first, so the time to draw hardly depends on the
number of cells, and changing the look needs no second pass over the events.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache

import numpy as np
from scipy import ndimage, signal

from .settings import PlotSettings

BLUES = ("#84b9f3", "#6aabf1", "#519ced", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
# Smoothing as a fraction of the axis, equal to the MATLAB program's 64 and 50 bins
SMOOTH_DENSITY, SMOOTH_CONTOUR = 0.0133, 0.0246
EDGE = {False: 0.01, True: 0.2}  # outermost contour, plain and X-normalised
ENOUGH = 12  # cells that a column needs to be shown in full when X-normalised
GRID = 160  # cells of the density grid along an axis, at least
FILL_LEVELS, LINE_LEVELS = 12, 6


@lru_cache(maxsize=16)
def colormap(name: str):
    import matplotlib
    from matplotlib.colors import LinearSegmentedColormap

    if name != "blue" and name in matplotlib.colormaps:
        return matplotlib.colormaps[name]
    return LinearSegmentedColormap.from_list("flowfret", BLUES)


def count_pixels(x, y, xlim, ylim, w: int, h: int) -> np.ndarray:
    """Events per pixel, row 0 at the bottom."""
    with np.errstate(all="ignore"):
        fx, fy = (x - xlim[0]) * (w / (xlim[1] - xlim[0])), (y - ylim[0]) * (h / (ylim[1] - ylim[0]))
        ok = (fx >= 0) & (fx < w) & (fy >= 0) & (fy < h)
    flat = fy[ok].astype(np.intp) * w + fx[ok].astype(np.intp)
    return np.bincount(flat, minlength=w * h).reshape(h, w).astype(np.float32)


def density(counts: np.ndarray, norm_x: bool, contour: bool = False) -> np.ndarray:
    """Smoothed density on a coarse grid, 0 to 1.

    With ``norm_x`` every column is divided by its own peak, which shows where the
    cells lie at each concentration however few there are. Columns with hardly any
    cells fade out, so a single cell does not look like a peak.
    """
    h, w = counts.shape
    sy, sx = max(1, h // GRID), max(1, w // GRID)
    d = np.add.reduceat(np.add.reduceat(counts, np.arange(0, h, sy), 0), np.arange(0, w, sx), 1)
    s = SMOOTH_CONTOUR if contour else SMOOTH_DENSITY
    across = s * w / sx
    d = ndimage.gaussian_filter(d, (s * h / sy, across), mode="nearest")
    if not d.max() > 0:
        return d
    if norm_x:
        near = d.sum(axis=0) * 2 * np.sqrt(np.pi) * across  # cells that shape a column
        top = d.max(axis=0)
        return d / np.where(top > 0, top, 1) * np.clip(near / ENOUGH, 0, 1)
    return d / d.max()


def _at_pixels(grid: np.ndarray, shape, on: np.ndarray) -> np.ndarray:
    """Grid values, interpolated, at the pixels marked in ``on``."""
    h, w = shape
    rows, cols = np.nonzero(on)
    sy, sx = max(1, h // GRID), max(1, w // GRID)
    at = np.array([(rows + 0.5) / sy - 0.5, (cols + 0.5) / sx - 0.5])
    return ndimage.map_coordinates(grid, at, order=1, mode="nearest")


def _disc(size: float) -> np.ndarray:
    """A dot of the given diameter in pixels, with soft edges."""
    n = int(np.ceil(max(size, 1.0))) | 1
    r = np.hypot(*np.mgrid[-(n // 2) : n // 2 + 1, -(n // 2) : n // 2 + 1])
    return np.clip(max(size, 1.0) / 2 + 0.5 - r, 0, 1).astype(np.float32)


def _ink(counts: np.ndarray, opacity: float, size: float) -> np.ndarray:
    """Optical depth of overlapping dots: n dots of opacity a cover 1 - (1 - a)^n."""
    disc = _disc(size)
    cover = signal.oaconvolve(counts, disc, mode="same") if disc.size > 1 else counts
    cover = np.where(cover > 1e-3, cover, 0)
    return cover * -np.log1p(-min(opacity, 0.9999))


def paint(counts: Sequence[np.ndarray], colors: Sequence[tuple], look: PlotSettings,
          scale: float = 1.0) -> np.ndarray:  # fmt: skip
    """RGBA picture of one or more clouds, given their events per pixel.

    One cloud is coloured by density. Several keep one colour each and mix where
    they overlap, so the order of the files does not decide what is visible.
    ``scale`` is pixels per screen point, for the dot size.
    """
    h, w = counts[0].shape
    out = np.zeros((h, w, 4), np.uint8)
    opacity = look.opacity if look.style == "dots" else look.density_opacity
    if not opacity > 0:
        return out
    single = len(counts) == 1
    if look.style == "contours":
        if not single:  # filled areas would hide each other: main draws the outlines
            return out
        everywhere = np.ones((h, w), bool)
        d = _at_pixels(density(counts[0], look.norm_x, contour=True), (h, w), everywhere).reshape(h, w)
        on = d > EDGE[look.norm_x]
        step = np.minimum(np.floor(d[on] * FILL_LEVELS), FILL_LEVELS - 1) / (FILL_LEVELS - 1)
        out[on] = colormap(look.colormap)(step, bytes=True)
        out[on, 3] = round(255 * opacity)
        return out
    total, mix = np.zeros((h, w), np.float32), np.zeros((h, w, 3), np.float32)
    for c, color in zip(counts, colors, strict=True):
        if not c.any():
            continue
        ink = _ink(c, opacity, look.dot_size * scale)
        on = ink > 0
        rgb = np.asarray(color, np.float32)[:3]
        if look.style == "density":
            d = _at_pixels(density(c, look.norm_x), (h, w), on)
            d = d if look.norm_x else np.sqrt(d)  # keeps thin regions apart in colour
            if single:
                rgb = colormap(look.colormap)(d)[:, :3].astype(np.float32) * 255
            else:
                ink[on] *= 0.08 + 0.92 * d
        total[on] += ink[on]
        mix[on] += ink[on][:, None] * rgb
    on = total > 0
    out[on, :3] = np.clip(mix[on] / total[on][:, None], 0, 255)
    out[on, 3] = 255 * -np.expm1(-total[on])
    return out


def over(top: np.ndarray, below: np.ndarray) -> np.ndarray:
    """One picture laid on another."""
    a, b = top[..., 3:] / 255.0, below[..., 3:] / 255.0
    alpha = a + b * (1 - a)
    rgb = (top[..., :3] * a + below[..., :3] * b * (1 - a)) / np.where(alpha > 0, alpha, 1)
    return np.concatenate([rgb, 255 * alpha], axis=2).round().astype(np.uint8)


def contour_lines(counts: np.ndarray, xlim, ylim, norm_x: bool) -> list[np.ndarray]:
    """Outlines of equal density as (n, 2) arrays in axis units."""
    from contourpy import contour_generator

    d = density(counts, norm_x, contour=True)
    if not d.max() > 0:
        return []
    h, w = counts.shape
    sy, sx = max(1, h // GRID), max(1, w // GRID)
    gx = xlim[0] + (np.arange(d.shape[1]) + 0.5) * sx / w * (xlim[1] - xlim[0])
    gy = ylim[0] + (np.arange(d.shape[0]) + 0.5) * sy / h * (ylim[1] - ylim[0])
    gen = contour_generator(gx, gy, d)
    levels = np.arange(1, LINE_LEVELS + 1) / (LINE_LEVELS + 1)
    return [line for v in levels for line in gen.lines(v) if len(line) > 3]
