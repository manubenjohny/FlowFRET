"""Scatter gates: polygon tests, automatic gates and the consensus gate."""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from scipy.spatial import ConvexHull, QhullError

from .blocks import map_blocks
from .settings import GatingSettings
from .stats import bin_index, count2d, prctile, smooth3
from .store import Events

AUTO_MAX_EVENTS = 30_000

Polygon = np.ndarray  # n x 2 vertices, not repeated at the end


class GateError(ValueError):
    """No gate could be found; the message says why."""


def as_polygon(points) -> Polygon | None:
    """Clean a vertex list: finite, open, at least three points; otherwise None."""
    if points is None:
        return None
    p = np.asarray(points, float).reshape(-1, 2)
    p = p[np.isfinite(p).all(axis=1)]
    if len(p) > 1 and (p[0] == p[-1]).all():
        p = p[:-1]
    return p if len(p) >= 3 else None


def inside(x: np.ndarray, y: np.ndarray, poly) -> np.ndarray:
    """True for points inside or on the edge of the polygon."""
    out = np.zeros(len(x), bool)
    poly = as_polygon(poly)
    if poly is None:
        return out
    (x0, y0), (x1, y1) = poly.min(axis=0), poly.max(axis=0)
    x, y = np.asarray(x, float), np.asarray(y, float)
    near = np.flatnonzero((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
    px, py = x[near], y[near]
    odd, edge = np.zeros(near.size, bool), np.zeros(near.size, bool)
    for (ax, ay), (cx, cy) in zip(poly, np.roll(poly, -1, axis=0), strict=True):
        cross = (cx - ax) * (py - ay) - (cy - ay) * (px - ax)
        odd ^= ((ay > py) != (cy > py)) & ((cross > 0) == (cy > ay))
        on = cross == 0
        if on.any():
            edge |= (
                on
                & (px >= min(ax, cx)) & (px <= max(ax, cx))
                & (py >= min(ay, cy)) & (py <= max(ay, cy))
            )  # fmt: skip
    out[near] = odd | edge
    return out


def in_polygon(x: np.ndarray, y: np.ndarray, poly) -> np.ndarray:
    """``inside`` for columns of any length, in blocks."""
    parts = list(map_blocks(lambda s: inside(x[s], y[s], poly), len(x)))
    return np.concatenate(parts) if parts else np.zeros(0, bool)


def gate_mask(events: Events, panels, gates) -> np.ndarray | None:
    """Events inside every drawn gate; None when there is nothing to apply."""
    active = [
        (events[xr], events[yr], poly)
        for (xr, yr), poly in zip(panels, gates, strict=False)
        if poly is not None and xr in events and yr in events
    ]
    if not active:
        return None

    def block(s: slice) -> np.ndarray:
        keep = np.ones(s.stop - s.start, bool)
        for x, y, poly in active:  # later gates only look at what is left
            keep[keep] = inside(x[s][keep], y[s][keep], poly)
        return keep

    parts = list(map_blocks(block, events.n))
    return np.concatenate(parts) if parts else np.zeros(0, bool)


def simplify(poly: Polygon, max_vertices: int) -> Polygon:
    """Drop the vertex closest to the line through its neighbours until few remain."""
    poly = np.asarray(poly, float)
    while len(poly) > max_vertices:
        a, b = np.roll(poly, 1, axis=0), np.roll(poly, -1, axis=0)
        v, w = b - a, poly - a
        length = np.hypot(v[:, 0], v[:, 1])
        with np.errstate(all="ignore"):
            cost = np.abs(v[:, 0] * w[:, 1] - v[:, 1] * w[:, 0]) / length
        cost[length == 0] = 0
        poly = np.delete(poly, int(np.argmin(cost)), axis=0)
    return poly


def two_means(pts: np.ndarray) -> np.ndarray:
    """Two-cluster k-means started along the long axis of the cloud.

    The fixed start makes gates reproducible; a random start would not.
    """
    mid = pts.mean(axis=0)
    _, vec = np.linalg.eigh(np.cov(pts.T))
    t = (pts - mid) @ vec[:, -1]
    c = mid + np.outer([-1, 1], vec[:, -1]) * t.std()
    lab = np.zeros(len(pts), int)
    for i in range(100):
        d = ((pts[:, None] - c) ** 2).sum(axis=2)
        new = d.argmin(axis=1)
        if i and (new == lab).all():
            break
        lab = new
        for k in (0, 1):
            if (lab == k).any():
                c[k] = pts[lab == k].mean(axis=0)
    return lab


def pick_cell_cluster(counts: np.ndarray, threshold: float) -> np.ndarray:
    """Cell cluster on a smoothed (x, y) density grid.

    Debris is often the densest spot. Every distinct density peak becomes a
    candidate, and of the substantial ones the peak at highest scatter wins.
    """
    nx, ny = counts.shape
    peak = counts.max()
    local = ndimage.maximum_filter(counts, size=7, mode="constant", cval=-np.inf)
    seeds = np.argwhere((counts >= local) & (counts >= 0.002 * peak) & (counts >= 3))
    seeds = seeds[np.argsort(-counts[tuple(seeds.T)], kind="stable")][:15]
    taken = np.zeros_like(counts, bool)
    gx, gy = (np.arange(nx) + 0.5) / nx, (np.arange(ny) + 0.5) / ny
    found = []
    for i, j in seeds:
        lab, _ = ndimage.label(counts >= threshold * counts[i, j])
        region = lab == lab[i, j]
        if taken[region].any():
            continue  # shoulder of a higher peak
        taken[i, j] = True
        w = np.where(region, counts, 0)
        mass = w.sum()
        far = np.hypot(w.sum(axis=1) @ gx, w.sum(axis=0) @ gy) / mass
        found.append((region, mass, far, i >= nx - 2 or j >= ny - 2))
    if not found:
        lab, _ = ndimage.label(counts >= threshold * peak)
        return lab == lab[np.unravel_index(counts.argmax(), counts.shape)]
    big = max(m for _, m, _, _ in found) * 0.10
    ok = [f for f in found if f[1] >= big and not f[3]] or [f for f in found if f[1] >= big]
    return max(ok, key=lambda f: f[2])[0]


def pick_cell_cluster_valley(counts: np.ndarray, threshold: float) -> np.ndarray:
    """Cell cluster on a smoothed (x, y) density grid, split at density valleys.

    The original rule merges cells into the debris spot when the density between
    them stays above half the height of the cell cluster, which is common in
    dense samples. Here a peak is a cluster of its own when the density dips on
    the way to any higher peak, and its region ends at that dip.
    """
    nx, ny = counts.shape
    smooth = ndimage.gaussian_filter(counts, 1.5, mode="constant")
    peak = smooth.max()
    local = ndimage.maximum_filter(smooth, size=7, mode="constant", cval=-np.inf)
    seeds = np.argwhere((smooth >= local) & (smooth >= 0.01 * peak))
    seeds = seeds[np.argsort(-smooth[tuple(seeds.T)], kind="stable")][:15]
    gx, gy = (np.arange(nx) + 0.5) / nx, (np.arange(ny) + 0.5) / ny
    found = []
    for r, (i, j) in enumerate(seeds):
        top = smooth[i, j]
        higher = seeds[:r]
        lo, hi = 0.0, top  # highest level that still joins this peak to a higher one
        for _ in range(12) if r else ():
            mid = (lo + hi) / 2
            lab, _ = ndimage.label(smooth >= mid)
            if (lab[tuple(higher.T)] == lab[i, j]).any():
                lo = mid
            else:
                hi = mid
        if r and top - hi < max(0.1 * top, np.sqrt(top)):
            continue  # no real dip: part of a higher peak
        # The region must also stop where lower neighbours begin; the threshold does that.
        lab, _ = ndimage.label(smooth >= max(threshold * top, hi if r else 0.0))
        region = lab == lab[i, j]
        w = np.where(region, smooth, 0)
        mass = w.sum()
        far = np.hypot(w.sum(axis=1) @ gx, w.sum(axis=0) @ gy) / mass
        found.append((region, mass, far, i >= nx - 2 or j >= ny - 2))
    big = max(m for _, m, _, _ in found) * 0.10
    ok = [f for f in found if f[1] >= big and not f[3]] or [f for f in found if f[1] >= big]
    return max(ok, key=lambda f: f[2])[0]


def auto_gate(events: Events, panel: int, gates: list, s: GatingSettings) -> Polygon:
    """Propose a gate for one panel, given the gates already set on earlier panels."""
    xr, yr = s.panels[panel]
    if xr not in events or yr not in events:
        raise GateError(f"the file has no {xr} / {yr} channels")
    pick = np.unique(np.linspace(0, events.n - 1, min(events.n, AUTO_MAX_EVENTS)).round())
    pick = pick.astype(np.intp)
    keep = np.ones(pick.size, bool)
    for (a, b), poly in list(zip(s.panels, gates, strict=False))[:panel]:
        if poly is not None and a in events and b in events:
            keep &= in_polygon(events[a][pick], events[b][pick], poly)
    x, y = events[xr][pick][keep].astype(float), events[yr][pick][keep].astype(float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 100:
        raise GateError("fewer than 100 cells are left by the earlier gates")

    if panel == 0 and s.method == "valley":
        # Saturated and stray events would squeeze the clusters into a few bins
        inside = (x < prctile(x, 98)) & (y < prctile(y, 98))
        x, y = x[inside], y[inside]
    ix, iy = bin_index(x, x.min(), x.max(), s.bins), bin_index(y, y.min(), y.max(), s.bins)
    raw = count2d(ix, iy, s.bins, s.bins)
    counts = smooth3(smooth3(raw))
    if panel == 0 and s.method == "valley":
        cluster = pick_cell_cluster_valley(raw, s.threshold)
    elif panel == 0:
        cluster = pick_cell_cluster(counts, s.threshold)
    else:
        lab, n = ndimage.label(counts >= s.threshold * counts.max())
        cluster = lab == 1 + np.argmax(np.bincount(lab.ravel(), minlength=n + 1)[1:])
    sel = cluster[ix, iy]
    if sel.sum() < 3:
        raise GateError("the main cluster is too small")
    pts = np.column_stack([x[sel], y[sel]])
    eps = np.finfo(float).eps

    # A thin bridge can join debris to the cells: split in two and, when one half
    # sits clearly further from the origin, keep that one.
    if len(pts) >= 30:
        sd = np.maximum(pts.std(axis=0, ddof=1), eps)
        lab = two_means(pts / sd)
        if 0 < lab.sum() < len(lab):
            far = [np.hypot(*pts[lab == k].mean(axis=0)) for k in (0, 1)]
            hi = int(far[1] > far[0])
            if far[hi] >= 1.5 * far[1 - hi] and (lab == hi).sum() >= 10:
                pts = pts[lab == hi]
    r2 = (((pts - np.median(pts, axis=0)) / np.maximum(pts.std(axis=0, ddof=1), eps)) ** 2).sum(1)
    core = pts[r2 <= prctile(r2, 98)]
    poly = simplify(_hull(core if len(core) >= 3 else pts), s.max_vertices)
    mid = poly.mean(axis=0)
    return mid + s.expand * (poly - mid)


def _hull(pts: np.ndarray) -> Polygon:
    try:
        return pts[ConvexHull(pts).vertices]
    except (QhullError, ValueError) as e:
        raise GateError("the cluster has no area") from e


def consensus_gates(per_file: list[list], s: GatingSettings) -> tuple[list, list[str]]:
    """One robust gate per panel from every file's own gates.

    Files whose automatic gate landed on debris form a second group of polygon
    centres; that group is left out. Returns (gates, messages).
    """
    gates, log = [], []
    kept = None  # files that agreed on the first panel
    for k in range(len(s.panels)):
        have = [(i, g[k]) for i, g in enumerate(per_file) if k < len(g) and g[k] is not None]
        if not have:
            gates.append(None)
            continue
        if k and kept is not None:
            same = [h for h in have if h[0] in kept]
            if len(same) >= 3:
                have = same
        if len(have) >= 4:
            c = np.array([p.mean(axis=0) for _, p in have])
            c = c / np.maximum(c.std(axis=0, ddof=1), np.finfo(float).eps)
            lab = two_means(c)
            size = np.bincount(lab, minlength=2)
            keep = None
            if size.min() > 0:
                far = [np.hypot(*c[lab == j].mean(axis=0)) for j in (0, 1)]
                if k == 0 and size.min() >= 0.25 * len(have) and max(far) >= 1.5 * min(far):
                    keep = int(np.argmax(far))  # two real groups: the lower one is debris
                elif size.max() >= 1.5 * size.min():
                    keep = int(np.argmax(size))
            if keep is not None:
                log.append(
                    f"Consensus gate {k + 1}: left out {size[1 - keep]} of {len(have)} files "
                    "whose own gate disagreed"
                )
                have = [h for h, j in zip(have, lab, strict=True) if j == keep]
                if k == 0:
                    kept = {i for i, _ in have}
        poly = simplify(_hull(np.vstack([p for _, p in have])), s.max_vertices)
        mid = poly.mean(axis=0)
        d = poly - mid
        gates.append(mid + np.where(d >= 0, 1.5, 1.1) * d)  # leans away from debris
    return gates, log
