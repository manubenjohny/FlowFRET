"""Statistics with MATLAB's conventions, so results match the original program."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy import ndimage, special

EPS = np.finfo(float).eps


def prctile(x: np.ndarray, p):
    """MATLAB ``prctile``: sample k of n sits at percentile 100 (k - 0.5) / n."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.full(np.shape(p), np.nan)[()]
    return np.percentile(x, p, method="hazen")


def trimmean(x: np.ndarray, percent: float) -> float:
    """MATLAB ``trimmean``: drop percent/2 of the values from each tail."""
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return np.nan
    k = x.size * percent / 200
    k = int(np.ceil(k - 0.5))  # halves round down
    if k <= 0:
        return float(x.mean())
    x = np.partition(x, [k, x.size - k - 1])
    return float(x[k : x.size - k].mean())


def smooth3(counts: np.ndarray) -> np.ndarray:
    """3 x 3 binomial smoothing with zero padding."""
    k = np.array([1.0, 2.0, 1.0]) / 4
    out = ndimage.convolve1d(counts.astype(float), k, axis=0, mode="constant")
    return ndimage.convolve1d(out, k, axis=1, mode="constant")


def bin_index(v: np.ndarray, lo: float, hi: float, n: int) -> np.ndarray:
    """Zero-based bin of each value; bins are closed on the right, ends clamped."""
    if hi <= lo:
        hi = lo + 1
    return np.clip(np.ceil((v - lo) / (hi - lo) * n), 1, n).astype(np.intp) - 1


def count2d(ix: np.ndarray, iy: np.ndarray, nx: int, ny: int) -> np.ndarray:
    return np.bincount(ix * ny + iy, minlength=nx * ny).reshape(nx, ny).astype(float)


# --- robust weights --------------------------------------------------------
def _bisquare(r):
    return np.where(np.abs(r) < 1, (1 - r * r) ** 2, 0.0)


def _logistic(r):
    r = np.maximum(np.sqrt(EPS), np.abs(r))
    return np.tanh(r) / r


def _fair(r):
    return 1 / (1 + np.abs(r))


WEIGHTS: dict[str, tuple[Callable, float]] = {
    "bisquare": (_bisquare, 4.685),
    "logistic": (_logistic, 1.205),
    "fair": (_fair, 1.4),
}


def mad_sigma(r: np.ndarray, p: int) -> float:
    """Robust scale: median |r| without the p-1 smallest values, over 0.6745."""
    a = np.abs(r)
    skip = max(p, 1) - 1
    m = a.size - skip
    lo, hi = skip + (m - 1) // 2, skip + m // 2
    a = np.partition(a, [lo, hi])
    return float((a[lo] + a[hi]) / 2 / 0.6745)


def robust_line(
    x: np.ndarray, y: np.ndarray, weight: str = "bisquare", intercept: bool = True
) -> tuple[float, float]:
    """Robust straight line by reweighted least squares; returns (intercept, slope).

    Same algorithm as MATLAB ``robustfit``, in closed form for a single
    predictor, so a fit to 100,000 cells takes milliseconds.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    p = 2 if intercept else 1
    if x.size <= p:
        if x.size == 2 and intercept and x[0] != x[1]:
            slope = (y[1] - y[0]) / (x[1] - x[0])
            return float(y[0] - slope * x[0]), float(slope)
        return np.nan, np.nan
    fun, tune = WEIGHTS[weight]

    def solve(w):
        if not intercept:
            return 0.0, float((w * x) @ y / ((w * x) @ x))
        sw = w.sum()
        mx, my = (w @ x) / sw, (w @ y) / sw
        dx = x - mx
        b = float((w * dx) @ (y - my) / ((w * dx) @ dx))
        return float(my - b * mx), b

    if intercept:
        dx = x - x.mean()
        lev = 1 / x.size + dx * dx / (dx @ dx)
    else:
        lev = x * x / (x @ x)
    adj = 1 / np.sqrt(1 - np.minimum(lev, 0.9999))
    tiny = 1e-6 * y.std(ddof=1) or 1.0
    a, b = solve(np.ones_like(x))
    for _ in range(50):
        r = (y - a - b * x) * adj
        w = fun(r / (max(mad_sigma(r, p), tiny) * tune))
        a0, b0 = a, b
        a, b = solve(w)
        tol = np.sqrt(EPS)
        if abs(a - a0) <= tol * max(abs(a), abs(a0)) and abs(b - b0) <= tol * max(abs(b), abs(b0)):
            break
    return a, b


# --- nonlinear least squares ----------------------------------------------
Model = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def _marquardt(model: Model, y, beta, w=None, max_iter=200):
    """Levenberg-Marquardt for a few parameters. ``model`` returns (value, jacobian)."""
    lam = 0.01
    f, jac = model(beta)
    sw = 1.0 if w is None else np.sqrt(w)
    r = (y - f) * sw
    sse = float(r @ r)
    for _ in range(max_iter):
        jw = jac if w is None else jac * sw[:, None]
        h, g = jw.T @ jw, jw.T @ r
        moved = False
        while lam < 1e16:
            d = np.diag(h)
            try:
                step = np.linalg.solve(h + lam * np.diag(np.where(d > 0, d, 1)), g)
            except np.linalg.LinAlgError:
                lam *= 10
                continue
            new = beta + step
            with np.errstate(all="ignore"):  # wild steps are rejected below
                f2, j2 = model(new)
                r2 = (y - f2) * sw
                sse2 = float(r2 @ r2)
            if np.isfinite(sse2) and sse2 <= sse:
                moved = True
                break
            lam *= 10
        if not moved:
            break
        done = (
            np.linalg.norm(step) < 1e-10 * (np.sqrt(EPS) + np.linalg.norm(beta)) or sse - sse2 <= 1e-14 * sse
        )
        beta, r, sse, jac = new, r2, sse2, j2
        lam = max(lam * 0.1, EPS)
        if done:
            break
    return beta


def nlinfit(model: Model, y: np.ndarray, beta0, weight: str | None = None, curves: int = 0):
    """Least-squares or robust fit; returns (beta, 95% confidence intervals).

    With ``weight`` set, residuals are reweighted until the estimate settles,
    as MATLAB ``nlinfit`` does with a robust weight function.

    The intervals of MATLAB assume the same scatter for all points and independent points. With
    ``curves`` they follow from the scatter found instead; ``y`` then holds that many values of
    each cell, one curve after the other, and the values of a cell may be correlated.
    """
    beta = np.atleast_1d(np.asarray(beta0, float)).copy()
    n, p = y.size, beta.size
    beta = _marquardt(model, y, beta)
    f, jac = model(beta)
    r = y - f
    ols = np.sqrt(float(r @ r) / max(n - p, 1))
    if weight is None:
        if curves:
            return beta, _found_intervals(beta, jac, r, np.ones(n), curves)
        return beta, _intervals(beta, jac, ols, n - p)

    fun, tune = WEIGHTS[weight]
    h = np.minimum(_leverage(jac), 0.9999)
    adj = 1 / np.sqrt(1 - h)
    for _ in range(100):
        s = mad_sigma(r * adj, p)
        if not s > 0:
            break
        w = fun(r * adj / (s * tune))
        old = beta
        beta = _marquardt(model, y, beta, w)
        f, jac = model(beta)
        r = y - f
        if np.all(np.abs(beta - old) < 1e-8 * np.maximum(np.abs(beta), np.abs(old))):
            break
    if curves:
        st, d = max(mad_sigma(r * adj, p) * tune, np.finfo(float).tiny), 1e-4
        u = r * adj / st
        slope = ((u + d) * fun(u + d) - (u - d) * fun(u - d)) / (2 * d)
        return beta, _found_intervals(beta, jac, r * adj * fun(u), slope, curves)
    s = _robust_sigma(fun, r * adj, p, mad_sigma(r * adj, p), tune, h)
    s = max(s, np.sqrt((ols**2 * p**2 + s**2 * n) / (p**2 + n)))
    return beta, _intervals(beta, jac, s, n - p)


def _leverage(jac):
    try:
        inv = np.linalg.inv(jac.T @ jac)
    except np.linalg.LinAlgError:
        return np.zeros(len(jac))
    return np.einsum("ij,jk,ik->i", jac, inv, jac)


def _robust_sigma(fun, r, p, s, tune, h):
    """DuMouchel and O'Brien (1989) scale estimate for a robust fit."""
    st = s * tune
    if not st > 0:
        return 0.0
    u, d = r / st, 1e-4
    psi = u * fun(u)
    slope = ((u + d) * fun(u + d) - (u - d) * fun(u - d)) / (2 * d)
    m1 = slope.mean()
    m2 = float(((1 - h) * psi**2).sum() / (r.size - p))
    return float((1 + p / r.size * (1 - m1) / m1) * np.sqrt(m2) * st / m1)


def _found_intervals(beta, jac, psi, slope, curves: int):
    """95% intervals of an M-estimate from the influence of the single cells (sandwich formula)."""
    p, cells = beta.size, len(jac) // curves
    pull = (jac * psi[:, None]).reshape(curves, cells, p).sum(axis=0)
    try:
        inv = np.linalg.inv(jac.T @ (jac * slope[:, None]))
    except np.linalg.LinAlgError:
        return np.full((p, 2), np.nan)
    dof = max(cells - p, 1)
    var = np.diag(inv @ (pull.T @ pull) @ inv.T) * cells / dof
    half = special.stdtrit(dof, 0.975) * np.sqrt(var)
    return np.column_stack([beta - half, beta + half])


def _intervals(beta, jac, sigma, dof):
    """95% intervals; NaN where the data do not determine a parameter."""
    try:
        var = np.diag(np.linalg.inv(jac.T @ jac))
    except np.linalg.LinAlgError:
        return np.full((beta.size, 2), np.nan)
    se = sigma * np.sqrt(np.where(var >= 0, var, np.nan))
    t = special.stdtrit(max(dof, 1), 0.975)
    return np.column_stack([beta - t * se, beta + t * se])
