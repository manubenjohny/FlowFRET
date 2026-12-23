"""Pictures of clouds: opacity adds up, densities are what they claim to be."""

import numpy as np
import pytest

from flowfret.core import render
from flowfret.core.settings import PlotSettings

BLACK = (0, 0, 0)


def test_overlapping_dots_add_up():
    counts = np.zeros((40, 40), np.float32)
    counts[10, 10], counts[30, 30] = 1, 3
    a = render.paint([counts], [BLACK], PlotSettings(opacity=0.25, dot_size=5))[..., 3] / 255
    assert a[10, 10] == pytest.approx(0.25, abs=0.01)
    assert a[30, 30] == pytest.approx(1 - 0.75**3, abs=0.01)
    assert a[20, 20] == 0 and a[10, 12] > 0


def test_file_order_does_not_matter():
    rng = np.random.default_rng(1)
    c = [rng.poisson(0.3, (50, 50)).astype(np.float32) for _ in range(2)]
    colors = [(255, 0, 0), (0, 0, 255)]
    one = render.paint(c, colors, PlotSettings()).astype(int)
    two = render.paint(c[::-1], colors[::-1], PlotSettings()).astype(int)
    assert np.abs(one - two).max() <= 1


def test_x_normalised_density_shows_sparse_columns():
    rng = np.random.default_rng(2)
    x = np.concatenate([rng.uniform(0, 0.4, 50_000), rng.uniform(0.6, 1, 500)])
    y = rng.normal(0.5, 0.05, x.size)
    counts = render.count_pixels(x, y, (0, 1), (0, 1), 320, 320)
    plain, normalised = render.density(counts, False), render.density(counts, True)
    left, right = slice(20, 55), slice(105, 150)
    assert plain[:, right].max() < 0.05
    assert normalised[:, right].max(axis=0).min() > 0.9 and normalised[:, left].max(axis=0).min() > 0.9
    assert abs(normalised[:, right].mean(axis=1).argmax() / 160 - 0.5) < 0.05


def test_single_cells_are_no_peaks():
    counts = np.zeros((320, 320), np.float32)
    counts[160, 40:120] = 50
    counts[200, 260] = 1
    d = render.density(counts, True, contour=True)
    assert d[:, 40].max() > 0.9 and d[:, 130].max() < render.EDGE[True]


def test_contour_lines_surround_the_peak():
    rng = np.random.default_rng(3)
    x, y = rng.normal(5, 1, 50_000), rng.normal(0.3, 0.1, 50_000)
    counts = render.count_pixels(x, y, (0, 10), (-0.2, 0.8), 400, 300)
    lines = render.contour_lines(counts, (0, 10), (-0.2, 0.8), False)
    assert len(lines) >= render.LINE_LEVELS
    for line in lines:
        assert np.allclose(line.mean(axis=0), (5, 0.3), atol=(0.4, 0.05))


@pytest.mark.parametrize("style", ["dots", "density", "contours"])
@pytest.mark.parametrize("files", [1, 2])
def test_nothing_to_draw(style, files):
    empty = [np.zeros((30, 20), np.float32)] * files
    assert not render.paint(empty, [BLACK] * files, PlotSettings(style=style)).any()
    assert render.contour_lines(empty[0], (0, 1), (0, 1), True) == []
