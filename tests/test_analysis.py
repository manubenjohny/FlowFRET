"""The analysis must return the numbers a synthetic experiment was made with."""

from dataclasses import asdict, replace

import numpy as np
import pytest

from flowfret.core import calibration, example, export, gating, overview, pipeline, uncertainty
from flowfret.core.binding import MODELS
from flowfret.core.experiment import Cancelled
from flowfret.core.fitting import EMAX_ONLY, FREE, KD_ONLY, TOGETHER, FitError, FitResult, fit_cells, fit_mask
from flowfret.core.fret import Calibration, Cells, compute_channels, free_concentrations
from flowfret.core.naming import CONSTRUCTS, classify, sort_order
from flowfret.core.plateaus import shared_plateaus
from flowfret.core.settings import AutoLoadSettings, FitSettings, Settings
from flowfret.core.stats import nlinfit, prctile, robust_line, trimmean
from synth import Truth, experiment


def test_files_are_classified(exp):
    assert {c: len(v) for c, v in exp.files.items()} == {
        "Constructs": 3, "Spurious_FRET": 1, "Dimers": 3, "Donor": 1, "Acceptor": 1,
        "Background": 1, "Red_only": 0
    }  # fmt: skip


@pytest.mark.parametrize("method", ["valley", "classic"])
def test_gates_keep_cells_not_debris(exp, method):
    exp.settings.gating.method = method
    pipeline.auto_gate_all(exp)
    for f in exp.constructs:
        kept = f.events["FSCH"][f.mask]
        assert (kept > 30000).mean() > 0.97
        singles = (f.events["FSCH"] > 30000) & (f.events["FSCA"] / f.events["FSCH"] < 1.7)
        assert (f.mask & singles).sum() > 0.75 * singles.sum()


def test_valley_separates_cells_that_touch_the_debris():
    # Debris is three times denser and the saddle lies above half the cell peak:
    # the rule of the MATLAB program then gates the debris.
    y, x = np.mgrid[0:80, 0:80]
    blob = lambda a, i, s: a * np.exp(-((x - i) ** 2 + (y - i) ** 2) / (2 * s * s))  # noqa: E731
    counts = np.round(blob(300, 8, 6) + blob(100, 24, 8))
    classic = gating.pick_cell_cluster(counts, 0.5)
    valley = gating.pick_cell_cluster_valley(counts, 0.5)
    assert classic[8, 8] and not classic[24, 24]
    assert valley[24, 24] and not valley[8, 8]


def test_calibration_recovers_truth(fitted):
    t, c = Truth(), fitted.cal
    np.testing.assert_allclose([c.bg_cfp, c.bg_yfp, c.bg_fret], t.bg[:3], atol=0.5)
    np.testing.assert_allclose([c.ra1, c.rd1, c.g, c.f], [t.ra1, t.rd1, t.g, t.f], rtol=0.03)
    assert c.rd2 == pytest.approx(t.rd2, abs=0.002)
    assert abs(c.ea_slope) < 1e-7 and abs(c.ed_slope) < 1e-7


def test_repeating_the_calibration_changes_nothing(fitted):
    before = fitted.cal
    pipeline.calibrate(fitted)
    assert fitted.cal == before
    fitted.touch("Donor")
    pipeline.calibrate(fitted)
    assert fitted.cal == before


def test_fits_recover_truth(fitted):
    for f in fitted.constructs:
        want = 40000 if "Mut" in f.name else 8000
        assert f.fit.kd == pytest.approx(want, rel=0.12)
        assert f.fit.ed_max == pytest.approx(0.4, rel=0.08)
        assert f.fit.ea_max == pytest.approx(0.4, rel=0.08)
        assert not f.fit.note


def cells(kd=5000.0, emax=0.4, n=1.0, noise=0.01, size=3000, model="1:1"):
    rng = np.random.default_rng(3)
    nd, na = np.exp(rng.normal(8.8, 1.2, (2, size)))
    fd, fa = MODELS[model].fractions(nd, na, kd, n)
    ed, ea = emax * fd + rng.normal(0, noise, size), emax * fa + rng.normal(0, noise, size)
    d, a = free_concentrations(nd, na, kd, n)
    z = np.zeros(size)
    return Cells(np.arange(size), z, z, z, ea, ed, nd, na, d, a)


@pytest.mark.parametrize(
    "opts",
    [{}, {"kd_from": "both"}, {"kd_from": "ea"}, {"log_kd": True}, {"weights": "balanced"},
     {"weights": "density"}, {"clean_cells": True},
     {"kd_from": "both", "log_kd": True, "weights": "balanced", "clean_cells": True}],
)  # fmt: skip
def test_every_fit_option(opts):
    o = FitSettings(**opts)
    r = fit_cells(cells(), FREE, o)
    assert (r.kd, r.ea_max, r.ed_max) == pytest.approx((5000, 0.4, 0.4), rel=0.08)
    assert r.ci[0, 0] < r.kd < r.ci[0, 1]
    r = fit_cells(cells(), KD_ONLY, o, ea_max=0.4, ed_max=0.4)
    assert r.kd == pytest.approx(5000, rel=0.08) and (r.ea_max, r.ed_max) == (0.4, 0.4)
    r = fit_cells(cells(), EMAX_ONLY, o, kd=5000)
    assert r.kd == 5000 and (r.ea_max, r.ed_max) == pytest.approx((0.4, 0.4), rel=0.05)


@pytest.mark.parametrize("n", [0.5, 2.0])
def test_stoichiometric_model(n):
    c = cells(n=n, model="nD/nA")
    r = fit_cells(c, FREE, FitSettings(model="nD/nA", kd_from="both"), n=n)
    assert (r.kd, r.ea_max, r.ed_max) == pytest.approx((5000, 0.4, 0.4), rel=0.08)


def test_non_binder_and_too_few_cells():
    r = fit_cells(cells(emax=0.0), FREE, FitSettings())
    assert r.undetected and r.quality == "weak" and np.isnan(r.kd_range[0]) and r.ka_ci[0] <= 0 < r.ka_ci[1]
    with pytest.raises(FitError, match="cells to fit"):
        fit_cells(cells(size=3), FREE, FitSettings())


def test_free_concentrations_obey_mass_action():
    nd, na, kd = np.array([10.0, 500, 9000]), np.array([400.0, 500, 20]), 300.0
    for n in (1.0, 0.5, 2.0):
        d, a = free_concentrations(nd, na, kd, n)
        assert (d > 0).all() and (a > 0).all()
        # n sites on the acceptor (n > 1), or 1/n sites on the donor
        sites, partner = (na * n, d) if n >= 1 else (nd / n, a)
        bound = (nd - d) if n >= 1 else (na - a)
        np.testing.assert_allclose((sites - bound) * partner / bound, kd, rtol=1e-9)


def test_edges_belong_to_a_polygon():
    sq = [(0, 0), (4, 0), (4, 4), (0, 4)]
    x, y = np.array([2, 0, 4, 4, 5, -1, 2.0]), np.array([2, 0, 4, 1, 1, 2, 4.0])
    np.testing.assert_array_equal(gating.in_polygon(x, y, sq), [1, 1, 1, 1, 0, 0, 1])
    assert not gating.in_polygon(x, y, [(0, 0), (1, 1)]).any()


def test_statistics():
    assert prctile(np.arange(1.0, 5), 50) == 2.5
    assert trimmean(np.array([*[5.0] * 98, 1e9, -1e9]), 2) == 5
    x = np.arange(100.0)
    y = 3 + 2 * x
    y[::10] += 1000
    np.testing.assert_allclose(robust_line(x, y), (3, 2), atol=1e-3)


def test_changes_make_results_outdated(fitted):
    f = fitted.constructs[0]
    assert not fitted.fit_outdated(f)
    fitted.edit_calibration("rd1", 3.0)
    assert fitted.fit_outdated(f)
    assert fitted.status["dimers"] == "stale" and fitted.status["rd"] == "done"


def test_typed_g_and_f_are_kept(fitted):
    fitted.edit_calibration("g", 0.03)
    fitted.touch("Dimers")
    pipeline.calibrate(fitted)
    assert fitted.cal.g == 0.03
    fitted.edit_calibration("g", 0)
    fitted.touch("Dimers")
    pipeline.calibrate(fitted)
    assert fitted.cal.g == pytest.approx(0.02, rel=0.05)


def test_missing_controls_are_explained(exp):
    exp.remove(list(exp.files["Dimers"]))
    pipeline.auto_gate_all(exp)
    pipeline.calibrate(exp)
    assert any("no Dimers files" in m for m in exp.log)
    with pytest.raises(calibration.CalibrationError, match="Dimers"):
        calibration.dimers(exp)


def test_files_without_a_scatter_channel_or_damaged(tmp_path):
    experiment(tmp_path, n=3000)
    (tmp_path / "Broken.fcs").write_bytes(b"nothing useful")
    from conftest import loaded

    exp = loaded(tmp_path)
    assert len(exp.constructs) == 3
    assert any("Broken" in m for m in exp.log)


def test_long_columns_are_split_without_a_trace(exp, monkeypatch):
    from flowfret.core import blocks

    pipeline.auto_gate_all(exp)
    pipeline.calibrate(exp)
    f = exp.constructs[0]
    whole, mask = exp.cells(f), f.mask
    monkeypatch.setattr(blocks, "BLOCK", 1000)
    exp.apply_gates(f)
    np.testing.assert_array_equal(f.mask, mask)
    split = exp.cells(f)
    np.testing.assert_array_equal(split.index, whole.index)
    np.testing.assert_array_equal(split.ea, whole.ea)
    exp._counts.clear()
    assert exp.n_cells(f) == len(whole)


def test_huge_files_are_fitted_on_a_sample(exp):
    pipeline.auto_gate_all(exp)
    pipeline.calibrate(exp)
    f = exp.constructs[0]
    exp.settings.fit.max_cells = 1500
    pipeline.fit_file(exp, f, FREE)
    assert 700 < f.fit.n_cells <= 1501 and "even sample" in f.fit.options
    assert f.fit.kd == pytest.approx(8000, rel=0.2)


def test_cancel(exp):
    def stop(_a, _t):
        raise Cancelled

    with pytest.raises(Cancelled):
        pipeline.auto_gate_all(exp, stop)


def test_names():
    r = AutoLoadSettings()
    assert classify("Dimers_C5V", r)[0] == "Dimers"
    assert classify("calib_CER", r)[0] == "Donor"
    assert classify("Calib_thing", r) == (None, "calibration file of unknown type")
    assert classify("Calib_ven_sp", r) == ("Spurious_FRET", "also matches Acceptor")
    assert classify("WT-1", r)[0] == CONSTRUCTS
    names = ["10 Min_A-1", "2 Min_A-1", "2 Min_A-2", "2 Min_B-1"]
    assert [names[i] for i in sort_order(names, "construct")] == [
        "2 Min_A-1", "2 Min_A-2", "10 Min_A-1", "2 Min_B-1"]  # fmt: skip


def short_range(kd, seed, emax=0.4, size=250):
    """Few cells that cover only the start of the curve."""
    rng = np.random.default_rng(seed)
    nd, na = np.exp(rng.normal(7.6, 0.8, size)), np.exp(rng.normal(8.4, 0.8, size))
    fd, fa = MODELS["1:1"].fractions(nd, na, kd, 1.0)
    ed, ea = (emax * f + rng.normal(0, 0.02, size) for f in (fd, fa))
    z = np.zeros(size)
    return Cells(np.arange(size), z, z, z, ea, ed, nd, na, *free_concentrations(nd, na, kd))


@pytest.mark.parametrize("kd_from", ["ed", "ea", "both"])
def test_shared_plateau_pins_down_kd(kd_from):
    o = FitSettings(kd_from=kd_from, weights="balanced", clean_cells=True, log_kd=True)
    kds = [3e3, 6e3, 1e4, 2e4, 3e4, 5e3]
    files = [(short_range(k, i), 1.0) for i, k in enumerate(kds)]
    s = shared_plateaus(files, o)
    assert (s.ea_max, s.ed_max) == pytest.approx((0.4, 0.4), rel=0.15)
    assert s.used == 6 and np.isfinite(s.pull).all() and all(0 < e < 0.1 for e in s.error)
    off = lambda mode, *e: np.median([  # noqa: E731
        abs(np.log(fit_cells(c, mode, o, 0, *e).kd / k))
        for (c, _), k in zip(files, kds, strict=True)])  # fmt: skip
    assert off(KD_ONLY, s.ea_max, s.ed_max) < min(0.2, off(FREE) + 0.02)


def test_shared_plateau_shows_the_odd_file():
    o = FitSettings(kd_from="both")
    files = [(short_range(5e3, i), 1.0) for i in range(5)] + [(short_range(3e3, 9, emax=0.8), 1.0)]
    s = shared_plateaus([*files, (cells(size=3), 1.0)], o)
    assert s.used == 6 and np.isnan(s.pull[6])
    assert np.nanargmax(np.abs(s.pull)) == 5 and abs(s.pull[5]) > 0.1
    with pytest.raises(FitError):
        shared_plateaus([(cells(size=3), 1.0)], o)


def test_files_may_keep_a_plateau_of_their_own():
    noisy = lambda kd, i, top: short_range(kd, i, top, 1000)  # noqa: E731
    files = [(noisy(k, i, 0.4), 1.0) for i, k in enumerate([2e3, 4e3, 8e3, 3e4, 5e4])]
    files.append((noisy(2e3, 9, 0.2), 1.0))
    same = shared_plateaus(files, FitSettings(kd_from="both"))
    assert same.ed_max == pytest.approx(0.4, rel=0.1)
    assert {p.ed_max for p in same.own} == {same.ed_max}
    assert [p.differs for p in same.own] == [False] * 5 + [True]
    free = shared_plateaus(files, FitSettings(kd_from="both"), vary=True)
    assert free.own[5].ed_max == pytest.approx(0.2, rel=0.2)
    assert all(p.ed_max == pytest.approx(0.4, rel=0.1) for p in free.own[:5])


@pytest.mark.parametrize("vary", [False, True])
def test_one_plateau_for_all_in_one_step(exp, vary):
    pipeline.auto_gate_all(exp)
    pipeline.calibrate(exp)
    exp.settings.fit.plateaus_vary = vary
    f = exp.constructs[0]
    f.fit.ea_max = f.fit.ed_max = 0.9  # an earlier value plays no part
    assert pipeline.fit_all(exp, TOGETHER) == 3
    for f, kd in zip(exp.constructs, (8000, 8000, 40000), strict=True):
        assert f.fit.mode == KD_ONLY and "shared plateau" in f.fit.options
        assert f.fit.kd == pytest.approx(kd, rel=0.12) and f.fit.ed_max == pytest.approx(0.4, rel=0.06)
        lo, hi = f.fit.kd_range
        assert 0.6 * f.fit.kd < lo < f.fit.kd < hi < 1.7 * f.fit.kd
        assert f.fit.record["shared_plateau"]["files"] == 3
    assert vary or len({f.fit.ed_max for f in exp.constructs}) == 1


def test_files_for_a_shared_plateau_reach_far():
    r = [pipeline.Reach(300, 1e3, 1e3 * (i + 1)) for i in range(12)] + [pipeline.Reach(30, 1e3, 9e4)]
    assert pipeline.far_reaching(r, "ed") == [9, 10, 11]  # not the one with few cells
    assert pipeline.far_reaching([], "ed") == []


def test_settings_of_version_1_keep_the_joint_fit():
    assert Settings.from_dict({"fit": {"joint_kd": True}}).fit.kd_from == "both"
    assert Settings.from_dict({"fit": {"joint_kd": True, "kd_from": "ea"}}).fit.kd_from == "ea"


def test_quality_tells_good_from_doubtful_fits():
    r = fit_cells(cells(), FREE, FitSettings())
    assert r.quality == "good" and np.isnan(r.plateau_effect)
    doubtful = [fit_cells(short_range(3e4, i), FREE, FitSettings()) for i in range(6)]
    assert all(r.quality != "good" and r.note for r in doubtful)
    c = cells()
    c.ea = 0.6 * c.ea  # the two curves no longer tell the same story
    r = fit_cells(c, KD_ONLY, FitSettings(), 0, 0.4, 0.4)
    assert r.quality == "unreliable" and "apart" in r.note
    r = fit_cells(cells(), KD_ONLY, FitSettings(), 0, 0.4, 0.4)
    assert r.quality == "good" and r.plateau_effect > 0.1
    assert fit_cells(cells(), EMAX_ONLY, FitSettings(), 5000).quality == ""


def test_the_range_of_kd_takes_the_calibration_error_once_it_is_known():
    r = fit_cells(cells(), FREE, FitSettings())
    assert r.kd_range == tuple(r.ci[0]) and r.kd_range[0] < r.kd < r.kd_range[1]
    r.kd_total = np.array([1000.0, 90_000.0])
    assert r.kd_range == (1000, 90_000)
    assert np.isnan(type(r)(kd=5000.0).kd_range).all()  # typed


def flat(kd, seed, size=250, noise=0.03):
    """Cells of a weak binder or, for kd = 0, of a pair that does not bind."""
    rng = np.random.default_rng(seed)
    nd, na = np.exp(rng.normal(9.2, 1.0, (2, size)))
    fd, fa = MODELS["1:1"].fractions(nd, na, kd or 1e15, 1.0)
    ed, ea = (0.4 * f + rng.normal(0, noise, size) for f in (fd, fa))
    return Cells(np.arange(size), nd, na, nd, ea, ed, nd, na, *free_concentrations(nd, na, kd or 1e15))


def test_no_binding_is_a_result_and_not_a_bad_fit():
    none = [fit_cells(flat(0, i), KD_ONLY, FitSettings(), 0, 0.4, 0.4) for i in range(10)]
    assert sum(r.undetected and r.quality == "weak" and np.isnan(r.kd_range[0]) for r in none) >= 8
    assert all(r.ka_ci[1] < 1 / 150_000 for r in none)  # an upper limit of Ka
    weak = [fit_cells(flat(3e5, i), KD_ONLY, FitSettings(), 0, 0.4, 0.4) for i in range(10)]
    assert sum(r.weak and not r.undetected for r in weak) >= 8
    assert np.median([r.ka for r in weak]) == pytest.approx(1 / 3e5, rel=0.3)


def test_shaded_range_and_plot_of_all_values(fitted):
    f = fitted.constructs[0]
    x = np.linspace(0, 1e5, 50)
    high, low = export.kd_band(f.fit, "ea", x)  # a small Kd gives the higher curve
    mid = export.fit_curve(f.fit, "ea", x)
    assert (low <= mid).all() and (mid <= high).all() and (low[1:] < high[1:]).all()
    none = replace(f.fit, kd=2e5, ci=((1.5e5, np.inf), *f.fit.ci[1:]))
    assert export.kd_band(none, "ea", x) is None
    limit = overview.Value(f, "none", 1.5e5, np.nan, np.nan, True)
    rows = [*overview.values(fitted, fitted.constructs), limit]
    assert overview.limits(rows, log=False)[1] < 1.5e5 < overview.limits(rows, log=True)[1]
    assert overview.limit_text(limit, "kd") == "> 150,000"
    for what, bars, log in (("kd", False, True), ("kd", True, False), ("ka", False, False)):
        assert len(overview.figure(rows, what, bars, log).axes) == 1


def test_rows_of_several_folders_get_headings(fitted):
    f = fitted.constructs[0]
    rows = [overview.Value(f, n, 1.0, 0.9, 1.1, group=g) for n, g in (("a", "x"), ("b", "x"), ("a", "y"))]
    y, heads, lines = overview.places(rows)
    assert list(y) == [1, 2, 4] and heads == [(0, "x"), (3, "y")] and lines == 5
    assert overview.places([replace(r, group="") for r in rows])[1] == []


def test_ka_belongs_to_kd():
    r = fit_cells(cells(), FREE, FitSettings())
    assert r.quality == "good" and r.ka == pytest.approx(1 / r.kd)
    assert r.ka_ci[0] < r.ka < r.ka_ci[1] and not r.weak


def test_calibration_error_widens_the_ranges(fitted):


    f = fitted.constructs[0]
    before = fitted.cal, dict(fitted.status), f.fit.kd
    assert uncertainty.add_ranges(fitted, fitted.constructs) == len(fitted.constructs)
    lo, hi = f.fit.kd_total
    assert lo < f.fit.ci[0][0] < f.fit.kd < f.fit.ci[0][1] < hi < 2 * f.fit.kd
    assert f.fit.total_from
    assert (fitted.cal, fitted.status, f.fit.kd) == before  # the analysis itself stays


def test_planner_follows_the_number_of_cells():
    from flowfret.core import planner

    few, many = planner.plan(planner.typical_noise(), 8000, 0.4, (50, 1000), (1.0,), FitSettings(), 12)
    assert 1 < many.held < few.held and many.held < many.free


def raw_cells(rng, kd: float, n=2500, spread=0.08):
    """Cells from simulated detector signals, with the scatter and cutoffs of a real measurement."""
    t = example.Truth(kd=kd)
    nd, na = np.exp(rng.normal(9.0, 1.1, (2, n)))
    s = nd + na + kd
    e = t.emax * (s - np.sqrt(s * s - 4 * nd * na)) / 2 / nd
    x = example.signals(rng, t, nd, na, e, np.array([32, 20, 45.0]), spread) - np.array(t.bg[:3])
    x = x[((x > 300) & (x < 2.5e5)).all(axis=1)]
    cal = Calibration(ra1=t.ra1, rd1=t.rd1, rd2=t.rd2, g=t.g, f=t.f)
    return compute_channels(np.arange(len(x)), *x.T, cal, kd)


@pytest.mark.parametrize("mode, kd_from", [(FREE, "ed"), (FREE, "both"), (KD_ONLY, "ea")])
@pytest.mark.parametrize("kd", [3000.0, 30000.0])
def test_fits_are_not_biased(mode, kd_from, kd):
    held = (0.4, 0.4) if mode == KD_ONLY else (0, 0)
    o = FitSettings(kd_from=kd_from)
    fits = [fit_cells(raw_cells(np.random.default_rng(k), kd), mode, o, 0, *held, judge=False)
            for k in range(16)]  # fmt: skip
    assert np.median([r.kd for r in fits]) == pytest.approx(kd, rel=0.07)
    assert sum(r.ci[0][0] < kd < r.ci[0][1] for r in fits) >= 12


def test_cells_below_zero_are_kept():
    c = raw_cells(np.random.default_rng(1), 1e6)
    assert 0.3 < np.mean(c.ed < 0) < 0.6  # hardly any FRET: noise goes both ways
    assert fit_mask(c, FitSettings()).mean() > 0.99
    assert not (c.take(fit_mask(c, FitSettings(weights="density"))).ed <= 0).any()
    c.nd[:5] = -1  # an impossible amount never counts
    for w in ("brightness", "density", "balanced"):
        assert not fit_mask(c, FitSettings(weights=w))[:5].any()


def test_intervals_for_cells_that_count_twice():
    """Two curves with the same noise hold no more information than one."""
    x = np.linspace(1, 10, 400)
    y = 2 * x + np.random.default_rng(1).normal(0, 1, 400)
    _, one = nlinfit(lambda b: (b[0] * x, x[:, None]), y, [1.0], "bisquare", 1)
    xx = np.concatenate([x, x])
    _, two = nlinfit(lambda b: (b[0] * xx, xx[:, None]), np.concatenate([y, y]), [1.0], "bisquare", 2)
    assert np.ptp(two) == pytest.approx(np.ptp(one), rel=0.03)


def test_dim_cells_are_left_out_of_fits(fitted):
    e, f = fitted, fitted.constructs[0]
    least = e.dim_cutoff()
    assert least == pytest.approx(e.cal.cut_fret / e.cal.f / 0.02) and least > 0
    c = e.fit_cells(f)
    assert min(c.nd.min(), c.na.min()) > least and f.fit.n_cells == len(c) <= len(e.cells(f))
    assert f.fit.record["dim_cutoff"] == least
    e.settings.fit.dim_error = 1e-6  # no cell is that bright
    assert len(e.fit_cells(f)) == len(e.cells(f))
    pipeline.fit_file(e, f, FREE)
    assert any("brightness cutoff" in line for line in e.log)
    e.settings.fit.dim_error, e.settings.fit.weights = 0.02, "density"  # as in MATLAB
    assert e.dim_cutoff() == 0


def test_settings_of_earlier_versions_keep_their_weights():
    assert FitSettings.from_saved({"balanced_weights": True}).weights == "balanced"
    old = FitSettings.from_saved({"kd_from": "ea"})
    assert (old.weights, old.dim_error, old.kd_from) == ("density", 0, "ea")
    new = FitSettings(kd_from="both", dim_error=0.03)
    assert FitSettings.from_saved(asdict(new)) == new
    assert Settings.from_dict({"fit": {"balanced_weights": True}}).fit.weights == "brightness"


def test_limit_of_weak_binding_includes_the_calibration():
    r = FitResult(kd=2e5, ea_max=0.4, ed_max=0.4, note="weak binding: x", ka_ci=np.array([1e-6, 9e-6]))
    r.ci[0] = 1 / 9e-6, 1e6
    assert not r.undetected
    r.ka_total = np.array([-1e-5, 2e-5])
    r.kd_total = np.array([5e4, np.nan])
    assert r.undetected and r.kd_above == 5e4 and r.kd_text("{:,.0f}".format) == "> 50,000"
    assert r.ka_range == (-1e-5, 2e-5)


def test_calibration_error_uses_the_settings_of_the_fit(fitted):
    f = fitted.constructs[0]
    uncertainty.add_ranges(fitted, [f])
    before = f.fit.kd_total.copy()
    fitted.settings.fit.kd_from, fitted.settings.fit.weights = "ea", "density"
    uncertainty.add_ranges(fitted, [f])
    np.testing.assert_allclose(f.fit.kd_total, before, rtol=1e-6)
    f.fit.ci[0] = np.nan  # the cells give no range: then there is no total either
    uncertainty.add_ranges(fitted, [f])
    assert not f.fit.has_total and any("no range of Kd" in line for line in fitted.log)
