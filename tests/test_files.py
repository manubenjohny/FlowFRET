"""Projects, exports, settings and files of the MATLAB program."""

import csv
import json
import re
import shutil
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.io import savemat

import conftest
import synth
from flowfret import cli
from flowfret.core import binding, checks, example, export, legacy, pipeline, project, report, store
from flowfret.core.fret import Calibration, FitRegion
from flowfret.core.history import History
from flowfret.core.settings import FigureSettings, Settings
from flowfret.core.study import Study


def same(a, b):
    a, b = a.sets[0], b.sets[0]
    assert a.cal == b.cal and a.limits == b.limits and a.status == b.status
    assert a.settings == b.settings
    assert [f.name for f in a.all_files()] == [f.name for f in b.all_files()]
    for f, g in zip(a.all_files(), b.all_files(), strict=True):
        assert (f.uid, f.category, f.n_gated) == (g.uid, g.category, g.n_gated)
        np.testing.assert_array_equal(f.fit.ci, g.fit.ci)
        assert (f.fit.kd, f.fit.ea_max, f.fit.note) == (g.fit.kd, g.fit.ea_max, g.fit.note)
        assert not b.fit_outdated(g)


@pytest.mark.parametrize("embed", [False, True])
def test_project_round_trip(fitted, tmp_path, embed):
    f = fitted.constructs[0]
    f.region = FitRegion(ea=np.array([[0, -1], [1e6, -1], [1e6, 1.0]]))
    f.fit_signature = fitted.signature(f)
    path = project.save(fitted, tmp_path / "x", embed)
    again = project.load(path)
    same(fitted, again)
    np.testing.assert_array_equal(again.constructs[0].region.ea, f.region.ea)
    for a, b in zip(fitted.all_files(), again.all_files(), strict=True):
        for role in a.events.columns:
            np.testing.assert_array_equal(a.events[role], b.events[role])
    assert not list(tmp_path.glob("*.tmp"))


def test_project_survives_moved_and_missing_files(fitted, tmp_path):
    f = fitted.constructs[0]
    f.path = tmp_path / "gone" / f.path.name  # events exist only in memory now
    path = project.save(fitted, tmp_path / "x")
    with h5py.File(path) as h:
        assert list(h["events"]) == [f.uid]
        kd = h["results/Kd"][:]
    assert kd[0] == f.fit.kd
    again = project.load(path)
    assert again.constructs[0].n_events == f.n_events
    # Saving over it keeps those events
    again = project.load(project.save(again, path))
    np.testing.assert_array_equal(again.constructs[0].events["CFP"], f.events["CFP"])


def test_results_stay_when_the_source_is_lost(fitted, tmp_path):
    log = []
    path = project.save(fitted, tmp_path / "x")
    with h5py.File(path, "r+") as h:
        s = json.loads(h["state"].asstr()[()])
        s["sets"][0]["files"][0] |= {"path": "/nowhere/a.fcs", "relative": "no.fcs"}
        del h["state"]
        h["state"] = json.dumps(s)
    again = project.load(path, say=log.append)
    assert again.constructs[0].events is None and again.constructs[0].fit.kd > 0
    assert "not found" in log[0]
    export.summary(again, again.constructs)
    project.save(again, path)


def test_large_embedded_events_use_the_cache(fitted, tmp_path):
    fitted.settings.storage.cache_above_mb = 0.0
    path = project.save(fitted, tmp_path / "x", embed=True)
    user = Settings()
    user.storage.cache_above_mb = 0.0
    for _ in range(2):
        again = project.load(path, user)
        assert list((tmp_path / "cache").glob("project-*.npy"))
        np.testing.assert_array_equal(again.constructs[1].events["YFP"], fitted.constructs[1].events["YFP"])


def test_failed_save_keeps_the_old_project(fitted, tmp_path, monkeypatch):
    path = project.save(fitted, tmp_path / "x")
    before = path.read_bytes()
    monkeypatch.setattr(project, "_write_events", lambda *a: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        project.save(fitted, path, embed=True)
    assert path.read_bytes() == before and len(list(tmp_path.glob("*x.ffproj*"))) == 1


def test_not_a_project(tmp_path):
    p = tmp_path / "a.ffproj"
    p.write_bytes(b"text")
    with pytest.raises(project.ProjectError):
        project.load(p)


def test_calibration_and_gates_files(fitted, tmp_path):
    cal, gates = fitted.cal, fitted.constructs[0].gates
    project.save_calibration(fitted, tmp_path / "c.json")
    fitted.edit_calibration("rd1", 9)
    project.load_calibration(fitted, tmp_path / "c.json")
    assert fitted.cal == cal
    project.save_gates(fitted, gates, tmp_path / "g.json")
    for a, b in zip(gates, project.load_gates(tmp_path / "g.json"), strict=True):
        np.testing.assert_allclose(a, b)
    with pytest.raises(project.ProjectError):
        project.load_gates(tmp_path / "c.json")


def matlab_analysis(exp, path):
    """The layout the MATLAB program saves."""
    c = exp.cal
    bg = {"CFP": c.bg_cfp, "YFP": c.bg_yfp, "FRET": c.bg_fret, "CFP_CUTOFF": c.cut_cfp,
          "YFP_CUTOFF": c.cut_yfp, "FRET_CUTOFF": c.cut_fret}  # fmt: skip
    par = {"BG": bg, "RA1": c.ra1, "RD1": c.rd1, "RD2": c.rd2, "gRatio": c.g, "fRatio": c.f,
           "EASlope": c.ea_slope, "EDSlope": c.ed_slope}  # fmt: skip

    def cells(items):
        out = np.empty((1, len(items)), object)
        out[0, :] = items
        return out

    def roi(f):
        out = np.empty((1, 3), [("Edge", object)])
        for k, g in enumerate(f.gates):
            out[0, k]["Edge"] = {"X": g[:, 0], "Y": g[:, 1]}
        return out

    fits = [{"Kdeff": f.fit.kd, "EAmax": f.fit.ea_max, "EDmax": f.fit.ed_max, "nDnA": 1.0,
             "CI": f.fit.ci, "KdNote": ""} for f in exp.constructs]  # fmt: skip
    gating = {}
    for cat, files in exp.files.items():
        rois = np.empty((1, len(files)), object)
        for i, f in enumerate(files):
            rois[0, i] = roi(f)
        gating[cat] = {"Files": cells([str(f.path) for f in files]), "ROI": rois}
    limits = {ch: {"Min": 400.0, "Max": 2e5} for ch in ("CFP", "YFP", "FRET")}
    savemat(path, {
        "PARAMETERS": par, "MASKPARAMS": {**limits, "NDNA": 5.0, "NAND": 4.0},
        "ConstructFiles": cells([str(f.path) for f in exp.constructs]),
        "FitParams": cells(fits), "Gating": gating,
    })  # fmt: skip
    savemat(path.with_suffix(".par"), par, appendmat=False)


def test_import_from_matlab(fitted, tmp_path):
    from flowfret.core.experiment import Experiment

    matlab_analysis(fitted, tmp_path / "old.mat")
    exp = Experiment(Settings())
    assert project.import_analysis(exp, tmp_path / "old.mat") == 10
    assert exp.cal == fitted.cal
    assert (exp.limits.cfp_min, exp.limits.na_nd_max) == (400, 4)
    for a, b in zip(fitted.constructs, exp.constructs, strict=True):
        assert a.name == b.name and a.n_gated == b.n_gated and a.fit.kd == b.fit.kd
    project.load_calibration(exp, tmp_path / "old.par")
    assert exp.cal == fitted.cal


def test_import_settings_from_matlab(tmp_path):
    s = {"Mask": {"GlobalFloor": 400.0}, "Fit": {"JointKd": 1.0},
         "AutoLoad": {"DonorTokens": np.array(["cer", "ceru"], object), "DimerPrefix": "dim"}}  # fmt: skip
    savemat(tmp_path / "s.mat", {"SETTINGS": s})
    got = legacy.load_settings(tmp_path / "s.mat")
    assert got.mask.floor == 400 and got.fit.kd_from == "both"
    assert got.autoload.donor == ["cer", "ceru"] and got.autoload.dimer_prefix == "dim"


def test_settings_file(tmp_path):
    s = Settings()
    s.fit.kd_from, s.channels.explicit = "both", {"CFP": "X"}
    s.save(tmp_path / "p.json")
    assert Settings.load(tmp_path / "p.json") == s
    s.save()
    assert Settings.load() == s
    (tmp_path / "config" / "settings.json").write_text("{broken")
    assert Settings.load() == Settings()
    assert Settings.from_dict({"fit": {"default_kd": 5, "unknown": 1}, "new": 2}).fit.default_kd == 5


def test_tables(fitted, tmp_path):
    header, rows = export.summary(fitted, fitted.constructs)
    export.write_table(tmp_path / "r.csv", header, rows)
    with open(tmp_path / "r.csv", encoding="utf-8-sig", newline="") as fh:
        got = list(csv.DictReader(fh))
    assert float(got[0]["Kd"]) == pytest.approx(fitted.constructs[0].fit.kd, rel=1e-5)
    n = export.write_cells(fitted, fitted.constructs, tmp_path / "c.txt")
    table = np.genfromtxt(tmp_path / "c.txt", delimiter="\t", names=True, encoding="utf-8-sig", dtype=None)
    assert len(table) == n == sum(r[header.index("Cells")] for r in rows)
    f = fitted.constructs[0]
    k = int(table["event"][0])
    assert table["cfp_direct"][0] == pytest.approx(
        fitted.cal.rd1 * (f.events["CFP"][k] - fitted.cal.bg_cfp), rel=1e-4
    )
    assert (tmp_path / "c_parameters.txt").exists()


@pytest.mark.parametrize("style", export.STYLES)
def test_figure_styles(fitted, tmp_path, style):
    fig = export.figure_file(fitted, fitted.constructs[0], style, (0, 1e5), (-0.1, 0.8))
    export.save_figure(fig, tmp_path / "f.svg")
    assert (tmp_path / "f.svg").stat().st_size > 5000


@pytest.mark.parametrize("log", [False, True])
def test_figure_size_and_lines(fitted, tmp_path, log):
    """Axes of 4 x 3 cm; axes, ticks and fit 0.5 points thick with round ends."""
    fitted.settings.plot.log_x = log
    try:
        fig = export.figure_file(fitted, fitted.constructs[0], export.ON_SCREEN, (0, 1.2e5), (-0.1, 0.8))
    finally:
        fitted.settings.plot.log_x = False
    for ax in fig.axes:
        assert ax.get_position().size * fig.get_size_inches() * 2.54 == pytest.approx([4, 3])
    export.save_figure(fig, tmp_path / "f.svg")
    lines = re.findall(r'style="([^"]*stroke:[^"]*)"', (tmp_path / "f.svg").read_text(encoding="utf-8"))
    assert len(lines) >= 8
    assert all("stroke-width: 0.5" in s and "stroke-linecap: round" in s for s in lines)


def test_figure_settings_change_the_figure(fitted, tmp_path):
    look = FigureSettings(width=6, height=2, axis_line=1.25, fit_line=0, round_ends=False, x_step=5e4,
                          label_size=12, names=False, dpi=300)  # fmt: skip
    fig = export.figure_file(fitted, fitted.constructs[0], "Black dots", (0, 1e5), (-0.1, 0.8), figure=look)
    ax = fig.axes[0]
    assert ax.get_position().size * fig.get_size_inches() * 2.54 == pytest.approx([6, 2])
    assert [t for t in ax.get_xticks() if 0 <= t <= 1e5] == [0, 5e4, 1e5]
    assert ax.images[0].get_array().shape[:2] == (round(2 / 2.54 * 300), round(6 / 2.54 * 300))
    export.save_figure(fig, tmp_path / "f.svg")
    text = (tmp_path / "f.svg").read_text(encoding="utf-8")
    assert "stroke-width: 1.25" in text and f"stroke: {look.fit_color}" not in text
    assert "linecap: round" not in text and fitted.constructs[0].name not in text


def test_quality_of_the_cells(fitted, tmp_path):
    """1200 dpi unless told otherwise, compressed without loss."""
    fig = export.figure_file(fitted, fitted.constructs[0], "Density dots", (0, 1e5), (-0.1, 0.8))
    assert fig.axes[0].images[0].get_array().shape == (1417, 1890, 4)
    export.save_figure(fig, tmp_path / "f.pdf")
    assert (tmp_path / "f.pdf").stat().st_size < 1.5e6


@pytest.mark.parametrize("ending", ["pdf", "png"])
def test_figure_of_all_files(fitted, tmp_path, ending):
    fig = export.figure_all(fitted, fitted.constructs * 2, "ed", export.ON_SCREEN, (0, 1e5), (-0.1, 0.8))
    export.save_figure(fig, tmp_path / f"f.{ending}")
    assert (tmp_path / f"f.{ending}").stat().st_size > 5000


def test_plugin(tmp_path):
    (tmp_path / "good.py").write_text(
        "from flowfret.core.binding import BindingModel, register\n"
        "register(BindingModel('half', 'test', lambda nd, na, kd, n: (na*0+.5, nd*0+.5)))\n"
    )
    (tmp_path / "bad.py").write_text("raise RuntimeError('no')")
    try:
        assert binding.load_plugins(tmp_path) == ["Plugin bad.py was not loaded: no"]
        assert "half" in binding.MODELS
    finally:
        binding.MODELS.pop("half", None)


def test_double_clicked_project_opens_the_window(monkeypatch):
    from flowfret.gui import app

    opened = []
    monkeypatch.setattr(app, "start", lambda p: opened.append(p) or 0)
    assert cli.main(["a b.ffproj"]) == 0 and cli.main([]) == 0
    assert [str(p) for p in opened] == ["a b.ffproj", "None"]


def test_command_line(data, tmp_path, capsys):
    out = tmp_path / "out"
    assert cli.main(["run", str(data), "--out", str(out), "--cells"]) == 0
    assert "Fitted 3 of 3" in capsys.readouterr().out
    assert {p.name for p in out.iterdir()} == {
        "summary.csv", "parameters.csv", "analysis.ffproj", "cells.csv", "cells_parameters.csv"}  # fmt: skip
    assert cli.main(["info", str(data / "Calib_Cer.fcs")]) == 0
    assert "BV421-A" in capsys.readouterr().out
    assert cli.main(["run", str(tmp_path / "none")]) == 1


def two_days(data, tmp_path):
    """Two data sets of the same constructs, measured with different detectors."""
    other = tmp_path / "day 2"
    synth.experiment(other, synth.Truth(rd1=1.6, ra1=0.15, g=0.035, f=1.5), n=9000)
    study = Study(Settings())
    for k, folder in enumerate((data, other)):
        e = study.active if k == 0 else study.new_set()
        e.name = f"day {k + 1}"
        pipeline.load(e, [(p, c) for p, c, _ in pipeline.scan_folder(folder, e) if c])
        pipeline.auto_gate_all(e)
        pipeline.calibrate(e)
    return study


def test_data_sets_keep_their_own_calibration(data, tmp_path):
    study = two_days(data, tmp_path)
    a, b = study.sets
    assert a.cal.rd1 == pytest.approx(2.8, rel=0.03) and b.cal.rd1 == pytest.approx(1.6, rel=0.03)
    assert pipeline.fit_all(study, "Free Fit") == 6
    header, rows = export.summary(study, study.constructs)
    table = [dict(zip(header, r, strict=True)) for r in rows]
    assert [r["Data_set"] for r in table] == ["day 1"] * 3 + ["day 2"] * 3
    for one, two in zip(table[:3], table[3:], strict=True):
        assert one["Kd"] == pytest.approx(two["Kd"], rel=0.15)  # the same construct on both days
    # A project keeps both
    again = project.load(project.save(study, tmp_path / "p"))
    assert [s.name for s in again.sets] == ["day 1", "day 2"]
    for x, y in zip(study.sets, again.sets, strict=True):
        assert x.cal == y.cal and [f.uid for f in x.all_files()] == [f.uid for f in y.all_files()]
    assert not any(again.fit_outdated(f) for f in again.constructs)
    assert again.log and again.constructs[0].fit.record["data_set"] == "day 1"
    # Moving a file to the other day puts that calibration in charge of it
    f = again.constructs[0]
    again.move(f, again.sets[1], "Constructs")
    assert again.owner(f) is again.sets[1] and again.fit_outdated(f)
    names, table = export.parameters(study)
    assert names == ["parameter", "day 1", "day 2"] and len(table[0]) == 3


def test_projects_of_version_1_open_as_one_data_set(fitted, tmp_path):
    path = project.save(fitted, tmp_path / "x")
    with h5py.File(path, "r+") as h:
        s = json.loads(h["state"].asstr()[()])
        old = {k: v for k, v in s.pop("sets")[0].items() if k != "name"}
        del h["state"]
        h["state"], h.attrs["version"] = json.dumps(s | old), 1
    same(fitted, project.load(path))


def test_undo_and_redo(fitted):
    study = Study.of(fitted)
    h = History(study)
    f, kept = fitted.constructs[0], fitted.constructs[0].n_gated
    assert not h.record("nothing")
    fitted.edit_calibration("rd1", 3.3)
    assert h.record("RD1")
    fitted.set_gates(f, [None] * 3)
    h.record("gates")
    fitted.remove([f])
    h.record("remove")
    f2 = fitted.constructs[0]
    f2.fit.kd = 1.0
    h.record("type")
    assert h.step(back=True) == "type" and f2.fit.kd > 100
    assert h.step(back=True) == "remove" and fitted.constructs[0] is f and f.n_gated == f.n_events
    assert h.step(back=True) == "gates" and f.n_gated == kept
    assert h.step(back=True) == "RD1" and fitted.cal.rd1 != 3.3 and not fitted.fit_outdated(f)
    assert h.step(back=True) is None
    assert h.step(back=False) == "RD1" and fitted.cal.rd1 == 3.3
    study.new_set("b")
    h.record("new set")
    assert not h.future
    h.step(back=True)
    assert len(study.sets) == 1


def test_recovery_copy_finds_embedded_events(fitted, tmp_path):
    f = fitted.constructs[0]
    f.path = tmp_path / "gone" / f.path.name
    saved = project.save(fitted, tmp_path / "x")
    copy = project.save(fitted, tmp_path / "copy", recovery_of=saved)
    with h5py.File(copy) as h:
        assert "events" not in h
    assert project.load(copy).constructs[0].n_events == f.n_events


def test_report(data, tmp_path):
    study = two_days(data, tmp_path)
    pipeline.fit_all(study, "Free Fit")
    path = report.write(study, tmp_path / "r.pdf", "Test $ report")
    raw = path.read_bytes()
    assert raw.startswith(b"%PDF") and raw.count(b"/Type /Page ") >= 6
    report.write(Study(Settings()), tmp_path / "empty.pdf")


def test_labels_from_file_names():
    from flowfret.core import samples

    a, b, c, d = samples.guess(["Ven-A+Cer-B-1", "Ven-A+Cer-B-Drug_2_10 Min", "o min_Ven-A+Cer-B-3", "plain"])
    assert a == {"Construct": "Ven-A+Cer-B", "Replicate": "1"} or a["Construct"].startswith("Ven-A+Cer-B")
    assert b["Time"] == "10 min" and b["Replicate"] == "2" and "Drug" in b["Treatment"] + b["Construct"]
    assert c["Time"] == "0 min" and d == {"Construct": "plain"}
    assert sorted(["1 h", "", "10 min", "30 s"], key=samples.order_key) == ["30 s", "10 min", "1 h", ""]


def test_sorting_and_labels_are_kept(fitted, tmp_path):
    from flowfret.core.study import Study

    study = Study.of(fitted)
    study.sort("kd")
    kds = [f.fit.kd for f in study.constructs]
    assert kds == sorted(kds)
    study.sort("kd", descending=True)
    assert [f.fit.kd for f in study.constructs] == kds[::-1]
    study.constructs[0].labels = {"Treatment": "Drug", "Pass/age": "7"}
    header, rows = export.summary(study, study.constructs)
    assert rows[0][header.index("Treatment")] == "Drug" and len(header) == len(rows[0])
    again = project.load(project.save(study, tmp_path / "s"))
    assert again.constructs[0].labels == study.constructs[0].labels
    assert np.allclose(again.constructs[0].fit.ka_ci, study.constructs[0].fit.ka_ci)


def test_check_finds_what_is_wrong(exp, fitted):
    from flowfret.core import checks

    assert not [f for f in checks.run(fitted) if f.level == "problem"]
    exp.cal = Calibration()
    lost = exp.files["Donor"].copy()
    exp.remove(lost)
    f = exp.constructs[0]
    f.events.info["voltage CFP"], exp.constructs[1].events.info["voltage CFP"] = "400", "500"
    found = " ".join(x.title for x in checks.run(exp))
    assert "No donor file" in found and "CFP detector set differently" in found


def test_long_common_start_of_names_is_left_out():
    names = ["Ven-Long+Cer-Short-Drug_1", "Ven-Long+Cer-Short-None_1"]
    assert [n[export.shared_start(names) :] for n in names] == ["Drug_1", "None_1"]
    assert export.shared_start(["A-1", "A-2"]) == 0 and export.shared_start(names[:1]) == 0


def scaled(folder, by: float, monkeypatch, **more):
    """The same experiment on a cytometer whose detectors go further."""
    write = synth.write_fcs

    def wide(path, names, data, **kw):
        size = np.where([n == "Time" for n in names], 1, by)
        extra = {f"$P{i}R": int(262144 * by) for i in range(1, len(names) + 1)} | more
        return write(path, names, data * size, extra=extra, **kw)

    monkeypatch.setattr(example, "write_fcs", wide)
    synth.experiment(folder, constructs={"Ven-A+Cer-B-1": 8000.0, "Ven-A+Cer-C-1": 30000.0})
    return conftest.loaded(folder)


@pytest.mark.parametrize("by", [1 / 4, 64])
def test_limits_follow_the_detectors(tmp_path, monkeypatch, by):
    sets = [scaled(tmp_path / str(k), k, monkeypatch) for k in (1, by)]
    for e in sets:
        pipeline.auto_gate_all(e)
        pipeline.calibrate(e)
        pipeline.fit_all(e, "Free Fit")
    here, other = sets
    assert here.limits.cfp_max == 250_000 and other.limits.cfp_max == pytest.approx(250_000 * by)
    assert not [f for f in checks.run(other) if "saturated" in f.title]
    for a, b in zip(here.constructs, other.constructs, strict=True):
        assert other.n_cells(b) == pytest.approx(here.n_cells(a), rel=0.02)
        assert b.fit.kd / by == pytest.approx(a.fit.kd, rel=0.05)


def test_channel_maximum_by_hand(exp):
    exp.settings.mask.auto_max = False
    exp.settings.mask.saturation = 1e5
    exp.reset_limits()
    assert exp.limits.yfp_max == 1e5


def test_settings_before_the_range_was_read():
    old = Settings().to_dict()
    del old["mask"]["auto_max"]
    assert Settings.from_dict(old).mask.auto_max
    old["mask"]["saturation"] = 1e6  # typed by hand, for example for a 20-bit cytometer
    assert not Settings.from_dict(old).mask.auto_max


def test_old_project_keeps_limits_and_channels(fitted, tmp_path):
    path = project.save(fitted, tmp_path / "x")
    with h5py.File(path, "r+") as h:
        state = json.loads(h["state"].asstr()[()])
        del state["settings"]["mask"]["auto_max"]
        state["settings"]["channels"]["tokens"]["CFP"] = ["bv510"]  # must not decide again
        for f in state["sets"][0]["files"]:
            del f["channels"]
        del h["state"]
        h["state"] = json.dumps(state)
    again = project.load(path)
    assert not again.settings.mask.auto_max and again.sets[0].limits == fitted.limits
    assert {f.events.names["CFP"] for f in again.all_files()} == {"BV421-A"}
    assert not any(again.fit_outdated(f) for f in again.constructs)


def test_other_gain_is_noticed(exp):
    f = exp.constructs[0]
    for g in exp.all_files()[::2]:  # a file without the keyword counts as 1
        g.events.info["gain CFP"] = "1.0"
    f.events.info["gain CFP"] = "2.0"
    (found,) = [x for x in checks.run(exp) if "gain" in x.title]
    assert found.level == "problem" and found.files == [f]


def test_exchanged_files_are_noticed(data, tmp_path):
    folder = tmp_path / "a"
    shutil.copytree(data, folder)
    e = conftest.loaded(folder)
    pipeline.auto_gate_all(e)
    pipeline.calibrate(e)
    pipeline.fit_all(e, "Free Fit")
    path = project.save(e, tmp_path / "x")
    a, b = e.constructs[0], e.constructs[2]
    kd = a.fit.kd
    shutil.copy(b.path, a.path)  # as many events, other values
    again = project.load(path)
    f, *others = again.constructs
    assert f.exchanged and again.fit_outdated(f) and f.fit.kd == pytest.approx(kd)
    assert not any(again.fit_outdated(g) for g in others)
    assert any("has changed since" in line for line in again.log)
    assert [x.files for x in checks.run(again) if "changed" in x.title] == [[f]]
    # It stays outdated after saving, until it is fitted again
    third = project.load(project.save(again, path))
    assert not third.constructs[0].exchanged and third.fit_outdated(third.constructs[0])
    # A control: every step that needs it is outdated
    donor = e.files["Donor"][0]
    shutil.copy(b.path, donor.path)
    status = project.load(path).sets[0].status
    assert status["rd"] == status["dimers"] == "stale" and status["ra"] == "done"


def test_moved_files_and_old_projects_are_not_suspected(fitted, data, tmp_path):
    shutil.copytree(data, tmp_path / "a")
    path = project.save(fitted, tmp_path / "a" / "x")
    with h5py.File(path, "r+") as h:
        state = json.loads(h["state"].asstr()[()])
        for rec in state["sets"][0]["files"]:
            rec["path"] = "Z:/gone/" + Path(rec["path"]).name  # found in the folder of the project
        state["sets"][0]["files"][0].pop("fingerprints")
        del h["state"]
        h["state"] = json.dumps(state)
    again = project.load(path)
    assert all(f.events for f in again.all_files()) and not any(f.exchanged for f in again.all_files())
    assert not any(again.fit_outdated(f) for f in again.constructs)


def test_fingerprints_beside_the_cache(data, tmp_path):
    s = Settings()
    path = next(data.glob("Ven*.fcs"))
    plain = store.load_fcs(path, s)[0].prints
    s.storage.cache_above_mb = 0.0
    assert store.load_fcs(path, s)[0].prints == plain and list((tmp_path / "cache").glob("*.json"))
    assert store.load_fcs(path, s)[0].prints == plain  # read from beside the cache
    store.prune_cache(0)
    assert len(list((tmp_path / "cache").glob("*.json"))) == len(list((tmp_path / "cache").glob("*.npy")))


def test_a_cache_that_cannot_be_written(fitted, tmp_path, monkeypatch):
    path = project.save(fitted, tmp_path / "x", embed=True)
    (tmp_path / "file").write_text("no folder")
    monkeypatch.setenv("FLOWFRET_CACHE_DIR", str(tmp_path / "file" / "cache"))
    user = Settings()
    user.storage.cache_above_mb = 0.0
    again = project.load(path, user)
    np.testing.assert_array_equal(again.constructs[1].events["YFP"], fitted.constructs[1].events["YFP"])
    assert sum("kept in memory" in line for line in again.log) == 1
    events, warnings = store.load_fcs(fitted.constructs[0].path, user)
    assert events.n and "kept in memory" in warnings[-1]


def test_work_can_go_on_while_a_draft_is_written(fitted, tmp_path):
    d = project.draft(fitted, tmp_path / "x")
    kd = fitted.constructs[0].fit.kd
    fitted.constructs[0].fit.kd = 1.0
    fitted.remove(fitted.constructs[1:])
    again = project.load(project.write(d))
    assert len(again.constructs) > 1 and again.constructs[0].fit.kd == pytest.approx(kd)
