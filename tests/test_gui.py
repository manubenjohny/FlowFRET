"""The window, driven the way a person would, on synthetic data."""

import re
import threading
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pytestqt")
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox, QPushButton, QTextBrowser

import synth
from flowfret.core import example, export, link, overview, pipeline, project, render, samples
from flowfret.core.experiment import Cancelled
from flowfret.core.fitting import NONE_NOTE, FitResult
from flowfret.core.settings import FigureSettings, Settings
from flowfret.core.study import Study
from flowfret.gui import channels, dialogs, figure, fitting, forms, gating, jobs, main, plots, recovery, red
from flowfret.gui.plots import Cloud, CloudPlot
from flowfret.gui.tree import ROLE


@pytest.fixture
def window(qtbot, monkeypatch):
    def unexpected(*a, **_k):
        raise AssertionError(f"unexpected message: {a[1:]}")

    for name in ("warning", "critical", "question", "information"):
        monkeypatch.setattr(QMessageBox, name, unexpected)
    w = main.MainWindow()
    w.resize(1200, 800)
    w.show()
    qtbot.addWidget(w, before_close_func=lambda w: setattr(w, "unsaved", False))
    return w


@pytest.fixture
def ready(window, fitted, tmp_path, qtbot):
    assert window.open_path(project.save(fitted, tmp_path / "x"))
    qtbot.wait(80)
    return window


def accept(monkeypatch, cls, act=lambda d: None):
    def run(d):
        act(d)
        d.accept()
        return d.result()

    monkeypatch.setattr(cls, "exec", run)


def pixel(plot, x, y) -> QPoint:
    return plot.mapFromScene(plot.plotItem.vb.mapViewToScene(plot.plotItem.vb.mapToView(
        plot.plotItem.vb.mapFromView(QPointF(x, y)))))  # fmt: skip


def draw(qtbot, plot, pts):
    for x, y in pts:
        qtbot.mouseClick(plot.viewport(), Qt.MouseButton.LeftButton, pos=pixel(plot, x, y))
    qtbot.keyClick(plot, Qt.Key.Key_Return)


def test_folder_to_fit(window, data, monkeypatch, tmp_path, qtbot):
    accept(monkeypatch, dialogs.LoadDialog)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: str(data))
    assert window.load_folder()
    assert len(window.exp.all_files()) == 10
    assert window.auto_gate_all(window) and window.calibrate()
    accept(monkeypatch, fitting.FitDialog)
    window.fit_all()
    kd = window.exp.constructs[0].fit.kd
    assert kd == pytest.approx(8000, rel=0.12)
    assert window.table.rowCount() == 3 and window.fit_edits["kd"].value() == kd
    assert window.windowTitle().startswith(f"{data.name} *") and window.exp.name == data.name
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "p.ffproj"), ""))
    assert window.save_project() and not window.unsaved
    assert project.load(tmp_path / "p.ffproj").constructs[0].fit.kd == kd


def test_full_pipeline(window, data, monkeypatch):
    accept(monkeypatch, dialogs.LoadDialog)
    accept(monkeypatch, gating.GateWindow)
    accept(monkeypatch, fitting.FitDialog, lambda d: (d.modes.button(2).click(),
                                                      d.held_table.set_every(0.4, 0.4)))  # fmt: skip
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: str(data))
    monkeypatch.setattr(QMessageBox, "exec", lambda box: 0)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: next(
        b for b in box.buttons() if b.text() == "Automatic"))  # fmt: skip
    window.full_pipeline()
    f = window.exp.constructs[0]
    assert f.fit.mode == "Kd Only" and f.fit.ea_max == 0.4
    assert f.fit.kd == pytest.approx(8000, rel=0.12)


def test_full_pipeline_is_offered_where_work_starts(window, data, monkeypatch):
    accept(monkeypatch, dialogs.LoadDialog)
    accept(monkeypatch, gating.GateWindow)
    accept(monkeypatch, fitting.FitDialog)
    folders = []
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", lambda *a: folders.append(1) or str(data))
    monkeypatch.setattr(QMessageBox, "exec", lambda box: 0)
    monkeypatch.setattr(QMessageBox, "question", lambda *a: pytest.fail("asked about the loaded files"))
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: next(
        b for b in box.buttons() if b.text() == "Automatic"))  # fmt: skip
    fitted = lambda: [bool(f.fit.kd) for f in window.exp.constructs]  # noqa: E731
    start = [b for b in window.start.findChildren(QPushButton) if b.text().startswith("Full pipeline")]
    start[0].click()
    assert len(fitted()) == 3 and all(fitted()) and len(folders) == 1
    window._use(Study(window.settings, window.say), None)
    window.load_folder()
    assert len(fitted()) == 3 and not any(fitted())
    window.steps.all.click()  # the loaded files, without asking for them again
    assert len(fitted()) == 3 and all(fitted()) and len(folders) == 2


def test_every_category_can_be_shown(ready, qtbot):
    for cat, files in ready.exp.files.items():
        if not files:
            continue
        ready.tree.fill(ready.study, files)
        ready.selection_changed()
        for key in ("subtract", "all"):
            ready.checks[key].toggle()
        for b in (*ready.bar.styles.values(), ready.bar.norm_x, *ready.bar.toggles.values()):
            b.click()
        assert ready.shown == cat
        qtbot.waitUntil(lambda: ready.raw[0].image.image is not None, timeout=5000)
    ready.checks["raw"].setChecked(False)
    assert ready.raw_box.isHidden()


def test_calibration_buttons_say_what_they_do(ready):
    b = ready.cal_buttons["background"]
    assert ready.exp.status["background"] and b.text() == "Recalculate"
    ready.exp.status["background"] = ""
    ready.refresh()
    assert b.text() == "Calculate"
    b.click()
    assert ready.exp.status["background"] == "done" and b.text() == "Recalculate"


def test_editing_values(ready):
    f = ready.exp.constructs[0]
    e = ready.cal_edits["rd1"]
    e.setText("3.5")
    e.editingFinished.emit()
    assert ready.exp.cal.rd1 == 3.5 and ready.unsaved and "Outdated" in ready.note.text()
    e.setText("nonsense")
    e.editingFinished.emit()
    assert ready.exp.cal.rd1 == 3.5 and e.text() == "3.5"
    e = ready.fit_edits["kd"]
    e.setText("1234")
    e.editingFinished.emit()
    assert f.fit.kd == 1234 and f.fit.mode == "typed"
    g = ready.cal_edits["g"]
    g.setText("0.05")
    g.editingFinished.emit()
    assert ready.exp.cal.gf_manual and not ready.gf_note.isHidden()


def test_copy_and_paste_fit_values(ready):
    a, b = ready.exp.constructs[:2]
    ready.copy_fit()
    ready.tree.fill(ready.study, [b])
    ready.paste_fit()
    assert b.fit.kd == pytest.approx(a.fit.kd, rel=1e-4)
    QApplication.clipboard().setText(
        "Kd = \t 512.25000 \n nDnA = \t 1.000000 \n EAmax = \t 0.30000 \n EDmax = \t 0.20000"
    )
    ready.paste_fit()  # text copied from the MATLAB program
    assert (b.fit.kd, b.fit.ea_max, b.fit.ed_max) == (512.25, 0.3, 0.2)


def test_gate_window(ready, qtbot, monkeypatch, tmp_path):
    f = ready.exp.constructs[0]
    w = gating.GateWindow(ready, f)
    qtbot.addWidget(w)
    w.show()
    qtbot.wait(60)
    before = f.n_gated
    p = w.plots[0]
    w.pick(0)
    draw(qtbot, p, [(40000, 25000), (70000, 25000), (70000, 50000), (40000, 50000)])
    assert len(f.gates[0]) == 4 and 0 < f.n_gated < before
    np.testing.assert_allclose(f.gates[0][2], (70000, 50000), rtol=0.03)
    # Dragging a corner of the drawn gate
    roi = w.rois[0]
    roi.movePoint(roi.getHandles()[0], QPointF(0, 0), coords="parent")
    assert f.gates[0][:, 0].min() < 1000
    w.pick(1)
    qtbot.keyClick(w.plots[1], Qt.Key.Key_Escape)
    w.clear(1)
    assert f.gates[1] is None
    w.auto(1)
    w.to_all()
    assert all(np.array_equal(g.gates[0], f.gates[0]) for g in ready.exp.all_files())
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "g.json"), ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (str(tmp_path / "g.json"), ""))
    w.save()
    w.go(1)
    w.clear(0)
    w.load()
    np.testing.assert_allclose(w.file.gates[0], f.gates[0])


@pytest.mark.parametrize("log", [False, True])
def test_fit_region_and_inspection(ready, qtbot, monkeypatch, log):
    if log:
        ready.bar.toggles["log_x"].click()
    f = ready.exp.constructs[0]
    n = ready.exp.n_cells(f)
    qtbot.wait(40)
    ready.pick_region()
    lo, hi = (np.log10(3000), np.log10(40000)) if log else (3000, 40000)
    draw(qtbot, ready.fret[1], [(lo, 0.0), (hi, 0.0), (hi, 0.6), (lo, 0.6)])
    assert f.region.ed is not None and 0 < ready.exp.n_cells(f) < n
    assert f.region.ed[0, 0] == pytest.approx(3000, rel=0.15)
    assert not ready.fret[0].picking
    ready.clear_region()
    assert ready.exp.n_cells(f) == n
    shown = []
    monkeypatch.setattr(dialogs.InspectDialog, "show", lambda d: shown.append(d))
    ready.inspect()
    draw(qtbot, ready.fret[1], [(lo, 0.0), (hi, 0.0), (hi, 0.6), (lo, 0.6)])
    assert len(shown) == 1


def test_gf_window(ready, monkeypatch, qtbot):
    d = dialogs.GFDialog(ready.exp, ready)
    qtbot.addWidget(d)
    assert d.g.value() == pytest.approx(0.02, rel=0.05)
    d.pct.setValue(20)
    d.center.setCurrentIndex(1)
    d.apply()
    assert not ready.exp.cal.gf_manual and ready.exp.settings.calibration.dimer_min_percentile == 20
    d._region(np.array([(0, -3), (1, -3), (1, 9), (0, 9.0)]))
    d.apply()
    assert ready.exp.cal.gf_manual
    ready.exp.cal.gf_manual = False
    shown = []
    monkeypatch.setattr(dialogs.SpuriousDialog, "exec", lambda d: shown.append(d))
    ready.spurious()
    assert shown


def test_moving_and_removing_files(ready):
    exp = ready.exp
    a, b, c = exp.constructs
    ready.move_files([c], "Constructs", 0)
    assert exp.constructs == [c, a, b]
    ready.move_files([c, a], "Constructs", 3)
    assert exp.constructs == [b, c, a]
    ready.move_files([a], "Dimers", -1)
    assert exp.files["Dimers"][-1] is a and exp.status["dimers"] == "stale"
    ready.remove([b, c])
    assert exp.constructs == [] and ready.table.rowCount() == 0


def test_settings_dialog(qtbot, window, monkeypatch, tmp_path):
    s = window.exp.settings
    d = forms.SettingsDialog(s)
    qtbot.addWidget(d)
    assert d.collect() == s
    d.editors["fit", "kd_from"].setCurrentIndex(2)
    d.editors["mask", "floor"].setText("450")
    d.editors["gating", "panels"].setText("FSCH, SSCH; FSCA, FSCH")
    d.editors["autoload", "donor"].setText("cer, tq2")
    d.channels.add_row("live", "7aad", "")
    new = d.collect()
    assert new.fit.kd_from == "both" and new.mask.floor == 450 and new.autoload.donor == ["cer", "tq2"]
    assert new.gating.panels == [["FSCH", "SSCH"], ["FSCA", "FSCH"]]
    assert new.channels.tokens["LIVE"] == ["7aad"]
    path = str(tmp_path / "s.json")
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (path, ""))
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a: (path, ""))
    d.export_file()
    other = forms.SettingsDialog(s)
    qtbot.addWidget(other)
    other.import_file()
    assert other.collect() == new
    d.editors["gating", "panels"].setText("FSCH")
    with pytest.raises(ValueError, match="pairs"):
        d.collect()


def test_limits_dialog(ready, monkeypatch):
    accept(monkeypatch, dialogs.LimitsDialog, lambda d: d.edits["cfp_min"].setText("700"))
    f = ready.exp.constructs[0]
    n = ready.exp.n_cells(f)
    ready.edit_limits()
    assert ready.exp.limits.cfp_min == 700 and ready.exp.limits_manual
    assert ready.exp.n_cells(f) < n


def test_figure_options(ready, monkeypatch, tmp_path):
    screen = asdict(ready.settings.plot)

    def change(d):
        d.boxes["width"].setValue(5)
        d.boxes["fit_line"].setValue(1)
        d.boxes["dot_size"].setValue(1.5)
        d.ticks["names"].setChecked(False)
        d.styles.setCurrentIndex(1)
        d._style(1)
        d.draw()
        assert not d.preview.picture.isNull()
        assert d.look.style == "density" and d.look.dot_size == pytest.approx(5)

    accept(monkeypatch, figure.ExportFigureDialog, change)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "f.pdf"), ""))
    ready.export_figure()
    assert (tmp_path / "f.pdf").exists()
    kept = Settings.load().figure  # for the next figure and the next start
    assert (kept.width, kept.fit_line, kept.names) == (5, 1, False)
    assert asdict(ready.settings.plot) == screen, "the plots on the screen stay as they are"

    def back(d):
        assert d.boxes["width"].value() == 5
        d.reset()
        assert d.figure == FigureSettings() and d.boxes["width"].value() == 4

    accept(monkeypatch, figure.ExportFigureDialog, back)
    ready.export_figure()


def test_figures_for_panelwise(ready, monkeypatch):
    def ask(d):
        d.send = True

    ready._picked(ready.study.constructs[:2])
    accept(monkeypatch, figure.ExportFigureDialog, ask)
    ready.export_figure()
    window = ready.sending
    names = [s.path.stem for s in window.tiles.sheets]
    assert window.tiles.count() == 4 and [n[-3:] for n in names] == [" EA", " ED"] * 2
    assert not window.parent() and not ready.unsaved
    window.tiles.selectAll()
    urls = window.tiles.files().urls()
    assert [Path(u.toLocalFile()).stem for u in urls] == names
    svg = Path(urls[0].toLocalFile()).read_text(encoding="utf-8")
    assert "<text" in svg and svg.count("<image") == 1
    # Each plot says which it is, so that Panelwise updates the panel it has of it
    first = ready.study.constructs[0]
    tie = link.read(svg)
    assert tie["key"] == f"{first.uid}/ea" and tie["kind"] == "plot" and tie["app"] == "FlowFRET"
    assert tie["name"] == names[0] and tie["alt"].endswith(f"|{names[0]}")
    assert svg.index("panelwise-link") < svg.index("<defs")
    if "Arial" in export.fonts():  # other programs do not have DejaVu Sans
        assert "Arial" in svg and "font-family: 'DejaVu Sans'" not in svg
    assert not window.copy_button.isEnabled()
    window.tiles.setCurrentRow(1)
    window.copy()
    data = QApplication.clipboard().mimeData()
    assert data.hasImage() and bytes(data.data("image/svg+xml")).startswith(b"<?xml")
    assert link.read(bytes(data.data("image/svg+xml")).decode())["key"] == f"{first.uid}/ed"
    QApplication.clipboard().clear()  # the clipboard of the test screen crashes when it outlives Python
    assert "66 mm" in window.size_note.text()

    known = [f for f in ready.study.constructs if f.fit.kd > 0 and not f.fit.undetected]
    ready.overview.fill(ready.study)
    ready.overview.choose(known[:2])
    ready.overview.send.click()
    sheets = ready.sending.tiles.sheets
    assert not window.isVisible()
    assert [s.path.stem for s in sheets] == ["Kd plot", "Kd values", "Kd values, selected"]
    plot, values, part = (link.read(s.path.read_text(encoding="utf-8")) for s in sheets)
    saved = ready.path.stem if ready.path else ""  # tells the plots of one analysis from another's
    assert plot["key"] == f"overview/kd/{saved}" and plot["kind"] == "plot" and "table" not in plot
    table = values["table"]
    assert values["kind"] == "values" and values["key"] == f"values/kd/{saved}" == part["key"]
    assert table["yTitle"] == "\U0001d612_{d} (a.u.)" and table["log"] is True
    assert sum(len(c["values"]) for c in table["columns"]) == len(known)
    assert table["leftOut"] == len(ready.study.constructs) - len(known)
    # Only the two files chosen above
    assert sum(len(c["values"]) for c in part["table"]["columns"]) == 2 < len(known)
    assert part["table"]["title"] == "Kd values, selected"
    assert part["table"]["part"] is True and table["part"] is False
    assert "bar graph" in sheets[1].note and sheets[0].note == ""
    ready.sending.tiles.setCurrentRow(1)
    assert "bar graph" in ready.sending.size_note.text()
    ready.sending.close()


def test_exports(ready, monkeypatch, tmp_path):
    accept(monkeypatch, figure.ExportFigureDialog, lambda d: d.what.setCurrentIndex(2))
    for name, call in (
        ("f.png", ready.export_figure),
        ("r.csv", ready.export_table),
        ("c.csv", ready.export_cells),
    ):
        monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a, n=name: (str(tmp_path / n), ""))
        call()
        assert (tmp_path / name).stat().st_size > 300
    assert not ready.unsaved
    ready.copy_table()
    assert QApplication.clipboard().text().count("\n") == 3


def test_paste_from_spreadsheet():
    names = ["A", "B", "C"]
    text = "Construct\tEAmax\tEDmax\nC\t0.3\t0.4\nA\t\t0.2\nZ\t1\t1\n"
    assert fitting.parse_held(text, names) == ({2: (0.3, 0.4), 0: (0.0, 0.2)}, 1, True)
    assert fitting.parse_held("0.1\t0,2\n0.3\t0.4", names) == ({0: (0.1, 0.2), 1: (0.3, 0.4)}, 0, False)
    assert fitting.parse_held("hello", names)[0] == {}


def test_jobs(qtbot, window):
    import time

    assert jobs.run_job(window, "x", lambda p: 7) == 7
    with pytest.raises(ZeroDivisionError):
        jobs.run_job(window, "x", lambda p: 1 / 0)

    def slow(progress):
        for i in range(400):
            progress(i / 400, "working")
            time.sleep(0.01)

    def press_cancel():
        for d in QApplication.topLevelWidgets():
            if isinstance(d, QDialog) and d.isVisible():
                d.canceled.emit()

    from PySide6.QtCore import QTimer

    QTimer.singleShot(600, press_cancel)
    with pytest.raises(Cancelled):
        jobs.run_job(window, "x", slow)


def test_closing_offers_to_save(ready, monkeypatch):
    ready.unsaved = True
    b = QMessageBox.StandardButton
    monkeypatch.setattr(QMessageBox, "question", lambda *a: b.Cancel)
    assert not ready.close()
    monkeypatch.setattr(QMessageBox, "question", lambda *a: b.Discard)
    assert ready.close()


def test_plot_counts_every_event(qtbot):
    p = CloudPlot("x", "y")
    qtbot.addWidget(p)
    p.resize(300, 300)
    p.show()
    rng = np.random.default_rng(0)
    c = Cloud(rng.random(100_000), rng.random(100_000), "#000000")
    p.set_clouds([c])
    p.set_home((0, 1), (0, 1))
    qtbot.wait(60)
    assert render.count_pixels(c.x, c.y, (0, 1), (0, 1), 200, 200).sum() == 100_000
    (x0, x1), _ = p.view()
    assert (x0, x1) == (0, 1)


def test_missing_controls_do_not_break_the_window(window, data, monkeypatch):
    rows = [(p, c) for p, c, _ in pipeline.scan_folder(data, window.exp) if c == "Constructs"]
    assert window._load([(None, "a", rows)])
    window.calibrate()
    assert not window.exp.cal.ready()
    told = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a: told.append(a[2]))
    window.fit_all()
    assert "Calibrate first" in told[0]


def test_look_of_the_cells(ready, qtbot):
    look, bar, p = ready.settings.plot, ready.bar, ready.fret[1]
    assert ready.exp.settings.plot is look  # figures use what is on screen

    def picture():
        qtbot.wait(60)
        return p.image.image.copy()

    faint = picture()
    bar.opacity.setValue(90)
    assert look.opacity > 0.25 and picture()[..., 3].sum() > faint[..., 3].sum()
    bar.opacity.setValue(0)
    assert look.opacity == 0 and not picture().any()
    bar.norm_x.click()  # plain dots have no density: switches to the density colours
    assert look.style == "density" and look.norm_x and bar.styles["density"].isChecked()
    normalised = picture()
    bar.norm_x.click()
    assert not np.array_equal(picture(), normalised)
    bar.toggles["lines"].click()
    picture()
    assert p._outlines
    bar.toggles["lines"].click()
    bar.toggles["medians"].click()
    n = len(p._extras)
    bar.toggles["medians"].click()
    assert len(p._extras) == n - 1
    bar.toggles["kd_band"].click()
    assert len(p._extras) == n - 2 and not look.kd_band
    bar.size.setValue(12)
    assert look.dot_size == 6
    bar.styles["contours"].click()
    bar.colors.setCurrentIndex(bar.colors.findData("jet"))
    bar.colors.activated.emit(0)
    assert look.colormap == "jet" and look.style == "contours" and picture().any()
    bar.styles["dots"].click()
    bar.colors.activated.emit(0)  # dots have no density to colour
    assert look.style == "density"


def test_limits_typed_on_the_plot(ready, qtbot):
    p = ready.fret[0]

    def enter(edit, text):
        qtbot.mouseClick(edit, Qt.MouseButton.LeftButton)
        edit.selectAll()
        qtbot.keyClicks(edit, text)
        qtbot.keyClick(edit, Qt.Key.Key_Return)

    x_from, x_to, _, y_to = p._limit_edits
    assert p.auto_button.isHidden()
    auto = p.view()[0]
    assert auto[0] == 0 and plots.parse_number(x_to.text()) == pytest.approx(auto[1])
    enter(x_to, "50k")
    enter(y_to, "0.5")
    assert p.view()[0] == pytest.approx((0, 50_000)) and p.view()[1] == pytest.approx((-0.1, 0.5))
    ready.tree.fill(ready.study, ready.exp.constructs[1:2])
    ready.selection_changed()  # typed limits stay for the next file
    assert p.view()[0] == pytest.approx((0, 50_000)) and not p.auto_button.isHidden()
    enter(x_from, "60k")  # above the other end
    enter(x_from, "abc")
    assert p.view()[0] == pytest.approx((0, 50_000)) and x_from.text() == "0"
    p.auto_button.click()
    assert p.view()[0][1] > 6e4 and p.auto_button.isHidden()
    p.plotItem.vb.setRange(xRange=(0, 2e4), yRange=(0, 0.3), padding=0)
    p.keep_button.click()
    assert p.locked[0] == pytest.approx((0, 2e4))


@pytest.mark.parametrize("text, value", [
    ("120k", 120e3), ("1.5M", 1.5e6), ("120,000", 120e3), ("0,5", 0.5), ("0,500", 0.5), ("-0.1", -0.1),
])  # fmt: skip
def test_numbers_as_people_type_them(text, value):
    assert plots.parse_number(text) == pytest.approx(value)


def test_limits_are_short():
    shown = [plots.compact(v) for v in (0, -0.1, 8100, -130, 50_000, 1.2e6)]
    assert shown == ["0", "-0.1", "8100", "-130", "50k", "1.2M"]
    assert plots.robust_limits([np.linspace(0, 153_600, 1000)]) == (0, 160_000)


def test_symbols():
    assert plots.axis_title("Dfree") == "<i>D</i><sub>free</sub> (a.u.)"
    assert plots.axis_title("E_A") == "<i>E</i><sub>A</sub>"
    assert plots.pretty("Fit nD/nA, EDmax and Kd") == (
        "Fit <i>n</i><sub>D</sub>/<i>n</i><sub>A</sub>, <i>E</i><sub>D,max</sub> and <i>K</i><sub>d</sub>"
    )


def test_stacked_or_side_by_side(ready, qtbot):
    a, b = ready.fret
    assert a.x() == b.x() and a.y() < b.y()
    ready.checks["stacked"].click()
    qtbot.wait(40)
    assert a.y() == b.y() and a.x() < b.x() and a.height() <= 0.81 * a.width()


def test_finding_files_and_start_page(ready, window):
    ready.filter.setText("mut")
    g = ready.tree.groups[0]
    assert [g.child(i).isHidden() for i in range(3)] == [True, True, False]
    assert ready.pages.currentIndex() == 1
    ready.remove(ready.exp.all_files())
    assert ready.pages.currentIndex() == 0


def test_results_have_room_and_the_arrangement_is_kept(ready, qtbot):
    qtbot.wait(60)
    docks = {d.windowTitle(): d for d in ready.findChildren(main.QDockWidget)}
    assert 0.18 < docks["Results and log"].height() / ready.height() < 0.29
    ready.resizeDocks([docks["Files"]], [420], Qt.Orientation.Horizontal)
    qtbot.wait(40)
    width = docks["Files"].width()
    ready.unsaved = False
    ready.close()
    again = main.MainWindow()
    qtbot.addWidget(again)
    again.show()
    qtbot.wait(60)
    files = next(d for d in again.findChildren(main.QDockWidget) if d.windowTitle() == "Files")
    assert files.width() == pytest.approx(width, abs=15) and not again.first_start


def test_fit_window(ready, monkeypatch, qtbot):
    files = ready.exp.constructs
    d = fitting.FitDialog(ready.exp, files[:1], "Free Fit", ready)
    qtbot.addWidget(d)
    d.show()
    assert not d.held_table.isVisible() and d.held() is None
    d.modes.button(1).click()
    assert d.mode == "Shared Plateau" and d.vary.isVisible() and d.held() is None
    d.vary.setChecked(True)
    assert d.options().plateaus_vary
    d.modes.button(2).click()
    assert d.held_table.isVisible() and d.mode == "Kd Only" and not d.vary.isVisible()
    d.sources.button(2).click()
    assert d.options().weights == "brightness"
    next(b for b in d.weights.buttons() if b.property("key") == "balanced").setChecked(True)
    assert d.options().kd_from == "both" and d.options().weights == "balanced"
    seen = []

    def choose(s):
        s.tick([0, 1, 2])
        seen.append(s.result_)

    accept(monkeypatch, fitting.SharedPlateauDialog, choose)
    d.share()
    s = seen[0]
    assert s.used == 3 and (s.ea_max, s.ed_max) == pytest.approx((0.4, 0.4), rel=0.1)
    assert d.held()[files[0].uid] == pytest.approx((s.ea_max, s.ed_max), rel=1e-4)
    told = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: told.append(a[2]))
    d.held_table.table.item(0, 1).setText("40")
    d.accept()
    assert d.result() == 0 and "at most 1" in told[0]


@pytest.fixture
def days(window, monkeypatch, tmp_path):
    """The tutorial data, loaded, gated and calibrated through the window."""
    accept(monkeypatch, dialogs.LoadDialog)
    window.open_example()
    assert [e.name for e in window.study.sets] == ["20260302_example", "20260309_example"]
    assert window.auto_gate_all() and window.calibrate()
    return window


def test_constructs_of_all_data_sets_together(days, monkeypatch, qtbot):
    tree, study = days.tree, days.study
    apart = [f.uid for f in study.constructs]
    days.sort_constructs("name")
    days.set_together()
    names = [tree.topLevelItem(i).text(0) for i in range(tree.topLevelItemCount())]
    assert names == [f"Ven-{who}+Cer-Partner (4)" for who in ("Weak", "Strong", "Medium")]
    assert [f.labels["Construct"] for f in study.constructs] == [n[:-4] for n in names for _ in range(4)]
    tree.itemClicked.emit(tree.topLevelItem(1), 0)
    picked = days.selected()
    assert len(picked) == 4 and {study.set_name(f) for f in picked} == {e.name for e in study.sets}
    assert "20260309" in "".join(tree.topLevelItem(1).child(i).text(0) for i in range(4))
    accept(monkeypatch, fitting.FitDialog, lambda d: d.modes.button(1).click())
    days.fit_selected()
    assert all(f.fit.kd == pytest.approx(3000, rel=0.15) for f in picked)
    assert len({f.fit.ed_max for f in picked}) == 1
    days.sort_constructs("kd")  # fitted ones first, still by construct
    assert [f.uid for f in study.constructs[:4]] == [f.uid for f in sorted(picked, key=lambda f: f.fit.kd)]
    days.filter.setText("weak")
    assert [tree.topLevelItem(i).isHidden() for i in range(3)].count(False) == 1
    days.filter.clear()
    days.set_together()
    assert sorted(f.uid for f in study.constructs) == sorted(apart) and tree.topLevelItemCount() == 2


def test_order_by_hand(days, monkeypatch, qtbot, tmp_path):
    """Files and whole constructs are dragged in the list of all data sets."""
    from PySide6.QtGui import QDragMoveEvent, QDropEvent

    tree, study = days.tree, days.study
    days.sort_constructs("name")
    if days.study.by[1]:
        days.sort_constructs("name")
    days.set_together()
    heading = tree.topLevelItem
    names = lambda: [heading(i).text(0).split("+")[0][4:] for i in range(tree.topLevelItemCount())]  # noqa: E731
    order = lambda: [f.uid for f in study.constructs]  # noqa: E731
    assert names() == ["Medium", "Strong", "Weak"]
    first = order()

    def drop(target, share, mime=None):
        """``share``: how far down the row the mouse is."""
        r = tree.visualItemRect(target)
        at = QPointF(r.center().x(), r.top() + share * r.height())
        args = Qt.DropAction.MoveAction, mime or tree.mimeData([tree.groups[0].child(0)]), \
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier  # fmt: skip
        move = QDragMoveEvent(at.toPoint(), *args)
        tree.dragMoveEvent(move)
        assert move.isAccepted()
        tree.dropEvent(QDropEvent(at, *args))

    # The heading of the last construct goes to the top
    monkeypatch.setattr("flowfret.gui.tree.QDrag.exec", lambda d, _a: drop(heading(0), 0.5, d.mimeData()))
    view, r = tree.viewport(), tree.visualItemRect(heading(2))
    qtbot.mousePress(view, Qt.MouseButton.LeftButton, pos=r.center())
    qtbot.mouseMove(view, r.center() + QPoint(0, -40))
    assert names() == ["Weak", "Medium", "Strong"] and study.by[0] == "hand"
    assert days.table.item(0, 1).text().startswith("Ven-Weak")
    # A click still selects the files
    qtbot.mouseClick(view, Qt.MouseButton.LeftButton, pos=tree.visualItemRect(heading(1)).center())
    assert [f.labels["Construct"] for f in days.selected()] == ["Ven-Medium+Cer-Partner"] * 4

    # A file within its construct, then into another one
    f = heading(0).child(3).data(0, ROLE)
    tree.fill(study, [f])
    drop(heading(0).child(0), 0.05)
    assert study.constructs[0] is f and names() == ["Weak", "Medium", "Strong"]
    drop(heading(2).child(1), 0.95)
    assert study.constructs[-3] is f and f.labels["Construct"] == "Ven-Strong+Cer-Partner"
    assert "Undo" in days.statusBar().currentMessage()
    days.undo()
    assert study.constructs[0] is f and f.labels["Construct"] == "Ven-Weak+Cer-Partner"

    # The order survives sorting, switching the list and the project file
    mine = order()
    days.sort_constructs("name")
    assert order() == first and names() == ["Medium", "Strong", "Weak"]
    days.sort_constructs("hand")
    days.set_together()
    days.set_together()
    assert order() == mine
    study.remove([study.constructs[5]])
    del mine[5]
    assert order() == mine
    again = project.load(project.save(study, tmp_path / "hand"))
    assert again.group == study.group
    assert [f.uid for f in again.constructs] == mine


def drag(qtbot, view, start, end):
    """The way of a mouse from one place to another."""
    left = Qt.MouseButton.LeftButton
    qtbot.mousePress(view, left, pos=start)
    for pos in (start + QPoint(0, 20), end):
        move = QMouseEvent(QEvent.Type.MouseMove, QPointF(pos), QPointF(view.mapToGlobal(pos)), left, left,
                           Qt.KeyboardModifier.NoModifier)  # fmt: skip
        QApplication.sendEvent(view, move)
    qtbot.mouseRelease(view, left, pos=end)


def fit_quickly(study):
    """Values without a fit, in the order of the files."""
    for i, f in enumerate(study.constructs):
        kd = 1000.0 * (i + 1)
        ci = np.array([[0.9 * kd, 1.1 * kd], [0.4, 0.4], [0.4, 0.4]])
        f.fit = FitResult(kd=kd, ea_max=0.4, ed_max=0.4, ci=ci)


@pytest.fixture
def arranged(days):
    days.resize(1400, 900)
    if days.study.by != ("name", False):
        days.sort_constructs("name")
    days.set_group("Construct")
    fit_quickly(days.study)
    return days


def test_kd_plot_is_grouped_and_dragged(arranged, qtbot):
    study, w = arranged.study, arranged.overview
    arranged.checks["overview"].click()
    QApplication.processEvents()
    names = lambda: [t.split("+")[0][4:] for _, t in w.heads]  # noqa: E731
    assert names() == ["Medium", "Strong", "Weak"] and w.group_button.text() == "Group by: Construct"
    assert w.rows[0].name.endswith("20260302") and len({r.name for r in w.rows}) == len(w.rows)

    def at(y):
        return w.plot.mapFromScene(w.plot.plotItem.vb.mapViewToScene(QPointF(0, y)))

    def middle(y):
        return QPoint(w.plot.width() // 2, at(y).y())

    view, files = w.plot.viewport(), study.constructs
    # The heading of the last group goes above the first one
    drag(qtbot, view, middle(w.heads[2][0]), middle(w.y[0] - 0.3))
    assert names() == ["Weak", "Medium", "Strong"] and study.by[0] == "hand"
    assert arranged.tree.topLevelItem(0).text(0).startswith("Ven-Weak")
    # A file within its group, then into another one
    f = study.constructs[3]
    drag(qtbot, view, middle(w.y[3]), middle(w.y[0] - 0.3))
    assert study.constructs[0] is f and names() == ["Weak", "Medium", "Strong"]
    drag(qtbot, view, middle(w.y[0]), middle(w.y[4] + 0.3))
    assert f.labels["Construct"] == "Ven-Medium+Cer-Partner" and study.constructs[4] is f
    arranged.undo()
    assert f.labels["Construct"] == "Ven-Weak+Cer-Partner" and study.constructs[0] is f
    # A click on a heading selects the group; a click beside nothing changes nothing
    qtbot.mouseClick(view, Qt.MouseButton.LeftButton, pos=middle(w.heads[1][0]))
    assert arranged.selected() == study.constructs[4:8]
    # Compact: one label per group, any row moves the group
    w.layouts["compact"].click()
    assert len(w.heads) == 3 and w.y[1] - w.y[0] < 0.5 < w.y[4] - w.y[3]
    drag(qtbot, view, middle(w.y[9]), middle(w.y[0]))
    assert names() == ["Strong", "Weak", "Medium"]
    assert len(w.figure().axes[0].get_yticks()) == 3
    # One line per group: a click takes the dot under the mouse, or beside the dots the group
    w.shapes["bars"].click()
    w.layouts["line"].click()
    assert w.lines < 4 and len(set(w.y)) == 3 and w.bars
    middle = {g: m for g, (_, m, _) in overview.medians(w.rows, w.y).items()}
    part = [r.value for r in w.rows if r.group == w.rows[4].group]
    assert middle[w.rows[4].group] == np.median(part) and "of 4 files" in w.describe_group(w.rows[4].group)
    ax = w.figure().axes[0]
    assert w.log_on and ax.get_xscale() == "log"  # the bars end at the median
    assert [b.get_x() + b.get_width() for b in ax.patches] == pytest.approx(list(middle.values()))
    assert len(ax.lines[0].get_xdata()) == 12
    spot = lambda i: w.plot.mapFromScene(  # noqa: E731
        w.plot.plotItem.vb.mapViewToScene(QPointF(w.x[i], w.y[i]))
    )
    qtbot.mouseClick(view, Qt.MouseButton.LeftButton, pos=spot(5))
    assert arranged.selected() == [w.rows[5].file]
    qtbot.mouseClick(view, Qt.MouseButton.LeftButton, pos=QPoint(20, spot(5).y()))
    assert arranged.selected() == study.constructs[4:8]
    drag(qtbot, view, spot(9), spot(0) - QPoint(0, 5))
    assert names() == ["Medium", "Strong", "Weak"]
    assert len(set(w.figure().axes[0].lines[0].get_ydata())) == 3
    arranged.set_group(samples.NO_GROUPS)
    assert (
        not w.heads
        and not w.layouts["compact"].isEnabled()
        and w.group_button.text() == "Group by: No groups"
    )
    assert len(w.rows) == len(files)
    arranged.set_group(samples.BY_SET)
    assert [t for _, t in w.heads] == [e.name for e in study.sets]


def test_files_are_dragged_within_a_data_set(arranged, qtbot):
    """Grouped by data set, files stay with their calibration."""
    study, w = arranged.study, arranged.overview
    arranged.set_group(samples.BY_SET)
    arranged.checks["overview"].click()
    QApplication.processEvents()
    middle = lambda y: QPoint(  # noqa: E731
        w.plot.width() // 2, w.plot.mapFromScene(w.plot.plotItem.vb.mapViewToScene(QPointF(0, y))).y()
    )
    before, view = list(study.constructs), w.plot.viewport()
    drag(qtbot, view, middle(w.y[0]), middle(w.y[8]))  # another day: no
    assert study.constructs == before
    drag(qtbot, view, middle(w.y[2]), middle(w.y[0] - 0.3))
    assert study.constructs == [before[2], *before[:2], *before[3:]]


def test_kd_values_are_copied_in_columns(arranged):
    study, w = arranged.study, arranged.overview
    arranged.checks["overview"].click()
    study.constructs[0].fit.kd = 1653946.35
    study.constructs[1].fit = FitResult(kd=1.6e9, ea_max=0.3, ed_max=0.3, note=f"{NONE_NOTE}: x")
    arranged._fill_page()
    named, plain = w.copy_button.menu().actions()
    named.trigger()
    rows = [r.split("\t") for r in QApplication.clipboard().text().split("\n")]
    assert rows[0] == [f"Ven-{k}+Cer-Partner" for k in ("Medium", "Strong", "Weak")]
    assert rows[1:] == [["1653950", "5000", "9000"], ["3000", "6000", "10000"],
                        ["4000", "7000", "11000"], ["", "8000", "12000"]]  # fmt: skip
    text = arranged.statusBar().currentMessage()
    assert text == "11 Kd values copied, in 3 columns; 1 file without a measured Kd left out."
    plain.trigger()
    assert QApplication.clipboard().text().split("\n") == ["\t".join(r) for r in rows[1:]]
    # Without groups the files are the rows
    arranged.set_group(samples.NO_GROUPS)
    named.trigger()
    rows = QApplication.clipboard().text().split("\n")
    assert rows[0] == "File\tKd" and len(rows) == 12 and rows[-1].endswith("\t12000")


def test_gallery_is_grouped_and_dragged(arranged, qtbot):
    study, g = arranged.study, arranged.gallery
    arranged.checks["gallery"].click()
    QApplication.processEvents()
    heads = lambda: [it for it in map(g.list.item, range(g.list.count())) if it.data(ROLE) is None]  # noqa: E731
    names = lambda: [it.data(ROLE + 2).split("+")[0][4:] for it in heads()]  # noqa: E731
    assert names() == ["Medium", "Strong", "Weak"] and g.list.count() == 12 + 3
    rect = lambda it: g.list.visualItemRect(it)  # noqa: E731
    assert len({rect(it).top() for it in heads()}) == 3 and rect(heads()[0]).width() > 400  # a line each
    view = g.list.viewport()
    drag(qtbot, view, rect(heads()[1]).center(), rect(heads()[0]).center())
    assert names() == ["Strong", "Medium", "Weak"]
    g.list.clearSelection()
    f, left = study.constructs[1], rect(g._cards()[0])
    drag(qtbot, view, rect(g._cards()[1]).center(), left.center() - QPoint(40, 0))
    assert study.constructs[0] is f and [t.data(ROLE) for t in g._cards()] == study.constructs
    g.list.scrollToTop()
    qtbot.mouseClick(view, Qt.MouseButton.LeftButton, pos=rect(heads()[0]).center())
    assert arranged.selected() == study.constructs[:4]


def test_group_by_the_label_that_differs(arranged):
    """All files have the same construct here, and the treatment tells them apart."""
    study = arranged.study
    for i, f in enumerate(study.constructs):
        f.labels = {"Construct": "Same", "Treatment": ("1-23", "12-3", "CT full", "CT_full")[i % 4]}
    arranged.set_group(samples.AUTO)
    assert study.grouping == "Treatment"
    assert [arranged.tree.topLevelItem(i).text(0) for i in range(3)] == [
        "1-23 (3)",
        "12-3 (3)",
        "CT full (6)",
    ]
    arranged._fill_group_menu()
    on = {a.text(): a.isChecked() for a in arranged.group_menu.actions()}
    assert on == {"Data set": False, "Treatment": True, "No groups": False}
    last = study.constructs[-1]
    arranged.place_files([last], study.constructs[0], False, True)
    assert last.labels == {"Construct": "Same", "Treatment": "1-23"}
    study.sort("kd")
    middle = [np.median([f.fit.kd for f in study.constructs if study.group_of(f) == k])
              for k in dict.fromkeys(map(study.group_of, study.constructs))]  # fmt: skip
    assert len(middle) == 3 and middle[0] <= middle[-1]


def test_file_without_kd_keeps_its_place(arranged):
    """FRET below zero gives neither a Kd nor a limit."""
    study, w = arranged.study, arranged.overview
    f = study.constructs[1]
    f.fit = FitResult(kd=1.6e9, ea_max=0.3, ed_max=0.3, n=1.0, note="no binding detected: x",
                      ka_ci=np.array([-7e-7, -6e-7]))  # fmt: skip
    study.constructs[2].fit = FitResult()
    arranged.refresh_all()
    arranged.checks["overview"].click()
    assert len(w.rows) == 12 and [r.missing("kd") for r in w.rows[:4]] == ["", "no Kd", "not fitted", ""]
    assert w.plot.plotItem.vb.viewRange()[0][1] < 5  # the axis belongs to the others
    assert overview.missing(w.rows, w.y, "ka", "compact")[0][1] == "no Ka, not fitted"
    heads = [(0.0, w.rows[0].group)]
    assert overview.labels(w.rows, [0] * 12, heads, "kd", "line")[0].endswith("(no Kd, not fitted)")
    texts = [t.get_text() for t in w.figure().axes[0].texts]
    assert "no Kd" in texts and "not fitted" in texts
    assert arranged.tree.topLevelItem(0).child(1).text(2) == "no Kd"
    shown = [arranged.table.item(1, c) for c in range(arranged.table.columnCount())]
    assert "no Kd" in [it.text() for it in shown if it] and "nan" not in "".join(
        it.text() for it in shown if it
    )
    for g in study.constructs:
        g.fit = f.fit
    arranged.refresh_all()
    assert len(w.rows) == 12 and w.empty.isHidden()


def test_data_sets_in_the_window(days, monkeypatch, qtbot, tmp_path):
    a, b = days.study.sets
    accept(monkeypatch, fitting.FitDialog, lambda d: d.sources.button(2).click())
    days.fit_all()
    assert days.table.rowCount() == 12 and not days.table.isColumnHidden(0)
    want = {"Strong": 3000, "Medium": 12000, "Weak": 40000}
    for f in days.study.constructs:
        kd = next(v for k, v in want.items() if k in f.name)
        assert f.fit.kd == pytest.approx(kd, rel=0.2) and f.fit.quality in ("good", "check")
    # Constructs of both days on one plot, each with its own calibration
    pair = [a.constructs[0], b.constructs[0]]
    days.tree.fill(days.study, pair)
    days.selection_changed()
    assert days.exp is a and len(days.fret[0].clouds) == 2
    days.choose_set(b)
    assert days.cal_edits["rd1"].value() == b.cal.rd1 != a.cal.rd1
    days.edit_calibration("rd1", 2.2)
    assert a.cal.rd1 != 2.2 and days.study.fit_outdated(pair[1]) and not days.study.fit_outdated(pair[0])
    days.undo()
    assert not days.study.fit_outdated(pair[1]) and days.redo_action.isEnabled()
    days.redo()
    assert b.cal.rd1 == 2.2
    days.move_files([pair[1]], "Constructs", 0, a)
    assert a.constructs[0] is pair[1]
    days.undo()
    monkeypatch.setattr(main.QInputDialog, "getItem", lambda *_a: ("20260302_example", True))
    days.study.active = b
    days.copy_calibration()
    assert b.cal == a.cal and b.cal is not a.cal
    days.remove_set(b)
    assert len(days.study.sets) == 1 and days.table.isColumnHidden(0)
    days.undo()
    assert len(days.study.sets) == 2
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *_a: (str(tmp_path / "r.pdf"), ""))
    days.export_report()
    assert (tmp_path / "r.pdf").stat().st_size > 50_000
    shown = []
    monkeypatch.setattr(main.Details, "exec", lambda d: shown.append(d))
    days.tree.fill(days.study, a.constructs[:1])
    days.show_record()
    assert shown


def test_a_second_folder_becomes_a_data_set(ready, data, monkeypatch):
    accept(monkeypatch, dialogs.LoadDialog, lambda d: None)
    assert ready.scan(data)
    assert len(ready.study.sets) == 2 and len({e.name for e in ready.study.sets}) == 2
    assert not ready.study.sets[1].cal.ready() and ready.study.sets[0].cal.ready()
    ready.undo()
    assert len(ready.study.sets) == 1
    # A folder of constructs alone joins the present data set
    rows = [r for r in pipeline.scan_folder(data, ready.exp) if r[1] == "Constructs"]
    d = dialogs.LoadDialog([("more", rows)], ready.study, ready)
    assert d.selected()[0][0] is ready.study.sets[0]


def test_work_is_recovered_after_a_crash(ready, monkeypatch, tmp_path, qtbot):
    ready.edit_calibration("rd1", 3.25)
    ready.keep_copy()
    ready.recovery.wait()
    copy = ready.recovery.copy
    assert copy.exists() and recovery.left_behind() == []  # this window is still open
    ready.recovery.lock.unlock()  # what the end of the program does
    monkeypatch.setattr(QMessageBox, "question", lambda *_a: QMessageBox.StandardButton.Yes)
    other = main.MainWindow()
    qtbot.addWidget(other, before_close_func=lambda w: setattr(w, "unsaved", False))
    other.offer_recovery()
    assert other.exp.cal.rd1 == 3.25 and other.unsaved and other.path == ready.path
    other.recovery.wait()
    assert not copy.exists() and other.recovery.copy.exists()
    other.unsaved = False
    other.close()
    assert not other.recovery.copy.exists()


def test_red_stays_out_of_the_way(ready, window):
    assert not ready.split_action.isVisible() and all(w.isHidden() for w in ready.red_rows)
    assert not any("Red" in g.text(0) for g in ready.tree.groups)


def test_red_channel_window(window, monkeypatch, tmp_path, qtbot):
    synth.experiment(tmp_path / "red", red=True, inhibited_by=6000.0, constructs={"Ven-A+Cer-B-1": 5000.0})
    accept(monkeypatch, dialogs.LoadDialog)
    window.scan(tmp_path / "red")
    window.auto_gate_all()

    def use(d):
        d.channel.setCurrentIndex(d.channel.findData(synth.RED))
        d.choose()
        d.keep.setCurrentIndex(1)
        d.plot.lines[0].setValue(float(red.spread(900)))
        d.plot.lines[0].sigPositionChangeFinished.emit(d.plot.lines[0])

    window.calibrate()
    accept(monkeypatch, red.RedDialog, use)
    window.red_channel()
    e = window.exp
    assert e.cal.red_leaks() and e.red_keep == "positive" and e.red_cut == pytest.approx(900, rel=0.01)
    assert not window.red_rows[0].isHidden() and window.split_action.isVisible()
    window.tree.fill(window.study, e.constructs)
    accept(monkeypatch, red.LevelsDialog, lambda d: d.n.setValue(2))
    window.split_red()
    assert len(e.constructs) == 3 and len(window.selected()) == 2 and len(window.fret[0].clouds) == 2


def test_tutorial(window, qtbot):
    window.tutorial()
    assert "Fit" in window._tutorial.findChild(QTextBrowser).toPlainText()
    window._tutorial.close()


def test_steps_show_what_is_next(ready, monkeypatch, tmp_path):
    text = lambda k: ready.steps.buttons[k].toolTip()  # noqa: E731
    assert "3 of 3" in text("fit") and ready.steps.buttons["report"].property("place") == "next"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "r.pdf"), ""))
    ready.steps.buttons["report"].click()
    assert "written" in text("report")
    ready.edit_calibration("rd1", 3.1)
    assert "outdated" in text("fit") and "outdated" in text("report")


def test_sorting_constructs_by_button_and_header(ready):
    ready.sort_constructs("kd")
    kds = [f.fit.kd for f in ready.study.constructs]
    assert kds == sorted(kds)
    ready.sort_constructs("kd")  # again: reversed
    assert [f.fit.kd for f in ready.study.constructs] == kds[::-1]
    names = [ready.table.horizontalHeaderItem(c).text() for c in range(ready.table.columnCount())]
    ready.table.horizontalHeader().sectionClicked.emit(names.index("File"))
    assert [f.name for f in ready.study.constructs] == sorted(f.name for f in ready.study.constructs)
    ready._fill_sort_menu()
    assert "Name (ascending)" in [a.text() for a in ready.sort_menu.actions()]
    ready.undo()
    assert [f.fit.kd for f in ready.study.constructs] == kds[::-1]


def test_the_results_table_is_short(ready, tmp_path):
    t = ready.table
    column = {t.horizontalHeaderItem(c).text(): c for c in range(t.columnCount())}
    shown = lambda: [k for k, c in column.items() if not t.isColumnHidden(c)]  # noqa: E731
    assert shown() == ["File", "Kd", "95% range", "Cells"]
    f = ready.study.constructs[0]
    assert t.item(0, column["95% range"]).text() == plots.range_text(f.fit)
    ready.all_columns.click()
    assert {"Ka", "Kd_lo", "EAmax", "Fit"} <= set(shown()) and "95% range" not in shown()
    ready.all_columns.click()
    assert len(shown()) == 4
    t.horizontalHeader().sectionClicked.emit(column["95% range"])
    assert ready.study.by[0] == "range"
    ready.copy_table()  # copies and exports hold everything
    header = QApplication.clipboard().text().splitlines()[0].split("\t")
    assert {"Ka", "Kd_lo", "EDmax", "Options"} <= set(header) and "95% range" not in header
    f.fit = type(f.fit)(kd=2e5, ci=((1.5e5, np.inf), (0, 1), (0, 1)), ka_ci=(-1e-6, 6e-6), note=NONE_NOTE)
    ready.refresh()
    row = ready.study.constructs.index(f)
    assert t.item(row, column["Kd"]).text() == "> 150,000" and not t.item(row, column["95% range"]).text()


def test_controls_fold_once_they_are_used(window, data, monkeypatch):
    accept(monkeypatch, dialogs.LoadDialog)
    window.scan(data)
    tree = window.tree
    box = lambda: tree._controls[0]  # noqa: E731
    assert box().text(0) == "Controls (7)" and box().isExpanded()  # to be looked at first
    assert window.auto_gate_all() and window.calibrate()
    assert not box().isExpanded()
    dimer = window.exp.files["Dimers"][0]
    tree.fill(window.study, [dimer])  # a selected control stays in sight
    assert box().isExpanded() and tree.files() == [dimer]
    tree.fill(window.study, window.exp.constructs[:1])
    assert not box().isExpanded()
    tree.set_filter("dimers")
    assert box().isExpanded()
    tree.set_filter("")
    assert not box().isExpanded()
    box().setExpanded(True)  # by hand: stays open
    window.refresh_all()
    assert box().isExpanded()


def test_only_kd_and_its_range_are_shown(ready):
    f = ready.study.constructs[0]
    f.fit.note = "a remark"
    ready.refresh_all()
    lo, hi = f.fit.kd_range
    row = next(g.child(0) for g in ready.tree.groups if g.text(0).startswith("Constructs"))
    assert row.text(3) == f"{plots.readable(lo)}–{plots.readable(hi)}" and not row.toolTip(3)
    names = [ready.table.horizontalHeaderItem(c).text() for c in range(ready.table.columnCount())]
    assert not {"Quality", "Note"} & set(names)
    assert ready.kd.text().endswith(plots.readable(f.fit.kd)) and "remark" not in ready.note.text()
    ready.sort_constructs("range")
    wide = [b / a for a, b in (f.fit.kd_range for f in ready.study.constructs)]
    assert wide == sorted(wide)


def test_look_in_light_and_dark(ready, qapp):
    from flowfret.gui import theme

    before = qapp.style().name(), qapp.palette(), qapp.styleSheet()
    try:
        theme.install(qapp)
        assert set(theme.LIGHT) == set(theme.DARK)
        images = re.findall(r'url\("(.+?)"\)', qapp.styleSheet())
        assert images and all(Path(p).exists() for p in images)
        for colors in (theme.DARK, theme.LIGHT):
            qapp.setPalette(theme._palette(colors))
            assert theme.color("text") == colors["text"] == plots.ink()
            ready.grab()
    finally:
        qapp.setStyle(before[0])
        qapp.setPalette(before[1])
        qapp.setStyleSheet(before[2])


def test_gallery(ready, qtbot):
    ready.checks["gallery"].click()
    g = ready.gallery
    qtbot.waitUntil(lambda: not g._todo, timeout=5000)
    assert g.list.count() == 3 and g.isVisible() and not ready.split.isVisible()
    g.list.clearSelection()
    g.list.item(2).setSelected(True)
    assert ready.selected() == [ready.study.constructs[2]]
    assert g.kinds.isHidden()  # everything is fitted: nothing to filter
    f = ready.study.constructs[0]
    f.fit = type(f.fit)()
    ready.refresh_all()
    assert not g.kinds.isHidden()
    g._filter("open")
    assert g.list.count() == 1
    g._filter("all")
    g.opened.emit(ready.study.constructs[1])
    assert ready.split.isVisible() and ready.selected() == [ready.study.constructs[1]]


def test_kd_of_all_constructs(ready, qtbot, monkeypatch, tmp_path):
    files, w = ready.study.constructs, ready.overview
    ready.checks["gallery"].click()
    ready.checks["overview"].click()
    assert w.isVisible() and not ready.checks["gallery"].isChecked() and not ready.bar.isVisible()
    assert [r.value for r in w.rows] == [f.fit.kd for f in files]
    view = lambda: w.plot.plotItem.vb.viewRange()[0]  # noqa: E731
    assert view()[0] < np.log10(min(f.fit.kd for f in files)) and view()[1] < 7
    w.shapes["bars"].click()
    top = max(f.fit.kd_range[1] for f in files)
    assert view()[0] == pytest.approx(0, abs=1) and view()[1] == pytest.approx(1.06 * top)
    w.values["ka"].click()
    assert [r.value for r in w.rows] == [f.fit.ka for f in files]
    at = w.plot.plotItem.vb.mapViewToDevice(QPointF(0, 2)) or w.plot.plotItem.vb.mapViewToScene(QPointF(0, 2))
    qtbot.mouseClick(w.plot.viewport(), Qt.MouseButton.LeftButton, pos=at.toPoint())
    assert ready.selected() == [files[2]] and w.chosen == {files[2].uid}
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *a: (str(tmp_path / "kd.pdf"), ""))
    w.save.click()
    assert (tmp_path / "kd.pdf").stat().st_size > 1000
    w.opened.emit(files[1])
    assert ready.split.isVisible() and ready.selected() == [files[1]] and ready.bar.isVisible()


def test_fit_buttons_of_the_toolbar(ready, monkeypatch):
    done = []
    monkeypatch.setattr(ready, "fit_selected", lambda: done.append("one"))
    monkeypatch.setattr(ready, "fit_all", lambda: done.append("all"))
    ready.steps.one.click()
    ready.steps.buttons["fit"].click()
    assert done == ["one", "all"]
    assert all(
        not b.icon().isNull() for b in (ready.steps.all, ready.steps.one, *ready.steps.buttons.values())
    )


def test_trying_other_values_moves_the_cells(ready, qtbot):
    f = ready.selected()[0]
    kd, x = f.fit.kd, ready.fret[1].clouds[0].x.copy()
    ready.try_values()
    ready.trial_box.sliders["kd"].setValue(300)
    now = ready.trial_box.trial.now
    assert now.kd == pytest.approx(kd * 10, rel=0.01) and f.fit.kd == kd
    moved = ready.fret[1].clouds[0].x
    assert np.nanmedian(moved) > np.nanmedian(x)  # weaker binding leaves more partner free
    assert "×" in ready.trial_box.verdict.text()
    ready.trial_box.back.click()
    assert ready.trial_box.trial.now.kd == kd
    ready.trial_box.sliders["kd"].setValue(300)
    ready.trial_box.use.click()
    assert f.fit.mode == "typed" and f.fit.kd == pytest.approx(kd * 10, rel=0.01)
    assert ready.trial_box.isHidden()


def test_sample_table_and_colours(ready, monkeypatch):
    from flowfret.gui import samples as table

    def edit(d):
        c = d.columns.index("Treatment") + 1
        d.table.item(0, c).setText("Drug")
        QApplication.clipboard().setText("File\tPassage\n" + d.table.item(1, 0).text() + "\t7")
        d.paste()
        d.apply_ = None

    accept(monkeypatch, table.SampleDialog, edit)
    ready.edit_samples()
    a, b, *_ = ready.study.constructs
    assert a.labels["Treatment"] == "Drug" and b.labels["Passage"] == "7"
    ready.tree.fill(ready.study, [a, b])
    ready.selection_changed()
    ready.color_by.setCurrentText("Treatment")
    ready._draw()
    assert [c.name for c in ready.fret[0].clouds] == ["Drug", "not given"]


def test_calibration_error_history_and_planner(ready, monkeypatch, qtbot):
    from flowfret.gui import planning

    ready.add_calibration_error()
    assert not ready.total.isHidden() and "calibration" in ready.total.text()
    d = planning.CalibrationHistory(ready.study, ready)
    qtbot.addWidget(d)
    assert len(d.days) == 1
    monkeypatch.setattr(planning, "COUNTS", (50, 200))
    p = planning.PlannerDialog(ready.study, ready.study.constructs[0], ready)
    qtbot.addWidget(p)
    p.calculate()
    assert "×" in p.tables["held"].item(1, 1).text() and p.verdict.text()


def test_findings_window(ready, qtbot):
    from flowfret.core.checks import Finding
    from flowfret.gui import guide

    f = ready.study.constructs[1]
    ready.findings = [Finding("warning", "Few cells", "Example", [f], ready.exp)]
    ready.refresh()
    assert ready.steps.findings.text() == "Check: 1 warning"
    d = guide.FindingsDialog(ready.findings, False, ready)
    qtbot.addWidget(d)
    d.show_files.connect(ready._picked)
    d._show(guide.QUrl("files:0"))
    assert ready.selected() == [f]


def test_unknown_channels_are_chosen_once(qtbot, window, monkeypatch, tmp_path):
    names = ["FSC-A", "FSC-H", "SSC-A", "SSC-H", "Ch1", "Ch2", "Ch3", "Time"]  # YFP, CFP, FRET
    write = synth.write_fcs
    monkeypatch.setattr(example, "write_fcs", lambda p, _n, data, **k: write(p, names, data, **k))
    synth.experiment(tmp_path / "a", n=3000)
    asked = []

    def choose(d):
        asked.append([k.missing for k in d.kinds])
        assert d.lists["CFP"].currentText() == "Choose…" and d.lists["FSCA"].currentData() == "FSC-A"
        for role, name in (("CFP", "Ch2"), ("YFP", "Ch1"), ("FRET", "Ch3")):
            d.lists[role].setCurrentIndex(d.lists[role].findData(name))

    def load(d):  # as if Load was pressed
        d.accept()
        return QDialog.DialogCode.Accepted if d.result() else QDialog.DialogCode.Rejected

    accept(monkeypatch, channels.ChannelDialog, choose)
    monkeypatch.setattr(dialogs.LoadDialog, "exec", load)
    assert window.scan(tmp_path / "a")
    assert asked == [[["CFP", "YFP", "FRET"]]]
    assert {f.events.names["CFP"] for f in window.study.all_files()} == {"Ch2"}
    assert Settings.load().channels.by_cytometer["Synthetic"]["YFP"] == "Ch1"  # for the next start too
    window.unsaved = False
    window.new()
    assert window.scan(tmp_path / "a") and len(asked) == 1


def test_channels_of_loaded_files_can_change(ready, monkeypatch):
    e = ready.exp
    pipeline.fit_all(e, "Free Fit")
    ready.changed("Fit")
    before = e.constructs[0].events

    def swap(d):
        assert d.lists["CFP"].currentData() == "BV421-A"
        d.lists["CFP"].setCurrentIndex(d.lists["CFP"].findData("BV510-A"))
        d.lists["FRET"].setCurrentIndex(d.lists["FRET"].findData("BV421-A"))

    accept(monkeypatch, channels.ChannelDialog, swap)
    ready.choose_channels()
    assert e.constructs[0].events.names["CFP"] == "BV510-A" and e.status["ra"] == "stale"
    assert all(e.fit_outdated(f) for f in e.constructs)
    ready.undo()
    assert e.constructs[0].events is before and not any(e.fit_outdated(f) for f in e.constructs)


def test_two_roles_cannot_share_a_channel(qtbot, ready, monkeypatch):
    paths = [f.path for f in ready.study.all_files()]
    d = channels.ChannelDialog(pipeline.cytometers(paths, ready.settings), ready.settings.channels)
    qtbot.addWidget(d)
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: warned.append(a[-1]))
    assert d.choices() == {}
    d.lists["FRET"].setCurrentIndex(d.lists["CFP"].currentIndex())
    d.accept()
    assert "three different" in warned[0] and not d.result()


def test_settings_forget_a_cytometer(qtbot):
    s = Settings()
    s.channels.by_cytometer["Mine"] = {"CFP": "A", "YFP": "B", "FRET": "C"}
    d = forms.SettingsDialog(s)
    qtbot.addWidget(d)
    assert d.collect() == s
    d.channels.forget.click()
    assert d.collect().channels.by_cytometer == {}


def test_cancel_in_the_red_window_takes_everything_back(window, monkeypatch, tmp_path):
    synth.experiment(tmp_path / "a", n=3000, red=True)
    accept(monkeypatch, dialogs.LoadDialog)
    window.scan(tmp_path / "a")

    pipeline.auto_gate_all(window.exp)
    pipeline.calibrate(window.exp)
    pipeline.fit_all(window.exp, "Free Fit")
    window.changed("Fit")
    window.unsaved = False
    key, past = window.history.now.key, len(window.history.past)

    def cancelled(d):
        d.channel.setCurrentIndex(d.channel.findData(synth.RED))
        d.choose()
        assert window.exp.has_red()
        return 0

    monkeypatch.setattr(red.RedDialog, "exec", cancelled)
    window.red_channel()
    assert not window.exp.has_red() and window.history.now.key == key
    assert len(window.history.past) == past and not window.history.future and not window.unsaved
    assert not any(window.exp.fit_outdated(f) for f in window.exp.constructs)
    assert "RED" not in window.settings.channels.explicit


def test_outdated_results_are_marked(ready, qtbot):
    f = ready.study.constructs[0]
    f.fit_signature = "other data"
    ready.changed("x")
    g, o = ready.gallery, ready.overview
    g.fill(ready.study)
    o.fill(ready.study)
    assert [it.data(ROLE + 6) for it in g._cards()] == [True] + [False] * (len(g._cards()) - 1)
    assert not o.old_note.isHidden() and "Outdated" in o.describe(o.rows[0])
    f.fit_signature = ready.study.signature(f)
    o.fill(ready.study)
    assert o.old_note.isHidden()


def test_recovery_copy_is_written_in_the_background(ready, monkeypatch):
    go, write = threading.Event(), project.write
    monkeypatch.setattr(project, "write", lambda d: (go.wait(20), write(d)))
    ready.edit_calibration("rd1", 3.25)
    ready.keep_copy()
    assert ready.recovery.busy and not ready.recovery.copy.exists()
    ready.edit_calibration("rd1", 3.5)  # work goes on; the next round waits
    ready.keep_copy()
    go.set()
    ready.recovery.wait()
    assert project.load(ready.recovery.copy).sets[0].cal.rd1 == 3.25
    ready.keep_copy()
    ready.recovery.wait()
    assert project.load(ready.recovery.copy).sets[0].cal.rd1 == 3.5
