"""An extra red fluorophore: leaks, the red gate and red levels."""

import numpy as np
import pytest

import synth
from flowfret.core import export, pipeline, project
from flowfret.core.experiment import Experiment
from flowfret.core.fitting import FREE, KD_ONLY
from flowfret.core.history import History
from flowfret.core.settings import Settings
from flowfret.core.study import Study


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    f = tmp_path_factory.mktemp("red")
    synth.experiment(f, red=True, inhibited_by=6000.0, n=16000,
                     constructs={"Ven-A+Cer-B-1": 5000.0, "Ven-A+Cer-B-2": 5000.0})  # fmt: skip
    return f


@pytest.fixture
def exp(folder):
    e = Experiment(Settings())
    e.log = []
    e.say = e.log.append
    pipeline.load(e, [(p, c) for p, c, _ in pipeline.scan_folder(folder, e) if c])
    assert synth.RED in pipeline.channel_names(e)
    assert pipeline.set_red_channel(e, synth.RED) == len(e.all_files())
    pipeline.auto_gate_all(e)
    pipeline.calibrate(e)
    return e


def test_leaks_are_measured(exp):
    c, t = exp.cal, synth.Truth()
    assert (c.red_cfp, c.red_yfp, c.red_fret) == pytest.approx(t.red_leak, abs=0.003)
    assert (c.cfp_red, c.yfp_red) == pytest.approx(t.into_red, abs=0.002)
    assert c.rd1 == pytest.approx(t.rd1, rel=0.03) and c.g == pytest.approx(t.g, rel=0.06)
    assert exp.status["red"] == "done" and c.cut_red > 0


def test_correction_removes_the_effect_of_red(folder, exp):
    """E_D of a cell must not depend on red beyond the inhibition put in."""
    f = exp.constructs[0]
    t = synth.Truth()

    def error(e):
        c = e.cells(f)
        red = e.red(f, c.index)
        kd = 5000 * (1 + np.maximum(red, 0) / 6000)
        s = c.nd + c.na + kd
        want = t.emax * 2 * c.na / (s + np.sqrt(s * s - 4 * c.nd * c.na))
        bright = red > np.quantile(red, 0.8)
        return abs(np.median((c.ed - want)[bright]))

    corrected = error(exp)
    from dataclasses import replace

    exp.cal = replace(exp.cal, red_cfp=0.0, red_yfp=0.0, red_fret=0.0)
    assert corrected < 0.01 and error(exp) > 3 * corrected


def test_red_gate_keeps_red_cells(exp):
    f, dimer = exp.constructs[0], exp.files["Dimers"][0]
    n, d = exp.n_cells(f), len(exp.cells(dimer))
    exp.red_keep = "positive"
    c = exp.cells(f)
    assert 0.6 * n < len(c) < 0.9 * n and exp.n_cells(f) == len(c)
    assert exp.red(f, c.index).min() >= exp.cal.cut_red
    assert len(exp.cells(dimer)) == d  # controls carry no red protein
    exp.red_keep = "negative"
    assert len(c) + len(exp.cells(f)) == n


def test_red_levels_show_the_inhibition(exp, tmp_path):
    study = Study.of(exp)
    exp.red_keep = "positive"
    files = list(exp.constructs)
    edges = pipeline.level_edges(pipeline.red_values(study, files), 3)
    levels = pipeline.split_red(study, files, edges)
    assert [f.name for f in exp.constructs[:2]] == [files[0].name, levels[0].name] and "red 1/3" in levels[
        0
    ].name
    assert sum(exp.n_cells(f) for f in levels[:3]) == exp.n_cells(files[0])
    pipeline.fit_all(study, KD_ONLY, levels, {f.uid: (0.4, 0.4) for f in levels})
    low, mid, high = (f.fit.kd for f in levels[:3])
    assert low < mid < high and high > 2.5 * low
    # Splitting again replaces the levels
    assert len(pipeline.split_red(study, files, edges[:1])) == 4 and len(exp.constructs) == 6
    pipeline.fit_all(study, FREE)
    path = project.save(study, tmp_path / "x", embed=True)
    again = project.load(path)
    assert [f.name for f in again.constructs] == [f.name for f in study.constructs]
    assert again.constructs[0].events is again.constructs[1].events
    assert again.sets[0].red_keep == "positive" and not any(map(again.fit_outdated, again.constructs))
    n = export.write_cells(study, study.constructs, tmp_path / "c.csv")
    first, row = (tmp_path / "c.csv").read_text(encoding="utf-8-sig").splitlines()[:2]
    assert first.endswith(",red") and float(row.split(",")[-1]) > 0 and n > 0


def test_red_can_be_undone_and_switched_off(exp):
    study = Study.of(exp)
    h = History(study)
    exp.red_keep = "positive"
    h.record("gate")
    h.step(back=True)
    assert exp.red_keep == ""
    pipeline.set_red_channel(study, "")
    assert not exp.has_red() and not exp.cal.red_leaks()
