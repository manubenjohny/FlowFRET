import os
import sys
from pathlib import Path

if os.environ.setdefault("QT_QPA_PLATFORM", "offscreen") == "offscreen":
    # Without this the screen is 800 x 800, smaller than the window
    screen = os.path.relpath(Path(__file__).with_name("screen.json")).replace("\\", "/")
    os.environ["QT_QPA_PLATFORM"] = f"offscreen:configfile={screen}"
sys.path.insert(0, str(Path(__file__).parent))

import pytest

import synth
from flowfret.core import pipeline
from flowfret.core.experiment import Experiment
from flowfret.core.settings import Settings


@pytest.fixture(autouse=True)
def own_folders(tmp_path, monkeypatch):
    """Tests never touch the settings or the cache of the person running them."""
    monkeypatch.setenv("FLOWFRET_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("FLOWFRET_CACHE_DIR", str(tmp_path / "cache"))


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    folder = tmp_path_factory.mktemp("experiment")
    synth.experiment(folder)
    return folder


def loaded(folder) -> Experiment:
    exp = Experiment(Settings())
    exp.log = []
    exp.say = exp.log.append
    pipeline.load(exp, [(p, c) for p, c, _ in pipeline.scan_folder(folder, exp) if c])
    return exp


@pytest.fixture
def exp(data):
    return loaded(data)


@pytest.fixture
def fitted(exp):
    pipeline.auto_gate_all(exp)
    pipeline.calibrate(exp)
    pipeline.fit_all(exp, "Free Fit")
    return exp
