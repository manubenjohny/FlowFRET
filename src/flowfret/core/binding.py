"""Binding models. Register a new one to make it available in the fit options.

A model turns total donor and acceptor into two saturation terms between 0 and 1:

    E_D = EDmax * f_D        E_A = EAmax * f_A

A plugin file in the ``plugins`` folder next to settings.json can add a model:

    from flowfret.core.binding import BindingModel, register
    register(BindingModel("my model", "What it does", my_function))

where ``my_function(nd, na, kd, n)`` returns ``(f_D, f_A)``.
"""

from __future__ import annotations

import importlib.util
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .fret import free_concentrations

Fractions = Callable[..., tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class BindingModel:
    name: str
    description: str
    fractions: Fractions
    # d(f_D, f_A)/dKd; a central difference is used when absent
    derivative: Fractions | None = None

    def slopes(self, nd, na, kd, n):
        if self.derivative is not None:
            return self.derivative(nd, na, kd, n)
        h = 1e-5 * max(abs(kd), 1e-6)
        up, down = self.fractions(nd, na, kd + h, n), self.fractions(nd, na, kd - h, n)
        return tuple((u - d) / (2 * h) for u, d in zip(up, down, strict=True))

    def curves(self, x, kd, n=1.0):
        """Saturation terms against free partner, for drawing: (E_D side, E_A side)."""
        with np.errstate(all="ignore"):
            return x / (x + (kd / n if n > 1 else kd)), x / (x + (kd * n if n < 1 else kd))


MODELS: dict[str, BindingModel] = {}


def register(model: BindingModel) -> BindingModel:
    MODELS[model.name] = model
    return model


def _one_to_one(nd, na, kd, n=1.0):
    s = nd + na + kd
    disc = np.sqrt(np.maximum(s * s - 4 * nd * na, 0))
    bound = 2 * nd * na / (s + disc)
    return bound / nd, bound / na


def _one_to_one_slope(nd, na, kd, n=1.0):
    s = nd + na + kd
    disc = np.sqrt(np.maximum(s * s - 4 * nd * na, np.finfo(float).tiny))
    d = -2 * nd * na / (s + disc) / disc
    return d / nd, d / na


def _stoichiometric(nd, na, kd, n=1.0):
    dfree, afree = free_concentrations(nd, na, kd, n)
    return (
        afree / (afree + (kd / n if n > 1 else kd)),
        dfree / (dfree + (kd * n if n < 1 else kd)),
    )


register(
    BindingModel("1:1", "One donor binds one acceptor (original program)", _one_to_one, _one_to_one_slope)
)
register(BindingModel("nD/nA", "Uses each file's nD/nA stoichiometry in the fit too", _stoichiometric))


def load_plugins(folder: Path) -> list[str]:
    """Run every .py file in ``folder``; returns one message per file that failed."""
    problems = []
    for p in sorted(folder.glob("*.py")) if folder.is_dir() else []:
        try:
            spec = importlib.util.spec_from_file_location(f"flowfret_plugin_{p.stem}", p)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
        except Exception as e:  # a broken plugin must not stop the program
            problems.append(f"Plugin {p.name} was not loaded: {e}")
    return problems
