"""Undo and redo: light copies of the analysis, without the event data."""

from __future__ import annotations

import copy
import hashlib
import pickle
from dataclasses import astuple, dataclass

from .naming import CATEGORIES
from .settings import Settings
from .study import Study

LIMIT = 100
FLAGS = ("name", "limits_manual", "rd1_refined", "red_keep", "red_cut")


@dataclass
class Snapshot:
    settings: Settings
    active: object
    sets: list[tuple]
    order: tuple  # how the constructs of all data sets are grouped and sorted, and the order made by hand
    key: str


def _settings_key(s: Settings) -> dict:
    d = s.to_dict()  # how plots look and where files are cached is not part of the analysis
    return {k: v for k, v in d.items() if k not in ("plot", "figure", "storage")}


def take(study: Study) -> Snapshot:
    sets, plain = [], [_settings_key(study.settings)]
    poly = lambda p: None if p is None else p.tobytes()  # noqa: E731
    for e in study.sets:
        files = {
            c: [
                (f, list(f.gates), copy.copy(f.fit), copy.copy(f.region), f.fit_signature, dict(f.labels),
                 f.events)  # fmt: skip
                for f in e.files[c]
            ]
            for c in CATEGORIES
        }
        flags = {k: getattr(e, k) for k in FLAGS}
        flags["red_on"] = list(e.red_on)
        sets.append(
            (e, flags, copy.copy(e.cal), copy.copy(e.limits), dict(e.status), e.spurious_report, files)
        )
        plain.append((id(e), flags, astuple(e.cal), astuple(e.limits), e.status, [
            (c, id(f), [poly(g) for g in gates], fit.kd, fit.ea_max, fit.ed_max, fit.n, fit.mode, fit.options,
             fit.note, poly(fit.ci), poly(fit.kd_total), poly(region.ea), poly(region.ed), signature, labels,
             events and events.uid)
            for c, rows in files.items() for f, gates, fit, region, signature, labels, events in rows
        ]))  # fmt: skip
    order = (study.group, study.by, list(study.hand))
    plain.append(order)
    key = hashlib.sha256(pickle.dumps(plain)).hexdigest()
    return Snapshot(copy.deepcopy(study.settings), study.active, sets, order, key)


def put_back(study: Study, snap: Snapshot) -> None:
    now = study.settings
    settings = copy.deepcopy(snap.settings)
    settings.plot, settings.figure, settings.storage = now.plot, now.figure, now.storage
    study.sets = [s[0] for s in snap.sets]
    study.settings = settings
    study.active = snap.active
    (group, study.by, hand) = snap.order
    study.set_group(group)
    study.hand = list(hand)
    for e, flags, cal, limits, status, report, files in snap.sets:
        for k, v in flags.items():
            setattr(e, k, list(v) if isinstance(v, list) else v)
        e.cal, e.limits, e.status = copy.copy(cal), copy.copy(limits), dict(status)
        e.spurious_report = report
        for c, rows in files.items():
            e.files[c] = [r[0] for r in rows]
            for f, gates, fit, region, signature, labels, events in rows:
                same = len(gates) == len(f.gates) and all(a is b for a, b in zip(gates, f.gates, strict=True))
                same = same and f.events is events
                f.category, f.gates, f.fit, f.region = c, list(gates), copy.copy(fit), copy.copy(region)
                f.fit_signature, f.labels, f.events = signature, dict(labels), events
                if not same:
                    e.apply_gates(f)


class History:
    def __init__(self, study: Study):
        self.study = study
        self.past: list[tuple[str, Snapshot]] = []  # (what changed next, state before it)
        self.future: list[tuple[str, Snapshot]] = []
        self.now = take(study)

    def record(self, label: str) -> bool:
        """Call after a change; False when nothing that matters is different."""
        new = take(self.study)
        if new.key == self.now.key:
            return False
        self.past.append((label, self.now))
        del self.past[:-LIMIT]
        self.future.clear()
        self.now = new
        return True

    def back_to(self, snap: Snapshot) -> None:
        """Drop all changes made since ``snap`` was the present state, as if they had not happened."""
        while self.past and self.now is not snap:
            self.now = self.past.pop()[1]
        self.future.clear()
        put_back(self.study, self.now)

    def step(self, back: bool) -> str | None:
        """Undo or redo one change; returns its name, or None at the end."""
        source, target = (self.past, self.future) if back else (self.future, self.past)
        if not source:
            return None
        label, snap = source.pop()
        target.append((label, self.now))
        put_back(self.study, snap)
        self.now = snap
        return label
