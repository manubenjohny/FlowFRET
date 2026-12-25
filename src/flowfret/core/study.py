"""Several data sets analysed together, each with its own controls and calibration."""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from datetime import datetime
from pathlib import Path

from . import samples
from .experiment import DataFile, Experiment, no_progress, parallel
from .fret import Cells
from .naming import CONSTRUCTS
from .settings import Settings

LOG_LINES = 5000


class Study:
    """One or more data sets that share the settings.

    Everything that concerns a file (cells, counts, fits) uses the calibration, limits
    and gates of the data set the file belongs to. The methods that take a file have the
    same names as those of ``Experiment``, so tables, figures and fits work on both.
    """

    def __init__(self, settings: Settings | None = None, say: Callable[[str], None] | None = None):
        self._settings = settings or Settings()
        self._say = say or (lambda _msg: None)
        self.log: list[str] = []  # kept with the project
        self.sets: list[Experiment] = []
        self.active = self.new_set()
        self.group = samples.BY_SET  # what stands together: a data set, or files with the same label
        self.by = ("name", False)  # key of the order, and whether it is reversed
        self.hand: list[str] = []  # uids in the order made by dragging
        self._rank: dict[str, int] = {}
        self.group_known = False  # whether the project file said how to group
        self._ranked = ""  # the group this order was made for

    @classmethod
    def of(cls, *sets: Experiment, say: Callable[[str], None] | None = None) -> Study:
        out = cls(sets[0].settings, say or sets[0].say)
        out.sets = []
        for s in sets:
            out.adopt(s)
        out.active = out.sets[0]
        return out

    # --- data sets ---------------------------------------------------------
    @property
    def many(self) -> bool:
        return len(self.sets) > 1

    def new_set(self, name: str = "") -> Experiment:
        return self.adopt(Experiment(self._settings), name)

    def adopt(self, exp: Experiment, name: str | None = None) -> Experiment:
        """Add a data set; its name is made unique."""
        exp.settings = self._settings
        exp.say = lambda msg: self.say(msg, exp)
        exp.name = self.unique(exp.name if name is None else name)
        self.sets.append(exp)
        return exp

    def unique(self, name: str, but: Experiment | None = None) -> str:
        taken = {s.name for s in self.sets if s is not but}
        base, k = name.strip() or ("Data set" if taken else ""), 2
        name = base
        while name in taken:
            name, k = f"{base} ({k})", k + 1
        return name

    def name_sets(self) -> None:
        """Data sets without a name take that of the folder of their files."""
        for s in self.sets:
            if not s.name and s.all_files():
                s.name = self.unique(Path(s.all_files()[0].path).parent.name, s)

    def drop_set(self, exp: Experiment) -> None:
        self.sets.remove(exp)
        if not self.sets:
            self.new_set()
        if self.active is exp:
            self.active = self.sets[0]

    def owner(self, f: DataFile) -> Experiment:
        for s in (self.active, *self.sets):
            if any(f is g for g in s.files[f.category]):
                return s
        raise KeyError(f.name)

    def say(self, msg: str, exp: Experiment | None = None) -> None:
        if exp is not None and self.many:
            warn = "Warning: " if msg.startswith("Warning: ") else ""
            msg = f"{warn}[{exp.name}] {msg[len(warn) :]}"
        self.log.append(f"{datetime.now():%Y-%m-%d %H:%M:%S}  {msg}")
        del self.log[:-LOG_LINES]
        self._say(msg)

    @property
    def settings(self) -> Settings:
        return self._settings

    @settings.setter
    def settings(self, new: Settings) -> None:
        self._settings = new
        for s in self.sets:
            s.settings = new

    # --- files of every data set -------------------------------------------
    def all_files(self) -> list[DataFile]:
        return [f for s in self.sets for f in s.all_files()]

    @property
    def together(self) -> bool:
        """Constructs of all data sets in one order, instead of set by set."""
        return self.group != samples.BY_SET

    @property
    def grouping(self) -> str:
        """The label that makes a group, also where the program chooses it."""
        if self.group == samples.AUTO:
            return samples.best_group([f for s in self.sets for f in s.constructs])
        return self.group

    def group_of(self, f: DataFile) -> tuple:
        return samples.group_key(f, self.grouping) if self.together else (self.set_name(f),)

    def group_name(self, f: DataFile) -> str:
        return samples.group_name(f, self.grouping) if self.together else self.set_name(f)

    def set_group(self, group: str) -> None:
        self.group, self._rank = group, {}

    def short_sets(self) -> dict[str, str]:
        """Names of the data sets without the end they all share, for lists with little room."""
        names = [s.name for s in self.sets if s.constructs]
        end = os.path.commonprefix([n[::-1] for n in names])[::-1] if len(names) > 1 else ""
        cut = min((i for i in (end.find(c) for c in "-_ ") if i >= 0), default=-1)
        end = end[cut:] if cut >= 0 else ""
        if not all(len(n) > len(end) for n in names):
            end = ""
        return {s.name: s.name.removesuffix(end) for s in self.sets}

    @property
    def constructs(self) -> list[DataFile]:
        files = [f for s in self.sets for f in s.constructs]
        if self.together:
            if self._ranked != self.grouping or any(f.uid not in self._rank for f in files):
                self._arrange(files)
            files.sort(key=lambda f: self._rank[f.uid])
        return files

    def _arrange(self, files) -> None:
        if self.by[0] == samples.HAND:  # files added since then come last in their group
            place = {uid: i for i, uid in enumerate(self.hand)}
            files = samples.by_group(sorted(files, key=lambda f: place.get(f.uid, len(place))), self.grouping)
        else:
            files = samples.together(self, files, *self.by, self.grouping)
        self._ranked = self.grouping
        self._rank = {f.uid: i for i, f in enumerate(files)}

    def place(self, files, beside: DataFile, after: bool = False, join: bool = True) -> None:
        """Move files next to another one in the list of all data sets. With ``join`` they
        get its label and so belong to its group; without it whole groups move."""
        now, group = self.constructs, self.grouping
        moving = {f.uid for f in files}
        at = now.index(beside) + after
        head = [f for f in now[:at] if f.uid not in moving]
        tail = [f for f in now[at:] if f.uid not in moving]
        for f in files if join else ():
            if samples.group_key(f, group) != samples.group_key(beside, group):
                new = {k: beside.labels.get(k, "") for k in samples.group_fields(group)}
                if "Construct" in new:
                    new["Construct"] = new["Construct"] or beside.name
                f.labels = {k: v for k, v in {**f.labels, **new}.items() if v}
        new = samples.by_group([*head, *(f for f in now if f.uid in moving), *tail], group)
        self.set_group(group)  # stays, also if the labels now suggest another one
        self.hand, self.by, self._rank = [f.uid for f in new], (samples.HAND, False), {}

    def remove(self, files: Iterable[DataFile]) -> None:
        for f in list(files):
            self.owner(f).remove([f])

    def move(self, f: DataFile, exp: Experiment, category: str, position: int | None = None) -> None:
        """To another category, or to another data set, whose calibration then applies."""
        old = self.owner(f)
        if old is not exp:
            old.remove([f])
            f.category = category
            exp.files[category].append(f)
            exp.touch(category)
        exp.move(f, category, position)

    # --- one file, with its own calibration --------------------------------
    def ready(self, f: DataFile) -> bool:
        return self.owner(f).cal.ready()

    def set_name(self, f: DataFile) -> str:
        return self.owner(f).name

    def label(self, f: DataFile) -> str:
        return f"{self.set_name(f)} / {f.name}" if self.many else f.name

    def cells(self, f: DataFile, region: bool = True, limit: int | None = None) -> Cells:
        return self.owner(f).cells(f, region, limit)

    def n_cells(self, f: DataFile) -> int:
        return self.owner(f).n_cells(f)

    def signature(self, f: DataFile) -> str:
        return self.owner(f).signature(f)

    def fit_outdated(self, f: DataFile) -> bool:
        return self.owner(f).fit_outdated(f)

    def sort(self, by: str, descending: bool = False) -> None:
        """Order the constructs of every data set by a value or a label."""
        for s in self.sets if by not in ("", samples.HAND) else ():
            s.files[CONSTRUCTS][:] = samples.sort_files(s, s.constructs, by, descending)
        self.by, self._rank = (by, descending), {}

    def count_all(self) -> None:
        for _ in parallel(self.n_cells, self.constructs, no_progress, "Counting"):
            pass
