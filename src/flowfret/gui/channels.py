"""Which detector of a cytometer plays which role, chosen from what is in the files."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)  # fmt: skip

from ..core.pipeline import Cytometer
from ..core.settings import REQUIRED, ChannelSettings
from .forms import button_box
from .plots import pretty

TITLES = {
    "CFP": "Donor (CFP)", "YFP": "Acceptor (YFP)", "FRET": "FRET",
    "FSCA": "FSC, area", "FSCH": "FSC, height", "SSCA": "SSC, area", "SSCH": "SSC, height",
}  # fmt: skip
HINTS = {
    "CFP": "Donor laser, donor filter. Often 405 nm and 450 nm",
    "YFP": "Acceptor laser, acceptor filter. Often 488 nm and 530 nm",
    "FRET": "Donor laser, acceptor filter. Often 405 nm and 525 nm",
}


def in_words(c: Cytometer) -> str:
    """CFP BV421-A, YFP FITC-A, FRET not found"""
    return ", ".join(f"{r} {c.roles.get(r) or 'not found'}" for r in REQUIRED)


class ChannelDialog(QDialog):
    """One list per role with the channels of the files. The choice is kept for the cytometer."""

    def __init__(self, kinds: list[Cytometer], channels: ChannelSettings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Channels")
        self.setMinimumWidth(560)
        self.kinds, self.at = kinds, 0
        self.chosen = [dict(k.roles) for k in kinds]
        lay = QVBoxLayout(self)
        self.which = QComboBox()
        for k in kinds:
            n = len(k.files)
            self.which.addItem(f"{k.name or 'Unnamed cytometer'}, {n} file{'s' if n != 1 else ''}")
        # The one that needs an answer first
        self.at = next((i for i, k in enumerate(kinds) if k.missing), 0)
        self.which.setCurrentIndex(self.at)
        form = QFormLayout()
        form.addRow("Cytometer", self.which)
        self.lists: dict[str, QComboBox] = {}
        roles = [r for r in dict.fromkeys([*REQUIRED, *channels.tokens]) if r != "RED"]
        for role in roles:
            box = self.lists[role] = QComboBox()
            box.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
            form.addRow(TITLES.get(role, role), box)
            if role in HINTS:
                h = QLabel(HINTS[role])
                h.setObjectName("muted")
                form.addRow("", h)
        lay.addLayout(form)
        self.note = QLabel(pretty("FlowFRET uses this choice for all files of this cytometer from now on."))
        self.note.setWordWrap(True)
        self.note.setObjectName("muted")
        lay.addWidget(self.note)
        lay.addWidget(button_box(self, "Use"))
        self.show_kind()
        self.which.currentIndexChanged.connect(self._other)

    def show_kind(self) -> None:
        k, now = self.kinds[self.at], self.chosen[self.at]
        for role, box in self.lists.items():
            box.clear()
            box.addItem("Choose…" if role in REQUIRED else "Not used", "")
            for c in k.channels:
                box.addItem(f"{c.name}   {c.label}" if c.label and c.label != c.name else c.name, c.name)
            box.setCurrentIndex(max(box.findData(now.get(role, "")), 0))

    def _keep(self) -> None:
        self.chosen[self.at] = {r: b.currentData() for r, b in self.lists.items()}

    def _other(self, i: int) -> None:
        self._keep()
        self.at = i
        self.show_kind()

    def accept(self) -> None:
        self._keep()
        for i, now in enumerate(self.chosen):
            light = [now.get(r, "") for r in REQUIRED]
            text = ""
            if not all(light):
                text = "Choose a channel for the donor, the acceptor and FRET."
            elif len(set(light)) < 3:
                text = "Donor, acceptor and FRET need three different channels."
            if text:
                self.which.setCurrentIndex(i)
                QMessageBox.warning(self, "Channels", text)
                return
        super().accept()

    def choices(self) -> dict[str, dict[str, str]]:
        """cytometer -> role -> channel, only where something differs from what was found."""
        same = lambda k, now: all(k.roles.get(r, "") == n for r, n in now.items())  # noqa: E731
        return {k.name: now for k, now in zip(self.kinds, self.chosen, strict=True) if not same(k, now)}


class ChannelLine(QWidget):
    """What was found, in one line, with a button to change it."""

    def __init__(self, change, parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        self.text = QLabel()
        self.text.setWordWrap(True)
        row.addWidget(self.text, 1)
        self.button = QPushButton("Change channels…")
        self.button.clicked.connect(change)
        row.addWidget(self.button)

    def show_kinds(self, kinds: list[Cytometer]) -> None:
        lines = [f"Channels of {k.name or 'the cytometer'}: {in_words(k)}" for k in kinds]
        self.text.setText("\n".join(dict.fromkeys(lines)))
        self.setVisible(bool(kinds))
