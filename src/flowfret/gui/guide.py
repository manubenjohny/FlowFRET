"""The line of steps above the plots, and the list of things to check."""

from __future__ import annotations

from html import escape

from PySide6.QtCore import QUrl, Signal
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)  # fmt: skip

from ..core.study import Study
from .plots import pretty

STEPS = (
    ("load", "Load", "Load a folder with FCS files"),
    ("gate", "Gate", "Gate cells"),
    ("calibrate", "Calibrate", "Run every calibration step that is not up to date"),
    ("fit", "Fit", "Fit all constructs"),
    ("report", "Report", "Write the PDF report"),
)


def states(study: Study, reported: str, now: str) -> dict[str, tuple[str, str]]:
    """(state, words) of every step. The state is "", "part", "done" or "stale".

    ``reported`` is the state of the analysis that the last report was made of.
    """

    def share(n: int, of: int) -> tuple[str, str]:
        return ("done" if n and n == of else "part" if n else "", f"{n} of {of}" if of else "")

    files = [f for f in study.all_files() if f.events]
    if not files:
        return {k: ("", "") for k, *_ in STEPS}
    out = {"load": ("done", f"{len(files)} files")}
    raw = [f for f in files if not f.events.pregated]
    out["gate"] = share(sum(any(g is not None for g in f.gates) for f in raw), len(raw)) if raw else (
        "done", "in the files")  # fmt: skip
    sets = [e for e in study.sets if e.constructs]
    if any("stale" in e.status.values() for e in sets):
        out["calibrate"] = "stale", "outdated"
    else:
        state, words = share(sum(e.cal.ready() for e in sets), len(sets))
        out["calibrate"] = state, words if len(sets) > 1 else {"done": "done"}.get(state, "")
    constructs = [f for f in study.constructs if f.events]
    old = sum(study.fit_outdated(f) for f in constructs)
    out["fit"] = ("stale", f"{old} outdated") if old else share(
        sum(bool(f.fit.kd) for f in constructs), len(constructs))  # fmt: skip
    out["report"] = ("", "") if not reported else ("done", "written") if reported == now else (
        "stale", "outdated")  # fmt: skip
    return out


class StepBar(QWidget):
    """Load, Gate, Calibrate, Fit, Report: what is done. The next step is in bold."""

    chosen = Signal(str)
    asked = Signal()  # show the findings

    def __init__(self, parent=None):
        super().__init__(parent)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        self.buttons: dict[str, QPushButton] = {}
        for key, text, tip in STEPS:
            b = self.buttons[key] = QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, k=key: self.chosen.emit(k))
            row.addWidget(b)
        row.addStretch()
        self.findings = QPushButton()
        self.findings.setToolTip("Possible problems with the files, controls or detectors")
        self.findings.clicked.connect(self.asked)
        row.addWidget(self.findings)

    def show_states(self, now: dict[str, tuple[str, str]]) -> None:
        following = next((k for k, *_ in STEPS if now[k][0] != "done"), None)
        for i, (key, text, _) in enumerate(STEPS, 1):
            b, words = self.buttons[key], now[key][1]
            b.setText(f"{i}. {text}{f' ({words})' if words else ''}")
            font = b.font()
            font.setBold(key == following)
            b.setFont(font)

    def show_findings(self, findings) -> None:
        serious = sum(f.level != "note" for f in findings)
        self.findings.setVisible(bool(findings))
        n = len(findings)
        self.findings.setText(f"Check: {serious} warnings" if serious > 1 else "Check: 1 warning" if serious
                              else f"Check: {n} note{'s' if n > 1 else ''}")  # fmt: skip


class FindingsDialog(QDialog):
    """What the check found, each with a link that selects its files."""

    show_files = Signal(list)

    def __init__(self, findings, many: bool, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Check of the data")
        self.resize(600, 460)
        self.found = findings
        lay = QVBoxLayout(self)
        text = QTextBrowser(openLinks=False)
        text.anchorClicked.connect(self._show)
        parts = []
        for i, f in enumerate(findings):
            where = f" ({escape(f.data_set.name)})" if many and f.data_set and f.data_set.name else ""
            link = f' <a href="files:{i}">Select files</a>' if f.files else ""
            parts.append(f"<p><b>{f.level.capitalize()}: {pretty(escape(f.title))}{where}</b><br>"
                         f"{pretty(escape(f.detail))}{link}</p>")  # fmt: skip
        text.setHtml("".join(parts))
        lay.addWidget(text)
        box = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        box.rejected.connect(self.reject)
        lay.addWidget(box)

    def _show(self, url: QUrl) -> None:
        self.show_files.emit(self.found[int(url.path())].files)
