"""Main window."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QByteArray, QSize, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QAction, QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QAbstractButton,
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTabWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)  # fmt: skip

from .. import __version__
from ..core import (
    binding,
    calibration,
    checks,
    example,
    export,
    link,
    overview,
    pipeline,
    project,
    report,
    samples,
    store,
    uncertainty,
)  # fmt: skip
from ..core.experiment import Cancelled, Experiment
from ..core.fitting import FREE, NO_KD, FitError, FitResult
from ..core.fret import FitRegion
from ..core.gating import GateError, in_polygon
from ..core.history import History
from ..core.link import Link
from ..core.naming import (
    ACCEPTOR,
    BACKGROUND,
    CATEGORIES,
    CONSTRUCTS,
    DIMERS,
    DONOR,
    RED_ONLY,
    SORT_MODES,
    SPURIOUS,
)  # fmt: skip
from ..core.settings import FigureSettings, Settings, cache_dir, config_dir
from ..core.study import Study
from . import send
from .channels import ChannelDialog
from .controls import PlotBar, StartPage, choice, toggle
from .dialogs import (
    GFDialog,
    InspectDialog,
    LimitsDialog,
    LoadDialog,
    SpuriousDialog,
)  # fmt: skip
from .figure import ExportFigureDialog
from .fitting import FitDialog
from .forms import NumberEdit, SettingsDialog, read_only
from .gallery import Gallery
from .gating import GateWindow
from .guide import FindingsDialog, StepBar, states
from .icons import WIDTH, icon
from .jobs import run_job
from .overview import Overview
from .planning import CalibrationHistory, PlannerDialog
from .plots import (
    FIT,
    GATE,
    GRAY,
    Cloud,
    CloudPlot,
    PlotGroup,
    SymbolHeader,
    pretty,
    ramp,
    range_text,
    readable,
    robust_limits,
    series,
)  # fmt: skip
from .recovery import Recovery, left_behind, remove
from .red import Details, LevelsDialog, RedDialog
from .samples import SampleDialog
from .tree import ROLE, SET, FileTree
from .trial import TrialBox
from .tutorial import Tutorial

AUTOSAVE_MS = 60_000
LAYOUT = 4  # raise when panels move, so that saved arrangements of older versions are not used
EXPECTED = (
    calibration.CalibrationError, GateError, FitError, project.ProjectError, OSError, ValueError,
)  # fmt: skip
FRET_HOME = ((0, 1.2e5), (-0.1, 0.8))
STEP_ROWS = (
    ("background", "Background", calibration.background),
    ("red", "Red bleedthrough", calibration.red),
    ("ra", "Acceptor (RA1)", calibration.acceptor),
    ("rd", "Donor (RD1, RD2)", calibration.donor),
    ("dimers", "Dimers (G, F)", None),
    ("spurious", "Spurious FRET", None),
)
CAL_FIELDS = (
    (("bg_cfp", "BG CFP"), ("bg_yfp", "BG YFP"), ("bg_fret", "BG FRET")),
    (("cut_cfp", "Cutoff CFP"), ("cut_yfp", "Cutoff YFP"), ("cut_fret", "Cutoff FRET")),
    (("ra1", "RA1"), ("rd1", "RD1"), ("rd2", "RD2")),
    (("g", "G"), ("f", "F")),
    (("ea_slope", "E_A slope"), ("ed_slope", "E_D slope")),
    (("bg_red", "BG red"), ("cut_red", "Cutoff red")),
    (("red_cfp", "Red in CFP"), ("red_yfp", "in YFP"), ("red_fret", "in FRET")),
    (("cfp_red", "CFP in red"), ("yfp_red", "YFP in red")),
)
STATUS = {"": "", "done": "done", "stale": "outdated"}
# Columns of the results that are shown only when they say something
OPTIONAL = {"Data_set", "Kd_total_lo", "Kd_total_hi", "nD_nA", "Outdated"}
RANGE = "95% range"  # low and high in one column, on the screen only
SHORT = {"Data_set", "File", "Kd", RANGE, "Cells", "Outdated"}  # the rest shows with "All columns"


class MainWindow(QMainWindow):
    said = Signal(str)  # carries log lines from worker threads

    def __init__(self):
        super().__init__()
        self.settings = Settings.load()
        self.state = self._read_state()
        self.path: Path | None = None
        self.unsaved = False
        self.sending: send.SendWindow | None = None  # figures on their way to another program
        self.fit_mode = FREE
        self.shown = CONSTRUCTS  # category on the plots
        self.findings: list[checks.Finding] = []
        self.reported = ""  # state of the analysis in the last report
        self.said.connect(self._log)
        self.study = Study(self.settings, self.say)
        self.study.set_group(samples.AUTO if self.state.get("together") else samples.BY_SET)
        self.history = History(self.study)
        self.recovery = Recovery()
        self._stored = ""  # state in the recovery copy
        self.resize(1450, 900)
        self._build()
        self._menus()
        saved = {k: QByteArray.fromBase64(self.state.get(k, "").encode()) for k in ("geometry", "layout")}
        self.first_start = not (saved["geometry"] and self.restoreGeometry(saved["geometry"]))
        self._sized = bool(saved["layout"]) and self.restoreState(saved["layout"], LAYOUT)
        for msg in binding.load_plugins(config_dir() / "plugins"):
            self.say(msg)
        self.refresh_all()
        self.tree.setFocus()
        self.autosave = QTimer(self, interval=AUTOSAVE_MS)
        self.autosave.timeout.connect(self.keep_copy)
        self.autosave.start()

    @property
    def exp(self) -> Experiment:
        """The data set in use: the one of the selected file."""
        return self.study.active

    # --- layout ------------------------------------------------------------
    def _build(self) -> None:
        self.tree = FileTree()
        self.tree.itemSelectionChanged.connect(self.selection_changed)
        self.tree.moved.connect(self.move_files)
        self.tree.placed.connect(self.place_files)
        self.tree.set_chosen.connect(self.choose_set)
        self.tree.dropped.connect(self.add_paths)
        self.tree.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._tree_menu)
        files = QWidget()
        column = QVBoxLayout(files)
        column.setContentsMargins(8, 8, 4, 4)
        self.filter = QLineEdit(placeholderText="Find a file", clearButtonEnabled=True)
        self.filter.textChanged.connect(self.tree.set_filter)
        self.sort_button = QToolButton(text="Sort")
        self.sort_button.setToolTip("Order of the constructs. Choosing the same again reverses it; "
                                    "files can also be dragged")  # fmt: skip
        self.sort_button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
        self.sort_menu = QMenu(self.sort_button, toolTipsVisible=True)
        self.sort_menu.aboutToShow.connect(self._fill_sort_menu)
        self.sort_button.setMenu(self.sort_menu)
        self.group_menu = QMenu("Group by", self, toolTipsVisible=True)
        self.group_menu.aboutToShow.connect(self._fill_group_menu)
        row = QHBoxLayout()
        row.addWidget(self.filter, 1)
        row.addWidget(self.sort_button)
        column.addLayout(row)
        column.addWidget(self.tree)
        files.setMinimumWidth(230)
        self._dock("Files", files, Qt.DockWidgetArea.LeftDockWidgetArea)

        center = QWidget()
        lay = QVBoxLayout(center)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(6)
        self.steps = StepBar()
        self.steps.chosen.connect(lambda k: {
            "load": self.load_folder, "gate": self.gate, "calibrate": self.calibrate, "fit": self.fit_all,
            "report": self.export_report, "one": self.fit_selected,
            "all": lambda: self.full_pipeline(ask=False)}[k]())  # fmt: skip
        self.steps.asked.connect(self.show_findings)
        self.title = QLabel()
        self.title.setObjectName("heading")
        self.title.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.title.setMinimumWidth(50)
        head = QHBoxLayout()
        head.addWidget(self.title, 1)
        self.color_label = QWidget()
        colors = QHBoxLayout(self.color_label)
        colors.setContentsMargins(0, 0, 0, 0)
        colors.addWidget(QLabel("Colour by"))
        self.color_by = QComboBox()
        self.color_by.setToolTip("What the colours of several files stand for")
        self.color_by.activated.connect(self._draw)
        colors.addWidget(self.color_by)
        head.addWidget(self.color_label)
        self.checks: dict[str, QAbstractButton] = {}
        for page, (key, text, tip) in enumerate((
            ("gallery", "Gallery", "A small curve for every construct"),
            ("overview", "Kd plot", "Kd or Ka of every construct with its range, as dots or bars"),
        ), 1):  # fmt: skip
            c = self.checks[key] = toggle(text, tip)
            c.toggled.connect(lambda on, p=page: self._show_page(p if on else 0))
        self.bar = PlotBar(self.settings.plot)
        for w in (self.bar.more, *self.checks.values()):
            head.addWidget(w)
        lay.addLayout(head)
        self.bar.look_changed.connect(self._look_changed)
        self.bar.content_changed.connect(self._draw)
        lay.addWidget(self.bar)
        for key, text, on, tip in (
            ("subtract", "Subtract background", True, "On the raw plots"),
            ("all", "Whole category", False, "Plot every file of the category, not only the selected"),
            ("raw", "Raw plots", True, "Show the three fluorescence plots"),
            ("stacked", "FRET plots above each other", self.settings.plot.stacked, "Instead of side by side"),
        ):
            c = self.checks[key] = choice(text, tip)
            c.setChecked(on)
            c.toggled.connect(self._stack if key == "stacked" else self._draw)
            self.bar.more.add(c)
        self.raw = [CloudPlot(a, b) for a, b in (("CFP", "YFP"), ("CFP", "FRET"), ("YFP", "FRET"))]
        self.fret = [CloudPlot("Dfree", "E_A"), CloudPlot("Afree", "E_D")]
        for p in (*self.raw, *self.fret):
            p.hovered.connect(self._hover)
        self.raw_box = PlotGroup(self.raw, tallest=1.0, widest=0.6)
        self.fret_box = PlotGroup(self.fret, tallest=0.8, widest=0.36)
        self.split = QSplitter()
        self.split.addWidget(self.raw_box)
        self.split.addWidget(self.fret_box)
        self.split.setChildrenCollapsible(False)
        self._arrange()
        self.gallery = Gallery()
        self.gallery.picked.connect(self._picked)
        self.gallery.opened.connect(self._open_from_gallery)
        self.gallery.arranged.connect(self.arrange)
        self.view = QStackedWidget()
        self.view.addWidget(self.split)
        self.view.addWidget(self.gallery)
        self.overview = Overview()
        self.overview.picked.connect(self._picked)
        self.overview.opened.connect(self._open_from_gallery)
        self.overview.save_asked.connect(self.save_overview)
        self.overview.send_asked.connect(self.send_overview)
        self.overview.copy_asked.connect(self.copy_overview)
        self.overview.arranged.connect(self.arrange)
        for w in (self.gallery, self.overview):
            w.sort_button.setMenu(self.sort_menu)
            w.group_button.setMenu(self.group_menu)
        self.view.addWidget(self.overview)
        lay.addWidget(self.view, 1)
        self.start = StartPage(
            self.load_folder, self.full_pipeline, self.open_project, self.open_path, self.open_example
        )
        self.pages = QStackedWidget()
        self.pages.addWidget(self.start)
        self.pages.addWidget(center)
        self.setCentralWidget(self.pages)
        self.setAcceptDrops(True)

        panel = QWidget()
        side = QVBoxLayout(panel)
        side.setContentsMargins(12, 4, 12, 8)
        side.setSpacing(8)
        side.addWidget(self._fit_box())
        side.addWidget(self._calibration_box())
        side.addStretch()
        scroll = QScrollArea(widgetResizable=True)  # small screens
        scroll.setWidget(panel)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        bar = scroll.verticalScrollBar().sizeHint().width()
        scroll.setMinimumWidth(panel.minimumSizeHint().width() + bar)
        self._dock("Parameters", scroll, Qt.DockWidgetArea.RightDockWidgetArea)

        self.table = QTableWidget()
        self.table.setHorizontalHeader(SymbolHeader(self.table))
        self.table.verticalHeader().hide()
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.setShowGrid(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().sectionClicked.connect(self._sort_column)
        self.table.itemDoubleClicked.connect(lambda it: self._show_row(it.row()))
        self.log = QPlainTextEdit(readOnly=True, maximumBlockCount=5000)
        tabs = QTabWidget()
        tabs.addTab(self.table, "Results")
        tabs.addTab(self.log, "Log")
        self.all_columns = toggle("All columns", "Also Ka, plateaus and how each file was fitted. "
                                  "Copied and exported tables always hold every column")  # fmt: skip
        self.all_columns.setChecked(bool(self.state.get("all_columns")))
        self.all_columns.toggled.connect(self._show_columns)
        tabs.setCornerWidget(self.all_columns)
        tabs.currentChanged.connect(lambda k: self.all_columns.setVisible(k == 0))
        self.tabs = tabs
        self._dock("Results and log", tabs, Qt.DockWidgetArea.BottomDockWidgetArea)
        # The parameters use the full height, the results the width of the files and plots
        self.setCorner(Qt.Corner.BottomRightCorner, Qt.DockWidgetArea.RightDockWidgetArea)
        self.setCorner(Qt.Corner.BottomLeftCorner, Qt.DockWidgetArea.BottomDockWidgetArea)
        self.where = QLabel()
        self.statusBar().addPermanentWidget(self.where)

    def showEvent(self, ev) -> None:
        super().showEvent(ev)
        if not self._sized:
            self._sized = True
            for ms in (0, 30):  # some systems lay the window out only after it is on screen
                QTimer.singleShot(ms, self._size_docks)

    def _size_docks(self) -> None:
        """Nearly a quarter of the height goes to the results, unless the person chose otherwise before."""
        docks = {d.windowTitle(): d for d in self.findChildren(QDockWidget)}
        self.resizeDocks([docks["Files"], docks["Parameters"]], [420, 320], Qt.Orientation.Horizontal)
        self.resizeDocks([docks["Results and log"]], [self.height() * 23 // 100], Qt.Orientation.Vertical)

    def _arrange(self) -> None:
        """Side by side: raw plots above. Stacked: raw plots in a column on the left."""
        stacked = self.settings.plot.stacked
        self.split.setOrientation(Qt.Orientation.Horizontal if stacked else Qt.Orientation.Vertical)
        for box in (self.raw_box, self.fret_box):
            box.set_vertical(stacked)
        self.split.setStretchFactor(0, 0 if stacked else 2)
        self.split.setStretchFactor(1, 1 if stacked else 3)
        self.split.setSizes([260, 560] if stacked else [270, 430])

    def _stack(self, on: bool) -> None:
        self.settings.plot.stacked = on
        self._arrange()

    def _dock(self, title: str, widget: QWidget, area) -> None:
        d = QDockWidget(title, self)
        d.setObjectName(title)
        d.setWidget(widget)
        d.setTitleBarWidget(QWidget())  # none: the View menu hides and shows the panels
        self.addDockWidget(area, d)

    def _calibration_box(self) -> QWidget:
        self.cal_box = box = QGroupBox("Calibration")
        box.setToolTip("Each data set has its own calibration. Select a file to see it.")
        grid = QGridLayout(box)
        self.value_rows: list[QWidget] = []
        self.show_numbers = QCheckBox("Show values")
        self.show_numbers.setChecked(bool(self.state.get("values")))
        self.show_numbers.toggled.connect(lambda on: (self.state.update(values=on), self._fill_calibration()))
        grid.addWidget(self.show_numbers, 0, 0, 1, 4)
        self.red_rows: list[QWidget] = []
        self.cal_grid = grid
        grid.setVerticalSpacing(3)
        self.lamps: dict[str, QLabel] = {}
        self.cal_buttons: dict[str, QPushButton] = {}
        self.cal_edits: dict[str, NumberEdit] = {}
        row = 1
        columns = {"background": CAL_FIELDS[:2], "ra": (CAL_FIELDS[2][:1],),
                   "rd": (CAL_FIELDS[2][1:],), "dimers": (CAL_FIELDS[3],),
                   "spurious": (CAL_FIELDS[4],), "red": CAL_FIELDS[5:]}  # fmt: skip
        for step, label, fn in STEP_ROWS:
            first = grid.count()
            lamp = self.lamps[step] = QLabel()
            lamp.setObjectName("muted")
            b = self.cal_buttons[step] = QPushButton("Recalculate")
            b.setObjectName("flat")
            b.setMinimumWidth(b.sizeHint().width())  # the same with the shorter word
            b.setToolTip(f"Work out {label} from the control files")
            run = {"dimers": self.dimers, "spurious": self.spurious}.get(step)
            b.clicked.connect(run or (lambda _=False, fn=fn: self.step(fn)))
            grid.addWidget(QLabel(pretty(label)), row, 0, 1, 2)
            grid.addWidget(lamp, row, 2)
            grid.addWidget(b, row, 3)
            row += 1
            for group in columns[step]:
                for c, (name, text) in enumerate(group):
                    lab = QLabel(pretty(text))
                    lab.setObjectName("muted")
                    grid.addWidget(lab, row, c)
                    e = self.cal_edits[name] = NumberEdit()
                    e.changed.connect(lambda v, n=name: self.edit_calibration(n, v))
                    grid.addWidget(e, row + 1, c)
                    self.value_rows += [lab, e]
                row += 2
            if step == "red":
                self.red_rows = [grid.itemAt(i).widget() for i in range(first, grid.count())]
        self.gf_note = QLabel("G and F were set by hand. Enter 0 to fit them again.")
        self.gf_note.setWordWrap(True)
        grid.addWidget(self.gf_note, row, 0, 1, 4)
        b = QPushButton("Cell limits…")
        b.clicked.connect(self.edit_limits)
        grid.addWidget(b, row + 1, 0, 1, 2)
        for c in range(3):
            grid.setColumnStretch(c, 1)
        return box

    def _fit_box(self) -> QWidget:
        self.fit_box = box = QGroupBox("Selected construct")
        grid = QGridLayout(box)
        self.fit_edits: dict[str, NumberEdit] = {}
        self.ci: dict[str, QLabel] = {}
        self.kd = QLabel()
        self.kd.setObjectName("heading")
        self.kd.setWordWrap(True)
        self.kd.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        grid.addWidget(self.kd, 1, 0, 1, 4)
        for r, (name, text) in enumerate(
            (("kd", "Kd"), ("ea_max", "EAmax"), ("ed_max", "EDmax"), ("n", "nD/nA")), 2
        ):
            grid.addWidget(QLabel(pretty(text)), r, 0)
            e = self.fit_edits[name] = NumberEdit()
            e.changed.connect(lambda v, n=name: self.edit_fit(n, v))
            grid.addWidget(e, r, 1)
            self.ci[name] = QLabel()
            self.ci[name].setObjectName("muted")
            self.ci[name].setToolTip("95% confidence interval of the fit; it covers the scatter "
                                     "between cells, not between replicates")  # fmt: skip
            grid.addWidget(self.ci[name], r, 2, 1, 2)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        self.ka = QLabel()
        self.ka.setToolTip("Association constant, 1/Kd. It goes to zero without binding")
        self.total = QLabel()
        self.total.setToolTip("95% range of Kd with the error of the calibration")
        self.note = QLabel()
        for r, w in enumerate((self.ka, self.total, self.note), 6):
            w.setWordWrap(True)
            w.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            grid.addWidget(w, r, 0, 1, 4)
        self.note.setObjectName("muted")
        self.try_button = QPushButton("Try other values")
        self.try_button.setToolTip("Sliders for Kd and the plateaus; the plots follow")
        self.try_button.clicked.connect(self.try_values)
        grid.addWidget(self.try_button, 9, 0, 1, 2)
        self.trial_box = TrialBox()
        self.trial_box.hide()
        self.trial_box.changed.connect(self._draw_trial)
        self.trial_box.accepted.connect(self.use_trial)
        self.trial_box.closed.connect(self.end_trial)
        grid.addWidget(self.trial_box, 10, 0, 1, 4)
        return box

    def _menus(self) -> None:
        def act(menu, text, slot, key=None, tip=""):
            a = QAction(text, self)
            a.triggered.connect(lambda _=False: slot())
            if key:
                a.setShortcut(QKeySequence(key))
            if tip:
                a.setToolTip(tip)
            menu.addAction(a)
            return a

        bar = self.menuBar()
        m = bar.addMenu("&File")
        act(m, "Load folder…", self.load_folder, "Ctrl+L")
        act(m, "Add files…", self.add_files)
        m.addSeparator()
        opened = act(m, "Open project…", self.open_project, "Ctrl+O")
        act(m, "Add the data sets of a project…", self.add_project)
        self.recent = m.addMenu("Recent projects")
        self.recent.aboutToShow.connect(self._fill_recent)
        saved = act(m, "Save project", self.save_project, "Ctrl+S")
        act(m, "Save project as…", lambda: self.save_project(ask=True), "Ctrl+Shift+S")
        act(m, "Save project with events…", lambda: self.save_project(ask=True, embed=True),
            tip="Stores the events in the project, so it can be moved to another computer alone")  # fmt: skip
        act(m, "Import MATLAB analysis…", self.import_matlab)
        m.addSeparator()
        act(m, "Load calibration…", self.load_calibration)
        act(m, "Save calibration…", self.save_calibration)
        m.addSeparator()
        act(m, "New", self.new, "Ctrl+N")
        act(m, "Quit", self.close, "Ctrl+Q")
        m = bar.addMenu("&Edit")
        self.undo_action = act(m, "Undo", self.undo, "Ctrl+Z")
        self.redo_action = act(m, "Redo", self.redo, "Ctrl+Y")
        m = bar.addMenu("&Analysis")
        act(m, "Full pipeline…", self.full_pipeline, "F5",
            "Load a folder, gate, calibrate and fit in one go")  # fmt: skip
        m.addSeparator()
        act(m, "Gate cells…", self.gate, "Ctrl+G")
        act(m, "Auto-gate every file", lambda: self.auto_gate_all(self))
        act(m, "Apply gates of this file to its category", self.gate_category)
        act(m, "Calibrate", self.calibrate, "Ctrl+K", "Calculates every step that is not up to date")
        act(m, "G and F from the dimers…", self.dimers)
        act(m, "Spurious FRET check", self.show_spurious)
        act(m, "Cell limits…", self.edit_limits)
        act(m, "Copy the calibration of another data set…", self.copy_calibration)
        m.addSeparator()
        act(m, "Red channel…", self.red_channel, tip="Correct for, and select by, an extra red protein")
        self.split_action = act(m, "Split by red level…", self.split_red,
                                tip="Compare cells of one file with different amounts of red")  # fmt: skip
        m.addSeparator()
        act(m, "Fit selected…", self.fit_selected, "Ctrl+F")
        act(m, "Fit all…", self.fit_all, "Ctrl+Shift+F")
        act(m, "Fit options…", lambda: self.edit_settings("Fit"))
        act(m, "How was this fitted?", self.show_record)
        act(m, "Add calibration error to the Kd ranges", self.add_calibration_error,
            tip="Repeats the calibration in other sensible ways and fits every file with each")  # fmt: skip
        m.addSeparator()
        act(
            m, "Sample table…", self.edit_samples, tip="Construct, treatment, time and replicate of each file"
        )
        act(m, "Check the data", self.show_findings)
        act(m, "Calibration over time", self.calibration_history)
        act(m, "Plan an experiment…", self.plan)
        m.addSeparator()
        act(m, "Inspect population", self.inspect, "Ctrl+I",
            "Draw a region on a FRET plot and see those cells in the raw channels")  # fmt: skip
        act(m, "Draw fit region", self.pick_region, "Ctrl+R",
            "Only cells inside a region drawn on a FRET plot are fitted")  # fmt: skip
        act(m, "Clear fit region", self.clear_region, "Ctrl+Shift+R")
        m = bar.addMenu("&Export")
        act(m, "PDF report…", self.export_report, "Ctrl+P",
                    "Data, gates, calibration, curves, results and settings in one document")  # fmt: skip
        figs = act(m, "Figure…", self.export_figure, "Ctrl+E")
        act(m, "Results table…", self.export_table)
        act(m, "Cells of the selected files…", self.export_cells, "Ctrl+D")
        m.addSeparator()
        act(m, "Copy results table", self.copy_table, "Ctrl+T")
        act(m, "Copy calibration and limits", self.copy_parameters)
        act(m, "Copy fit values", self.copy_fit, "Ctrl+Shift+C")
        act(m, "Paste fit values", self.paste_fit, "Ctrl+Shift+V")
        m = bar.addMenu("&Tools")
        prefs = act(m, "Settings…", self.edit_settings, "Ctrl+,")
        act(m, "Channels…", self.choose_channels, tip="Which detectors are donor, acceptor and FRET")
        act(m, "Clear disk cache", self.clear_cache)
        act(m, "Open settings folder", self.open_config)
        self.view_menu = m = bar.addMenu("&View")
        for d in self.findChildren(QDockWidget):
            m.addAction(d.toggleViewAction())
        m = bar.addMenu("&Help")
        act(m, "Tutorial", self.tutorial, "F1")
        act(m, "Open example data", self.open_example)
        m.addSeparator()
        act(m, "About FlowFRET", self.about)
        tools = QToolBar("Main")
        tools.setObjectName("toolbar")
        tools.setMovable(False)
        self.addToolBar(tools)
        tools.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        tools.setIconSize(QSize(WIDTH, 16))
        tools.addWidget(self.steps)
        space = QWidget()
        space.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        tools.addWidget(space)
        self.tool_icons = {"open": opened, "save": saved, "undo": self.undo_action, "redo": self.redo_action,
                           "figure": figs, "settings": prefs}  # fmt: skip
        for name, a in self.tool_icons.items():
            if not a.shortcut().isEmpty():
                a.setToolTip(f"{a.toolTip()} ({a.shortcut().toString()})")
            if name in ("undo", "figure"):
                tools.addSeparator()
            tools.addAction(a)
            a.setIconVisibleInMenu(False)
            if name in ("undo", "redo"):  # their arrows say enough
                tools.widgetForAction(a).setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonIconOnly)
        self._icons()

    def _icons(self) -> None:
        """Icons in the colours of the light or dark look."""
        for name, a in self.tool_icons.items():
            a.setIcon(icon(name))
        self.steps.show_icons()

    # --- helpers -------------------------------------------------------------
    def say(self, text: str) -> None:
        self.said.emit(text)

    def _log(self, text: str) -> None:
        self.log.appendPlainText(text)
        if text.startswith("Warning"):
            self.statusBar().showMessage(text, 10_000)

    def _hover(self, text: str) -> None:
        self.where.setText(text)

    def run(self, title: str, fn, parent: QWidget | None = None):
        """Run a long operation and refresh; returns None when it failed or was cancelled."""
        study = self.study

        def work(progress):
            out = fn(progress)
            study.count_all()
            self.findings = checks.run(study)
            return True if out is None else out

        try:
            return run_job(parent or self, title, work)
        except Cancelled:
            self.say(f"{title}: cancelled")
        except EXPECTED as e:
            self.say(f"Warning: {title}: {e}")
            QMessageBox.warning(parent or self, title, str(e))
        finally:
            self.changed(title)
        return None

    def _count(self, study: Study) -> None:
        study.count_all()
        self.findings = checks.run(study)

    def changed(self, what: str = "Change") -> None:
        """The analysis changed: mark it unsaved, remember it for undo, show the new state."""
        self.unsaved = True
        self.history.record(what)
        self.refresh_all()

    def undo(self) -> None:
        self._step(back=True)

    def redo(self) -> None:
        self._step(back=False)

    def _step(self, back: bool) -> None:
        what = self.history.step(back)
        if what is None:
            return
        self.settings = self.study.settings
        self.unsaved = True
        run_job(self, "Undo", lambda _p: self._count(self.study))
        self.refresh_all()
        self.statusBar().showMessage(f"{'Undone' if back else 'Redone'}: {what}", 5000)

    def keep_copy(self) -> None:
        """A recovery copy of unsaved work, when something changed since the last one."""
        if self.recovery.busy:
            return  # the next round will do
        if e := self.recovery.failure():
            self.say(f"Warning: no recovery copy could be written: {e}")
        key = self.history.now.key
        if not self.unsaved or key == self._stored or not self.study.all_files():
            return
        try:
            self.recovery.store(self.study, self.path)
            self._stored = key
        except (OSError, ValueError) as e:
            self._stored = key  # once per state, not once a minute
            self.say(f"Warning: no recovery copy could be written: {e}")

    def offer_recovery(self) -> None:
        """After a start: work that an earlier window could not save."""
        b = QMessageBox.StandardButton
        for copy, path, when in left_behind():
            name = f"“{Path(path).name}”" if path else "an analysis that was never saved"
            answer = QMessageBox.question(
                self, "Recover unsaved work",
                f"FlowFRET did not close properly. There are unsaved changes to {name} from {when}.\n\n"
                "Open them now? “No” deletes this copy. “Cancel” asks again at the next start.",
                b.Yes | b.No | b.Cancel, b.Yes,
            )  # fmt: skip
            if answer == b.Cancel:
                return
            if answer == b.No:
                remove(copy)
                continue
            try:
                study = run_job(self, "Recover", lambda p, c=copy: self._read_project(c, p))
            except EXPECTED as e:
                QMessageBox.warning(self, "Recover unsaved work", str(e))
                return
            self._use(study, Path(path) if path else None)
            self.unsaved = True
            self.keep_copy()
            remove(copy)
            self.refresh()
            return

    def refresh_all(self) -> None:
        self.tree.fill(self.study)
        self.refresh()

    def refresh(self) -> None:
        """Everything except the rows of the file list."""
        self.pages.setCurrentIndex(1 if self.study.all_files() else 0)
        for a, past in ((self.undo_action, self.history.past), (self.redo_action, self.history.future)):
            a.setEnabled(bool(past))
            word = "Undo" if a is self.undo_action else "Redo"
            a.setText(word)
            a.setToolTip(f"{word}: {past[-1][0]} ({a.shortcut().toString()})" if past else word)
        self.start.show_recent(self.state.get("recent", []))
        self.split_action.setVisible("RED" in self.study.settings.channels.explicit)  # rarely needed
        self.tree.show_values(self.study)
        self.steps.show_states(states(self.study, self.reported, self.history.now.key))
        self.steps.show_findings(self.findings if self.study.all_files() else [])
        self.end_trial(draw=False)
        self._fill_colors()
        self._fill_page()
        self._fill_calibration()
        self._fill_fit()
        self._fill_table()
        self._draw()
        folders = ", ".join(e.name for e in self.study.sets if e.name and e.all_files())
        name = self.path.name if self.path else export.short(folders, 60) or "New analysis"
        self.setWindowTitle(f"{name}{' *' if self.unsaved else ''} – FlowFRET")

    def selected(self, category: str | None = None):
        return [f for f in self.tree.files() if category in (None, f.category)]

    def constructs_or_warn(self):
        files = [f for f in self.selected(CONSTRUCTS) if f.events is not None]
        if not files:
            self.statusBar().showMessage("Select one or more constructs first.", 6000)
        return files

    def _fill_calibration(self) -> None:
        for name, e in self.cal_edits.items():
            e.show_value(getattr(self.exp.cal, name))
        for step, lamp in self.lamps.items():
            state = self.exp.status[step]
            lamp.setText(STATUS[state])
            self.cal_buttons[step].setText("Recalculate" if state else "Calculate")
        self.gf_note.setVisible(self.exp.cal.gf_manual)
        name = f": {export.short(self.exp.name, 26)}" if self.exp.name else ""
        self.cal_box.setTitle(f"Calibration{name}")
        red = self.exp.has_red() or self.exp.cal.red_leaks()
        numbers = self.show_numbers.isChecked()
        for w in {*self.red_rows, *self.value_rows}:
            w.setVisible((red or w not in self.red_rows) and (numbers or w not in self.value_rows))

    def _fill_fit(self) -> None:
        files = self.selected(CONSTRUCTS)
        self.fit_box.setEnabled(bool(files))
        r = files[0].fit if files else FitResult()
        text = r.kd_text(readable)
        if text == NO_KD:
            text = "No Kd"
        else:
            text = f"Kd {'' if r.undetected else '= '}{text}" if text else "Not fitted"
        self.kd.setText(pretty(text) if files else "No construct selected")
        ka = export.scientific(r.ka) if r.kd else ""
        if ka and np.isfinite(r.ka_ci).all():
            ka += " ({} to {})".format(*map(export.scientific, r.ka_ci))
        self.ka.setText(pretty(f"Ka = {ka}") if ka else "")
        self.ka.setVisible(bool(ka))
        lo, hi = r.kd_total
        wide = f"{readable(lo)} to {readable(hi)}" if np.isfinite(hi) else f"above {readable(lo)}"
        self.total.setText(pretty(f"With calibration error: {wide}. From: {r.total_from}"))
        self.total.setVisible(bool(np.isfinite(lo)))
        self.try_button.setVisible(bool(files and r.kd and files[0].events and self.study.ready(files[0])))
        for name, e in self.fit_edits.items():
            e.show_value(getattr(r, name))
        for name, ci in zip(("kd", "ea_max", "ed_max"), r.ci, strict=True):
            ok = np.isfinite(ci).all() and ci[1] > ci[0]
            self.ci[name].setText(f"{readable(ci[0])} to {readable(ci[1])}" if ok else "")
        lines = []
        if r.mode:
            lines.append(f"{r.mode}, {r.model}, {r.options}; {r.n_cells:,} cells")
        if np.isfinite(r.plateau_effect):
            lines.append(f"With 10% higher plateaus Kd would change by {100 * r.plateau_effect:+.0f}%.")
        if files and self.study.fit_outdated(files[0]):
            lines.insert(0, "Outdated: gates, limits or calibration changed after this fit.")
        if len(files) > 1:
            lines.append(f"{len(files)} constructs selected; the first is shown.")
        self.note.setText("\n".join(lines))

    def _fill_table(self) -> None:
        header, rows = export.summary(self.study, self.study.constructs)
        at = header.index("Kd")
        for f, row in zip(self.study.constructs, rows, strict=True):
            if f.fit.undetected:
                row[at] = f.fit.kd_text(readable)
            row.insert(at + 1, range_text(f.fit))
        header.insert(at + 1, RANGE)
        self.table.setColumnCount(len(header))
        self.table.setHorizontalHeaderLabels(header)
        self.table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, v in enumerate(row):
                text = v if isinstance(v, str) else ("" if v != v else readable(v))
                if header[c] == "Cells" and text:
                    text = f"{int(v):,}"
                it = read_only(text, not isinstance(v, str) or header[c] in ("Kd", RANGE))
                self.table.setItem(r, c, it)
        plain = {"nD_nA": 1.0, "Data_set": rows[0][0] if rows and not self.study.many else None}
        for c, name in enumerate(header):
            blank = all(row[c] in ("", plain.get(name)) or row[c] != row[c] for row in rows)
            extra = name == RANGE if self.all_columns.isChecked() else name not in SHORT
            self.table.setColumnHidden(c, extra or (blank and name in OPTIONAL))
        shape = [
            len(rows),
            self.study.many,
            self.all_columns.isChecked(),
            sum(bool(row[header.index("Kd")]) for row in rows),
        ]
        if self.table.property("shape") != shape:  # widths set by hand stay until rows or fits are added
            self.table.setProperty("shape", shape)
            self.table.resizeColumnsToContents()
            for c in range(len(header)):
                self.table.setColumnWidth(c, min(self.table.columnWidth(c) + 8, 420))

    def _show_columns(self, every: bool) -> None:
        self.state["all_columns"] = every
        self._fill_table()

    def _show_row(self, row: int) -> None:
        self.tree.fill(self.study, [self.study.constructs[row]])
        self.selection_changed()

    # --- plots ---------------------------------------------------------------
    def selection_changed(self) -> None:
        files = self.selected()
        if files:
            self.shown = files[0].category
            self.study.active = self.study.owner(files[0])
            self._fill_calibration()
        self.end_trial(draw=False)
        self._fill_fit()
        if self.checks["gallery"].isChecked():
            self.gallery.choose(files)
        elif self.checks["overview"].isChecked():
            self.overview.choose(files)
        self._draw()

    def choose_set(self, exp: Experiment) -> None:
        """A click on a data set: its calibration is shown and edited."""
        if exp in self.study.sets and exp is not self.study.active:
            self.study.active = exp
            self._fill_calibration()

    def _look_changed(self) -> None:
        for p in (*self.raw, *self.fret):
            p.set_look(self.settings.plot)

    def _plotted(self):
        if self.checks["all"].isChecked():
            files = self.exp.files[self.shown]
        else:
            files = self.selected(self.shown)
        return [f for f in files if f.events is not None]

    def _draw(self, *_) -> None:
        files = self._plotted()
        names = " | ".join(self.study.label(f) for f in files)
        many = len(names) > 60 and len(files) > 1
        self.title.setText(f"{len(files)} files" if many else export.short(names, 60))
        self.title.setToolTip("\n".join(str(f.path) for f in files[:30]))
        self.raw_box.setVisible(self.checks["raw"].isChecked())
        many = len(files) > 1 and self.shown == CONSTRUCTS and self.color_by.count() > 1
        for w in (self.color_label, self.color_by):
            w.setVisible(many)
        if self.view.currentIndex():
            return
        colors, self._names = self._colors(files, many)
        if self.checks["raw"].isChecked():
            self._draw_raw(files, colors)
        self._draw_fret(files, colors)

    def _fill_colors(self) -> None:
        """What several files can be coloured by: the labels that differ."""
        now, files = self.color_by.currentText(), self.study.constructs
        self.color_by.clear()
        self.color_by.addItem("File")
        for k in samples.fields(files):
            if len({f.labels.get(k, "") for f in files}) > 1:
                self.color_by.addItem(k)
        self.color_by.setCurrentIndex(max(self.color_by.findText(now), 0))

    def _colors(self, files, by_label: bool) -> tuple[list[str], list[str]]:
        """A colour and a name in the legend for every file."""
        k = self.color_by.currentText()
        if not by_label or k in ("", "File"):
            one = len({id(self.study.owner(f)) for f in files}) < 2
            return series(len(files)), [f.name if one else self.study.label(f) for f in files]
        values = sorted({f.labels.get(k, "") for f in files}, key=samples.order_key)
        hues = ramp(len(values)) if k == "Time" else series(max(len(values), 2))
        color = dict(zip(values, hues, strict=False))
        names, seen = [], set()
        for f in files:
            v = f.labels.get(k, "")
            names.append("" if v in seen else v or "not given")
            seen.add(v)
        return [color[f.labels.get(k, "")] for f in files], names

    def _draw_raw(self, files, colors) -> None:
        cal, plot = self.exp.cal, self.settings.plot
        subtract = self.checks["subtract"].isChecked() and self.shown != BACKGROUND
        levels = lambda c: {"CFP": c.bg_cfp, "YFP": c.bg_yfp, "FRET": c.bg_fret}  # noqa: E731
        bg = levels(cal)
        budget = max(plot.max_events // max(len(files), 1), 1000)
        data = []
        for f in files:
            d, own = {}, levels(self.study.owner(f).cal)
            level = self._level_rows(f) if f.red_range else None
            for ch in bg:
                col = f.events[ch]
                if f.red_range:  # only the cells of this level
                    col = np.asarray(col[level])
                elif f.mask is not None and f.n_events > 4 * budget:
                    step = f.n_events // (4 * budget) + 1  # thin before the mask: less to read
                    col = np.asarray(col[::step])[f.mask[::step]]
                elif f.mask is not None:
                    col = col[f.mask]
                col = np.asarray(col[:: col.size // budget + 1])
                d[ch] = col - (own[ch] if subtract else 0)
            data.append(d)
        limits = {ch: robust_limits([d[ch] for d in data]) for ch in bg}
        for p in self.raw:
            a, b = p.names
            legend = p is self.raw[0] and self.shown not in (CONSTRUCTS, DIMERS, SPURIOUS)
            clouds = [
                Cloud(d[a], d[b], c, self.study.label(f) if legend else "")
                for d, c, f in zip(data, colors, files, strict=True)
            ]
            p.set_clouds(clouds, plot)
            p.set_home(limits[a], limits[b])
        if not files:
            return
        top = {ch: np.array([0, lim[1]]) for ch, lim in limits.items()}
        if self.shown == BACKGROUND and cal.bg_cfp:
            for p in self.raw:
                p.add_points(bg[p.names[0]], bg[p.names[1]])
        elif self.shown == ACCEPTOR and cal.ra1:
            self.raw[2].add_line(top["YFP"], cal.ra1 * top["YFP"])
        elif self.shown == DONOR and cal.rd1:
            self.raw[1].add_line(top["CFP"], cal.rd1 * top["CFP"])
            self.raw[0].add_line(top["CFP"], cal.rd2 * top["CFP"])

    def _level_rows(self, f) -> np.ndarray:
        rows = np.arange(f.n_events) if f.mask is None else np.flatnonzero(f.mask)
        red, (lo, hi) = self.study.owner(f).red(f, rows), f.red_range
        return rows[(red >= (-np.inf if lo is None else lo)) & (red < (np.inf if hi is None else hi))]

    def _draw_fret(self, files, colors) -> None:
        exp, plot = self.study, self.settings.plot
        ready = [k for k, f in enumerate(files) if exp.ready(f)]
        files, colors, names = ([v[k] for k in ready] for v in (files, colors, self._names))
        trial = self.trial_box.trial if len(files) == 1 else None
        ea, ed = self.fret
        total = self.shown in (DIMERS, SPURIOUS)  # these do not bind: show total partner
        ea.names, ed.names = (("ND", "E_A"), ("NA", "E_D")) if total else (("Dfree", "E_A"), ("Afree", "E_D"))
        for p in self.fret:
            p.set_log_x(plot.log_x)
            p.theme()
        if not files or self.shown not in (CONSTRUCTS, DIMERS, SPURIOUS):
            for p in self.fret:
                p.set_clouds([])
                p.set_home(*FRET_HOME)
            return
        cells = [trial.moved()] if trial else [
            exp.cells(f, region=False, limit=plot.max_events) for f in files]  # fmt: skip
        x = [(c.nd, c.na) if total else (c.dfree, c.afree) for c in cells]
        for k, p in enumerate(self.fret):
            clouds = [Cloud(x[i][k], c.ed if k else c.ea, colors[i], names[i]) for i, c in enumerate(cells)]
            p.set_clouds(clouds, plot)
            if trial and trial.drawn:
                continue  # the axes stay while a slider moves
            top = robust_limits([c.x for c in clouds])[1]
            p.set_home((0, top) if top > 0 else FRET_HOME[0], FRET_HOME[1])
        if trial:
            trial.drawn = True
        if self.shown == SPURIOUS:
            for p in self.fret:
                p.add_line([1, 3e5], [0, 0], dash=True)
        if self.shown != CONSTRUCTS:
            return
        grid = np.concatenate([np.logspace(-2, 3, 60), np.linspace(1e3, 3e5, 1200)])
        for f, color in zip(files, colors, strict=True):
            for side, p in zip(export.SIDES, self.fret, strict=True):
                y = export.fit_curve(trial.now if trial else f.fit, side, grid)
                if trial:  # the stored fit stays visible for comparison
                    p.add_line(grid, export.fit_curve(f.fit, side, grid), GRAY, 1.5, dash=True)
                band = export.kd_band(f.fit, side, grid) if plot.kd_band and not trial else None
                if band is not None:
                    p.add_band(grid, *band, FIT if len(files) == 1 else color)
                if y is not None:
                    p.add_line(grid, y, FIT if len(files) == 1 else color, 2.5)
        if plot.medians:
            for f, c, color in zip(files, cells, colors, strict=True):
                kd = trial.now.kd if trial else f.fit.kd if f.fit.kd > 0 else exp.settings.fit.default_kd
                for p, x, y in ((ea, c.dfree, c.ea), (ed, c.afree, c.ed)):
                    p.add_points(*export.binned(x, y, kd), "#ffffff" if len(files) == 1 else color, 7)
        if len(files) == 1:
            ea.add_polygon(files[0].region.ea, GATE)
            ed.add_polygon(files[0].region.ed, GATE)

    # --- gallery and trial values ----------------------------------------------
    def _show_page(self, page: int) -> None:
        """0: the plots of the selected files, 1: the gallery, 2: Kd of all constructs."""
        for k, key in enumerate(("gallery", "overview"), 1):
            b = self.checks[key]
            b.blockSignals(True)
            b.setChecked(k == page)
            b.blockSignals(False)
        self.view.setCurrentIndex(page)
        for w in (self.bar, self.bar.more):
            w.setVisible(not page)
        self.end_trial(draw=False)
        self._fill_page()
        self._draw()

    def _fill_page(self) -> None:
        names = {samples.BY_SET: "Data set", samples.NO_GROUPS: "No groups"}
        now = self.study.grouping if self.study.together else samples.BY_SET
        for w in (self.gallery, self.overview):
            w.group_button.setText(f"Group by: {names.get(now, now)}")
        if self.view.currentIndex() == 1:
            self.gallery.fill(self.study, self.selected())
        elif self.view.currentIndex() == 2:
            self.overview.chosen = {f.uid for f in self.selected()}
            self.overview.fill(self.study)

    def save_overview(self) -> None:
        name, _ = QFileDialog.getSaveFileName(
            self, "Save figure",
            str(Path(self._start_folder()) / f"{self.overview.what.capitalize()} plot.pdf"),
            "PDF (*.pdf);;SVG (*.svg);;PNG (*.png);;TIFF (*.tif)",
        )  # fmt: skip
        if name:
            self._export("Save figure", lambda _p: export.save_figure(self.overview.figure(), name) or [name])

    def send_overview(self) -> None:
        """The plot as it is drawn here, and its values for a bar graph that Panelwise draws."""
        view, what = self.overview, self.overview.what
        chosen = [r for r in view.rows if r.file.uid in view.chosen]
        parts = [(f"{what.capitalize()} values", view.rows)]
        if 0 < len(chosen) < len(view.rows):
            parts.append((f"{what.capitalize()} values, selected", chosen))

        def work(_progress):
            font, folder = export.for_programs(FigureSettings()).font, send.new_folder()
            name = f"{what.capitalize()} plot"
            key = f"{what}/{self._project()}"
            out = [send.write(view.figure(font), folder, name, Link(f"overview/{key}", name))]
            for title, rows in parts:
                table = overview.table(rows, what, view.log_on)
                n = sum(len(c["values"]) for c in table["columns"])
                if not n:
                    continue
                fig = overview.figure(rows, what, True, view.log_on, view.packed, font)
                note = (
                    f"{title}: Panelwise draws a bar graph of its own from them, "
                    f"{len(table['columns'])} {'bar' if len(table['columns']) == 1 else 'bars'} "
                    f"with {n} {'value' if n == 1 else 'values'}."
                )
                if table["leftOut"]:
                    note += f" {table['leftOut']} without a measured {what.capitalize()} left out."
                # Some of the values only: Panelwise fills a graph that holds the same groups, never another
                table |= {"title": title, "part": rows is not view.rows}
                tie = Link(f"values/{key}", title, link.VALUES, table=table)
                out.append(send.write(fig, folder, title, tie, note))
            return out

        self._send(work)

    def _project(self) -> str:
        """Tells the plots of one saved analysis from those of another, in the links for Panelwise."""
        return self.path.stem if self.path else ""

    def copy_overview(self, named: bool) -> None:
        """The values of the Kd plot, a column per group, to paste into a table."""
        what, values = self.overview.what.capitalize(), self.overview.rows
        names, rows, out = overview.columns(values, what)
        if not rows:
            self.statusBar().showMessage(f"There is no {what} to copy.", 6000)
            return
        grouped = any(r.group for r in values)
        table = [names, *rows] if named else rows if grouped else [r[1:] for r in rows]
        QApplication.clipboard().setText("\n".join("\t".join(r) for r in table))
        text = f"{len(values) - out} {what} values copied" + (f", in {len(names)} columns" if grouped else "")
        if out:
            text += f"; {out} {'file' if out == 1 else 'files'} without a measured {what} left out"
        self.statusBar().showMessage(f"{text}.", 10_000)

    def _send(self, work) -> None:
        """Show the figures that ``work`` makes as tiles to drag into another program."""
        was = self.unsaved
        sheets = self.run("Figures for Panelwise", work)
        self.unsaved = was
        self.refresh()
        if sheets:
            if self.sending is not None:
                self.sending.close()
            self.sending = send.SendWindow(sheets)
            self.sending.show()

    def _picked(self, files) -> None:
        self.tree.fill(self.study, files)
        self.selection_changed()

    def _open_from_gallery(self, f) -> None:
        self._show_page(0)
        self._picked([f])

    def try_values(self) -> None:
        files = self.selected(CONSTRUCTS)[:1]
        if not files or not files[0].fit.kd:
            return
        self._show_page(0)
        self.checks["all"].setChecked(False)
        if self.selected() != files:
            self._picked(files)
        f = files[0]
        self.try_button.hide()
        self.trial_box.show()
        self.trial_box.start(self.study.owner(f).fit_cells(f, self.settings.plot.max_events), f.fit)

    def _draw_trial(self) -> None:
        files = self._plotted()
        self._draw_fret(files, series(len(files)))

    def end_trial(self, draw: bool = True) -> None:
        if self.trial_box.trial is None:
            return
        self.trial_box.trial = None
        self.trial_box.hide()
        self.try_button.show()
        if draw:
            self._draw()

    def use_trial(self, now: FitResult) -> None:
        files = self.selected(CONSTRUCTS)[:1]
        self.end_trial(draw=False)
        for f in files:
            f.fit = FitResult(now.kd, now.ea_max, now.ed_max, now.n, mode="typed", model=now.model)
        self.run("Use tried values", lambda _p: None)

    # --- checks, samples, planning ------------------------------------------------
    def show_findings(self) -> None:
        if not self.findings:
            self.statusBar().showMessage("Nothing to report.", 6000)
            return
        d = FindingsDialog(self.findings, self.study.many, self)
        d.show_files.connect(lambda files: self._picked([f for f in files if f in self.study.all_files()]))
        d.show()

    def edit_samples(self) -> None:
        if not self.study.constructs:
            self.statusBar().showMessage("Load constructs first.", 6000)
            return
        d = SampleDialog(self.study, self)
        if d.exec():
            d.apply()
            if self.study.together:  # the names of constructs decide the order
                self.study.sort(*self.study.by)
            self.table.setProperty("shape", None)
            self.changed("Sample table")

    def calibration_history(self) -> None:
        if not any(e.cal.ready() for e in self.study.sets):
            self.statusBar().showMessage("Calibrate first.", 6000)
            return
        CalibrationHistory(self.study, self).show()

    def plan(self) -> None:
        files = [f for f in self.selected(CONSTRUCTS) if f.fit.kd and f.events and self.study.ready(f)]
        PlannerDialog(self.study, files[0] if files else None, self).exec()

    def add_calibration_error(self) -> None:
        files = [f for f in self.study.constructs if f.fit.quality and not self.study.fit_outdated(f)]
        if not files:
            self.statusBar().showMessage("Fit the constructs first.", 6000)
            return
        self.table.setProperty("shape", None)
        n = self.run("Calibration error", lambda p: uncertainty.add_ranges(self.study, files, p) or -1)
        if n and n > 0:
            self.say(f"Ranges with the error of the calibration added for {n} files")

    # --- files -----------------------------------------------------------------
    def _start_folder(self) -> str:
        return self.state.get("folder", "")

    def load_folder(self) -> bool:
        folder = QFileDialog.getExistingDirectory(self, "Folder with FCS files", self._start_folder())
        if not folder:
            return False
        self.state["folder"] = folder
        return self.scan(Path(folder))

    def scan(self, folder: Path) -> bool:
        groups = pipeline.scan_sets(folder, self.exp)
        if not groups:
            QMessageBox.information(self, "Load folder", f"No .fcs or .ffa files in\n{folder}")
            return False
        return self._ask_load(groups)

    def _ask_load(self, groups) -> bool:
        self.know_cytometers()
        d = LoadDialog(groups, self.study, self)
        if not (d.exec() and d.selected()):
            return False
        self.keep_channels(d.channel_choices)
        return self._load(d.selected())

    def know_cytometers(self) -> None:
        """A project also gets the channels chosen for cytometers it does not know."""
        here = self.study.settings.channels.by_cytometer
        self.study.settings.channels.by_cytometer = self.settings.channels.by_cytometer | here

    def keep_channels(self, choices: dict[str, dict[str, str]]) -> None:
        """Remember the channels chosen for cytometers, in this analysis and for later ones."""
        for s in (self.study.settings, self.settings):
            s.channels.by_cytometer = {**s.channels.by_cytometer, **deepcopy(choices)}
        if choices:
            self._save_settings()

    def choose_channels(self) -> None:
        """Other detectors for the files that are loaded; they are read again."""
        files = [f for f in self.study.all_files() if f.events and f.path.suffix.lower() == ".fcs"]
        used = {f.path: f.events.names for f in files}
        kinds = pipeline.cytometers(used, self.study.settings, used)
        if not kinds:
            self.statusBar().showMessage("Load FCS files first.", 6000)
            return
        d = ChannelDialog(kinds, self.study.settings.channels, self)
        if d.exec() and (choices := d.choices()):
            self.keep_channels(choices)
            mine = {p for k in kinds if k.name in choices for p in k.files}
            again = [f for f in files if f.path in mine]
            self.run("Channels", lambda p: pipeline.read_again(self.study, again, p) and None)
            self.say("Channels changed: calibrate and fit again")

    def _load(self, plans) -> bool:
        """``plans``: (data set or None for a new one, its name, files with categories)."""
        study, targets = self.study, []
        for target, name, _items in plans:
            if target is None:
                if study.all_files() and not study.sets[0].name:
                    first = study.sets[0]
                    first.name = study.unique(first.all_files()[0].path.parent.name, first)
                target = next((e for e in study.sets if not e.all_files() and e not in targets), None)
                if target is None:
                    target = study.new_set(name)
                else:
                    target.name = study.unique(name, target)
            targets.append(target)
        study.active = targets[0]

        def work(progress):
            new = []
            for k, (e, (_, _, items)) in enumerate(zip(targets, plans, strict=True)):
                new += pipeline.load(e, items, lambda a, t, k=k: progress((k + a) / len(plans), t))
            return new

        new = self.run("Load files", work)
        study.name_sets()
        if not new or new is True:
            return False
        first = next((f for f in new if f.category == CONSTRUCTS), new[0])
        self.tree.fill(study, [first])
        self.selection_changed()
        return True

    def add_files(self) -> None:
        paths, _ = QFileDialog.getOpenFileNames(
            self, "Add files", self._start_folder(), "Flow cytometry files (*.fcs *.FCS *.ffa)"
        )
        self.add_paths([Path(p) for p in paths])

    def add_paths(self, paths: list[Path]) -> None:
        """Files, folders or a project from a dialog or dropped on the list."""
        if len(paths) == 1 and paths[0].suffix.lower() == ".ffproj":
            self.open_path(paths[0])
            return
        from ..core.naming import classify

        groups, loose = [], []
        for p in paths:
            if p.is_dir():
                groups += pipeline.scan_sets(p, self.exp)
            elif p.suffix.lower() in (".fcs", ".ffa"):
                loose.append((p, *classify(p.stem, self.exp.settings.autoload)))
        if loose:
            groups.append((loose[0][0].parent.name, loose))
        if groups:
            self._ask_load(groups)

    def move_files(self, files, category: str, position: int, exp: Experiment | None = None) -> None:
        exp = exp or self.study.owner(files[0])
        lst = exp.files[category]
        before = None
        if position >= 0:  # the first row at or after the target that stays in place
            before = next((f for f in lst[position:] if f not in files), None)
        for f in files:
            pos = lst.index(before) if before else None
            if pos is not None and f in lst and lst.index(f) < pos:
                pos -= 1
            self.study.move(f, exp, category, pos)
        self.shown = category
        self.study.by = ("", False)
        self.changed("Move files")

    def arrange(self, files, beside, after: bool, join: bool) -> None:
        """Files or groups were dragged in the gallery or the Kd plot."""
        if self.study.together:
            self.place_files(files, beside, after, join)
        else:
            exp = self.study.owner(beside)
            self.move_files(files, CONSTRUCTS, exp.constructs.index(beside) + after, exp)

    def place_files(self, files, beside, after: bool, join: bool) -> None:
        """Order the list of all data sets by hand."""
        before = {f.uid: self.study.group_of(f) for f in files}
        self.study.place(files, beside, after, join)
        self.changed("Move files")
        if new := [f for f in files if self.study.group_of(f) != before[f.uid]]:
            many = f"{len(new)} file{'s now belong' if len(new) > 1 else ' now belongs'}"
            self.statusBar().showMessage(
                f"{many} to {self.study.group_name(new[0])}. Undo takes it back.", 8000
            )

    def _tree_menu(self, pos) -> None:
        it = self.tree.itemAt(pos)
        if it is None:
            return
        files = self.selected()
        exp = it.data(0, SET)
        on_file = exp is None
        if self.tree.is_construct(it):
            self.tree.pick(it)
            it, files = it.child(0), self.selected()
        exp = exp or self.study.owner(it.data(0, ROLE))
        category = files[0].category if files and on_file else it.data(0, ROLE)
        m = QMenu(self)
        if on_file and files:
            m.addAction("Gate cells…", self.gate)
            if category == CONSTRUCTS:
                m.addAction("Fit…", self.fit_selected)
                m.addAction("How was this fitted?", self.show_record)
                if exp.has_red():
                    m.addAction("Split by red level…", self.split_red)
            move = m.addMenu("Move to")
            for c in CATEGORIES:
                if c != category and (c != RED_ONLY or self.split_action.isVisible()):
                    move.addAction(c.replace("_", " "), lambda c=c: self.move_files(files, c, -1))
            others = [e for e in self.study.sets if e is not exp]
            if others:
                other = m.addMenu("Move to data set")
                for e in others:
                    other.addAction(e.name, lambda e=e: self.move_files(files, category, -1, e))
            m.addAction(
                "Copy path",
                lambda: QApplication.clipboard().setText("\n".join(str(f.path) for f in files)),
            )
            m.addAction(
                "Show in folder",
                lambda: QDesktopServices.openUrl(QUrl.fromLocalFile(str(files[0].path.parent))),
            )
            m.addAction(f"Remove {len(files)} from the list", lambda: self.remove(files))
            m.addSeparator()
        else:
            m.addAction("Rename data set…", lambda: self.rename_set(exp))
            if self.study.many:
                m.addAction("Remove data set", lambda: self.remove_set(exp))
            m.addSeparator()
        category = category if category in CATEGORIES else CONSTRUCTS
        if self.study.together:
            m.exec(self.tree.viewport().mapToGlobal(pos))
            return
        order = m.addMenu(f"Sort {category.replace('_', ' ')}")
        for mode, text in SORT_MODES.items():
            if mode != "none":
                order.addAction(text, lambda mode=mode: self.sort(category, mode, exp))
        m.exec(self.tree.viewport().mapToGlobal(pos))

    def rename_set(self, exp: Experiment) -> None:
        name, ok = QInputDialog.getText(self, "Rename data set", "Name:", text=exp.name)
        if ok and name.strip():
            exp.name = self.study.unique(name, exp)
            self.changed("Rename data set")

    def remove_set(self, exp: Experiment) -> None:
        """Takes it out of the analysis; the FCS files stay, and undo brings it back."""
        self.study.drop_set(exp)
        self.changed("Remove data set")

    def sort(self, category: str, mode: str, exp: Experiment | None = None) -> None:
        (exp or self.exp).sort(category, mode)
        if category == CONSTRUCTS:
            self.settings.autoload.sort_mode = self.exp.settings.autoload.sort_mode = mode
            self._save_settings()
        self.changed("Sort")

    def _fill_sort_menu(self) -> None:
        self.sort_menu.clear()
        a = self.sort_menu.addAction("Constructs of all data sets together", self.set_together)
        a.setToolTip("Files of different days that belong together under one heading, without the controls")
        a.setCheckable(True)
        a.setChecked(self.study.together)
        self.sort_menu.addMenu(self.group_menu)
        self.sort_menu.addSeparator()
        by, down = self.study.by
        fields = samples.fields(self.study.constructs)
        for key, text in {**samples.SORTS, **{k: k for k in fields}}.items():
            direction = (" (descending)" if down else " (ascending)") if key == by else ""
            a = self.sort_menu.addAction(text + direction, lambda k=key: self.sort_constructs(k))
            a.setCheckable(True)
            a.setChecked(key == by)
        if self.study.together:
            a = self.sort_menu.addAction("By hand", lambda: self.sort_constructs(samples.HAND))
            a.setToolTip(
                "Drag files or headings to where you want them, in the list, the gallery or the Kd plot"
            )
            a.setCheckable(True)
            a.setChecked(by == samples.HAND)
            a.setEnabled(bool(self.study.hand))
        self.sort_menu.addSeparator()
        self.sort_menu.addAction("Sample table…", self.edit_samples)

    def set_together(self) -> None:
        """Switch between a list by data set and one by construct."""
        self.set_group(samples.BY_SET if self.study.together else samples.AUTO)

    def set_group(self, group: str) -> None:
        """What stands together in the list, the gallery and the Kd plot."""
        self.state["together"] = group != samples.BY_SET
        self.study.set_group(group)
        self.changed("Group")

    def _fill_group_menu(self) -> None:
        self.group_menu.clear()
        now = self.study.grouping if self.study.together else samples.BY_SET
        found = samples.groupings(self.study.constructs) or ["Construct"]
        if self.study.together and now not in (*found, samples.NO_GROUPS):
            found = [now, *found]
        for key, text in ((samples.BY_SET, "Data set"), *((k, k) for k in found),
                          (samples.NO_GROUPS, "No groups")):  # fmt: skip
            a = self.group_menu.addAction(text, lambda k=key: self.set_group(k))
            a.setCheckable(True)
            a.setChecked(key == now)

    def sort_constructs(self, by: str) -> None:
        """Order every data set. The same again reverses it; equal files keep their order."""
        now, down = self.study.by
        self.study.sort(by, not down if now == by and by != samples.HAND else False)
        self.changed("Sort")

    def _sort_column(self, column: int) -> None:
        name = self.table.horizontalHeaderItem(column).text()
        key = {"File": "name", "Cells": "cells", RANGE: "range"}.get(name, name)
        key = "kd" if name.startswith(("Kd", "Ka")) else key
        if key in samples.SORTS or key in samples.fields(self.study.constructs):
            self.sort_constructs(key)

    def remove(self, files) -> None:
        self.study.remove(files)
        self.changed("Remove files")

    # --- projects ----------------------------------------------------------------
    def keep_changes(self) -> bool:
        """Offer to save; False when the user wants to stay."""
        if not self.unsaved or not self.study.all_files():
            return True
        b = QMessageBox.StandardButton
        answer = QMessageBox.question(
            self, "FlowFRET", "Save the changes to this analysis?", b.Save | b.Discard | b.Cancel
        )
        if answer == b.Save:
            return self.save_project()
        return answer == b.Discard

    def _use(self, study: Study, path: Path | None) -> None:
        # How plots and figures look belongs to the person, not the project
        study.settings.plot, study.settings.figure = self.settings.plot, self.settings.figure
        study.name_sets()
        if not study.group_known:
            study.set_group(samples.AUTO if self.state.get("together") else samples.BY_SET)
        self.study, self.path, self.unsaved = study, path, False
        self.history = History(study)
        self.recovery.clear()
        self._stored = self.reported = ""
        if not study.all_files():
            self.findings = []
        self.table.setProperty("shape", None)
        self.shown = CONSTRUCTS
        self.tree.fill(study, study.constructs[:1])
        self.refresh()

    def new(self) -> None:
        if self.keep_changes():
            self._use(Study(self.settings, self.say), None)

    def open_project(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Open project", self._start_folder(), "FlowFRET projects (*.ffproj)"
        )
        if path:
            self.open_path(Path(path))

    def add_project(self) -> None:
        """Data sets of another project, with their calibration, gates and fits."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Add the data sets of a project", self._start_folder(), "FlowFRET projects (*.ffproj)"
        )
        if not path:
            return
        study = self.study

        def work(progress):
            other = project.load(path, self.settings, self.say, progress)
            if study.all_files() and not study.sets[0].name:
                study.sets[0].name = study.unique(
                    study.sets[0].all_files()[0].path.parent.name, study.sets[0]
                )
            if not study.all_files():
                study.sets.clear()
            for e in other.sets:
                study.adopt(e, e.name or Path(path).stem)
            study.active = study.sets[-1]

        self.run("Add data sets", work)
        self.say("The fit and gate settings of this analysis are used for the added data sets.")

    def _read_project(self, path: Path, progress) -> Study:
        study = project.load(path, self.settings, self.say, progress)
        self._count(study)
        return study

    def open_path(self, path: Path) -> bool:
        if path.is_dir():
            return self.scan(path)
        if not self.keep_changes():
            return False
        try:
            study = run_job(self, "Open project", lambda p: self._read_project(path, p))
        except Cancelled:
            return False
        except EXPECTED as e:
            QMessageBox.warning(self, "Open project", str(e))
            return False
        self._use(study, path)
        self._remember(path)
        self.say(f"Opened {path}")
        return True

    def save_project(self, ask: bool = False, embed: bool | None = None) -> bool:
        path = self.path
        if path is None or ask:
            start = path or Path(self._start_folder()) / "analysis.ffproj"
            name, _ = QFileDialog.getSaveFileName(
                self, "Save project", str(start), "FlowFRET projects (*.ffproj)"
            )
            if not name:
                return False
            path = Path(name)
        if embed is None:  # a project saved with its events keeps them
            embed = _has_events(path)
        saved = self.run("Save project", lambda p: project.save(self.study, path, embed, p))
        if not saved:
            return False
        self.path, self.unsaved = saved, False
        self.recovery.clear()
        self._stored = ""
        self._remember(saved)
        self.refresh()
        self.statusBar().showMessage(f"Saved {saved}", 6000)
        return True

    def import_matlab(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Import MATLAB analysis", self._start_folder(), "Saved analysis (*.mat)"
        )
        if path and self.keep_changes():
            study = Study(self.settings, self.say)
            self._use(study, None)
            if self.run("Import", lambda p: project.import_analysis(study.active, path, p)):
                self.tree.fill(study, study.constructs[:1])
                self.selection_changed()

    def load_calibration(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load calibration", self._start_folder(), "Calibration (*.json *.par)"
        )
        if path:
            self.run("Load calibration", lambda _: project.load_calibration(self.exp, path))

    def save_calibration(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save calibration", "calibration.json", "Calibration (*.json)"
        )
        if path:
            project.save_calibration(self.exp, path)

    def copy_calibration(self) -> None:
        """For a day without its own controls."""
        others = [e for e in self.study.sets if e is not self.exp and e.cal.ready()]
        if not others:
            self.statusBar().showMessage("No other data set has a calibration to copy.", 6000)
            return
        name, ok = QInputDialog.getItem(
            self, "Copy a calibration",
            f"“{self.exp.name}” gets the calibration of:\n(valid only for the same detector voltages)",
            [e.name for e in others], 0, False,
        )  # fmt: skip
        if ok:
            e, other = self.exp, next(e for e in others if e.name == name)
            e.cal, e.rd1_refined, e.status = replace(other.cal), other.rd1_refined, dict(other.status)
            if not e.limits_manual:
                e.reset_limits()
            e.say(f"Calibration copied from {name}")
            self.run("Copy calibration", lambda _p: None)

    # --- red channel ---------------------------------------------------------------
    def red_channel(self) -> None:
        if not self.study.all_files():
            self.statusBar().showMessage("Load FCS files first.", 6000)
            return
        before, unsaved = self.history.now, self.unsaved
        if RedDialog(self).exec():
            self.run("Red gate", lambda _p: None)
        elif self.history.now is not before:  # Cancel also takes back the detector tried here
            self.history.back_to(before)
            self.settings = self.study.settings
            run_job(self, "Red channel", lambda _p: self._count(self.study))
            self.unsaved = unsaved
            self.refresh_all()

    def split_red(self) -> None:
        files = [f for f in self.constructs_or_warn() if "RED" in f.events and not f.red_range]
        if not files:
            self.statusBar().showMessage("Select constructs, and set up Analysis > Red channel first.", 8000)
            return
        d = LevelsDialog(self, files)
        if d.exec():
            levels = pipeline.split_red(self.study, files, d.limits())
            self.run("Split by red level", lambda _p: None)
            self.tree.fill(self.study, levels[: len(d.limits()) + 1])
            self.selection_changed()

    # --- gates ---------------------------------------------------------------------
    def gate(self) -> None:
        files = [f for f in (self.selected() or self.study.constructs) if f.events]
        self._gate_window(files[0] if files else None)

    def _gate_window(self, file, note: str = "", close: str = "Close") -> bool:
        if not any(f.events and not f.events.pregated for f in self.study.all_files()):
            self.statusBar().showMessage("Load FCS files first.", 6000)
            return False
        w = GateWindow(self, file, note, close)
        ok = bool(w.exec())
        w.deleteLater()
        self.run("Gates", lambda _p: None)
        return ok

    def apply_gates(self, gates, files, parent=None) -> None:
        self.run(
            "Apply gates", lambda p: pipeline.apply_gates(self.study.owner(files[0]), gates, files, p), parent
        )

    def gate_category(self) -> None:
        files = self.selected()
        if files:
            self.apply_gates(files[0].gates, self.exp.files[files[0].category])

    def auto_gate_all(self, parent=None) -> bool:
        return bool(self.run("Automatic gates", self._each_set(pipeline.auto_gate_all), parent))

    def _each_set(self, fn):
        """``fn(data set, progress)`` for every data set that has files."""
        sets = [e for e in self.study.sets if e.all_files()]

        def work(progress):
            for k, e in enumerate(sets):
                fn(e, lambda a, t, k=k: progress((k + a) / len(sets), t))
            return True

        return work

    # --- calibration -------------------------------------------------------------
    def step(self, fn) -> None:
        self.run("Calibration", lambda _p: fn(self.exp))

    def calibrate(self) -> bool:
        return bool(self.run("Calibration", self._each_set(pipeline.calibrate)))

    def dimers(self) -> None:
        try:
            d = GFDialog(self.exp, self)
        except EXPECTED as e:
            QMessageBox.warning(self, "G and F", str(e))
            return
        if not d.clouds:
            QMessageBox.warning(self, "G and F", "The dimer files hold no usable cells. Calculate "
                                "Background, RA and RD first and check the gates.")  # fmt: skip
        elif d.exec():
            d.apply()
            self.run("G and F", lambda _p: None)

    def spurious(self) -> None:
        if self.run("Spurious FRET", lambda _p: calibration.spurious(self.exp)):
            self.show_spurious()

    def show_spurious(self) -> None:
        if self.exp.spurious_report is None:
            self.statusBar().showMessage("Calculate spurious FRET first.", 6000)
        else:
            SpuriousDialog(self.exp.spurious_report, self).exec()

    def edit_calibration(self, name: str, value: float) -> None:
        self.exp.edit_calibration(name, value)
        self.run("Calibration value", lambda _p: None)

    def edit_limits(self) -> None:
        d = LimitsDialog(self.exp, self)
        code = d.exec()
        if code == 2:
            self.exp.reset_limits()
        elif not code or not d.apply():
            return
        self.run("Cell limits", lambda _p: None)

    # --- fits ----------------------------------------------------------------------
    def edit_fit(self, name: str, value: float) -> None:
        files = self.selected(CONSTRUCTS)
        if name == "n" and not value > 0:
            self._fill_fit()
            return
        for f in files:
            r = f.fit
            f.fit = FitResult(r.kd, r.ea_max, r.ed_max, r.n, mode="typed", model=r.model, n_cells=r.n_cells)
            setattr(f.fit, name, value)
        self.run("Fit value", lambda _p: None)

    def _ask_fit(self, files, parent=None):
        """Mode and plateaus to hold, or None when cancelled."""
        d = FitDialog(self.study, files, self.fit_mode, parent or self)
        if not d.exec():
            return None
        self.fit_mode = d.mode
        self.settings.fit = self.study.settings.fit = d.options()
        self._save_settings()
        return d.mode, d.held()

    def _fit(self, files) -> None:
        bad = {self.study.set_name(f) for f in files if not self.study.ready(f)}
        files = [f for f in files if self.study.ready(f)]
        if not files:
            QMessageBox.information(self, "Fit", "Calibrate first (Ctrl+K).")
            return
        if bad:
            QMessageBox.information(self, "Fit", f"Not calibrated, so not fitted: {', '.join(sorted(bad))}")
        choice = self._ask_fit(files)
        if choice:
            self.run("Fit", lambda p: pipeline.fit_all(self.study, choice[0], files, choice[1], p))

    def fit_selected(self) -> None:
        if files := self.constructs_or_warn():
            self._fit(files)

    def fit_all(self) -> None:
        if files := [f for f in self.study.constructs if f.events is not None]:
            self._fit(files)

    def full_pipeline(self, ask: bool = True) -> None:
        """Load, gate, calibrate and fit. ``ask``: whether to use the files that are loaded."""
        if self.study.constructs and ask:
            b = QMessageBox.StandardButton
            answer = QMessageBox.question(
                self, "Full pipeline", "Use the files that are already loaded?", b.Yes | b.No | b.Cancel
            )
            if answer == b.Cancel:
                return
            if answer == b.No:
                if not self.keep_changes():
                    return
                self._use(Study(self.settings, self.say), None)
        if not self.study.constructs and not self.load_folder():
            return
        if not self.study.constructs:
            QMessageBox.warning(
                self, "Full pipeline", "No constructs were loaded, so there is nothing to fit."
            )
            return
        box = QMessageBox(self)
        box.setWindowTitle("Full pipeline")
        box.setText("How should the cells be gated?")
        box.setInformativeText(
            "Automatic: one gate is found from all files, and you can check it.\n"
            "By hand: draw the gates on one file; they are used for all files.\n"
            "Keep: use the present gates, or none."
        )
        role = QMessageBox.ButtonRole.AcceptRole
        auto, hand, keep = (box.addButton(t, role) for t in ("Automatic", "By hand", "Keep"))
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        first = self.study.constructs[0]
        if box.clickedButton() is auto:
            if not self.auto_gate_all() or not self._gate_window(
                first,
                "One gate was found from all files of each data set. Step through a few files to check it, "
                "correct it if needed, then continue.",
                "Continue",
            ):
                return
        elif box.clickedButton() is hand:
            if not self._gate_window(
                first,
                "Draw the gates on this file and press Apply to all files, then continue.",
                "Continue",
            ):
                return
        elif box.clickedButton() is not keep:
            return
        if not self.calibrate():
            return
        files = [f for f in self.study.constructs if f.events is not None]
        if not any(self.study.ready(f) for f in files):
            QMessageBox.warning(self, "Full pipeline", "The calibration is incomplete. See the log.")
            return
        self._fit(files)

    # --- regions -------------------------------------------------------------------
    def _pick_on_fret(self, done) -> None:
        self.statusBar().showMessage(
            "Click corners on the EA or ED plot. Double click closes the region, Esc cancels."
        )

        def finish(side, poly):
            for p in self.fret:
                if p.picking:
                    p.cancel_pick()
            self.statusBar().clearMessage()
            if poly is not None:
                done(side, poly)

        used = []

        def start(side, p):
            def ended(poly):
                if not used:
                    used.append(side)
                    finish(side, poly)

            p.pick_polygon(ended)

        for side, p in zip(export.SIDES, self.fret, strict=True):
            p.cancel_pick()
            start(side, p)

    def pick_region(self) -> None:
        files = self.constructs_or_warn()
        if files:

            def done(side, poly):
                for f in files:
                    f.region = FitRegion(**{**vars(f.region), side: poly})
                self.run("Fit region", lambda _p: None)

            self._pick_on_fret(done)

    def clear_region(self) -> None:
        for f in self.selected(CONSTRUCTS):
            f.region = FitRegion()
        self.run("Clear fit region", lambda _p: None)

    def inspect(self) -> None:
        files = self.constructs_or_warn()
        if not files or not self.study.ready(files[0]):
            return
        f = files[0]

        def done(side, poly):
            c = self.study.cells(f, region=False)
            x, y = (c.dfree, c.ea) if side == "ea" else (c.afree, c.ed)
            chosen = c.index[in_polygon(x, y, poly)]
            if chosen.size:
                InspectDialog(self.study.owner(f), f, chosen, len(c), self).show()
            else:
                self.statusBar().showMessage("No cells inside the region.", 6000)

        self._pick_on_fret(done)

    # --- export ----------------------------------------------------------------------
    def export_figure(self) -> None:
        files = [f for f in self.study.constructs if f.events is not None and self.study.ready(f)]
        if not files:
            self.statusBar().showMessage("There are no calibrated constructs to export.", 6000)
            return
        chosen = [f for f in self.selected(CONSTRUCTS) if f in files]
        xs, ys = zip(*(p.view() for p in self.fret), strict=True)  # both panels get the same axes
        xlim, ylim = ((min(a[0] for a in v), max(a[1] for a in v)) for v in (xs, ys))
        d = ExportFigureDialog(self.study, chosen, files, xlim, ylim, self)
        if not d.exec():
            return
        what, look, limits = d.what.currentData(), d.look, d.limits()
        self.settings.figure = self.study.settings.figure = d.figure
        self._save_settings()
        if what == "each" and not chosen:
            self.constructs_or_warn()
            return
        if d.send:
            self._send(lambda p: self._sheets(p, what, chosen if what == "each" else files, look, limits))
            return
        name, _ = QFileDialog.getSaveFileName(
            self, "Export figure", str(Path(self._start_folder()) / "figure.pdf"),
            "PDF (*.pdf);;SVG (*.svg);;PNG (*.png);;TIFF (*.tif)",
        )  # fmt: skip
        if not name:
            return
        target = Path(name)

        def work(progress):
            if what != "each":
                fig = export.figure_all(self.study, files, what, look, *limits,
                                        progress=lambda a, t: progress(0.6 * a, t))  # fmt: skip
                progress(0.6, "Writing the figure")
                export.save_figure(fig, target)
                return [target]
            out = []
            for k, f in enumerate(chosen):
                progress(k / len(chosen), f"Drawing {f.name}")
                safe = export.file_name(f.name)
                path = (
                    target if len(chosen) == 1 else target.with_name(f"{target.stem}_{safe}{target.suffix}")
                )
                export.save_figure(export.figure_file(self.study, f, look, *limits), path)
                out.append(path)
            return out

        self._export("Export figure", work)

    def _sheets(self, progress, what: str, files, look, limits) -> list:
        """Every plot as a figure of its own, or all files on one page."""
        folder, figure = send.new_folder(), export.for_programs(self.settings.figure)
        if what != "each":
            fig = export.figure_all(self.study, files, what, look, *limits, figure=figure,
                                    progress=lambda a, t: progress(0.8 * a, t))  # fmt: skip
            name = f"{what.upper()} of {len(files)} files"
            return [send.write(fig, folder, name, Link(f"all/{what}/{self._project()}", name))]
        out = []
        for k, f in enumerate(files):
            progress(k / len(files), f"Drawing {f.name}")
            for side in export.SIDES:
                fig = export.figure_file(self.study, f, look, *limits, figure=figure, sides=(side,))
                name = f"{f.name} {side.upper()}"
                tie = Link(f"{f.uid}/{side}", name, alt=f"{self.study.set_name(f)}|{name}")
                out.append(send.write(fig, folder, name, tie))
        return out

    def export_report(self) -> None:
        if not self.study.all_files():
            self.statusBar().showMessage("Load files first.", 6000)
            return
        title = self.path.stem if self.path else self.exp.name or "FlowFRET report"
        name, _ = QFileDialog.getSaveFileName(
            self, "PDF report", str(Path(self._start_folder()) / f"{title}.pdf"), "PDF (*.pdf)"
        )
        if name:
            done = self._export("PDF report", lambda p: [report.write(self.study, name, title, p)])
            self.reported = self.history.now.key if done else self.reported
            self.refresh()

    def show_record(self) -> None:
        files = self.selected(CONSTRUCTS)
        if files and files[0].fit.record:
            text = json.dumps(files[0].fit.record, indent=2, ensure_ascii=False)
            Details(f"How {files[0].name} was fitted", re.sub(r'[{}",]', "", text).strip(), self).exec()
        elif files:
            self.statusBar().showMessage(
                "There is no record: the values were typed or the fit is older.", 6000
            )

    def _export(self, title: str, work) -> bool:
        """Run an export; it does not change the analysis."""
        was = self.unsaved
        out = self.run(title, work)
        self.unsaved = was
        self.refresh()
        if out:
            self.say(f"Wrote {', '.join(str(p) for p in out)}")
            self.statusBar().showMessage(f"Wrote {out[0]}", 8000)
        return bool(out)

    def _ask_table(self, title: str, name: str) -> str:
        return QFileDialog.getSaveFileName(
            self, title, str(Path(self._start_folder()) / name), "CSV (*.csv);;Tab-separated text (*.txt)"
        )[0]

    def export_table(self) -> None:
        if name := self._ask_table("Results table", "results.csv"):
            self._export("Results table", lambda _p: export.write_table(
                name, *export.summary(self.study, self.study.constructs)) or [name])  # fmt: skip

    def export_cells(self) -> None:
        files = self.constructs_or_warn()
        if files and (name := self._ask_table("Cells", "cells.csv")):
            self._export("Cells", lambda _p: export.write_cells(self.study, files, name) and [name])

    def copy_table(self) -> None:
        QApplication.clipboard().setText(export.to_tsv(*export.summary(self.study, self.study.constructs)))
        self.statusBar().showMessage("Results table copied; paste it into a spreadsheet.", 6000)

    def copy_parameters(self) -> None:
        QApplication.clipboard().setText(export.to_tsv(*export.parameters(self.study)))
        self.statusBar().showMessage("Calibration and limits copied.", 6000)

    def copy_fit(self) -> None:
        if files := self.selected(CONSTRUCTS):
            r = files[0].fit
            QApplication.clipboard().setText(
                f"Kd\t{r.kd:.6g}\nnDnA\t{r.n:.6g}\nEAmax\t{r.ea_max:.6g}\nEDmax\t{r.ed_max:.6g}"
            )

    def paste_fit(self) -> None:
        text = QApplication.clipboard().text()
        values = [
            float(m) for line in text.splitlines()
            for m in re.findall(r"(?:^|\s)([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)(?=\s|$)", line)
        ]  # fmt: skip
        if len(values) != 4 or not values[1] > 0:
            self.statusBar().showMessage("The clipboard does not hold Kd, nD/nA, EAmax and EDmax.", 6000)
            return
        for f in self.selected(CONSTRUCTS):
            f.fit = FitResult(values[0], values[2], values[3], values[1], mode="typed")
        self.run("Paste fit values", lambda _p: None)

    # --- settings ----------------------------------------------------------------------
    def edit_settings(self, tab: str = "Fit") -> None:
        old = self.exp.settings
        d = SettingsDialog(old, self, tab)
        if not d.exec():
            return
        new = d.settings
        self.settings = self.study.settings = new
        self.bar.show_look(new.plot)
        self._save_settings()
        study = self.study
        for exp in study.sets:
            if new.mask != old.mask and not exp.limits_manual:
                exp.reset_limits()
            if new.calibration != old.calibration:
                for c in CATEGORIES:
                    exp.touch(c)
            if new.gating.panels != old.gating.panels:
                for f in exp.all_files():
                    f.gates = [None] * len(new.gating.panels)
                    exp.apply_gates(f)
        if new.gating.panels != old.gating.panels and study.all_files():
            self.say("The gate plots changed, so all gates were cleared. Undo brings them back.")
        if new.channels != old.channels and study.all_files():
            QMessageBox.information(
                self, "Settings", "New channel names apply to files loaded from now on. "
                "Choose Tools > Channels to change the files that are loaded."
            )  # fmt: skip
        self.run("Settings", lambda _p: None)

    def _save_settings(self) -> None:
        try:
            self.settings.save()
        except OSError as e:
            self.say(f"Warning: the settings could not be saved: {e}")

    def clear_cache(self) -> None:
        freed = store.prune_cache(0)
        QMessageBox.information(
            self, "Disk cache", f"{freed / 1e6:,.0f} MB freed. Files in use were kept.\n{cache_dir()}"
        )

    def open_config(self) -> None:
        (config_dir() / "plugins").mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(config_dir())))

    def tutorial(self) -> None:
        if not hasattr(self, "_tutorial"):
            self._tutorial = Tutorial(self)
        self._tutorial.show()
        self._tutorial.raise_()

    def open_example(self) -> None:
        """Two simulated data sets with known answers, to try everything on."""
        folder = cache_dir() / "example data"
        try:
            if not folder.exists():
                run_job(self, "Making the example data", lambda _p: example.tutorial_data(folder))
        except EXPECTED as e:
            QMessageBox.warning(self, "Example data", str(e))
            return
        if self.keep_changes():
            self._use(Study(self.settings, self.say), None)
            self.scan(folder)

    def about(self) -> None:
        QMessageBox.about(
            self, "About FlowFRET",
            f"<b>FlowFRET {__version__}</b><p>Binding curves from flow-cytometry FRET.</p>",
        )  # fmt: skip

    # --- window state ---------------------------------------------------------------------
    def _read_state(self) -> dict:
        try:
            d = json.loads((config_dir() / "window.json").read_text(encoding="utf-8"))
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def _remember(self, path: Path) -> None:
        recent = [p for p in self.state.get("recent", []) if p != str(path)]
        self.state["recent"] = [str(path), *recent][:10]

    def _fill_recent(self) -> None:
        self.recent.clear()
        for p in self.state.get("recent", []):
            self.recent.addAction(p, lambda p=p: self.open_path(Path(p)))

    def changeEvent(self, ev) -> None:
        super().changeEvent(ev)
        if ev.type() == ev.Type.PaletteChange and hasattr(self, "fret"):
            QTimer.singleShot(0, self._retheme)

    def _retheme(self) -> None:
        for p in (*self.raw, *self.fret):
            p.theme()
        self._icons()
        self._fill_page()
        self._draw()

    def dragEnterEvent(self, ev) -> None:
        if ev.mimeData().hasUrls():
            ev.acceptProposedAction()

    def dropEvent(self, ev) -> None:
        paths = [Path(u.toLocalFile()) for u in ev.mimeData().urls() if u.isLocalFile()]
        ev.acceptProposedAction()
        QTimer.singleShot(0, lambda: self.add_paths(paths))  # let the other program finish the drop

    def closeEvent(self, ev) -> None:
        if not self.keep_changes():
            ev.ignore()
            return
        self.autosave.stop()
        if self.sending is not None:
            self.sending.close()
        self.recovery.close()
        self._save_settings()
        self.state["geometry"] = bytes(self.saveGeometry().toBase64()).decode()
        self.state["layout"] = bytes(self.saveState(LAYOUT).toBase64()).decode()
        try:
            config_dir().mkdir(parents=True, exist_ok=True)
            (config_dir() / "window.json").write_text(json.dumps(self.state), encoding="utf-8")
        except OSError:
            pass
        ev.accept()


def _has_events(path: Path) -> bool:
    import h5py

    try:
        with h5py.File(path, "r") as h:
            return bool(len(h["events"])) if "events" in h else False
    except OSError:
        return False
