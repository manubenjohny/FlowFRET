"""User settings: plain dataclasses stored as JSON.

Everything a lab may need to adapt (channel names, file-name rules, gate axes,
mask limits, fit options) lives here instead of in the code. Unknown keys are
ignored and missing keys take their default, so profiles stay usable across
versions.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

APP = "FlowFRET"


def config_dir() -> Path:
    if env := os.environ.get("FLOWFRET_CONFIG_DIR"):
        return Path(env)
    if sys.platform == "win32":
        return Path(os.environ.get("APPDATA", Path.home())) / APP
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / APP
    return Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "flowfret"


def cache_dir() -> Path:
    if env := os.environ.get("FLOWFRET_CACHE_DIR"):
        return Path(env)
    if sys.platform == "win32":
        return Path(os.environ.get("LOCALAPPDATA", Path.home())) / APP / "Cache"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Caches" / APP
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "flowfret"


MAX_18_BIT = 2.5e5  # what counts as saturated on a cytometer whose detectors end at 262,144


@dataclass
class MaskSettings:
    floor: float = 300.0  # channel minimum when the background cutoff is lower
    auto_max: bool = True  # channel maximum from the range each file gives for its detectors
    saturation: float = MAX_18_BIT  # channel maximum otherwise
    nd_na_max: float = 5.0
    na_nd_max: float = 5.0


@dataclass
class FitSettings:
    model: str = "1:1"
    default_kd: float = 1000.0
    default_emax: float = 0.28
    emax_percentile: float = 90.0
    density_bins: int = 25
    kd_from: str = "ed"  # curve that decides Kd: ed, ea or both
    plateaus_vary: bool = False  # shared plateau: a file may differ where its cells show it
    log_kd: bool = False
    weights: str = "brightness"  # how much a cell counts: brightness, density or balanced
    clean_cells: bool = False
    max_cells: int = 200_000  # files with more cells are fitted on an even sample
    # Leave out cells whose E an error as large as the background cutoff would shift by more than this
    dim_error: float = 0.02
    e_min: float = -0.2
    e_max: float = 1.0

    @classmethod
    def from_saved(cls, data: dict[str, Any]) -> FitSettings:
        """The settings a saved fit was made with, also by an earlier version."""
        return merge_into(cls(weights=former_weights(data), dim_error=0.0), data)


@dataclass
class CalibrationSettings:
    trim_percent: float = 0.1  # percent trimmed in total, half from each tail
    cutoff_percentile: float = 99.5
    robust_ratio: bool = True
    dimer_median: bool = True
    dimer_min_percentile: float = 50.0


@dataclass
class GatingSettings:
    # Each panel is an (x, y) pair of channel roles. The first one separates
    # cells from debris; the others are singlet gates on what passed before.
    panels: list[list[str]] = field(
        default_factory=lambda: [["FSCH", "SSCH"], ["FSCA", "FSCH"], ["SSCA", "SSCH"]]
    )
    # "valley" splits cells from debris at the density dip between them;
    # "classic" is the rule of the MATLAB program.
    method: str = "valley"
    bins: int = 80
    threshold: float = 0.5
    max_vertices: int = 9
    expand: float = 1.8


WORDS_1_9 = {"CFP": ["pacificblue", "v450", "vl1", "bv421"], "FRET": ["amcyan", "v525", "vl2", "bv510"]}
REQUIRED = ("CFP", "YFP", "FRET")  # channels without which there is no FRET


@dataclass
class ChannelSettings:
    # role -> substrings looked for in the cleaned, lower-case channel name.
    # Extra roles (a viability dye, say) can be added and used in gate panels.
    tokens: dict[str, list[str]] = field(
        default_factory=lambda: {
            "FSCA": ["fsca"],
            "FSCH": ["fsch"],
            "SSCA": ["ssca"],
            "SSCH": ["ssch"],
            "CFP": ["pacificblue", "v450", "vl1", "bv421", "pb450", "vioblue"],
            "YFP": ["fitc", "b530", "bl1"],
            "FRET": ["amcyan", "v525", "vl2", "bv510", "ko525", "viogreen"],
        }
    )
    # role -> exact channel name; wins over the tokens when the file has it
    explicit: dict[str, str] = field(default_factory=dict)
    # cytometer ($CYT) -> role -> channel name, as chosen in the channel window; "" = not used.
    # It wins over both where the file has these channels.
    by_cytometer: dict[str, dict[str, str]] = field(default_factory=dict)

    def exact(self, cytometer: str, names) -> dict[str, str]:
        """The exact channel names that hold for a file of this cytometer."""
        kept = self.by_cytometer.get(cytometer, {})
        if not kept or any(kept.get(r) not in names for r in REQUIRED):
            return self.explicit
        return self.explicit | {r: n for r, n in kept.items() if not n or n in names}


@dataclass
class AutoLoadSettings:
    dimer_prefix: str = "dimer"
    calib_prefix: str = "calib"
    donor: list[str] = field(default_factory=lambda: ["cer"])
    acceptor: list[str] = field(default_factory=lambda: ["ven"])
    spurious: list[str] = field(default_factory=lambda: ["sp"])
    background: list[str] = field(default_factory=lambda: ["unst", "blank", "bg"])
    red: list[str] = field(default_factory=lambda: ["red", "mcherry", "rfp", "mscarlet", "tdtom"])
    sort_mode: str = "construct"


@dataclass
class PlotSettings:
    max_events: int = 2_000_000  # interactive plots thin files larger than this
    style: str = "dots"  # dots, density or contours
    norm_x: bool = False  # density relative to the peak at the same concentration
    lines: bool = False  # contour lines over the cells
    medians: bool = False  # binned medians over the cells
    kd_band: bool = True  # curves between the ends of the Kd range, shaded
    opacity: float = 0.25  # of one dot; overlapping dots add up
    density_opacity: float = 0.9  # the same for density colours and contours
    dot_size: float = 3.0  # points on the screen
    colormap: str = "blue"  # any other value is a matplotlib name, e.g. "turbo"
    gate_colormap: str = "jet"  # the same for the gate window
    log_x: bool = False
    stacked: bool = True  # E_A above E_D, raw plots in a column beside them


@dataclass
class FigureSettings:
    """Exported figures. Sizes of the axes in cm, everything else in points."""

    width: float = 4.0
    height: float = 3.0
    axis_line: float = 0.5
    round_ends: bool = True
    tick_length: float = 3.0
    x_step: float = 0.0  # between the numbers of an axis; 0 chooses round ones
    y_step: float = 0.0
    fit_line: float = 0.5  # 0 leaves the fit out
    fit_color: str = "#dc3c3d"
    label_size: float = 8.0
    number_size: float = 7.0
    font: str = "DejaVu Sans"
    names: bool = True  # of the files, above the plots
    dpi: int = 1200  # of the cells, a picture in PDF and SVG too, and of PNG and TIFF files


@dataclass
class StorageSettings:
    cache_above_mb: float = 32.0  # larger FCS files get a column cache on disk
    cache_limit_gb: float = 20.0


@dataclass
class Settings:
    mask: MaskSettings = field(default_factory=MaskSettings)
    fit: FitSettings = field(default_factory=FitSettings)
    calibration: CalibrationSettings = field(default_factory=CalibrationSettings)
    gating: GatingSettings = field(default_factory=GatingSettings)
    channels: ChannelSettings = field(default_factory=ChannelSettings)
    autoload: AutoLoadSettings = field(default_factory=AutoLoadSettings)
    plot: PlotSettings = field(default_factory=PlotSettings)
    figure: FigureSettings = field(default_factory=FigureSettings)
    storage: StorageSettings = field(default_factory=StorageSettings)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> Settings:
        s = merge_into(cls(), data or {})
        mask = (data or {}).get("mask") or {}
        if "auto_max" not in mask:  # before version 1.10; a value typed there stays in force
            s.mask.auto_max = s.mask.saturation == MAX_18_BIT
        for role, words in WORDS_1_9.items():  # settings saved with the former default words
            if s.channels.tokens.get(role) == words:
                s.channels.tokens[role] = ChannelSettings().tokens[role]
        fit = (data or {}).get("fit") or {}
        if fit.get("joint_kd") and "kd_from" not in fit:  # version 1.0
            s.fit.kd_from = "both"
        return s

    def save(self, path: Path | None = None) -> Path:
        path = Path(path or config_dir() / "settings.json")
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        os.replace(tmp, path)
        return path

    @classmethod
    def load(cls, path: Path | None = None) -> Settings:
        """Read a profile. The default file may be absent or damaged; a file the
        caller names explicitly must be readable."""
        if path is not None:
            return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
        try:
            text = (config_dir() / "settings.json").read_text(encoding="utf-8")
            return cls.from_dict(json.loads(text))
        except (OSError, ValueError):
            return cls()


def former_weights(fit: dict[str, Any]) -> str:
    """Weights in fit settings of version 1.9 and older, which had one switch for them."""
    return fit.get("weights") or ("balanced" if fit.get("balanced_weights") else "density")


def merge_into(obj, data: dict[str, Any]):
    """Copy matching keys of ``data`` into dataclass ``obj``, coercing scalars."""
    for f in fields(obj):
        if f.name not in data:
            continue
        cur, new = getattr(obj, f.name), data[f.name]
        if is_dataclass(cur):
            if isinstance(new, dict):
                merge_into(cur, new)
        elif isinstance(cur, bool):
            setattr(obj, f.name, bool(new))
        elif isinstance(cur, int):
            setattr(obj, f.name, int(new))
        elif isinstance(cur, float):
            setattr(obj, f.name, float(new))
        elif isinstance(cur, list) and isinstance(new, str):
            setattr(obj, f.name, [new])
        else:
            setattr(obj, f.name, new)
    return obj
