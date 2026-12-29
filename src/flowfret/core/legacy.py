"""Read files written by the MATLAB program: .ffa, .par, .gate, .mat."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.io import loadmat

from .fret import Calibration, MaskLimits
from .settings import MAX_18_BIT, REQUIRED, Settings
from .store import Events


class LegacyError(ValueError):
    """Not a file the MATLAB program wrote, or one that cannot be read here."""


def _load(path: str | Path) -> dict:
    try:
        return _plain(loadmat(path, simplify_cells=True))
    except NotImplementedError:
        raise LegacyError(
            f"{Path(path).name} is a MATLAB v7.3 file. Load it in MATLAB and save it with '-v7'."
        ) from None
    except Exception as e:
        raise LegacyError(f"{Path(path).name} is not a readable MATLAB file: {e}") from e


def _plain(v):
    """Structs that simplify_cells leaves inside nested cells, as dicts too."""
    if hasattr(v, "_fieldnames"):
        return {k: _plain(getattr(v, k)) for k in v._fieldnames}
    if isinstance(v, dict):
        return {k: _plain(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray) and v.dtype == object:
        return [_plain(x) for x in v.tolist()]
    return v


def _num(d: dict, key: str, default: float = 0.0) -> float:
    try:
        v = float(d[key])
    except (KeyError, TypeError, ValueError):
        return default
    return v if np.isfinite(v) else default


def _list(v) -> list:
    """simplify_cells turns one-element cells into scalars; undo that."""
    if v is None:
        return []
    if isinstance(v, np.ndarray):
        return v.tolist() if v.dtype == object or v.dtype.kind in "US" else [v]
    return list(v) if isinstance(v, (list, tuple)) else [v]


def load_ffa(path: str | Path) -> Events:
    d = _load(path)
    if "FILTData" not in d:
        raise LegacyError(f"{Path(path).name} has no FILTData")
    raw = d.get("RawData", d["FILTData"])
    same = np.size(raw.get("FSCH")) == np.size(d["FILTData"].get("FSCH"))
    source = d["FILTData"] if same else raw
    cols = {
        k: np.ravel(v).astype(np.float32)
        for k, v in source.items()
        if k in (*REQUIRED, "FSCA", "FSCH", "SSCA", "SSCH") and np.size(v) > 1
    }
    missing = [r for r in REQUIRED if r not in cols]
    if missing:
        raise LegacyError(f"{Path(path).name} lacks {', '.join(missing)}")
    n = min(len(c) for c in cols.values())
    return Events({k: c[:n] for k, c in cols.items()}, info={"version": "ffa"}, pregated=same)


def calibration_from(p: dict) -> Calibration:
    bg = p.get("BG", {})
    if "RA1" not in p or not isinstance(bg, dict):
        raise LegacyError("no FlowFRET calibration in this file")
    return Calibration(
        *(_num(bg, k) for k in ("CFP", "YFP", "FRET", "CFP_CUTOFF", "YFP_CUTOFF", "FRET_CUTOFF")),
        *(_num(p, k) for k in ("RA1", "RD1", "RD2", "gRatio", "fRatio", "EASlope", "EDSlope")),
    )


def load_calibration(path: str | Path) -> Calibration:
    return calibration_from(_load(path))


def gates_from(roi) -> list:
    from .gating import as_polygon

    out = []
    for r in _list(roi):
        e = r.get("Edge", {})
        x, y = np.ravel(e.get("X", [])), np.ravel(e.get("Y", []))
        out.append(as_polygon(np.column_stack([x, y])) if x.size == y.size and x.size else None)
    return out


def load_gates(path: str | Path) -> list:
    d = _load(path)
    if "ROI" not in d:
        raise LegacyError(f"{Path(path).name} holds no gates")
    return gates_from(d["ROI"])


def load_settings(path: str | Path) -> Settings:
    d = _load(path).get("SETTINGS")
    if not isinstance(d, dict):
        raise LegacyError(f"{Path(path).name} holds no FlowFRET settings")
    sec = lambda k: d.get(k, {})  # noqa: E731
    s = Settings()
    s.mask.floor = _num(sec("Mask"), "GlobalFloor", s.mask.floor)
    s.mask.saturation = _num(sec("Mask"), "SaturationCap", s.mask.saturation)
    s.mask.auto_max = s.mask.saturation == MAX_18_BIT
    s.mask.nd_na_max = _num(sec("Mask"), "NDNAmax", s.mask.nd_na_max)
    s.mask.na_nd_max = _num(sec("Mask"), "NANDmax", s.mask.na_nd_max)
    f = sec("Fit")
    s.fit.default_kd = _num(f, "DefaultKd", s.fit.default_kd)
    s.fit.default_emax = _num(f, "DefaultEmaxFallback", s.fit.default_emax)
    s.fit.emax_percentile = _num(f, "EmaxTopPercentile", s.fit.emax_percentile)
    s.fit.kd_from = "both" if _num(f, "JointKd") else "ed"
    s.fit.log_kd = bool(_num(f, "LogKd"))
    s.fit.weights = "balanced" if _num(f, "BalancedWeights") else "density"
    s.fit.clean_cells = bool(_num(f, "CleanCells"))
    s.fit.e_min = _num(f, "EWindowLo", s.fit.e_min)
    s.fit.e_max = _num(f, "EWindowHi", s.fit.e_max)
    s.gating.bins = int(_num(sec("Plot"), "DensityBins", s.gating.bins))
    c = s.calibration
    c.trim_percent = _num(sec("BG"), "TrimmeanFraction", c.trim_percent)
    c.cutoff_percentile = _num(sec("BG"), "CutoffPercentile", c.cutoff_percentile)
    c.robust_ratio = bool(_num(sec("Calib"), "RobustRatio", 1))
    c.dimer_median = bool(_num(sec("Calib"), "DimerMedian", 1))
    a, al = sec("AutoLoad"), s.autoload
    al.dimer_prefix = str(a.get("DimerPrefix", al.dimer_prefix))
    al.calib_prefix = str(a.get("CalibPrefix", al.calib_prefix))
    al.sort_mode = str(a.get("SortMode", al.sort_mode))
    for name in ("Donor", "Acceptor", "Spurious", "Background"):
        if f"{name}Tokens" in a:
            setattr(al, name.lower(), [str(t) for t in _list(a[f"{name}Tokens"])])
    for role in REQUIRED:
        if f"{role}Tokens" in sec("ChannelMap"):
            toks = _list(sec("ChannelMap")[f"{role}Tokens"])
            s.channels.tokens[role] = [str(t) for t in toks]
    return s


def load_analysis(path: str | Path) -> dict:
    """Contents of a saved analysis.

    Returns ``cal``, ``limits`` and ``files``: dicts with path, category, gates,
    fit (kd, ea_max, ed_max, n, ci, note) and region polygons.
    """
    d = _load(path)
    if "PARAMETERS" not in d:
        raise LegacyError(f"{Path(path).name} is not a FlowFRET analysis")
    out = {"cal": calibration_from(d["PARAMETERS"]), "limits": None, "files": []}
    m = d.get("MASKPARAMS")
    if isinstance(m, dict):
        lims = [_num(m[c], e) for c in ("CFP", "YFP", "FRET") for e in ("Min", "Max")]
        out["limits"] = MaskLimits(*lims, _num(m, "NDNA", 5.0), _num(m, "NAND", 5.0))
    files: dict[tuple[str, str], dict] = {}
    for cat, block in (d.get("Gating") or {}).items():
        rois = block["ROI"]
        paths = _list(block["Files"])
        # one file: its ROI array is not nested in a cell any more
        nested = [rois] if len(paths) == 1 else _list(rois)
        for p, roi in zip(paths, nested, strict=True):
            files[cat, p] = {"path": p, "category": cat, "gates": gates_from(roi)}
    paths = _list(d.get("ConstructFiles"))
    fits, regions = _list(d.get("FitParams")), _list(d.get("FitRegion"))
    for i, p in enumerate(paths):
        rec = files.setdefault(("Constructs", p), {"path": p, "category": "Constructs", "gates": []})
        if i < len(fits):
            fp = fits[i]
            ci = np.asarray(fp.get("CI", np.nan), float)
            rec["fit"] = {
                "kd": _num(fp, "Kdeff"),
                "ea_max": _num(fp, "EAmax"),
                "ed_max": _num(fp, "EDmax"),
                "n": _num(fp, "nDnA", 1.0) or 1.0,
                "ci": ci if ci.shape == (3, 2) else np.full((3, 2), np.nan),
                "note": str(fp["KdNote"]) if np.size(fp.get("KdNote", "")) else "",
            }
        if i < len(regions) and isinstance(regions[i], dict):
            r = regions[i]
            rec["region"] = {
                "ea": np.column_stack([np.ravel(r.get("Dfree", [])), np.ravel(r.get("EA", []))]),
                "ed": np.column_stack([np.ravel(r.get("Afree", [])), np.ravel(r.get("ED", []))]),
            }
    out["files"] = list(files.values())
    return out
