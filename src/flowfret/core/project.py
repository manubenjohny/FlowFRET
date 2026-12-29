"""Project files (.ffproj): one HDF5 file with the whole analysis.

Layout (documented in docs/file-format.md):

    /state            JSON text: settings and the data sets, each with its calibration,
                      limits, files, gates and fits
    /results/<column> the summary table, readable from MATLAB, R or HDFView
    /events/<uid>     optional copy of the event data, one dataset per channel

The file is written to a temporary name and swapped in, so a crash or a full
disk cannot damage an existing project, and it is never kept open.
"""

from __future__ import annotations

import contextlib
import copy
import json
import os
import uuid
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import numpy as np

from .. import __version__
from . import gating, legacy, samples
from .experiment import STEPS, DataFile, Experiment, Progress, no_progress, parallel
from .fitting import FitResult
from .fret import Calibration, FitRegion, MaskLimits
from .naming import CATEGORIES, CONSTRUCTS
from .settings import FitSettings, Settings, cache_dir, merge_into
from .store import Events, exchanged
from .study import Study

FORMAT, VERSION = "FlowFRET project", 2
RANGES = ("ka_ci", "kd_total", "ka_total")  # pairs of a fit result
CHUNK = 1 << 18
WORKERS = min(8, os.cpu_count() or 1)


class ProjectError(ValueError):
    """Not a project file, or one that cannot be read here."""


def _poly(p):
    return None if p is None else np.asarray(p).tolist()


def _file_state(f: DataFile, folder: Path) -> dict:
    fit = asdict(f.fit)
    plain = lambda a: [float(v) if np.isfinite(v) else None for v in a]  # noqa: E731
    fit["ci"] = [plain(row) for row in f.fit.ci]
    for k in RANGES:
        fit[k] = plain(fit[k])
    for k in ("kd", "ea_max", "ed_max", "plateau_effect"):
        fit[k] = fit[k] if np.isfinite(fit[k]) else None
    try:
        rel = Path(os.path.relpath(f.path, folder)).as_posix()
    except ValueError:  # another drive on Windows
        rel = ""
    return {
        "uid": f.uid,
        "path": str(f.path),
        "relative": rel,
        "category": f.category,
        "n_events": f.n_events,
        "channels": dict(f.events.names) if f.events else f.channels,
        "fingerprints": f.events.prints if f.events else f.prints,
        "gates": [_poly(g) for g in f.gates],
        "region": {"ea": _poly(f.region.ea), "ed": _poly(f.region.ed)},
        "fit": fit,
        "fit_signature": f.fit_signature,
        "red_range": f.red_range,
        "tag": f.tag,
        "labels": f.labels,
    }


def _set_state(exp: Experiment, folder: Path) -> dict:
    return {
        "name": exp.name,
        "calibration": asdict(exp.cal),
        "limits": exp.limits.to_dict(),
        "limits_manual": exp.limits_manual,
        "rd1_refined": exp.rd1_refined,
        "status": exp.status,
        "red": {"keep": exp.red_keep, "cut": exp.red_cut, "on": exp.red_on},
        "files": [_file_state(f, folder) for f in exp.all_files()],
    }


@dataclass
class Draft:
    """All a project file needs, detached from the analysis, which may go on changing."""

    path: Path
    state: str
    header: list[str]
    rows: list[list]
    keep: list[DataFile]  # files whose events are stored
    recovery_of: Path | None = None


def draft(study: Study | Experiment, path: str | Path, embed=False, recovery_of: Path | None = None) -> Draft:
    from .export import summary

    path = Path(path).with_suffix(".ffproj").absolute()
    state = {
        "app_version": __version__,
        "settings": study.settings.to_dict(),
        "log": getattr(study, "log", []),
        "recovery_of": str(recovery_of or ""),
        "sets": [_set_state(e, path.parent) for e in study.sets],
        "order": {
            "by": list(getattr(study, "by", ())),
            "hand": getattr(study, "hand", []),
            "group": getattr(study, "group", ""),
        },
    }
    whole = {id(f.events) for f in study.all_files() if not f.red_range}  # red levels share the events
    keep = [copy.copy(f) for f in study.all_files() if f.events and (embed or not f.path.exists())
            and not (f.red_range and id(f.events) in whole)]  # fmt: skip
    header, rows = summary(study, study.constructs)
    return Draft(path, json.dumps(state, allow_nan=False), header, rows, keep, recovery_of)


def save(
    exp: Study | Experiment, path: str | Path, embed: bool = False, progress: Progress = no_progress,
    recovery_of: Path | None = None,
) -> Path:  # fmt: skip
    """Write the project. ``embed`` stores the events too, so it can be moved alone.

    Events that exist nowhere else (their source file is gone) are always kept. A recovery
    copy refers to the project it belongs to, ``recovery_of``, for the events stored there.
    """
    return write(draft(exp, path, embed, recovery_of), progress)


def write(d: Draft, progress: Progress = no_progress) -> Path:
    path, keep = d.path, d.keep
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    if d.recovery_of:
        stored = _embedded(d.recovery_of)
        keep = [f for f in keep if f.uid not in stored]
    try:
        with h5py.File(tmp, "w") as h, _previous(path) as old:
            h.attrs["format"], h.attrs["version"] = FORMAT, VERSION
            h["state"] = d.state
            text = h5py.string_dtype()
            for k, name in enumerate(d.header):
                col = [r[k] for r in d.rows]
                is_text = any(isinstance(v, str) for v in col)
                h.create_dataset(
                    f"results/{name.replace('/', '_')}", data=col, dtype=text if is_text else "f8"
                )
            with ThreadPoolExecutor(WORKERS) as pool:
                for k, f in enumerate(keep):
                    progress(k / len(keep), f"Storing events of {f.name}")
                    _write_events(h.require_group("events"), f, old, pool)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    progress(1.0, "Saved")
    return path


def _embedded(path: Path) -> set[str]:
    """Which files a project holds the events of."""
    try:
        with h5py.File(path, "r") as h:
            return set(h["events"]) if "events" in h else set()
    except OSError:
        return set()


@contextlib.contextmanager
def _previous(path: Path):
    """The project being replaced, so unchanged events are copied, not recompressed."""
    h = None
    if path.exists():
        with contextlib.suppress(OSError):
            h = h5py.File(path, "r")
    try:
        yield h
    finally:
        if h:
            h.close()


def _write_events(group, f: DataFile, old, pool: ThreadPoolExecutor) -> None:
    e = f.events
    if old is not None and f"events/{f.uid}" in old:
        prev = old["events"][f.uid]
        if prev.attrs.get("content") == e.uid:
            old.copy(prev, group, name=f.uid)
            return
    g = group.create_group(f.uid)
    g.attrs["file"], g.attrs["content"], g.attrs["pregated"] = f.path.name, e.uid, e.pregated
    g.attrs["names"], g.attrs["info"] = json.dumps(e.names), json.dumps(e.info)
    size = min(CHUNK, max(e.n, 1))
    data = {
        role: g.create_dataset(
            role, (e.n,), col.dtype, chunks=(size,),
            compression="gzip", compression_opts=1, shuffle=True,
        )
        for role, col in e.columns.items()
    }  # fmt: skip
    # HDF5 compresses on one thread; doing it here on several is much faster.
    todo = [(role, a) for role in data for a in range(0, e.n, size)]
    for k in range(0, len(todo), 2 * WORKERS):  # in rounds, to bound memory
        part = todo[k : k + 2 * WORKERS]
        packed = pool.map(lambda t: _pack(e[t[0]][t[1] : t[1] + size], size), part)
        for (role, a), raw in zip(part, packed, strict=True):
            data[role].id.write_direct_chunk((a,), raw)


def _pack(part: np.ndarray, size: int) -> bytes:
    """One chunk as the HDF5 shuffle and gzip filters would store it."""
    full = np.zeros(size, part.dtype)
    full[: part.size] = part
    return zlib.compress(full.view(np.uint8).reshape(size, -1).T.tobytes(), 1)


def _read_events(path: Path, uid: str, settings: Settings) -> Events:
    """Embedded events, unpacked to the disk cache when they are large."""
    with h5py.File(path, "r") as h:
        g = h["events"][uid]
        roles = list(g)
        n = g[roles[0]].shape[0]
        dtype = np.result_type(*(g[r].dtype for r in roles))
        content = str(g.attrs["content"])
        big = n * len(roles) * dtype.itemsize > settings.storage.cache_above_mb * 1e6
        target, in_memory = cache_dir() / f"project-{content}.npy", False
        data = None
        if big and target.exists():
            with contextlib.suppress(OSError, ValueError):
                data = np.load(target, mmap_mode="r")
                data = data if data.shape == (len(roles), n) else None
        if data is None:
            tmp, out = target.with_name(f"{uuid.uuid4().hex[:12]}.part"), None  # short: Windows limits paths
            if big:
                with contextlib.suppress(OSError):
                    target.parent.mkdir(parents=True, exist_ok=True)
                    out = np.lib.format.open_memmap(tmp, "w+", dtype, (len(roles), n))
            on_disk = out is not None
            data = out if on_disk else np.empty((len(roles), n), dtype)
            for k, r in enumerate(roles):
                for a in range(0, n, CHUNK * 4):
                    data[k, a : a + CHUNK * 4] = g[r][a : a + CHUNK * 4]
            if on_disk:
                data.flush()
                data._mmap.close()
                del data, out
                with contextlib.suppress(OSError):
                    os.replace(tmp, target)
                data = np.load(target, mmap_mode="r")
            else:
                data.flags.writeable = False
                in_memory = big
        e = Events(
            {r: data[k] for k, r in enumerate(roles)},
            json.loads(g.attrs["names"]),
            json.loads(g.attrs["info"]),
            bool(g.attrs["pregated"]),
            content,
        )
        if in_memory:
            e.info["memory"] = str(data.nbytes)  # belongs on disk
        return e


def _embedded_events(path: Path, rec: dict, settings: Settings) -> Events:
    """Events stored in a project cannot change by themselves, so their fingerprints are not made again."""
    e = _read_events(path, rec["uid"], settings)
    e._prints = {r: p for r, p in (rec.get("fingerprints") or {}).items() if r in e}
    _ = e.prints  # those of an older project are made now, on a worker thread
    return e


def _channels(rec: dict, block: dict) -> dict[str, str] | None:
    """Channels a file was analysed with. Version 1.9 and older noted them with the fits only."""
    if names := rec.get("channels"):
        return names
    for r in (rec, *block["files"]):
        if names := (r.get("fit") or {}).get("record", {}).get("channels"):
            return names
    return None


def _fit(d: dict) -> FitResult:
    d = dict(d)
    d["ci"] = np.array([[np.nan if v is None else v for v in row] for row in d.get("ci") or []], float)
    if d["ci"].shape != (3, 2):
        d["ci"] = np.full((3, 2), np.nan)
    for k in RANGES:
        d[k] = np.array([np.nan if v is None else v for v in d.get(k) or (None, None)], float)
    known = {k: v for k, v in d.items() if k in FitResult.__dataclass_fields__}
    return FitResult(**{k: (np.nan if v is None else v) for k, v in known.items()})


def locate(rec: dict, folder: Path) -> Path | None:
    """The source file: saved path, path relative to the project, or same folder."""
    tries = [Path(rec["path"])]
    if rec.get("relative"):
        tries.append(folder / rec["relative"])
    # The path may come from another operating system
    name = rec["path"].replace("\\", "/").rsplit("/", 1)[-1]
    tries.append(folder / name)
    for p in tries:
        with contextlib.suppress(OSError):
            if p.is_file():
                return Path(os.path.abspath(p))
    return None


def load(path: str | Path, user: Settings | None = None, say=None, progress: Progress = no_progress) -> Study:
    """Open a project. Analysis settings come from the project, storage and
    display preferences from the user."""
    path = Path(path).absolute()
    try:
        with h5py.File(path, "r") as h:
            if h.attrs.get("format") != FORMAT:
                raise ProjectError(f"{path.name} is not a FlowFRET project")
            if h.attrs["version"] > VERSION:
                raise ProjectError(f"{path.name} was made by a newer version of FlowFRET")
            state = json.loads(h["state"].asstr()[()])
            embedded = set(h["events"]) if "events" in h else set()
    except OSError as e:
        raise ProjectError(f"{path.name} cannot be opened: {e}") from e
    settings = Settings.from_dict(state["settings"])
    if "auto_max" not in state["settings"].get("mask", {}):
        settings.mask.auto_max = False  # projects of earlier versions keep the limits they were made with
    settings.fit = FitSettings.from_saved(state["settings"].get("fit") or {})  # and their weights
    if user:
        settings.plot, settings.storage = user.plot, user.storage
    study = Study(settings, say)
    origin = Path(state["recovery_of"]) if state.get("recovery_of") else None
    in_origin = _embedded(origin) if origin else set()
    blocks = state.get("sets", [state])  # version 1 had one data set
    todo = [(k, rec) for k, d in enumerate(blocks) for rec in d["files"] if rec["category"] in CATEGORIES]

    # Red levels use the events of the file they were taken from
    whole = {(k, rec["path"]): i for i, (k, rec) in enumerate(todo) if not rec.get("red_range")}

    def read(item) -> Events | None:
        rec = item[1]
        if rec.get("red_range") and (item[0], rec["path"]) in whole:
            return None
        if rec["uid"] in embedded:
            return _embedded_events(path, rec, settings)
        if rec["uid"] in in_origin:
            return _embedded_events(origin, rec, settings)
        src = locate(rec, path.parent)
        return study.active.read(src, _channels(rec, blocks[item[0]])) if src else None

    events: dict[int, Events | None] = {}
    for i, res in parallel(read, todo, progress, "Loading"):
        if isinstance(res, Exception):
            study.say(f"Warning: {todo[i][1]['path']}: {res}")
            res = None
        events[i] = res
    if size := sum(int(e.info.pop("memory", 0)) for e in events.values() if e):
        study.say(f"Warning: the disk cache could not be written, so {size / 1e6:,.0f} MB of events are "
                  f"kept in memory: {cache_dir()}")  # fmt: skip
    for i, (k, rec) in enumerate(todo):
        if rec.get("red_range"):
            events[i] = events[whole[k, rec["path"]]] if (k, rec["path"]) in whole else events[i]
    study.log = [*state.get("log", []), *study.log]
    study.sets = []
    for d in blocks:
        study.new_set(d.get("name", ""))
    study.active = study.sets[0]
    changed: list[tuple[Experiment, DataFile]] = []
    for i, (k, rec) in enumerate(todo):
        e, exp = events[i], study.sets[k]
        if e is None:
            exp.say(f"Warning: source file not found: {rec['path']}. Its results are kept.")
        elif e.n != rec["n_events"]:
            exp.say(
                f"Warning: {rec['path']} has {e.n:,} events, not the {rec['n_events']:,} it had "
                "when the project was saved."
            )
        f = DataFile(
            locate(rec, path.parent) or Path(rec["path"]), rec["category"], e,
            [gating.as_polygon(g) for g in rec["gates"]], _fit(rec["fit"]),
            FitRegion(*(gating.as_polygon(rec["region"][k]) for k in ("ea", "ed"))),
            rec["fit_signature"], rec["uid"],
            red_range=tuple(rec["red_range"]) if rec.get("red_range") else None, tag=rec.get("tag", ""),
            labels=dict(rec.get("labels", {})), channels=dict(rec.get("channels") or {}),
            prints=dict(rec.get("fingerprints") or {}),
        )  # fmt: skip
        if e and (e.n != rec["n_events"] or exchanged(f.prints, e)):
            changed.append((exp, f))
        exp.files[f.category].append(f)
    for _, res in parallel(study.sets[0].apply_gates, study.all_files(), no_progress, "Gating"):
        if isinstance(res, Exception):
            raise res
    for exp, d in zip(study.sets, blocks, strict=True):
        exp.cal = merge_into(Calibration(), d["calibration"])
        exp.limits = merge_into(MaskLimits(), d["limits"])
        exp.limits_manual, exp.rd1_refined = d["limits_manual"], d["rd1_refined"]
        exp.status = {s: d["status"].get(s, "") for s in STEPS}
        if red := d.get("red"):
            exp.red_keep, exp.red_cut, exp.red_on = red["keep"], red["cut"], red["on"]
        samples.fill_in(exp.constructs)  # projects of earlier versions have no labels
    for exp, f in changed:
        exp.file_exchanged(f)
    order = state.get("order") or {}
    study.by, study.hand = tuple(order.get("by") or study.by), list(order.get("hand", []))
    study.set_group(order.get("group") or "")
    study.group_known = "group" in order
    progress(1.0, "Opened")
    return study


def import_analysis(exp: Experiment, path: str | Path, progress: Progress = no_progress) -> int:
    """Load an analysis saved by the MATLAB program into ``exp``; returns files loaded."""
    data = legacy.load_analysis(path)
    folder = Path(path).absolute().parent
    items = {}
    for rec in data["files"]:
        src = locate(rec, folder)
        if src is None:
            exp.say(f"Warning: source file not found: {rec['path']}")
        else:
            items[str(src), rec["category"]] = rec
    exp.add(items, progress)
    exp.cal = data["cal"]
    exp.limits = data["limits"] or exp.limits
    exp.limits_manual = data["limits"] is not None
    n = 0
    for f in exp.all_files():
        rec = items.get((str(f.path), f.category))
        if rec is None:
            continue
        n += 1
        if any(g is not None for g in rec["gates"]):
            exp.set_gates(f, rec["gates"])
        if "fit" in rec:
            f.fit = FitResult(**rec["fit"])
        if "region" in rec:
            f.region = FitRegion(*(gating.as_polygon(rec["region"][k]) for k in ("ea", "ed")))
    c = exp.cal
    have = (c.bg_cfp or c.bg_yfp, c.red_leaks(), c.ra1, c.rd1, c.g and c.f, c.ea_slope or c.ed_slope)
    exp.status = {s: "done" if v else "" for s, v in zip(STEPS, have, strict=True)}
    for f in exp.files[CONSTRUCTS]:
        if f.fit.kd:
            f.fit_signature = exp.signature(f)
    return n


# --- small text files -------------------------------------------------------
def save_calibration(exp: Experiment, path: str | Path) -> None:
    text = json.dumps({"flowfret": "calibration", **asdict(exp.cal)}, indent=2)
    Path(path).write_text(text, encoding="utf-8")


def load_calibration(exp: Experiment, path: str | Path) -> None:
    """Calibration from a .json file or a MATLAB .par file."""
    if Path(path).suffix.lower() == ".json":
        exp.cal = merge_into(Calibration(), _json(path, "calibration"))
    else:
        exp.cal = legacy.load_calibration(path)
    exp.rd1_refined = False
    exp.status = dict.fromkeys(STEPS, "done")
    if not exp.limits_manual:
        exp.reset_limits()


def save_gates(exp: Experiment, gates, path: str | Path) -> None:
    body = {"flowfret": "gates", "panels": exp.settings.gating.panels, "gates": list(map(_poly, gates))}
    Path(path).write_text(json.dumps(body, indent=2), encoding="utf-8")


def load_gates(path: str | Path) -> list:
    """Gates from a .json file or a MATLAB .gate file."""
    if Path(path).suffix.lower() == ".json":
        return [gating.as_polygon(g) for g in _json(path, "gates")["gates"]]
    return legacy.load_gates(path)


def _json(path, kind: str) -> dict:
    try:
        d = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise ProjectError(f"{Path(path).name} cannot be read: {e}") from e
    if not isinstance(d, dict) or d.get("flowfret") != kind:
        raise ProjectError(f"{Path(path).name} holds no FlowFRET {kind}")
    return d
