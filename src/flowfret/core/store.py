"""Event storage: one compact array per channel, on disk when files are large.

Small files are held in memory as float32. For large files the needed columns
are streamed once into a cache file and memory-mapped from there, so reopening
is immediate and the operating system decides what stays in RAM. Gates never
copy events; they are kept as polygons plus a boolean mask.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .fcs import FCSError, FCSFile, map_channels, open_fcs
from .settings import REQUIRED, Settings, cache_dir

LOOK = 200_000  # events looked at in the start, middle and end of a file for the top of its range


FLUORESCENCE = (*REQUIRED, "RED")


@dataclass
class Events:
    """Columns by role. Arrays are read-only and may be memory-mapped."""

    columns: dict[str, np.ndarray]
    names: dict[str, str] = field(default_factory=dict)  # role -> channel name in the file
    info: dict[str, str] = field(default_factory=dict)
    pregated: bool = False  # True when the source holds gated events only
    uid: str = field(default_factory=lambda: uuid.uuid4().hex)  # content never changes

    def __post_init__(self):
        sizes = {len(c) for c in self.columns.values()}
        if len(sizes) > 1:
            raise ValueError("channels have different lengths")
        self.n = sizes.pop() if sizes else 0
        self._prints: dict[str, str] = {}

    @property
    def prints(self) -> dict[str, str]:
        """Fingerprint of the values of each role, to notice a file that was exchanged."""
        for role, col in self.columns.items():
            if role not in self._prints:
                self._prints[role] = fingerprint(col)
        return {r: self._prints[r] for r in self.columns}

    def __getitem__(self, role: str) -> np.ndarray:
        return self.columns[role]

    def __contains__(self, role: str) -> bool:
        return role in self.columns


def fingerprint(col: np.ndarray) -> str:
    h = hashlib.blake2b(digest_size=12)
    for a in range(0, len(col), 1 << 20):
        h.update(np.ascontiguousarray(col[a : a + (1 << 20)]).data)
    return h.hexdigest()


def exchanged(old: dict[str, str], new: Events) -> bool:
    """True if a role holds other values than it had. Nothing is known without old fingerprints."""
    return any(old[r] != p for r, p in new.prints.items() if r in old) if old else False


def load_fcs(
    path: str | Path, settings: Settings, progress: Callable[[float], None] | None = None,
    names: dict[str, str] | None = None,
) -> tuple[Events, list[str]]:  # fmt: skip
    """Read the mapped channels of an FCS file. Returns (events, warnings).

    ``names`` (role -> channel) holds instead of the settings where the file has all of them.
    """
    f = open_fcs(path)
    roles = channel_roles(f, settings, names)
    missing = [r for r in REQUIRED if r not in roles]
    if missing:
        have = ", ".join(c.name for c in f.channels)
        raise FCSError(
            f"{f.path.name}: no channel found for {', '.join(missing)}. The file has: {have}. "
            "Choose them under Tools > Channels, or their names under Settings > Channels."
        )
    warnings = list(f.warnings)
    used: dict[int, list[str]] = {}
    for role, idx in roles.items():
        used.setdefault(idx, []).append(role)
    for idx, same in used.items():
        if len(same) > 1:
            warnings.append(f"{f.channels[idx].name} is used for {' and '.join(same)}")

    columns = sorted(used)
    prints = None
    if f.path.stat().st_size > settings.storage.cache_above_mb * 1e6:
        data, prints = _cached(f, columns, settings, progress)
        if prints is None:
            mb = f"{data.nbytes / 1e6:,.0f} MB"
            warnings.append(f"the disk cache could not be written, so {mb} are kept in "
                            f"memory: {cache_dir()}")  # fmt: skip
    else:
        data = f.read(columns, progress=progress)
        data.flags.writeable = False
    pos = {c: k for k, c in enumerate(columns)}
    info = {
        "version": f.version,
        "cytometer": f.text.get("$CYT", ""),
        "date": f.text.get("$DATE", ""),
        "events": str(f.n_events),
    }
    for role, idx in roles.items():
        if f.channels[idx].voltage:
            info[f"voltage {role}"] = f.channels[idx].voltage
        if f.channels[idx].gain:
            info[f"gain {role}"] = f.channels[idx].gain
        if role in FLUORESCENCE:
            kind, top = detector_top(data[pos[idx]], f.channels[idx].range)
            info[f"{kind} {role}"] = f"{top:g}" if top != int(top) else str(int(top))
    events = Events(
        {r: data[pos[i]] for r, i in roles.items()},
        {r: f.channels[i].name for r, i in roles.items()},
        info,
    )
    if prints:
        events._prints = {r: prints[pos[i]] for r, i in roles.items()}
    return events, warnings


def channel_roles(f: FCSFile, settings: Settings, names: dict[str, str] | None = None) -> dict[str, int]:
    """Which channel of a file plays each role."""
    have, s = {c.name: c.index for c in f.channels}, settings.channels
    if names and all(names.get(r) for r in REQUIRED) and all(n in have for n in names.values()):
        red = s.explicit.get("RED")
        return {r: have[n] for r, n in names.items()} | ({"RED": have[red]} if red in have else {})
    return map_channels(f.channels, s.tokens, s.exact(f.text.get("$CYT", ""), have))


def detector_top(values: np.ndarray, given: float) -> tuple[str, float]:
    """Where a detector ends: ("range", value), or ("seen", highest value) if that cannot be told.

    ``given`` is what the file states ($PnR). Some programs write a number there that has nothing to do
    with the values, so it only counts if the values stay below it. Many events at the very same
    highest value are saturated ones, even if the file claims that the detector goes further.
    """
    n = len(values)
    starts = (0, (n - LOOK) // 2, n - LOOK) if n > 3 * LOOK else range(0, max(n, 1), LOOK)
    v = np.concatenate([values[a : a + LOOK] for a in starts]).astype(float)
    v = v[np.isfinite(v)]
    top = float(v.max()) if v.size else 0.0
    trusted = given >= 256 and (top <= 0 or np.mean(v > 1.01 * given) < 0.001)
    if top > 0:
        at = int((v == top).sum())
        piled = at >= 20 and at > int(((v >= 0.8 * top) & (v < top)).sum())
        if piled and not (trusted and top >= 0.9 * given):
            return "range", top
    return ("range", float(given)) if trusted else ("seen", max(top, 0.0))


def _cached_prints(target: Path, data: np.ndarray) -> list[str]:
    """Fingerprints kept beside a cache file, so that opening it does not read all of it again."""
    note = target.with_suffix(".json")
    with contextlib.suppress(OSError, ValueError):
        prints = json.loads(note.read_text(encoding="utf-8"))
        if isinstance(prints, list) and len(prints) == len(data):
            return prints
    prints = [fingerprint(row) for row in data]
    with contextlib.suppress(OSError):
        note.write_text(json.dumps(prints), encoding="utf-8")
    return prints


def _cached(f, columns: list[int], settings: Settings, progress) -> tuple[np.ndarray, list[str] | None]:
    st = f.path.stat()
    key = json.dumps([str(f.path.resolve()), st.st_size, st.st_mtime_ns, columns])
    folder = cache_dir()
    target = folder / f"{hashlib.sha256(key.encode()).hexdigest()[:32]}.npy"
    if target.exists():
        with contextlib.suppress(OSError, ValueError):
            data = np.load(target, mmap_mode="r")
            if data.shape == (len(columns), f.n_events):
                with contextlib.suppress(OSError):
                    os.utime(target)  # marks it as recently used for pruning
                return data, _cached_prints(target, data)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f"{uuid.uuid4().hex}.part"
        out = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=f.column_dtype, shape=(len(columns), f.n_events)
        )
    except OSError:  # cache not writable: fall back to memory
        return f.read(columns, progress=progress), None
    try:
        f.read(columns, out=out, progress=progress)
        out.flush()
    except BaseException:
        out._mmap.close()
        tmp.unlink(missing_ok=True)
        raise
    out._mmap.close()
    try:
        os.replace(tmp, target)
    except OSError:  # another window has it open with the same content
        tmp.unlink(missing_ok=True)
    prune_cache(settings.storage.cache_limit_gb, keep=target)
    data = np.load(target, mmap_mode="r")
    return data, _cached_prints(target, data)


def prune_cache(limit_gb: float, keep: Path | None = None) -> int:
    """Delete the least recently used cache files above the limit; returns bytes freed."""
    files = []
    for p in cache_dir().glob("*.npy"):
        with contextlib.suppress(OSError):
            st = p.stat()
            files.append((st.st_mtime, st.st_size, p))
    total, freed = sum(s for _, s, _ in files), 0
    for _, size, p in sorted(files):
        if total <= limit_gb * 1e9:
            break
        if p == keep:
            continue
        with contextlib.suppress(OSError):  # in use on Windows
            p.unlink()
            p.with_suffix(".json").unlink(missing_ok=True)
            total -= size
            freed += size
    return freed
