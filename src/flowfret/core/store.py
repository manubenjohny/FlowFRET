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

from .fcs import FCSError, map_channels, open_fcs
from .settings import Settings, cache_dir

REQUIRED = ("CFP", "YFP", "FRET")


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

    def __getitem__(self, role: str) -> np.ndarray:
        return self.columns[role]

    def __contains__(self, role: str) -> bool:
        return role in self.columns


def load_fcs(
    path: str | Path, settings: Settings, progress: Callable[[float], None] | None = None
) -> tuple[Events, list[str]]:
    """Read the mapped channels of an FCS file. Returns (events, warnings)."""
    f = open_fcs(path)
    roles = map_channels(f.channels, settings.channels.tokens, settings.channels.explicit)
    missing = [r for r in REQUIRED if r not in roles]
    if missing:
        have = ", ".join(c.name for c in f.channels)
        raise FCSError(
            f"{f.path.name}: no channel found for {', '.join(missing)}. The file has: {have}. "
            "Set the channel names under Settings > Channels."
        )
    warnings = list(f.warnings)
    used: dict[int, list[str]] = {}
    for role, idx in roles.items():
        used.setdefault(idx, []).append(role)
    for idx, same in used.items():
        if len(same) > 1:
            warnings.append(f"{f.channels[idx].name} is used for {' and '.join(same)}")

    columns = sorted(used)
    if f.path.stat().st_size > settings.storage.cache_above_mb * 1e6:
        data = _cached(f, columns, settings, progress)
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
    return (
        Events(
            {r: data[pos[i]] for r, i in roles.items()},
            {r: f.channels[i].name for r, i in roles.items()},
            info,
        ),
        warnings,
    )


def _cached(f, columns: list[int], settings: Settings, progress) -> np.ndarray:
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
                return data
    try:
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f"{uuid.uuid4().hex}.part"
        out = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=f.column_dtype, shape=(len(columns), f.n_events)
        )
    except OSError:  # cache not writable: fall back to memory
        return f.read(columns, progress=progress)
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
    return np.load(target, mmap_mode="r")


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
            total -= size
            freed += size
    return freed
