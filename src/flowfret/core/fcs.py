"""Streaming reader for FCS 2.0, 3.0, 3.1 and 3.2 list-mode files.

FCS stores events row by row. FlowFRET needs a handful of columns, so the
reader walks the file in fixed-size blocks and copies only those columns:
memory use depends on the columns kept, never on the size of the file.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

BLOCK_BYTES = 8 << 20


class FCSError(ValueError):
    """The file is not an FCS file this reader can decode."""


@dataclass(frozen=True)
class Channel:
    index: int
    name: str  # $PnN, the detector
    label: str  # $PnS, the stain
    bits: int
    range: float
    voltage: str
    gain: str = ""
    laser: str = ""  # $PnL, the excitation wavelength
    filter: str = ""  # $PnF


@dataclass
class FCSFile:
    path: Path
    version: str
    text: dict[str, str]
    channels: list[Channel]
    n_events: int
    data_start: int
    dtypes: list[np.dtype]
    warnings: list[str] = field(default_factory=list)

    @property
    def event_bytes(self) -> int:
        return sum(d.itemsize for d in self.dtypes)

    @property
    def column_dtype(self) -> np.dtype:
        """float32 unless a column would lose precision in it."""
        wide = any(
            d.kind == "f" and d.itemsize == 8 or d.kind == "u" and c.range > 2**24
            for d, c in zip(self.dtypes, self.channels, strict=True)
        )
        return np.dtype("f8" if wide else "f4")

    def read(
        self,
        columns: Sequence[int],
        out: np.ndarray | None = None,
        progress: Callable[[float], None] | None = None,
    ) -> np.ndarray:
        """Return ``columns`` as an array of shape (len(columns), n_events).

        ``out`` may be a memory-mapped array, which keeps files larger than RAM
        workable.
        """
        n, width = self.n_events, self.event_bytes
        if out is None:
            out = np.empty((len(columns), n), self.column_dtype)
        uniform = len(set(self.dtypes)) == 1
        offsets = np.concatenate([[0], np.cumsum([d.itemsize for d in self.dtypes])])
        masks = [self._int_mask(c) for c in columns]
        block = max(1, BLOCK_BYTES // width)
        buf = bytearray(block * width)
        with open(self.path, "rb", buffering=0) as fh:
            fh.seek(self.data_start)
            for a in range(0, n, block):
                b = min(n, a + block)
                view = memoryview(buf)[: (b - a) * width]
                got = 0
                while got < len(view):
                    k = fh.readinto(view[got:])
                    if not k:
                        raise FCSError(f"{self.path.name}: file ended while reading events")
                    got += k
                if uniform:
                    rows = np.frombuffer(view, self.dtypes[0]).reshape(b - a, -1)
                    cols = [rows[:, c] for c in columns]
                else:
                    rec = np.frombuffer(
                        view,
                        np.dtype(
                            {
                                "names": [f"c{c}" for c in columns],
                                "formats": [self.dtypes[c] for c in columns],
                                "offsets": [int(offsets[c]) for c in columns],
                                "itemsize": width,
                            }
                        ),
                    )
                    cols = [rec[f"c{c}"] for c in columns]
                for k, (col, m) in enumerate(zip(cols, masks, strict=True)):
                    out[k, a:b] = col if m is None else col & m
                if progress:
                    progress(b / n)
        return out

    def _int_mask(self, c: int):
        """Integer data may carry junk above $PnR; the standard says to mask it."""
        dt, rng = self.dtypes[c], int(self.channels[c].range)
        if dt.kind != "u" or rng <= 0 or rng >= 2 ** (8 * dt.itemsize):
            return None
        return dt.type(2 ** (rng - 1).bit_length() - 1)


def _parse_text(raw: str) -> dict[str, str]:
    """Split a TEXT segment into keywords. A doubled delimiter is a literal one."""
    delim, body = raw[0], raw[1:]

    def pairs(parts: list[str]) -> dict[str, str]:
        return {k.strip().upper(): v.strip() for k, v in zip(parts[::2], parts[1::2], strict=False)}

    if delim * 2 not in body:
        return pairs(body.split(delim))
    parts = [p.replace("\0\0", delim) for p in body.replace(delim * 2, "\0\0").split(delim)]
    text = pairs(parts)
    # Some instruments write empty values, which look like escaped delimiters.
    return text if "$PAR" in text and "$P1N" in text else pairs(body.split(delim))


def _int(text: dict[str, str], key: str, default: int | None = None) -> int:
    try:
        return int(float(text[key]))
    except (KeyError, ValueError):
        if default is None:
            raise FCSError(f"missing or unreadable keyword {key}") from None
        return default


def open_fcs(path: str | Path) -> FCSFile:
    """Parse the header and TEXT segment; events are read later by ``read``."""
    path = Path(path)
    size = path.stat().st_size
    with open(path, "rb") as fh:
        head = fh.read(58)
        version = head[:6].decode("latin-1")
        if not re.fullmatch(r"FCS[23]\.\d", version):
            raise FCSError(f"{path.name}: not an FCS 2.x or 3.x file")

        def offset(a: int) -> int:
            s = head[a : a + 8].strip()
            return int(s) if s.isdigit() else 0

        t0, t1, d0 = offset(10), offset(18), offset(26)
        if t1 <= t0 or t1 >= size:
            raise FCSError(f"{path.name}: damaged header")
        fh.seek(t0)
        blob = fh.read(t1 - t0 + 1)
    try:
        raw = blob.decode("utf-8")
    except UnicodeDecodeError:
        raw = blob.decode("latin-1")
    text = _parse_text(raw)

    warnings: list[str] = []
    # Offsets above 99,999,999 do not fit in the header and are written as 0.
    if d0 == 0:
        d0 = _int(text, "$BEGINDATA")
    if text.get("$MODE", "L").upper() != "L":
        raise FCSError(f"{path.name}: only list-mode data is supported")
    if _int(text, "$NEXTDATA", 0):
        warnings.append("file holds several data sets; only the first is read")

    kind = text.get("$DATATYPE", "").upper()
    order = text.get("$BYTEORD", "1,2,3,4").replace(" ", "")
    endian = "<" if order.startswith("1") else ">"
    channels, dtypes = [], []
    for i in range(1, _int(text, "$PAR") + 1):
        bits = _int(text, f"$P{i}B", 0) if text.get(f"$P{i}B") != "*" else 0
        try:
            rng = float(text.get(f"$P{i}R", 0))
        except ValueError:
            rng = 0.0
        name = text.get(f"$P{i}N", f"P{i}")
        more = (text.get(f"$P{i}{k}", "") for k in "VGLF")
        channels.append(Channel(i - 1, name, text.get(f"$P{i}S", ""), bits, rng, *more))
        k = text.get(f"$P{i}DATATYPE", kind).upper()  # per-channel type: FCS 3.2
        if k == "F":
            dtypes.append(np.dtype(endian + "f4"))
        elif k == "D":
            dtypes.append(np.dtype(endian + "f8"))
        elif k == "I" and bits in (8, 16, 32, 64):
            dtypes.append(np.dtype(f"{endian}u{bits // 8}"))
        else:
            raise FCSError(f"{path.name}: channel {name} has unsupported type {k!r}/{bits} bits")

    log = [
        c.name
        for c, d in zip(channels, dtypes, strict=True)
        if d.kind == "u" and text.get(f"$P{c.index + 1}E", "0,0").split(",")[0].strip(" 0.")
    ]
    if log:
        warnings.append(
            f"log-amplified channels ({', '.join(log)}) are read as stored, not converted to "
            "linear; FRET needs linear data"
        )
    width = sum(d.itemsize for d in dtypes)
    fits = max(0, size - d0) // width
    n = _int(text, "$TOT", fits)
    if n > fits:
        warnings.append(f"file is truncated: {n} events announced, {fits} present")
        n = fits
    return FCSFile(path, version, text, channels, n, d0, dtypes, warnings)


def clean_name(name: str) -> str:
    """'Pacific Blue-A' -> 'pacificbluea', the form the channel tokens match."""
    return re.sub(r"[-:,/#$&*><|~@! ]", "", name).lower()


def measure(name: str) -> str:
    """A, H or W for the area, height or width of the pulse; "" if the name does not say."""
    m = re.search(r"(?:^|[^a-z0-9])(area|height|width|a|h|w)[)\]]*$", name.strip(), re.I)
    return m[1][0].upper() if m else ""


def map_channels(
    channels: Sequence[Channel], tokens: dict[str, list[str]], explicit: dict[str, str]
) -> dict[str, int]:
    """Find which channel plays each role (CFP, FSCA, ...). Absent roles are left out.

    An exact name wins ("" = not used), then the first detector name holding a token, then the
    first stain label holding one. The area of a pulse is preferred to its height and width.
    What is still missing is worked out from the laser and filter, see ``guess``.
    """
    found: dict[str, int] = {}
    for role, toks in tokens.items():
        want = explicit.get(role)
        if want == "":
            continue
        hit = next((c.index for c in channels if want and c.name == want), None)
        low = [t.lower() for t in toks if t]
        for attr in ("name", "label"):
            if hit is None:
                hits = [c for c in channels if any(t in clean_name(getattr(c, attr)) for t in low)]
                hits.sort(key=lambda c: measure(c.name) in ("H", "W"))  # keeps the order otherwise
                hit = hits[0].index if hits else None
        if hit is not None:
            found[role] = hit
    for role in tokens:
        if role not in found and explicit.get(role) != "":
            hit = guess(channels, role, {i for r, i in found.items() if r in LIGHT})
            if hit is not None:
                found[role] = hit
    return found


# Laser and centre of the emission filter in nm that suit each role
LIGHT = {"CFP": (405, 450), "YFP": (488, 530), "FRET": (405, 525)}
SCATTER = {"FSC": ("fs", "forward"), "SSC": ("ss", "sidesc")}


def guess(channels: Sequence[Channel], role: str, taken: set[int]) -> int | None:
    """The channel that fits a role by its own description, whatever the cytometer calls it."""
    if role[:3] in SCATTER and role[3:] in ("A", "H", "W"):
        fits = (c for c in channels if clean_name(c.name).startswith(SCATTER[role[:3]]))
        return next((c.index for c in fits if measure(c.name) == role[3:]), None)
    if role not in LIGHT:
        return None
    free = [c for c in channels if c.index not in taken and measure(c.name) not in ("H", "W")]
    for c in free:  # channels named by hand after the protein or the role
        for text in (clean_name(c.name), clean_name(c.label)):
            if role.lower() in text and (role == "FRET" or "fret" not in text):
                return c.index
    laser, middle = LIGHT[role]
    near = []
    for c in free:
        light, filt = optics(c)
        if light and filt and abs(light - laser) <= 15 and abs(filt - middle) <= 20:
            near.append((abs(filt - middle), c.index))
    return min(near)[1] if near else None


def optics(c: Channel) -> tuple[int, int]:
    """Laser line and filter centre of a detector in nm, 0 where nothing tells."""
    numbers = [int(n) for n in re.findall(r"(?<!\d)\d{3}(?!\d)", c.name)]
    lasers = re.findall(r"(?<!\d)\d{3}(?!\d)", c.laser)
    letter = re.match(r"(V|B)[ _-]?(?=\d{3})", c.name.strip(), re.I)
    if lasers:
        laser = int(lasers[0])
    elif letter:
        laser = {"V": 405, "B": 488}[letter[1].upper()]
    else:
        laser = numbers[0] if len(numbers) > 1 else 0
    filters = re.findall(r"(?<!\d)\d{3}(?!\d)", c.filter) or [n for n in numbers if n != laser]
    return laser, int(filters[0]) if filters else 0
