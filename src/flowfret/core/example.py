"""Simulated experiments with a known answer: for the tutorial and the tests.

Cells are generated from binding theory and turned into detector signals by
inverting the FRET equations, so an analysis must return the numbers put in.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

NAMES = ["FSC-A", "FSC-H", "SSC-A", "SSC-H", "FITC-A", "BV421-A", "BV510-A", "Time"]
RED = "PE-Texas Red-A"


@dataclass
class Truth:
    ra1: float = 0.08
    rd1: float = 2.8
    rd2: float = 0.01
    g: float = 0.02
    f: float = 2.2
    kd: float = 8000.0
    emax: float = 0.4
    bg: tuple = (65.0, 5.0, 100.0, 40.0)  # CFP, YFP, FRET, red
    red_leak: tuple = (0.01, 0.03, 0.05)  # of red into CFP, YFP and FRET
    into_red: tuple = (0.002, 0.02)  # of CFP and YFP into red


def write_fcs(
    path: Path, names, data: np.ndarray, version="FCS3.0", datatype="F", endian=">",
    bits=None, extra: dict | None = None, data_start=0, delimiter="/", big_offsets=False,
) -> Path:  # fmt: skip
    """``data`` is events x channels."""
    n, p = data.shape
    bits = bits or {"F": 32, "D": 64, "I": 16}[datatype]
    kind = {"F": "f4", "D": "f8"}.get(datatype, f"u{bits // 8}")
    body = data.astype(endian + kind).tobytes()
    kw = {
        "$PAR": p, "$TOT": n, "$MODE": "L", "$DATATYPE": datatype, "$NEXTDATA": 0,
        "$BYTEORD": "4,3,2,1" if endian == ">" else "1,2,3,4", "$CYT": "Synthetic",
    }  # fmt: skip
    for i, name in enumerate(names, 1):
        kw |= {f"$P{i}N": name, f"$P{i}B": bits, f"$P{i}R": 262144, f"$P{i}E": "0,0"}
    kw |= extra or {}
    esc = lambda v: str(v).replace(delimiter, delimiter * 2)  # noqa: E731

    def build(start):
        d = {**kw, "$BEGINDATA": f"{start:012d}", "$ENDDATA": f"{start + len(body) - 1:012d}"}
        return (delimiter + delimiter.join(f"{k}{delimiter}{esc(v)}" for k, v in d.items())
                + delimiter).encode()  # fmt: skip

    start = max(data_start, 58 + len(build(0)))
    text = build(start)
    ends = (0, 0) if big_offsets else (start, start + len(body) - 1)
    head = f"{version}    " + "".join(f"{v:8d}" for v in (58, 57 + len(text), *ends, 0, 0))
    with open(path, "wb") as fh:
        fh.write(head.encode() + text)
        fh.write(b" " * (start - fh.tell()) + body)
    return path


def signals(rng, t: Truth, nd, na, e_d, noise=8.0, spread=0.0, red=None) -> np.ndarray:
    """CFP, YFP, FRET (and red) channel values for given donor, acceptor and E_D."""
    cfp_direct = nd * (1 - e_d)
    yfp_fret = e_d * nd * t.f
    yfp_direct = na * t.g * t.f
    c = cfp_direct / t.rd1
    y = yfp_direct / t.ra1 + t.rd2 * c
    fr = yfp_fret + t.ra1 * y - (t.ra1 * t.rd2 - t.rd1) * c
    out = np.column_stack([c, y, fr])
    if red is not None:
        r = red + t.into_red[0] * c + t.into_red[1] * y
        out = np.column_stack([out + red[:, None] * np.array(t.red_leak), r])
    out *= rng.normal(1, 0.01, (len(c), 1))
    out *= rng.normal(1, spread, out.shape)
    return out + np.array(t.bg[: out.shape[1]]) + rng.normal(0, noise, out.shape)


def scatter(rng, n, cells: np.ndarray) -> np.ndarray:
    """FSC-A, FSC-H, SSC-A, SSC-H; events that are not cells become debris."""
    h = np.where(cells, rng.normal(55000, 9000, n), rng.gamma(2, 3500, n))
    s = np.where(cells, rng.normal(38000, 6000, n), rng.gamma(2, 2500, n))
    fa, sa = h * rng.normal(1.35, 0.05, n), s * rng.normal(1.3, 0.05, n)
    double = cells & (rng.random(n) < 0.05)
    fa, sa = np.where(double, fa * 1.8, fa), np.where(double, sa * 1.8, sa)
    return np.column_stack([fa, h, sa, s])


def sample(
    rng, t: Truth, kind: str, n: int = 12000, kd=None, e=0.0, spread=0.0, red=False, inhibited_by=0.0
) -> np.ndarray:
    """All channels of one file. ``red`` adds a red channel; with ``inhibited_by`` (a red
    level) the Kd of a construct rises in proportion to the red protein."""
    cells = rng.random(n) < 0.6
    nd, na = np.exp(rng.normal(9.2, 1.1, (2, n)))
    level = None
    if red:
        level = np.zeros(n)
        if kind in ("construct", "red"):
            level = np.where(rng.random(n) < 0.8, np.exp(rng.normal(8.7, 1.1, n)), 0.0)
    if kind in ("blank", "red"):
        nd = na = np.zeros(n)
    elif kind == "donor":
        na = np.zeros(n)
    elif kind == "acceptor":
        nd = np.zeros(n)
    elif kind == "dimer":
        na = nd * rng.normal(1, 0.02, n)
    e_d = np.full(n, e, float)
    if kind == "construct":
        k = kd or t.kd
        if inhibited_by:
            k = k * (1 + level / inhibited_by)
        s = nd + na + k
        e_d = t.emax * (s - np.sqrt(s * s - 4 * nd * na)) / 2 / nd
    dim = np.where(cells, 1.0, 0.0)  # debris carries no fluorophore
    x = signals(rng, t, nd * dim, na * dim, e_d, spread=spread, red=None if level is None else level * dim)
    return np.column_stack([scatter(rng, n, cells), x[:, 1], x[:, 0], x[:, 2], np.arange(n), *x[:, 3:].T])


def experiment(
    folder: Path,
    t: Truth | None = None,
    constructs: dict | None = None,
    n=12000,
    spread=0.0,
    red=False,
    inhibited_by=0.0,
    seed=7,
):
    """A complete experiment as FCS files. ``constructs`` maps names to Kd."""
    t = t or Truth()
    rng = np.random.default_rng(seed)
    folder.mkdir(parents=True, exist_ok=True)
    constructs = constructs or {"Ven-A+Cer-B-1": 8000.0, "Ven-A+Cer-B-2": 8000.0, "Ven-A+Cer-Mut-1": 40000.0}
    plan = [("Calib_unstained", "blank", {}), ("Calib_Cer", "donor", {}),
            ("Calib_Ven", "acceptor", {}), ("Calib_SPFRET", "spurious", {})]  # fmt: skip
    plan += [(f"Dimers_{k}", "dimer", {"e": e}) for k, e in (("short", 0.5), ("mid", 0.3), ("long", 0.1))]
    plan += [(name, "construct", {"kd": kd, "inhibited_by": inhibited_by}) for name, kd in constructs.items()]
    plan += [("Calib_Red", "red", {})] if red else []
    names = [*NAMES, RED] if red else NAMES
    for name, kind, kw in plan:
        write_fcs(folder / f"{name}.fcs", names, sample(rng, t, kind, n, spread=spread, red=red, **kw))
    return t


FOLDERS = ("20260302_example", "20260309_example")


def tutorial_data(folder: Path) -> Path:
    """Two folders, recorded with different detector settings, for the tutorial."""
    kds = {"Strong": 3000.0, "Medium": 12000.0, "Weak": 40000.0}
    part = folder.with_name(f"{folder.name}.part")
    truths = (Truth(), Truth(ra1=0.11, rd1=1.9, g=0.031, f=1.7))
    for k, (name, t) in enumerate(zip(FOLDERS, truths, strict=True), 1):
        names = {f"Ven-{who}+Cer-Partner-{r}": kd for who, kd in kds.items() for r in (1, 2)}
        experiment(part / name, t, names, n=10000, spread=0.02, seed=k)
    return part.replace(folder)
