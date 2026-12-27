"""What a figure sent to Panelwise says about itself, so that sending it again updates its panel there.

The link is one line of JSON in a ``<metadata id="panelwise-link">`` element at the start of the SVG.
Other programs skip it. ``key`` is the same whenever the same plot of the same file is sent. ``alt``
finds the panel when the files were loaded anew and have new ids. A link of the kind "values" carries
a table: Panelwise draws a bar graph of its own from it, and keeps the look of that graph when new
values arrive. A table marked ``part`` holds some of the values only; it fills a graph with the same
groups and never the graph of all values.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape

from .. import __version__

MARK = "panelwise-link"
PLOT, VALUES = "plot", "values"


@dataclass
class Link:
    key: str
    name: str
    kind: str = PLOT
    alt: str = ""
    table: dict | None = None

    def text(self) -> str:
        out = {"panelwise": 1, "app": "FlowFRET", "version": __version__, "kind": self.kind,
               "key": self.key, "name": self.name}  # fmt: skip
        if self.alt:
            out["alt"] = self.alt
        if self.table is not None:
            out["table"] = self.table
        return json.dumps(out, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def mark(path: str | Path, link: Link) -> None:
    """Write the link into an SVG file, right after the opening tag."""
    path = Path(path)
    svg = path.read_text(encoding="utf-8")
    start = re.search(r"<svg\b[^>]*>", svg)
    if start:
        tag = f'\n <metadata id="{MARK}">{escape(link.text())}</metadata>'
        path.write_text(svg[: start.end()] + tag + svg[start.end() :], encoding="utf-8")


def read(svg: str) -> dict | None:
    """The link of an SVG text, or None."""
    found = re.search(rf'<metadata id="{MARK}">(.*?)</metadata>', svg, re.S)
    if not found:
        return None
    text = found.group(1).replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&")
    return json.loads(text)
