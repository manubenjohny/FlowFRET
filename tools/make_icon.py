"""Draw the program icon (needs Pillow, which comes with Matplotlib)."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
S = 1024

image = Image.new("RGBA", (S, S), (0, 0, 0, 0))
draw = ImageDraw.Draw(image)
draw.rounded_rectangle((40, 40, S - 40, S - 40), 200, fill="#10243e")
rng = np.random.default_rng(4)
x = rng.random(170)
y = x / (x + 0.18) + rng.normal(0, 0.075, 170)
for a, b in zip(160 + 720 * x, 850 - 720 * y, strict=True):
    if 110 < b < 900:
        draw.ellipse((a - 15, b - 15, a + 15, b + 15), fill="#3aa0d8")
t = np.linspace(0, 1, 2000)
for a, b in zip(160 + 720 * t, 850 - 720 * t / (t + 0.18), strict=True):
    draw.ellipse((a - 23, b - 23, a + 23, b + 23), fill="#ffd23f")
image.save(ROOT / "packaging/icon.ico", sizes=[(n, n) for n in (16, 24, 32, 48, 64, 128, 256)])
image.save(ROOT / "packaging/icon.icns")
image.resize((256, 256), Image.Resampling.LANCZOS).save(ROOT / "src/flowfret/gui/icon.png")
