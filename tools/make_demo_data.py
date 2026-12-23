"""Write a small synthetic experiment to try the program with.

Usage: python tools/make_demo_data.py FOLDER

True values: Kd 8000 for the two Ven-A+Cer-B files and 40000 for the mutant,
Emax 0.4, G 0.02, F 2.2, RA1 0.08, RD1 2.8. Each signal carries 3% noise, which
makes the fitted Kd about 5% to 12% too low.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

import synth

if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    synth.experiment(Path(sys.argv[1]), n=40_000, spread=0.03)
    print(f"Wrote {len(list(Path(sys.argv[1]).glob('*.fcs')))} files to {sys.argv[1]}")
