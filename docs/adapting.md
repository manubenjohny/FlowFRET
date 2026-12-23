# Adapting FlowFRET

## Settings and profiles

**Tools > Settings** holds everything that depends on the lab or the cytometer.
*Export* and *Import* in that window write and read a profile (`.json`), so a lab can share
one. The command line takes it with `--settings`.

| Section | For |
|---|---|
| Channels | Which detector is donor, acceptor and FRET, by name or by part of a name |
| File names | Words that identify the controls |
| Gates | Axes of the gates, method, size |
| Calibration | Rules described in [Methods](methods.md), channel and ratio limits |
| Fit | Binding model and fit options |
| Display and storage | Colours, when to use the disk cache and how large it may grow |

**Other fluorophores.** Assign the donor-excitation/donor-emission detector to CFP, the
acceptor-excitation/acceptor-emission detector to YFP and the
donor-excitation/acceptor-emission detector to FRET. The method is the same for any pair.

**Additional gates.** Add a channel role such as `LIVE` with the name of its detector, then
use it as an axis under *Gates > Gate plots*, for example `FSCH, SSCH; FSCA, FSCH; FSCA, LIVE`.

Projects keep the settings they were made with.

## Binding models

A model is a Python file in the `plugins` folder next to the settings
(**Tools > Open settings folder**):

```python
import numpy as np
from flowfret.core.binding import BindingModel, register


def with_competitor(nd, na, kd, n):
    """1:1 binding with a fifth of the acceptor blocked."""
    na_open = 0.8 * na
    s = nd + na_open + kd
    bound = (s - np.sqrt(s * s - 4 * nd * na_open)) / 2
    return bound / nd, bound / na


register(BindingModel("blocked acceptor", "20% of the acceptor cannot bind", with_competitor))
```

It then appears under *Fit > Binding model*. The function gets total donor, total acceptor,
Kd and nD/nA, and returns the two saturation terms between 0 and 1.

Plugins run as ordinary Python code with your rights. Install only files you trust.

## As a library

```python
from pathlib import Path
from flowfret.core import pipeline
from flowfret.core.experiment import Experiment
from flowfret.core.fitting import FREE
from flowfret.core.settings import Settings

exp = Experiment(Settings.load())
rows = pipeline.scan_folder(Path("my experiment"), exp)
pipeline.load(exp, [(path, category) for path, category, _ in rows if category])
pipeline.auto_gate_all(exp)
pipeline.calibrate(exp)
pipeline.fit_all(exp, FREE)
for f in exp.constructs:
    print(f.name, f.fit.kd, f.fit.ka, f.fit.verdict)
```

`flowfret.core.study.Study` holds several data sets. The fit, export, report and project functions
accept it in place of an `Experiment`.

`flowfret.core` does not import Qt, so it also runs on servers.
