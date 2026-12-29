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

**Other cytometers.** List-mode FCS 2.0 to 3.2 files with linear data can be read. For every role FlowFRET looks for

1. what you chose under *Tools > Channels* for this cytometer (`$CYT`),
2. the exact name in *Settings > Channels*,
3. the words in *Settings > Channels*, in the name of the detector, then in its stain,
4. a channel named after the protein, or with the right laser and filter in its name or in `$PnL` and `$PnF`.

If donor, acceptor or FRET is still missing, a window asks for it. Of area, height and width, the area is taken.
A project notes the channels of each file and opens with the same ones.

*Channel maximum from the files* sets the upper limit to 95.4% of the range of each detector (`$PnR`), which is
250,000 on an 18-bit cytometer. If many cells sit at one lower highest value, the detector ends there. A range that
the values do not fit counts as missing, and the maximum typed below it is used, or the highest value in the
files if that is larger. The range may differ between files of a data set; the smallest one counts then, and
**Check** says so. Projects of version 1.9 and older keep the limits they were made with.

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
    print(f.name, f.fit.kd, f.fit.kd_range)
```

`flowfret.core.study.Study` holds several data sets. The fit, export, report and project functions
accept it in place of an `Experiment`.

`flowfret.core` does not import Qt, so it also runs on servers.
