# Project files (`.ffproj`)

A project is an HDF5 file.

| Path | Content |
|---|---|
| `/` attributes | `format` = "FlowFRET project", `version` = 2 |
| `/state` | JSON text: settings, log and `sets`. Each set has its name, calibration, limits, files, gates, fit regions and fits, and each fit the settings it was made with |
| `/results/<column>` | the results table, one dataset per column |
| `/events/<uid>/<channel>` | optional copy of the events, compressed in chunks |

A fit in `/state` holds the values, `ci` (95% intervals of Kd, EAmax, EDmax), `ka_ci`, and, if the
calibration error was added, `kd_total`, `ka_total` and `total_from`. An interval without an end
is stored as `null`. A file holds `labels`, such as construct, treatment, time and replicate; each
label is also a column of the results.

`uid` identifies the content of a file; each entry of `files` in `/state` carries it.

Without embedded events the project refers to the FCS files by absolute path and by path
relative to the project. A project folder moved as a whole keeps working. When an FCS file
cannot be found, its gates and results stay in the project. For each file `channels` notes which detector played which role, and `fingerprints` holds a checksum of the
values of each role. If a file has other values when the project is opened, its results are marked as outdated. **File > Save project with
events** stores the events as well. Only the channels in use are stored, so keep the
original FCS files.

Version 1 held one data set without the `sets` list. FlowFRET 1.1 reads it and writes version 2,
which FlowFRET 1.0 cannot open.

A project is written to a temporary file and then swapped in. An interrupted save leaves
the old project intact.

## Reading results elsewhere

```matlab
kd   = h5read('analysis.ffproj', '/results/Kd');
file = h5read('analysis.ffproj', '/results/File');
```

```python
import h5py

with h5py.File("analysis.ffproj") as h:
    kd = h["results/Kd"][:]
```
