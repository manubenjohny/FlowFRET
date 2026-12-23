# Development

```
pip install -e ".[dev]"
pytest
ruff check .
```

| Folder | Content |
|---|---|
| `src/flowfret/core` | reading, gating, calibration, fitting, projects, export; no Qt |
| `src/flowfret/core/experiment.py`, `study.py` | one data set; all data sets of a project |
| `src/flowfret/core/render.py` | pictures of the cells, for the screen and for figures |
| `src/flowfret/gui` | windows and plots; standard controls of the system, added colours in `theme.py` |
| `src/flowfret/core/uncertainty.py`, `planner.py`, `checks.py`, `samples.py` | calibration error, planner, checks after loading, labels and sorting |
| `src/flowfret/cli.py` | command line and program start |
| `tests` | tests on synthetic FCS files made from known Kd, G, F, … (`core/example.py`, also used by the tutorial) |
| `packaging`, `.github/workflows` | builds, tests on every push, releases |

Do not commit measurements. `.gitignore` leaves out FCS files and projects.

## Comparison with MATLAB

`tools/record_matlab_reference.m` runs the original `FlowFRET.m` on files of your choice and
writes its numbers to a JSON file. Then

```
python tools/compare_with_matlab.py ref.json
```

repeats the analysis here and prints the differences. With real data (three constructs, six
control files, all fit modes, MATLAB R2026a) the largest relative differences were:

| | |
|---|---|
| Cells in the gates, background | 0 |
| RA1, RD1, RD2 | 3 × 10⁻¹⁰ |
| G, F | 3 × 10⁻⁵ |
| Kd, EAmax, EDmax over 30 fits | 2 × 10⁻⁵ |
| 95% intervals | 3 × 10⁻⁵ |

## Speed

Measured on a 20-core Windows computer:

| | |
|---|---|
| Open one 2 GB FCS file (50 million events), first time / later | 5 s / 0.1 s |
| Gate it / fit it | 11 s / 11 s |
| Peak program memory while loading / gating / fitting | 0.2 / 0.4 / 1.8 GB |
| Open a project with 63 files, 8.8 million events | 3.5 s |

## Building the programs

```
pyinstaller packaging/flowfret.spec
```

makes `dist/FlowFRET` on Windows or `dist/FlowFRET.app` on macOS. Each system builds only
its own version. To release, set the version in `src/flowfret/__init__.py` and push a tag
such as `v1.0.0`. GitHub then builds both programs and attaches them to a draft release.

`packaging/windows.iss` makes the Windows setup program with Inno Setup 6, and `packaging/macos_dmg.sh`
the disk image for macOS. GitHub installs both and starts the installed program before it makes the
release. `packaging/test_windows_setup.ps1` removes FlowFRET at the end: do not run it where you use it.

The builds are not signed. Signing needs an Apple Developer account and a Windows
code-signing certificate.
