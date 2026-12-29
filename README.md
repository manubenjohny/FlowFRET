# FlowFRET

Binding curves from flow-cytometry FRET, on Windows and macOS.

FlowFRET reads the FCS files of a three-cube FRET experiment, gates the cells,
calibrates the instrument from the control samples and fits Kd, Ka, EAmax and EDmax
for every construct. It is a rewrite of a MATLAB program and needs no MATLAB.

![Main window with synthetic demo data](docs/images/main.png)

## Features

- **Whole pipeline in one step.** Load a folder, gate, calibrate, fit. Every step
  can also be run and checked on its own, and undone.
- **Several days in one project.** Each data set has its own controls, gates and
  calibration. Constructs of all sets can be plotted, fitted and exported together.
- **Large files.** Only the channels in use are read. Big files get a column cache
  on disk, so events are paged in when needed instead of filling the memory.
- **FCS 2.0, 3.0, 3.1 and 3.2**, with integer, float and double data.
- **Gating** with automatic gates that you can drag, redraw and copy to other files.
- **Calibration** with background, RA1, RD1, RD2, G, F and spurious-FRET correction.
  Results that no longer match the current gates or calibration are marked.
- **Fits** with free plateaus, held plateaus or held Kd. Kd comes from the E_D curve,
  the E_A curve or both.
- **One plateau for all:** EAmax and EDmax from all selected files together, then Kd of each
  file. For files that do not reach the plateau themselves.
- **Try other values.** Sliders for Kd and the plateaus. Free donor and acceptor are
  calculated again for every Kd, so the cells move along with the curve.
- **The 95% range of every Kd** next to its value. Where no binding can be seen, Kd is given as
  a lower limit, with Ka.
- **Checks after loading:** missing controls, detectors set differently, saturation, drift,
  few cells, files loaded twice.
- **Sorting** by name, Kd, width of its range, number of cells, or by construct, treatment, time and
  replicate, which are read from the file names and can be edited in a table. Files
  of different days that belong together can stand under one heading, by construct, treatment or any
  other label. Drag files and groups into your own order, in the list, the gallery or the Kd plot.
- **Gallery** of all curves on one page ([picture](docs/images/gallery.png)).
- **Kd plot:** Kd or Ka of all constructs with their ranges, as dots or bars, in one click.
  All files of a construct or treatment can share a line
  ([picture](docs/images/kd_plot.png)).
- **Calibration error** can be added to the Kd ranges, and the calibration compared between days.
- **Experiment planner:** how many cells, and how bright, a Kd needs.
- **Projects** in one HDF5 file that MATLAB, R and Python can open. It can hold the
  events too, so an analysis can be handed over as a single file.
- **Plots** as transparent dots, density colours or contours, each also normalised
  along X, with contour lines and binned medians on top. Click the number at the end
  of an axis to change it.
- **PDF report** with gates, calibration, curves, results and settings in one document.
- **Export** of figures (PDF, SVG, PNG, TIFF), result tables and the values of every cell. Size of the
  axes, lines, text, dots and colours are set beside a preview; cells are drawn at up to 1200 dpi.
- **Figures for [Panelwise](https://github.com/manubenjohny/panelwise)**: drag finished plots from FlowFRET
  onto the page of a figure there, or copy and paste them. Axes, fits and text stay vectors. Send a plot
  again after a change and Panelwise updates the panel it has, in its place and size. The Kd or Ka values
  go along as a bar graph that Panelwise draws itself and keeps up to date in the same way.
- **Kd or Ka values to paste** into Excel or Prism, with a column for every group.
- **Work is not lost.** Unsaved changes are copied every minute and offered again after
  a crash.
- **Optional red channel** for experiments with a third protein: bleedthrough correction,
  red-positive cells only, or curves by red level.
- **Command line** for unattended analysis of many experiments.
- **Adaptable.** Channel names, file-name rules, gate axes and limits are settings,
  not code. New binding models are small plugin files.
- **Opens MATLAB FlowFRET files:** saved analyses (`.mat`), settings, `.par`, `.gate`
  and `.ffa`.

## Install

Download it from the [Releases page](https://github.com/manubenjohny/FlowFRET/releases/latest):

- **Windows:** open `FlowFRET-Windows-Setup.exe`. It needs no administrator rights and adds FlowFRET to
  the Start menu. Run a newer one to update; remove it in *Settings > Apps*. Where installing is not
  allowed, unpack `FlowFRET-Windows.zip` and start `FlowFRET.exe`.
- **Mac with Apple silicon (M1 or newer):** open `FlowFRET-macOS-Apple-silicon.dmg` and drag FlowFRET
  onto *Applications*. To update, do the same and choose *Replace*.

The programs are not signed, so the first start needs one extra step:

- Windows: *More info*, then *Run anyway*.
- macOS: try to open FlowFRET once, then choose *Open Anyway* in *System Settings > Privacy & Security*.

**From source** (Python 3.11 or newer):

```
pip install .
flowfret
```

## First analysis

**Help > Tutorial** opens a [ten-minute walk](src/flowfret/gui/tutorial.md) through simulated
data with known answers. With your own files:

1. Press **Full pipeline** and choose the folder with the FCS files. If it has one
   subfolder per day, each becomes a data set. Files that are already loaded are used
   as they are.
2. Check the category of each file. They are recognised by name:

   | Category | Sample | Default file name |
   |---|---|---|
   | Background | unstained cells | `calib…` with `unst`, `blank` or `bg` |
   | Donor | donor only | `calib…` with `cer` |
   | Acceptor | acceptor only | `calib…` with `ven` |
   | Dimers | donor-acceptor fusions, two or more | `dimer…` |
   | Spurious FRET | donor and acceptor that do not bind | `calib…` with `sp` |
   | Constructs | your samples | everything else |

3. Look at the gates. This is the step most worth checking by eye.
4. Choose how to fit. The results appear in the table and as curves on the plots. The steps
   beside **Full pipeline** show what comes next, and each can be run on its own.
5. Choose above the plots how cells are drawn. **Kd range** shades the curves between the ends of the
   95% range. Limits typed on a plot stay for the files you look at next; **Auto** returns to automatic ones.
6. Save the project and export figures or tables.

FlowFRET finds the channels by their names, or by laser and filter if the file gives them. The window that
lists the files shows what it found, and **Change channels** there lets you choose others. The choice is kept
for that cytometer. **Tools > Channels** changes the files that are loaded. The upper brightness limit follows
the range of the detectors in the file.

## Command line

```
flowfret run FOLDER --figures --cells
flowfret info FILE.fcs
flowfret settings --out my-lab.json
flowfret run FOLDER --settings my-lab.json --gates gates.json
```

On Windows the command-line program is `flowfret-cli.exe`, in the folder of FlowFRET.

## Documentation

- [Methods](docs/methods.md): every equation and rule, and what differs from the MATLAB program
- [Adapting FlowFRET](docs/adapting.md): settings, profiles, plugins
- [Project file format](docs/file-format.md)
- [Development](docs/development.md): tests, comparison with MATLAB, building the programs

## Citing and contributing

[CITATION.cff](CITATION.cff) holds the reference, which GitHub shows under *Cite this repository*. How to report a
problem or change the program is in [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE). The downloads also contain Python, Qt for Python (LGPL) and other libraries, which
keep their own licenses.
