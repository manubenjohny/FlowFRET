# From FCS files to Kd

This takes about ten minutes. The example data are simulated, so the right answers are known.

## 1. Load two folders

Press **Open example data** below. It opens two folders, *20260302_example*
and *20260309_example*. Each becomes a **data set** with the name of its folder and with its own
controls, gates and calibration, because the detectors were set differently.

The bar at the top holds the steps of an analysis, with the next one in blue. If
something looks wrong with the files, a **Check** button appears at their right. **Full pipeline**
goes through gating, calibration and fitting in one go; here we take the steps one at a time.

Check the categories in the list and press **Load**. Files are sorted by their names:
`Dimers_…` are the fused pairs, `Calib_…` the other controls, and everything else is a
construct. The line below the list shows which detectors are used. If one is wrong or missing on your
cytometer, press **Change channels**; the choice is kept.

With your own data, choose **File > Load folder**. If the folder holds one subfolder per day,
every subfolder becomes a data set. You can also load the days one after the other.

## 2. Gate the cells

Choose **Analysis > Auto-gate every file**, then press **Gate** to look at the result. Drag the corners of a gate to correct it. **Apply to all files** copies the gates to the
files of that day.

## 3. Calibrate

Press **Calibrate**. Every day is calibrated from its own controls. Click a file or the name of
a day to see its calibration on the right; **Show values** lists the numbers. *Outdated* means
that something changed and the step should be recalculated.

The controls then fold into one line, **Controls**, so that the constructs have the room. Click the
arrow beside it to see them again.

## 4. Fit

Press **Fit all**. **Fit selected** does the same for the constructs selected in the list.

- **Kd and plateaus** fits everything for each file. It needs cells far along the curve.
- **One plateau for all** first finds the EAmax and EDmax that suit all these files together, then
  fits Kd of each with them held. This is the better choice when some files cover only the start of
  the curve. Select the files that should give the same FRET, then press **Fit selected**.
- **Kd only** holds plateaus that you type into the table. **Shared plateau** there estimates them
  from other files, which you tick.
- **Kd from** chooses the curve that decides: E_D, E_A, or both together.

The example was made with these values. All plateaus are 0.40.

| Construct | Kd |
|---|---|
| Strong | 3,000 |
| Medium | 12,000 |
| Weak | 40,000 |

The table below the plots shows Kd, its range and the number of cells. **All columns** adds Ka, the
plateaus and how each file was fitted; copied and exported tables always hold everything.

## 5. Check before you believe

The file list shows the 95% range beside each Kd. A narrow range means that these cells fix the Kd
well. A wide one means that they do not: use more or brighter cells, or hold the plateaus. **Kd range**
above the plots shades the curves between its ends.

A Kd shown as *> 150,000* is a lower limit: binding cannot be told from none. Compare Ka for weak
binders. It goes to zero as binding disappears, while Kd has no upper end.

The range belongs to one file. It cannot tell whether a held plateau is right, or how replicates
differ, so look at the curves as well. **Analysis > How was this fitted?** lists everything the
result was made with.

**Try other values** gives you sliders for Kd and the plateaus. The cells move too, because free
donor and acceptor are calculated from Kd. The dashed line is the stored fit.

## 6. Sort and compare

**Sort** above the file list orders the constructs by name, Kd, width of the Kd range or number of cells.
Clicking a column title does the same. **Sample table** in that menu holds construct, treatment,
time and replicate, read from the file names. Correct them there, then sort or colour by them.

**Constructs of all data sets together**, also in that menu, leaves out the controls and puts files of
different days that belong together under one heading. Click a heading to select all its files, for
example to fit them with one plateau.

**Gallery** shows the curves of all constructs side by side. **Kd plot** shows Kd or Ka of all
constructs with their ranges, as dots or bars, and saves it as a figure. Double-click a construct
in either one to open it. A file whose fit gives no Kd keeps its row, marked *no Kd*.

**Group by** and **Sort** above both views arrange them together with the file list. Files can be
grouped by data set, or by any label of the sample table that differs between them, such as construct
or treatment. In the Kd plot, **Compact** shows one label per group with its files close together, and
**One line** puts all files of a group on the same line. With **Bars**, a bar behind these dots ends at
their median; files without a Kd are not counted in it.

You can also arrange by hand, in the list, the gallery or the Kd plot: drag a heading to move a group,
or drag files. A file dropped in another group gets the label of that group; the file itself is not
changed. **By hand** in the **Sort** menu brings your order back after another sorting. It is saved with
the project.

## 7. Export

**Export > PDF report** writes the gates, calibration, curves, results and settings of the whole
analysis into one document. Tables and single figures are in the same menu.
**Figure** shows a preview where axes, lines, text and colours can be adjusted before the export.

**To Panelwise…**, in the figure window and above the Kd plot, opens a small window with the finished
plots. Drag them from there onto the page of a figure in Panelwise, or use **Copy** and paste there;
**Copy** is also for programs such as Word and PowerPoint. After changing a gate or a fit, send the
plot again: Panelwise replaces the one it has and keeps its place, size and letter. Above the Kd plot
the window also holds the **values**. Panelwise draws a bar graph of its own from them, with a bar
for every group, and fills in new values when they are sent again. Select files first to get a
second tile with only their values.

**Copy data**, above the Kd plot, copies the values with a column for every group, as Excel and Prism
expect them. In Prism paste into the first row; the names become the column titles. **Values
only** is for tables that take nothing but numbers. Files without a measured Kd are left out.

**Edit > Undo** takes back any step. Unsaved work is copied every minute and offered again if the
program did not close properly.
