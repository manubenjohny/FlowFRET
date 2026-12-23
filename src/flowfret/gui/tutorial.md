# From FCS files to Kd

This takes about ten minutes. The example data are simulated, so the right answers are known.

## 1. Load two days

Press **Open example data** below. It opens two folders, *Day 1* and *Day 2*. Each becomes a
**data set** with its own controls, gates and calibration, because the detectors were set
differently on the two days.

The buttons above the plots are the steps of an analysis, with the next one in bold. If
something looks wrong with the files, a **Check** button appears at their right.

Check the categories in the list and press **Load**. Files are sorted by their names:
`Dimers_…` are the fused pairs, `Calib_…` the other controls, and everything else is a
construct.

With your own data, choose **File > Load folder**. If the folder holds one subfolder per day,
every subfolder becomes a data set. You can also load the days one after the other.

## 2. Gate the cells

Choose **Analysis > Auto-gate every file**, then press **2. Gate** to look at the result. Drag the corners of a gate to correct it. **Apply to all files** copies the gates to the
files of that day.

## 3. Calibrate

Press **3. Calibrate**. Every day is calibrated from its own controls. Click a file or the name of
a day to see its calibration on the right; **Show values** lists the numbers. *Outdated* means
that something changed and the step should be run again.

## 4. Fit

Press **4. Fit**.

- **Kd and plateaus** fits everything for each file. It needs cells far along the curve.
- **Kd only** holds the plateaus. Type them into the table, or press **Shared plateau** to
  estimate one value from files that you tick. This is the better choice when your cells cover
  only the start of the curve.
- **Kd from** chooses the curve that decides: E_D, E_A, or both together.

The example was made with these values. All plateaus are 0.40.

| Construct | Kd |
|---|---|
| Strong | 3,000 |
| Medium | 12,000 |
| Weak | 40,000 |

## 5. Check before you believe

The *Fit* column says how far to trust each Kd:

- **good**: the interval is narrow, and E_A and E_D agree.
- **weak**: less than a quarter is bound even in the brightest cells. This is a result, not a
  bad fit. Compare Ka here: it goes to zero as binding disappears, while Kd has no upper end.
- **no binding**: Ka cannot be told from zero. The Kd shown is a lower limit.
- **check**: look at the plot first.
- **unreliable**: do not use the number as it is.

The reason is written below the Kd on the right. **Analysis > How was this fitted?** lists
everything the result was made with.

These words judge one file. They cannot tell whether a held plateau is right, or how replicates
differ.

**Try other values** gives you sliders for Kd and the plateaus. The cells move too, because free
donor and acceptor are calculated from Kd. The dashed line is the stored fit.

## 6. Sort and compare

**Sort** above the file list orders the constructs by name, Kd, quality or number of cells.
Clicking a column title does the same. **Sample table** in that menu holds construct, treatment,
time and replicate, read from the file names. Correct them there, then sort or colour by them.

**Gallery** shows the curves of all constructs side by side. Double-click one to open it.

## 7. Export

**Export > PDF report** writes the gates, calibration, curves, results and settings of the whole
analysis into one document. Tables and single figures are in the same menu.

**Edit > Undo** takes back any step. Unsaved work is copied every minute and offered again if the
program did not close properly.
