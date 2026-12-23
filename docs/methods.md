# Methods

## Quantities

CFP, YFP and FRET are channel intensities after subtracting the background.

| Quantity | Formula |
|---|---|
| Direct donor signal | `CFPdirect = RD1 · CFP` |
| Direct acceptor signal | `YFPdirect = RA1 · (YFP − RD2 · CFP)` |
| Sensitised emission | `YFPfret = FRET − RA1 · YFP + (RA1 · RD2 − RD1) · CFP` |
| Acceptor-side efficiency | `E_A = G · YFPfret / YFPdirect` |
| Donor-side efficiency | `E_D = YFPfret / (YFPfret + F · CFPdirect)` |
| Donor amount | `N_D = CFPdirect / (1 − E_D)` |
| Acceptor amount | `N_A = YFPdirect / (G · F)` |

N_D, N_A and Kd share one arbitrary unit (the donor's fluorescence). Kd values can be
compared between samples of the same calibration. They are not molar.

Free donor and acceptor follow from N_D, N_A and Kd by mass action. The spurious-FRET
slopes times free partner are then subtracted from E_A and E_D.

## Gating

Three gates in sequence: FSC-H/SSC-H for cells against debris, then FSC-A/FSC-H and
SSC-A/SSC-H for single cells. The axes can be changed in the settings.

The automatic gate works on a smoothed 2-D histogram. *Valley* (default) separates
populations at the dip in density between them and takes the cells rather than the
debris in the corner. *Classic* is the rule of the MATLAB program. The pipeline then
applies one consensus gate to all files.

Classic can take debris for cells when debris is denser than the cells and the two
populations touch. Fits then rest on a handful of events. Compare the two methods
before you compare new results with old ones.

After the gates, a cell must lie between the channel limits, and N_D/N_A and N_A/N_D
must stay below their maximum. The lower limit of a channel is the 99.5th percentile of
the background sample or the general floor, whichever is higher.

## Calibration

1. **Background:** trimmed mean of each channel.
2. **RA1** from the acceptor control; **RD1** and **RD2** from the donor control. Only
   expressing cells are used. The ratio is fitted against 1/signal, so each cell counts by
   its relative error and an offset in the background does not tilt the result.
3. **G and F:** each dimer is one point, `x = YFPdirect/CFPdirect` and
   `y = YFPfret/CFPdirect`. All dimers lie on `y = x/G − F`. A point is the median of the
   brighter cells, or the density peak. The log warns if the two choices give G values
   more than 15% apart.
4. **Spurious FRET:** RD1 is adjusted until E_D of the non-binding pair extrapolates to
   zero without acceptor. The slopes that remain are shared by spurious and dimer files
   and become the corrections. G and F are then computed again with the new RD1.

G or F typed by hand are kept until you clear them.

Every data set is calibrated from its own controls. Kd is in the units of the donor
fluorescence, so values of different days are comparable only if the donor channel was set the
same way. Repeat one construct on every day to check this.

## Fits

`E_D = EDmax · bound/N_D` and `E_A = EAmax · bound/N_A`, with bound from the 1:1 binding
equation. Both curves are fitted, with cells weighted by the density of the cloud.

- **Free Fit:** Kd and both plateaus.
- **Kd Only:** plateaus held at the values you give. A blank value is estimated from the top
  cells, which is too low if the cells do not reach the plateau.
- **Emax Only:** Kd held.

*Kd from* chooses the curve that decides:

- **ED curve** (default, as in the MATLAB program): Kd from E_D. The E_A curve only gives EAmax.
- **EA curve:** Kd from E_A. The E_D curve only gives EDmax.
- **Both curves:** one Kd fitted to E_A and E_D together.

*Every concentration counts equally* gives each part of the concentration range the same say.
Without it, the many dim cells dominate.

The 95% intervals describe the scatter between cells within one
file. They do not include the difference between replicates or the calibration error, so
they are usually far too narrow to compare constructs. Use replicate samples for that.

If the cells cover only the start of the curve, Kd and plateau cannot be told apart, and
only their ratio is well determined. Hold the plateaus (*Kd Only*) in that case.

### Shared plateau

*Shared plateau* estimates one EAmax and one EDmax from files you tick, while each of these
files keeps its own Kd. The values are then held for all selected constructs. Tick files of
constructs that should have the same FRET efficiency when bound and that reach far along the
curve. *Pull* is the change of the plateau when that file joins the others; one large value
means the result rests on that file.

The ± is the agreement between files. It does not cover the choice of curve and weights. The
window therefore repeats the estimate in the other ways and warns if the results differ by more
than 15%. Kd moves with a held plateau; the line below a Kd says by how much. Ratios between
constructs that share the plateau are less affected than the Kd values.

Typical error of Kd in simulated files of 250 cells that cover only the start of the curve
(two thirds of the files are closer than this):

| | Kd from E_D |
|---|---|
| Free plateaus | 1.4 to 1.5-fold |
| Free plateaus, every concentration counts equally | 1.3-fold |
| Shared plateau from the files that reach furthest | 1.07 to 1.2-fold |
| Correct plateaus held | 1.05 to 1.1-fold |

### Quality of a fit

| Mark | Width of the 95% interval of Kd | Kd from E_A against Kd from E_D |
|---|---|---|
| good | up to 1.5-fold | within 1.25-fold |
| check | up to 3-fold | within 2-fold |
| unreliable | wider | further apart |

The worse of the two counts. A Kd is also unreliable if a plateau lies above 1 or the fit
reports another problem. These two signs separated right from wrong fits best in
simulations; the number of cells and the range alone said little. In 1,800 simulated free fits,
Kd was wrong by more than 1.5-fold in 2% of those marked good, 28% of check and 78% of unreliable.

The marks cannot see a wrong held plateau, a wrong calibration or the difference between
replicates.

## Red channel (optional)

Only for experiments with a third, red protein. Without **Analysis > Red channel** nothing here
plays a part and the calculation is the one above.

- **Red into the FRET channels.** A red-only control gives the share of red signal that appears
  in CFP, YFP and FRET. It is subtracted from every cell before E is calculated.
- **CFP and YFP into red** are measured on the donor and acceptor controls and subtracted from
  the red signal. All shares can also be typed.
- **Red-positive cells.** The threshold starts at the level of unstained cells.
- **Red levels** split a construct into groups by red signal, with the same limits for all
  selected constructs. Fit them with held plateaus to compare Kd.

Energy transfer from YFP to the red protein is not corrected. It lowers YFP and FRET when the
red protein is close, which can look like weaker binding. Check it with a red protein that does
not bind.

Files with more than 200,000 usable cells are fitted on an even sample of them. The fit
options column says so.

## Differences from the MATLAB program

With *Classic* gates, or the same gates, the numbers agree; see
[Development](development.md). These things were changed on purpose:

| MATLAB program | FlowFRET |
|---|---|
| Only the last four digits of the data offset were read, so files with a text section over 10 kB were misread | Offsets read in full |
| FCS 3.0 always read as 32-bit float; FCS 3.1 refused | Data type taken from the file; FCS 2.0 to 3.2 |
| Automatic gates used random starting points | Same data, same gates |
| Automatic gate could settle on debris | *Valley* method by default |
| Rerunning Background set G and F to 0 | Values stay and are marked outdated |
| Calibration values rounded to five digits on the way through the text boxes | Full precision |
| Spurious FRET used only the highlighted file | Uses all files of the category |
| Files named `calib…` with no known word were dropped silently | Shown in the load dialog, with a note |
| Selecting a dimer file refitted G and F | Looking at data changes nothing |
| nD/nA changed the plot but not the fit | Optional model *nD/nA* uses it in the fit |
| The setting for density bins had no effect | It works |
| X-normalised plots left out every spot below 1 to 1.5% of the overall peak, so the curve ended where cells became few | Each column counts on its own and fades out below about 12 cells |
| Density in a grid over all events, outliers included | Density of the view, so zooming in shows more detail |
| FRET plots opened at 0 to 120,000 | Fitted to the cells shown |
