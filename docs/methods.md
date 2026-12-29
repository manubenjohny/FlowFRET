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

The spurious-FRET slopes times the total amount of the partner are then subtracted: N_D for E_A and N_A
for E_D, as in the MATLAB program. Free donor and acceptor follow from N_D, N_A and Kd by mass action.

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
the background sample or the general floor, whichever is higher. The upper limit is a little below the end of
the detector; see [Adapting FlowFRET](adapting.md).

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
equation. Both curves are fitted.

- **Free Fit:** Kd and both plateaus.
- **Kd Only:** plateaus held at the values you give. A blank value is estimated from the top
  cells, which is too low if the cells do not reach the plateau.
- **Emax Only:** Kd held.

*Kd from* chooses the curve that decides:

- **ED curve** (default, as in the MATLAB program): Kd from E_D. The E_A curve only gives EAmax.
- **EA curve:** Kd from E_A. The E_D curve only gives EDmax.
- **Both curves:** one Kd fitted to E_A and E_D together.

### Which cells count, and how much

*Cells count* in the fit window has three choices:

- **By brightness** (default since version 1.10): a cell counts by the scatter that E has at its brightness.
  Outliers are left out step by step.
- **By density, as in MATLAB:** cells count most where the plot is crowded.
- **Every concentration equally:** each part of the concentration range has the same say.

With *By brightness*, dim cells are left out. In a dim cell a small error of the background shifts E, and it
does so in the same direction for all cells, which no weight can put right. A cell needs N_D and N_A above
`FRET cutoff / F / 0.02`, where the FRET cutoff is the 99.5th percentile of the unstained cells above their
mean. An error of that size then changes E_D by 0.02 at most. The number can be changed under *Settings >
Fit*; 0 keeps all cells. With fewer than 30 bright cells all are used, and the log says so.

Of the cells that remain, all are used, also those with E below 0. There is no negative FRET, but
where FRET is near 0, noise puts about half of the cells below it. Leaving out only those moves the average up
and looks like binding. The other two choices leave them out, as the MATLAB program does.

Error of Kd in simulated files that start from detector signals, and in brackets the share of files whose 95%
range holds the true Kd (40 files for each case; `python tools/simulate_fits.py` repeats this):

| True Kd | Fit | By brightness | By density | Every concentration equally |
|---|---|---|---|---|
| 3,000 | Free Fit, ED | −1% (98%) | −30% (0%) | +17% (2%) |
| 3,000 | Kd Only, EA | −1% (95%) | −3% (62%) | +14% (0%) |
| 10,000 | Free Fit, ED | −2% (90%) | −34% (0%) | +8% (30%) |
| 10,000 | Kd Only, EA | −1% (95%) | −6% (25%) | +3% (35%) |
| 30,000 | Free Fit, ED | −3% (90%) | −60% (0%) | −5% (52%) |
| 30,000 | Kd Only, EA | −1% (100%) | −13% (0%) | −12% (0%) |

With a FRET background that is 40 too high or too low, *By brightness* was off by up to 10%. Real cells can
differ from these in other ways.

Projects of version 1.9 and older keep the weights they were made with, so their Kd values stay the same.

The 95% intervals describe the scatter between cells within one
file. With *By brightness* they follow from the scatter found, and E_A and E_D of one cell do not count as
two independent measurements. The other choices give the intervals of MATLAB, which are too narrow. No interval includes
the difference between replicates or the calibration error, so they are usually too narrow to compare
constructs. Use replicate samples for that.

*Analysis > Add calibration error to the Kd ranges* widens them by the second of these; see
[below](#calibration-error).

If the cells cover only the start of the curve, Kd and plateau cannot be told apart, and
only their ratio is well determined. Hold the plateaus (*Kd Only*) in that case.

### One plateau for all files

A file that covers only the start of its curve cannot show its plateau. *One plateau for all* finds
one EAmax and one EDmax from all selected files, while each file keeps its own Kd. It then fits Kd
of each file with these values held, as *Kd Only* does. Select files whose complexes should have the
same FRET efficiency.

- For each file the misfit is calculated for a whole range of Kd and plateau heights, and the files
  are added up. A file therefore counts as much as its cells say about the plateau: one that reaches
  far along the curve decides, one that covers only the start hardly does.
- Cells are weighted by the scatter of E at their brightness, and outliers are left out step by step.
  Every cell with positive N_D and N_A is used, up to 3,000 per file. Plateaus above 1 are excluded.
- The range of Kd includes the error of the plateau.
- The log gives the plateau with its error, from leaving out one file at a time. It names files whose own cells
  clearly show another plateau.

*Let a file have its own plateau where its cells clearly show one* treats the plateaus as similar
instead of equal. How much they differ is estimated from the files. A file that says little about its
plateau stays near the shared one, and one that shows it clearly keeps its own.

*Shared plateau* in the table of *Kd Only* makes the same estimate from files you tick, for use with
other files. *Pull* is the change of the plateau without that file; one large value means the result
rests on that file. The window warns if the E_D and the E_A curves by themselves give plateaus more
than 15% apart.

Simulated sets of 12 files with Kd from 2,000 to 100,000 and 1,000 cells each, 36 files for each
case. Two thirds of the files are closer to the true Kd than the factor given:

| True plateaus | Free plateaus | One plateau for all | Files may differ | Right plateaus held |
|---|---|---|---|---|
| all equal | 5.1 | 1.05 | 1.07 | 1.04 |
| differ by 10% | 5.0 | 1.26 | 1.09 | 1.04 |
| 3 of 12 files at about half: the other 9 | 7.6 | 1.11 | 1.07 | 1.04 |
| 3 of 12 files at about half: these 3 | 3.8 | 2.8 | 1.5 | 1.08 |

With equal plateaus the 95% range held the true Kd in 92% of the files. With one plateau for files
whose plateaus differ it did so in only half of them.

### Weak binding and Ka

`Ka = 1/Kd`, in the inverse of the same arbitrary unit. For weak binding the bound share is about
`Ka · Dfree` or `Ka · Afree`, so the scatter of the cells gives a symmetric error of Ka, which can include
zero. Kd has no upper end then and looks far more uncertain than the measurement is.

If less than a quarter would be bound at the highest concentrations of the file, FlowFRET fits Ka
directly, with these differences:

- The plateaus are held, because such a file cannot show them. A free fit takes the typical
  plateaus of the other constructs of the analysis, or the default Emax if there are none. The
  log says which values were assumed.
- Every cell counts by the precision of its E, also cells with E_D below zero. Leaving those out,
  as the ordinary fit does, makes a pair that does not bind look like a weak binder.

If the interval of Ka includes zero, no binding was detected. The Kd shown is then the lower
limit of its interval, as *> 150,000*, and the Kd column of exported tables is empty while *Kd_lo* and *Ka_hi* hold
the limits.

Ka depends on the assumed plateau: with weak binding only the product Ka · Emax is measured. No
FRET also does not prove that nothing binds; the fluorophores may be too far apart or turned
the wrong way.

In simulations with the right plateaus held (20 files for each case), Ka from 1,000 cells was on
average within 5% of the true value from Kd 5,000 to 1,000,000, and 58 of 60 files without binding
were reported as such. The 95% interval of Ka held the true value in 75 to 100% of the files with
weak or no binding. For stronger binding the ordinary fit is used, whose interval was too narrow
when there are many cells: with 1,000 cells it held the true value in 20 to 65% of the files,
although the values were only a few percent off.

### Calibration error

The calibration of the data set is made again in other, equally sensible ways: each control file
left out in turn (if there are at least two, or three dimers), the other centre of the dimers,
another trimming of the background, and RD1 from the donor control alone. Every file is fitted
again with each. The changes of log Kd are added to the interval of the fit as independent
errors, and the largest source is named. The Kd itself stays.

With one file per control, differences between preparations cannot be seen. The log says which
controls this concerns.

### Range of Kd

The range beside each Kd is its 95% interval. It comes from the scatter of the cells or, once
**Add calibration error to the Kd ranges** was used, from that and the calibration together. The shaded
area around a curve lies between the curves for the two ends of this range, with the plateaus as fitted.

In simulations the width of this interval, and how far Kd from E_A lies from Kd from E_D, separated
right from wrong fits best; the number of cells alone said little. In 1,800 free fits, Kd was wrong
by more than 1.5-fold in 2% of the files with an interval up to 1.5-fold wide and curves within
1.25-fold, in 27% of those up to 3-fold and 2-fold, and in 58% of the others. The log gives the
distance of the two curves when it exceeds 1.25-fold.

When little is bound ([above](#weak-binding-and-ka)) the assumed plateau matters: Kd was wrong by
more than 1.5-fold in 54% of the weak results of free fits, where a default Emax was assumed, but in
1% with the right plateaus held.

The range cannot see a wrong held plateau or the difference between replicates.

The simulations of this section and of the two above were made with the weights of version 1.9.

## Trying other values

The sliders change Kd and the plateaus of one construct. For every Kd, free donor and acceptor
are calculated again from N_D and N_A, as in a fit, so the cells shift along X. *Misfit* is the
mean weighted squared distance of the cells from both curves, with outliers limited, relative to
that of the stored fit. *Use* stores the values, marked as typed.

## Calibration over time

One point per data set for G, F, RD1 and RA1. The band is 15% around the median. A value outside is
worth a look; it is no proof of a mistake, because a changed detector setting changes these
numbers as well.

## Experiment planner

It simulates files with the concentrations and the scatter of E of a file you choose, for several
cell numbers and expression levels, and fits them. The table shows the typical error of Kd as a
factor: two of three simulated files are closer to the true value. Differences between
replicates and errors of the calibration come on top.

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
| Cells weighted by density, only those with E_D above 0 | Weighted by the scatter at their brightness, dim cells left out; the old way can be chosen |
| nD/nA changed the plot but not the fit | Optional model *nD/nA* uses it in the fit |
| The setting for density bins had no effect | It works |
| X-normalised plots left out every spot below 1 to 1.5% of the overall peak, so the curve ended where cells became few | Each column counts on its own and fades out below about 12 cells |
| Density in a grid over all events, outliers included | Density of the view, so zooming in shows more detail |
| FRET plots opened at 0 to 120,000 | Fitted to the cells shown |
