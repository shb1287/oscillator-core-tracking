# SCN inputs and analysis

The recordings, fluorescence traces and cell coordinates are from Abel et al.,
*Functional network inference of the suprachiasmatic nucleus*, PNAS 113 (2016),
4512–4517 ([article](https://doi.org/10.1073/pnas.1521178113)). The manuscript
cites the [original authors' data repository at the analyzed revision](https://github.com/johnabel/scn-resynchronization-data-2016/tree/c835ba14ceabfea6407433b51b16b4613e3778c8).

## Packaged inputs

`data/scn/SCN1.npz` through `SCN5.npz` hold the estimated Hilbert phases
(`theta`), peak-based phases (`peak_theta`) and their availability masks
(`valid`, `peak_valid`). Arrays are organized as observations by cells.
`after_wash` spans 24–120 h in one-hour increments (97 observations).
Column order follows the original fluorescence CSV. Outputs use one-based
cell IDs. An excluded phase has label −1 (U), an available phase outside
the cores has label 0 (BG), and positive labels index snapshot-local cores.
`expected_labels` is a reference used to check fresh Hilbert-core extraction.

The release contains derived phase inputs. The source repository provides the
original fluorescence and coordinate files under the authors' terms.
`data/scn/provenance.json` identifies the source, processed inputs and raw
fluorescence CSV hashes. The main README describes how to regenerate the
Figure 6 distance analysis from the source coordinates.

## Rebuild the phase inputs from fluorescence

Download the source data as a [ZIP of the analyzed revision](https://github.com/johnabel/scn-resynchronization-data-2016/archive/c835ba14ceabfea6407433b51b16b4613e3778c8.zip).
Run from the package directory:

```sh
python prepare_scn.py --archive path/to/original-data.zip
```

The program verifies the phase values and both validity masks against the
packaged inputs, and exports reconstructed arrays to
`results/scn_preprocessing/`. Each raw CSV begins at recording hour zero.
TTX starts at hours 90, 109, 82, 107 and 113 for SCN1–5; the corresponding
washout hours are 234, 252, 224, 240 and 242.

`src/scn_phase.py` removes a 73-hour quadratic Savitzky–Golay trend, applies
a second-order 16–36-hour Butterworth bandpass forward and backward with
72-hour reflection padding, and takes the phase of the Hilbert analytic
signal. Validity depends on block endpoints, amplitude, local sinusoid-fit
partial R-squared and phase velocity. The alternative estimator smooths the
detrended signal and interpolates phase between detected peaks separated
by 18–36 h. Supplementary Section S2.1 and `src/scn_phase.py` specify the
thresholds and edge handling.

## Core paths and histories

`src.scn.run(output)` writes hourly labels, cell histories and curves for
the five explants, including `baseline_summary.csv`, `trajectories.csv` and
`cell_histories.csv`. It computes Appendix Table B.1 by repeating the
analysis at (kappa, eta) = (18, 0.5), (12, 0.5), (27, 0.5), (18, 0.4) and
(18, 0.6). The per-setting results and their ranges are in
`sensitivity_by_setting.csv` and `sensitivity_ranges.csv`.
`link_and_sampling_checks.csv` covers the shared-ID thresholds and two-hour
observation spacing. Separate regenerated SCN outputs for Table 2 and
Figures 5 and 6 are indexed in the main README.

## Phase estimates, adjacent overlap and observation spacing

The following standalone command reproduces the SCN supplementary comparisons:

```sh
python -m src.scn_phase_control
```

Its default output directory is `results/scn_phase_control/`.

| File | Quantity |
| --- | --- |
| `table_S2_phase_cohorts.csv` | Initial and final core sizes, endpoint states, continuous members and returns for each estimator's own initial cohort. |
| `table_S3_history_agreement.csv` | Counts and percentages agreeing on classification of the fixed initial Hilbert cohort. The second comparison restricts to cells with both phases available at all 97 observations. A BG or U state at the first hour contributes under the alternative estimator. |
| `table_S4_adjacent_overlap.csv` | Minimum observed shared fraction and minimum size bound across the 96 Hilbert-core links within each explant. |
| `hourly_overlap.csv` | Individual core sizes, shared cell counts, valid-cell union and both fractions for each of the 480 links. |
| `two_hour_spacing.csv` | Counts on both observation grids, with an identity-level check of continuous participants. Also gives the one-based IDs of BG-return cells reclassified as U-only. |

Both phase estimates use primary KDE settings and their own validity masks.
The comparison checks whether a single linked core spans each full window and
compares the resulting counts against the numbers transcribed from Tables S2–S4.
The spacing check uses every second Hilbert observation, retaining both endpoints.
