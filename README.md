# Tracking oscillator identities to separate group persistence from member turnover in coupled systems

Reproduction code and analysis inputs for the manuscript. Software release 1.1.0.

## Reproduce the paper

Use Python 3.12 in a separate environment. Run these commands from the folder containing this README:

```sh
python -m pip install -r requirements.txt
python verify_files.py
python check_methods.py
python reproduce.py
```

The default run uses archived trajectories for three adaptive-model runs and processed phases for five SCN explants. It extracts cores from the phase inputs and computes the reported membership histories, tables and sensitivity analyses. It writes the seven figure PDFs and a verification record under `results/`. Figure 6 is plotted from the included numerical table in this offline run.

For the complete SCN analysis, download the [original Abel et al. data ZIP at the manuscript revision](https://github.com/johnabel/scn-resynchronization-data-2016/archive/c835ba14ceabfea6407433b51b16b4613e3778c8.zip). Keep the ZIP intact and provide its local path:

```sh
python reproduce.py --scn-archive "path/to/original-data.zip" --output results_from_raw
```

This command reconstructs both phase estimates and their validity masks from the fluorescence traces and compares them with the packaged inputs. It also reads the original cell coordinates, recomputes the 150 group-by-distance rows for Figure 6 and checks them against the published plotting table. The offline and raw-data runs use the same membership definitions. The new output directory keeps their verification records separate. Use a fresh output directory for each run or variant.

## Find a reported result

Paths below are relative to the output directory. `verification.json` records the software versions, numerical checks and the Figure 6 input used.

| Manuscript item | Output or implementation |
| --- | --- |
| Table 1, participation-history definitions | Applied to individual initial/final memberships in `scn/cell_histories.csv` and to model initial members in `adaptive/longest_path_initial_histories.csv`. The table itself gives definitions. |
| Figures 1, 2 and C.1, model cores and redistribution | `figures/figure1.pdf`, `figures/figure2.pdf`, `figures/figureC1.pdf` and `adaptive/run1_cores.npz` |
| Figure 3, longest initial path | `adaptive/initial_paths.csv`, `adaptive/longest_path_trajectory.csv`, `figures/figure3.pdf` |
| Figures 4 and 5, SCN membership | `scn/trajectories.csv`, `scn/baseline_summary.csv`, `scn/cell_histories.csv`, `figures/figure4.pdf`, `figures/figure5.pdf` |
| Table 2 and complete-phase sensitivity | `scn/table2_intervals.csv`. Each explant contributes four 24-hour intervals. The denominator resets to the core at each interval start. |
| Figure 6, distance and phase similarity | `figures/figure6.pdf`. The published plotting data are in `expected/phase_similarity_by_distance.csv`. The raw-data run writes `figures/phase_similarity_by_distance.csv`. |
| Appendix A, Fourier identities | Analytical derivation in the manuscript. `check_methods.py` numerically checks normalization and the first three Fourier moments. |
| Table B.1, SCN sensitivity | `scn/sensitivity_by_setting.csv` (25 recording/setting combinations), `scn/sensitivity_ranges.csv`, `scn/link_and_sampling_checks.csv` |
| Table C.1 and Supplementary Table S1, pair comparisons | `adaptive/reference_validation.csv`, `adaptive/supplement_table_S1.csv` |
| Supplementary Tables S2–S4 and two-hour spacing | `scn_phase_control/table_S2_phase_cohorts.csv`, `table_S3_history_agreement.csv`, `table_S4_adjacent_overlap.csv` and `two_hour_spacing.csv` in the same directory |

## Inputs and additional calculations

- **Adaptive model.** `data/adaptive/` holds the three study-generated phase trajectories, seeds 1103–1105, and comparison labels. `docs/adaptive.md` specifies initialization, pulse selection, pair eligibility and the optional C++ simulator. Compiler and platform can affect long chaotic trajectories.
- **SCN.** `data/scn/` holds derived Hilbert and peak-based phases, observation masks and comparison labels. In the output, BG denotes an observed phase outside the core and U an unavailable phase. `docs/scn_data.md` identifies recordings, processing choices and source files. The upstream authors host the raw fluorescence traces and coordinates.
- **Calibration.** `data/calibration/` contains the null prominence cutoffs used in the paper. To rebuild them, run `python recalibrate.py --output results_calibration` in a fresh calibration directory.
- **Checks.** Regression targets check the calculations after extraction. `SHA256SUMS.txt` identifies the packaged files. `release.json` identifies the manuscript and supplement by hash. `validation/release_checks.json` summarizes the checks against the submitted paper, including all seven figure comparisons at 120 dpi. Plot text may use a substitute font on systems without the original typeface.

## Sources, credit and reuse

Please cite the manuscript and identify the software release when reusing these analyses. Cite the SCN measurements independently ([Abel et al., 2016](https://doi.org/10.1073/pnas.1521178113)) and the source of the adaptive model ([Kasatkin and Nekorkin, 2023](https://doi.org/10.3390/e25060913)). OpenAI Codex assisted with writing and revising the analysis and visualization code.

The original Python and C++ code and its accompanying software documentation are licensed under the [MIT License](LICENSE). This software license does not cover datasets, including the original SCN recordings, coordinates or derived research data, or grant rights to third-party materials. The original data sources and credits are listed above and in `docs/scn_data.md`.
