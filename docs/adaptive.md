# Adaptive-model reproduction

Model source: D. V. Kasatkin and V. I. Nekorkin, "Transient Phase Clusters in a
Two-Population Network of Kuramoto Oscillators with Heterogeneous Adaptive
Interaction," Entropy 25 (2023) 913, https://doi.org/10.3390/e25060913.
The distributed trajectories and simulation implementation are this study's
numerical reproduction, not files obtained from that publication.

`python -m src.adaptive --output results` recomputes the Section 3 measurements
and the two-population reference comparisons in Appendix C. Run it from the
package root. It does not run an expensive new simulation.

## Analysis inputs and observation selection

The three unchanged compressed phase archives in `data/adaptive` contain the
publication trajectories for random seeds 1103, 1104 and 1105. They each contain
100 oscillator phases at times 0, 2, ..., 20000, and their final coupling weights.
`provenance.json` records their original project paths and SHA-256 hashes.
The accompanying `adaptive_peak_labels_seed*.npz` archives contain the original
selected indices, labels and relative-phase reference. These latter arrays are
regression targets only: analysis extracts cores again from the phase arrays.

At each stored time, the second-harmonic magnitude is computed separately for
the two fixed populations of 50 oscillators. The selected observations are peaks
of their mean second-harmonic magnitude, found with `scipy.signal.find_peaks`
using `distance=100` stored samples and `prominence=0.1`, and retained only when
both population magnitudes exceed 0.9 and time exceeds 1000. Thus distance 100 is
200 model-time units. The resulting 97 selected peaks across all three runs are
checked against the original selection. This is observation selection, not a new
onset-detection algorithm.

Each selected observation uses a KDE of all 100 pooled phases, with kappa 18,
branch fraction eta 0.5, and the matching uniform-phase null cutoff. Within each
fixed population, the reference assigns an oscillator by the sign of the cosine
of its phase difference from that population's first oscillator. It represents
the two opposite half-circles. Reference group numbers are not tracked core IDs.

## Reported measurements

`results/adaptive/reference_validation.csv` reproduces Table C.1. It examines
unordered within-population oscillator pairs at two successive selected peaks.
An eligible comparison requires both oscillators to be in a KDE core at both
peaks. The same pair can contribute at multiple intervals. Both populations have
115150 possible comparisons; the eligible totals are 102841 and 101266. All
eligible split, reunion and unchanged relations match the reference.
The computation also checks agreement on co-membership at each endpoint
separately. `supplement_table_S1.csv` reports all, excluded and eligible counts
for both populations and their combined total. The 33, 32 and 32 selected
peaks provide 94 within-run intervals. Of 230300 pair comparisons, 204107
(88.63%) qualify.

`initial_paths.csv` contains every path starting from a core at the first selected
peak in each run, including single-node paths. For every adjacent observation,
the implementation requires a positive, unique, mutually largest shared-ID match
and shared membership of at least one half of each core. A tie ends the path;
there is no reconnection after a missing link. Duration is the last linked time
minus the initial time. Current occupancy and persistent participation share the
fixed initial-core denominator. Persistent participation uses an intersection of
all core sets visited so far, which is also checked with an independent explicit
ID-by-ID calculation.

The longest initial path is run 2, initial core 4: ten sampled nodes over 5378
model-time units, with zero continuously participating initial members and nine
initial members currently present at the endpoint (out of 21 initially).
`longest_path_trajectory.csv` provides the two plotted curves of Fig. 3.
`longest_path_initial_histories.csv` records each initial ID's continuous
participation, BG and other-core visits, U visits, and final state. This permits
history interpretation separately from the direct duration/participation result.

`run1_cores.npz` through `run3_cores.npz` contain selected times, unwrapped phase
values, newly extracted labels, reference labels, and original sample indices.
These are also inputs for the density/alluvial displays in Fig. 2 and Fig. C.1.
After the adaptive analysis, `python -m src.adaptive_figures --output results`
reconstructs `results/figures/figure2.pdf` and `figureC1.pdf`. The renderer
recomputes the order parameters from the seed-1103 phase trajectory and
checks the initial-group counts, focal-group redistribution, and ribbon flows.
For the published example use the first five selected peaks of run 1; the two
reference populations occupy columns 0:50 and 50:100. Colors in an alluvial plot
must retain the initial reference group of each fixed ID. Core labels themselves
are snapshot-local and must not be treated as identities across observations.

`summary.json` contains these results together with complete initial-path nodes,
trajectories and initial-member histories. All oscillator IDs in history outputs
are 1-based. The codes are 1 (path core), 2 (other core), 0 (BG), and -1 (U).
This model has no unavailable phases. An absent common initial member does not
imply that all members are novel: endpoint occupancy and the histories reveal
returns. Links between pulse peaks do not establish uninterrupted phase
concentration during the intervals between the selected observations.

## Optional simulation from initial conditions

`src/adaptive_model.cpp` preserves the numerical right-hand side and fixed-step
classical RK4 scheme used for the archived trajectories. Its only source-level
portability change is the shared-library export macro. The model is

    d(phi_i)/dt = -(1/N) sum_{j != i} w_ij sin(phi_i - phi_j + alpha)
    d(w_ij)/dt  = -epsilon_ij [sin(phi_i - phi_j + beta_j) + w_ij]

with N=100, alpha=0.32*pi, beta_j=0.41*pi for both populations,
epsilon_ij=0.01 within a population and 0.1 between populations, and no self
coupling. A zero common natural frequency is used in the rotating frame. The
generator is NumPy `default_rng(seed)`, drawing all initial phases uniformly on
[-pi,pi), then all initial weights uniformly on [-1,1), with the diagonal reset
to zero. RK4 has h=0.2 and stores phases every 2 time units until 20000.

Install a GNU-compatible C++ compiler separately to run, for example:

    python -m src.simulate_adaptive --seed 1103 --output results/resimulation --archival-flags

Repeat for seeds 1104 and 1105. This is optional and can be substantially more
expensive than the archived-input analysis. The original Windows build used
g++ with `-O3 -march=native -ffast-math -shared`. The optional flag above restores
the numerical optimization flags; the default omits `-march=native` and
`-ffast-math` for portability. On non-Windows systems `-fPIC` is added. No DLL or
executable is distributed. A new compiler/library/optimization combination may
produce a different long chaotic trajectory. The archived publication inputs
and their hashes therefore remain available for exact result verification.
Use `--duration 2` as a short compilation/integration smoke check.
