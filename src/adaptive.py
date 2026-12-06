"""Reproduce the adaptive-model measurements from archived trajectories.

The raw phase trajectories, rather than archived core labels, are the analysis
inputs. Archived labels are used only for a regression comparison. All core
extraction is pooled over the 100 oscillator phases. Relative-phase reference
groups are defined separately within the two fixed populations of 50.
"""
from pathlib import Path
import argparse
import csv
import json

import numpy as np
from scipy.signal import find_peaks

from . import core

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "adaptive"
SEEDS = (1103, 1104, 1105)
EXPECTED_PATHS = [(1620, 3), (1188, 11), (0, 25), (0, 16),
                  (0, 21), (1386, 10), (1674, 6), (5378, 0),
                  (454, 14), (852, 8), (0, 27), (0, 24)]


def _write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def selected_peaks(times, theta):
    """Original observation selection; distance=100 stored samples = 200 time units."""
    r2 = abs(np.exp(2j * theta).reshape(-1, 2, 50).mean(axis=2))
    peaks, _ = find_peaks(r2.mean(axis=1), distance=100, prominence=.1)
    peaks = peaks[(r2[peaks].min(axis=1) > .9) & (times[peaks] > 1000)]
    return peaks, r2


def relative_phase_reference(theta):
    first = 1 + (np.cos(theta[:, :50] - theta[:, [0]]) < 0)
    second = 3 + (np.cos(theta[:, 50:] - theta[:, [50]]) < 0)
    return np.column_stack((first, second))


def pair_counts(labels, reference, population):
    """Within-population unordered pairs, repeated over successive pulse intervals."""
    left, right = np.triu_indices(50, k=1)
    left += 50 * (population - 1)
    right += 50 * (population - 1)
    a, b = labels[:, left], labels[:, right]
    in_core = (a > 0) & (b > 0)
    eligible = in_core[:-1] & in_core[1:]
    kde_event = (a == b)[1:].astype(int) - (a == b)[:-1].astype(int)
    same_ref = reference[:, left] == reference[:, right]
    same_kde = a == b
    # An unchanged relation could hide two incorrect endpoint assignments.
    # Compare co-membership itself at both eligible endpoints (Appendix C).
    for endpoint in (slice(None, -1), slice(1, None)):
        np.testing.assert_array_equal(same_kde[endpoint][eligible],
                                      same_ref[endpoint][eligible])
    ref_event = same_ref[1:].astype(int) - same_ref[:-1].astype(int)
    matched = kde_event == ref_event
    counts = {"all_pairs": int(eligible.size), "eligible": int(eligible.sum()),
              "matched": int((eligible & matched).sum())}
    for name, event in (("split", -1), ("reunion", 1), ("unchanged", 0)):
        counts[name] = int((eligible & (ref_event == event)).sum())
        counts[name + "_matched"] = int((eligible & matched & (ref_event == event)).sum())
    return counts


def initial_path(labels, times, group, run, seed, overlap=.5):
    """Follow the unique mutual-largest shared-ID match, with two-sided overlap."""
    nodes = [(0, int(group))]
    while nodes[-1][0] < len(labels) - 1:
        q, g = nodes[-1]
        left = np.unique(labels[q][labels[q] > 0])
        right = np.unique(labels[q + 1][labels[q + 1] > 0])
        if not right.size:
            break
        flow = np.array([[int(((labels[q] == a) & (labels[q + 1] == b)).sum())
                          for b in right] for a in left])
        i = int(np.flatnonzero(left == g).item())
        candidates = np.flatnonzero(flow[i] == flow[i].max())
        if len(candidates) != 1:
            break
        j = int(candidates.item())
        shared = int(flow[i, j])
        if (shared <= 0 or shared != flow[:, j].max()
                or np.count_nonzero(flow[:, j] == shared) != 1
                or shared < overlap * np.count_nonzero(labels[q] == g)
                or shared < overlap * np.count_nonzero(labels[q + 1] == right[j])):
            break
        nodes.append((q + 1, int(right[j])))

    ids = np.flatnonzero(labels[0] == group)
    states = np.array([np.where(labels[q, ids] == g, 1,
                               np.where(labels[q, ids] == 0, 0,
                                        np.where(labels[q, ids] < 0, -1, 2)))
                       for q, g in nodes])
    in_path = states == 1
    current = in_path.sum(axis=1)
    persistent = np.logical_and.accumulate(in_path, axis=0).sum(axis=1)
    for k in range(len(nodes)):
        expected = sum(all(labels[q, identifier] == g
                           for q, g in nodes[:k + 1]) for identifier in ids)
        assert int(persistent[k]) == expected
    trajectory = [dict(index=q, time=float(times[q]), elapsed=float(times[q] - times[0]),
                       core_id=g, core_size=int((labels[q] == g).sum()),
                       initial_current=int(current[k]), persistent=int(persistent[k]),
                       current_fraction=float(current[k] / len(ids)),
                       persistent_fraction=float(persistent[k] / len(ids)))
                  for k, (q, g) in enumerate(nodes)]
    histories = [dict(oscillator_id=int(identifier + 1),
                      continuous=bool(in_path[:, j].all()),
                      ever_BG=bool((states[:, j] == 0).any()),
                      ever_other_core=bool((states[:, j] == 2).any()),
                      ever_U=bool((states[:, j] == -1).any()),
                      final_state=int(states[-1, j]))
                 for j, identifier in enumerate(ids)]
    return dict(run=run, seed=seed, initial_core=int(group), initial_size=len(ids),
                duration=float(times[nodes[-1][0]] - times[0]), observations=len(nodes),
                persistent=int(persistent[-1]),
                persistent_fraction=float(persistent[-1] / len(ids)),
                endpoint_shared=int(current[-1]),
                endpoint_shared_fraction=float(current[-1] / len(ids)),
                right_boundary=bool(nodes[-1][0] == len(times) - 1),
                singleton=bool(len(nodes) == 1), nodes=nodes,
                trajectory=trajectory, initial_member_histories=histories)


def run(output: Path):
    """Recompute Section 3 and Appendix C, returning the JSON-compatible summary."""
    out = Path(output) / "adaptive"
    out.mkdir(parents=True, exist_ok=True)
    totals = {pop: {} for pop in (1, 2)}
    paths, runs, pulse_rows = [], [], []
    for run_index, seed in enumerate(SEEDS, 1):
        name = f"adaptive_b0.41_0.41_seed{seed}_T20000_h0.20.npz"
        with np.load(DATA / name) as z:
            times, theta = z["times"], z["theta"]
        peaks, r2 = selected_peaks(times, theta)
        phase = theta[peaks]
        labels = np.array([core.extract(row) for row in phase])
        reference = relative_phase_reference(phase)
        with np.load(DATA / f"adaptive_peak_labels_seed{seed}.npz") as archived:
            np.testing.assert_array_equal(peaks, archived["indices"])
            np.testing.assert_array_equal(times[peaks], archived["times"])
            np.testing.assert_array_equal(reference, archived["reference_labels"])
            np.testing.assert_array_equal(labels, archived["labels"])
        for pop in (1, 2):
            counts = pair_counts(labels, reference, pop)
            for field, value in counts.items():
                totals[pop][field] = totals[pop].get(field, 0) + value
        for group in np.unique(labels[0][labels[0] > 0]):
            paths.append(initial_path(labels, times[peaks], group, run_index, seed))
        for k, q in enumerate(peaks):
            pulse_rows.append(dict(run=run_index, seed=seed, sample_index=int(q),
                                   time=float(times[q]), R2_population1=float(r2[q, 0]),
                                   R2_population2=float(r2[q, 1]),
                                   core_count=int(labels[k].max())))
        np.savez_compressed(out / f"run{run_index}_cores.npz", times=times[peaks],
                            phase=phase, labels=labels, reference_labels=reference,
                            sample_indices=peaks)
        runs.append(dict(run=run_index, seed=seed, selected_peaks=len(peaks),
                         archived_selection_and_labels_match=True))
    assert sum(r["selected_peaks"] for r in runs) == 97
    intervals = sum(r["selected_peaks"] - 1 for r in runs)
    assert intervals == 94
    assert [(r["duration"], r["persistent"]) for r in paths] == EXPECTED_PATHS
    assert sum(r["singleton"] for r in paths) == 5
    expected = {1: (102841, 25942, 25943, 50956),
                2: (101266, 25536, 25554, 50176)}
    pair_rows, eligibility_rows = [], []
    for pop, counts in totals.items():
        assert counts["all_pairs"] == intervals * (50 * 49 // 2) == 115150
        assert tuple(counts[k] for k in ("eligible", "split", "reunion", "unchanged")) == expected[pop]
        assert counts["matched"] == counts["eligible"]
        pair_rows.append(dict(population=pop, **counts,
                              eligible_percent=100 * counts["eligible"] / counts["all_pairs"],
                              agreement_percent=100 * counts["matched"] / counts["eligible"]))
        eligibility_rows.append(dict(population=pop, all_comparisons=counts["all_pairs"],
                                     excluded_BG=counts["all_pairs"] - counts["eligible"],
                                     eligible=counts["eligible"]))
    combined = {k: sum(row[k] for row in eligibility_rows)
                for k in ("all_comparisons", "excluded_BG", "eligible")}
    eligibility_rows.append(dict(population="Both", **combined))
    for row in eligibility_rows:
        row["eligible_percent"] = round(100 * row["eligible"] / row["all_comparisons"], 2)
    assert [row["excluded_BG"] for row in eligibility_rows] == [12309, 13884, 26193]
    assert [row["eligible_percent"] for row in eligibility_rows] == [89.31, 87.94, 88.63]
    longest = max(paths, key=lambda p: (p["duration"], -p["run"], -p["initial_core"]))
    assert (longest["run"], longest["initial_core"], longest["duration"],
            longest["observations"], longest["initial_size"],
            longest["persistent"], longest["endpoint_shared"]) == (2, 4, 5378, 10, 21, 0, 9)
    assert all(h["ever_other_core"] for h in longest["initial_member_histories"])
    assert next(i for i, node in enumerate(longest["trajectory"], 1)
                if node["persistent"] == 0) == 5
    _write_csv(out / "selected_peaks.csv", pulse_rows)
    _write_csv(out / "reference_validation.csv", pair_rows)
    _write_csv(out / "supplement_table_S1.csv", eligibility_rows)
    _write_csv(out / "initial_paths.csv", [{k: v for k, v in p.items()
                                           if k not in ("nodes", "trajectory", "initial_member_histories")}
                                          for p in paths])
    _write_csv(out / "longest_path_trajectory.csv", longest["trajectory"])
    _write_csv(out / "longest_path_initial_histories.csv", longest["initial_member_histories"])
    summary = dict(runs=runs, reference_validation=pair_rows, initial_paths=paths,
                   longest_initial_path=longest,
                   interpretation={"sampling": "Selected pulse peaks; no between-peak persistence is asserted.",
                                   "path_duration": "Last observed linked node minus first observed node.",
                                   "P_denominator": "The fixed initial core size.",
                                   "reference_eligibility": "Both oscillators assigned to a KDE core at both compared peaks.",
                                   "history_codes": {"-1": "U", "0": "BG", "1": "path core", "2": "other core"}})
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    summary = run(args.output)
    print(json.dumps(dict(runs=summary["runs"], validation=summary["reference_validation"],
                          longest_duration=summary["longest_initial_path"]["duration"]), indent=2))
