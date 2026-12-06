"""Recompute the five SCN membership analyses from phase inputs.

This module extracts and summarizes membership. The distance analysis uses its baseline labels in src.scn_distance.
Run from the package root with ``python -m src.scn --output results/scn``.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import core

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "scn"
KDE_SETTINGS = (("baseline", 18., .5), ("kappa12", 12., .5),
                ("kappa27", 27., .5), ("eta04", 18., .4),
                ("eta06", 18., .6))
EXPECTED = ((300, 291, 199, 33, 8, 60, 0, 48, 3),
            (209, 209, 141, 30, 0, 35, 3, 37, 1),
            (279, 240, 194, 32, 0, 53, 0, 14, 0),
            (149, 132, 64, 21, 12, 13, 39, 10, 25),
            (133, 163, 78, 22, 19, 7, 7, 12, 32))
EXPECTED_FIELDS = ("initial", "final", "continuous", "bg_return", "u_only_return",
                   "final_bg", "final_u", "new_from_bg", "new_from_u")


def _write_csv(path, rows):
    rows = list(rows)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _successors(labels, overlap):
    """Mutual unique greatest shared-ID count and two-sided size threshold."""
    successors = {}
    for q in range(len(labels) - 1):
        left = [int(g) for g in np.unique(labels[q]) if g > 0]
        right = [int(g) for g in np.unique(labels[q + 1]) if g > 0]
        if not left or not right:
            continue
        flow = np.array([[np.count_nonzero((labels[q] == g) &
                                          (labels[q + 1] == h)) for h in right]
                         for g in left])
        for i, g in enumerate(left):
            choices = np.flatnonzero(flow[i] == flow[i].max())
            if len(choices) != 1:
                continue
            j = int(choices[0])
            count = int(flow[i, j])
            if (count > 0 and count == flow[:, j].max()
                    and np.count_nonzero(flow[:, j] == count) == 1
                    and count >= overlap * np.count_nonzero(labels[q] == g)
                    and count >= overlap * np.count_nonzero(labels[q + 1] == right[j])):
                successors[q, g] = (q + 1, right[j])
    return successors


def summarize(labels, times, recording, overlap=.5):
    """Follow the largest first-node core; keep its initial denominator fixed."""
    labels, times = np.asarray(labels), np.asarray(times, dtype=float)
    if labels.ndim != 2 or len(times) != len(labels) or np.any(np.diff(times) <= 0):
        raise ValueError("Expected labels[observation, ID] with increasing times")
    groups, counts = np.unique(labels[0][labels[0] > 0], return_counts=True)
    if len(groups) == 0:
        raise ValueError(f"{recording}: no initial core")
    start = int(groups[np.argmax(counts)])
    successors = _successors(labels, overlap)
    nodes = [(0, start)]
    while nodes[-1] in successors:
        nodes.append(successors[nodes[-1]])
    in_path = np.array([labels[q] == g for q, g in nodes])
    observed = np.array([labels[q] >= 0 for q, _ in nodes])
    bg = np.array([labels[q] == 0 for q, _ in nodes])
    initial, final = in_path[0], in_path[-1]
    continuous = in_path.all(axis=0)
    ever_bg = bg.any(axis=0)
    ever_u = (~observed).any(axis=0)
    n0 = int(initial.sum())
    common = np.logical_and.accumulate(in_path[:, initial], axis=0)
    current = in_path[:, initial].sum(axis=1)
    persistent = common.sum(axis=1)
    # An independent intersection expression checks every point in P(t).
    np.testing.assert_array_equal(persistent, [in_path[:q + 1, initial].all(axis=0).sum()
                                               for q in range(len(nodes))])
    row = dict(recording=recording, initial=n0, final=int(final.sum()),
               continuous=int((initial & continuous).sum()),
               bg_return=int((initial & final & ever_bg).sum()),
               u_only_return=int((initial & final & ever_u & ~ever_bg).sum()),
               final_bg=int((initial & bg[-1]).sum()),
               final_u=int((initial & ~observed[-1]).sum()),
               new_from_bg=int((~initial & final & bg[0]).sum()),
               new_from_u=int((~initial & final & ~observed[0]).sum()),
               endpoint_shared=int((initial & final).sum()),
               duration_h=float(times[nodes[-1][0]] - times[0]),
               observations=len(nodes),
               reaches_right_boundary=bool(nodes[-1][0] == len(times) - 1))
    row.update(final_persistent_fraction=row["continuous"] / n0,
               endpoint_shared_fraction=row["endpoint_shared"] / n0,
               net_size_change=row["final"] - n0,
               endpoint_exchange=n0 + row["final"] - 2 * row["endpoint_shared"])
    # Every SCN result reported here has one positive core per observation.
    # This guarantees the five initial-cohort categories below are exhaustive.
    if not all(np.unique(x[x > 0]).tolist() == [1] for x in labels):
        raise AssertionError("SCN-only summary expects exactly one core at every observation")
    assert sum(row[k] for k in ("continuous", "bg_return", "u_only_return", "final_bg", "final_u")) == n0
    assert row["continuous"] + row["bg_return"] + row["u_only_return"] == row["endpoint_shared"]
    assert row["endpoint_shared"] + row["new_from_bg"] + row["new_from_u"] == row["final"]
    trajectory = [dict(recording=recording, time_after_wash_h=float(times[q]),
                       elapsed_h=float(times[q] - times[0]), core=int(g),
                       core_size=int(in_path[j].sum()), initial_size=n0,
                       initial_current=int(current[j]), persistent=int(persistent[j]),
                       current_fraction=float(current[j] / n0),
                       persistent_fraction=float(persistent[j] / n0))
                  for j, (q, g) in enumerate(nodes)]
    histories = []
    last_labels = labels[nodes[-1][0]]
    for i in range(labels.shape[1]):
        if initial[i]:
            category = ("continuous" if continuous[i] else
                        "bg_return" if final[i] and ever_bg[i] else
                        "u_only_return" if final[i] else
                        "final_bg" if last_labels[i] == 0 else "final_u")
        elif final[i]:
            category = "new_from_bg" if labels[0, i] == 0 else "new_from_u"
        else:
            category = "outside_both_endpoint_cores"
        histories.append(dict(recording=recording, cell_id_1based=i + 1,
                              initial_label=int(labels[0, i]), final_label=int(last_labels[i]),
                              category=category, ever_bg=bool(ever_bg[i]), ever_u=bool(ever_u[i])))
    return row, trajectory, histories


def run(output: Path, sensitivity=True):
    """Write baseline results, optional five-setting sensitivity and checks.

    Returns a JSON-serializable dictionary. The packaged baseline labels are
    reference outputs, never substituted for extraction from theta and valid.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    baseline, trajectories, histories, variants, checks = [], [], [], [], []
    for index in range(1, 6):
        name = f"SCN{index}"
        with np.load(DATA / f"{name}.npz") as saved:
            theta, valid = saved["theta"], saved["valid"]
            times, expected_labels = saved["after_wash"], saved["expected_labels"]
        np.testing.assert_array_equal(times, np.arange(24., 121.))
        settings = KDE_SETTINGS if sensitivity else KDE_SETTINGS[:1]
        for setting, kappa, eta in settings:
            labels = np.array([core.extract(th, mask, kappa=kappa, branch_fraction=eta)
                               for th, mask in zip(theta, valid)])
            row, curve, member_rows = summarize(labels, times, name)
            row.update(setting=setting, kappa=kappa, eta=eta, overlap=.5, step_h=1)
            variants.append(row.copy())
            if setting != "baseline":
                np.savez_compressed(output / f"{name}_{setting}_labels.npz", labels=labels, after_wash=times)
            if setting == "baseline":
                np.testing.assert_array_equal(labels, expected_labels)
                assert tuple(row[k] for k in EXPECTED_FIELDS) == EXPECTED[index - 1]
                baseline.append(row.copy())
                trajectories.extend(curve)
                histories.extend(member_rows)
                for cutoff in (.4, .6):
                    alt, _, _ = summarize(labels, times, name, overlap=cutoff)
                    checks.append(dict(recording=name, check=f"overlap_{cutoff:g}",
                                       same_duration=alt["duration_h"] == row["duration_h"],
                                       same_continuous=alt["continuous"] == row["continuous"],
                                       **{k: alt[k] for k in ("duration_h", "continuous", "bg_return", "u_only_return")}))
                alt, _, _ = summarize(labels[::2], times[::2], name)
                checks.append(dict(recording=name, check="step_2h",
                                   same_duration=alt["duration_h"] == row["duration_h"],
                                   same_continuous=alt["continuous"] == row["continuous"],
                                   **{k: alt[k] for k in ("duration_h", "continuous", "bg_return", "u_only_return")}))
                np.savez_compressed(output / f"{name}_baseline_labels.npz", labels=labels, after_wash=times)
        print(f"{name}: reconstructed {len(settings)} KDE settings", flush=True)
    _write_csv(output / "baseline_summary.csv", baseline)
    _write_csv(output / "trajectories.csv", trajectories)
    _write_csv(output / "cell_histories.csv", histories)
    _write_csv(output / "link_and_sampling_checks.csv", checks)
    if sensitivity:
        _write_csv(output / "sensitivity_by_setting.csv", variants)
        ranges = []
        for row in baseline:
            selected = [v for v in variants if v["recording"] == row["recording"]]
            result = dict(recording=row["recording"])
            for key in ("duration_h", "final_persistent_fraction", "endpoint_shared_fraction", "net_size_change", "endpoint_exchange"):
                result[key + "_min"] = min(v[key] for v in selected)
                result[key + "_max"] = max(v[key] for v in selected)
            assert all(v["duration_h"] == 96 and v["continuous"] < v["endpoint_shared"]
                       and v["endpoint_exchange"] > abs(v["net_size_change"]) for v in selected)
            ranges.append(result)
        _write_csv(output / "sensitivity_ranges.csv", ranges)
    assert all(r["same_duration"] and r["same_continuous"] for r in checks)
    receipt = dict(baseline_reextraction_exact=True, baseline_counts_match_manuscript=True,
                   baseline_recordings=5, setting_combinations=len(variants),
                   all_baseline_paths_span_96_h=all(r["duration_h"] == 96 for r in baseline),
                   link_threshold_and_sampling_checks=checks,
                   scope="Membership summaries from fixed Hilbert phase inputs")
    (output / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "scn")
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps(run(args.output, sensitivity=not args.baseline_only), indent=2))
