"""Reproduce Supplementary Tables S2–S4 and the two-hour spacing comparison.

From the package root: python -m src.scn_phase_control
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from . import core
from .scn import DATA, ROOT, _write_csv, summarize

COHORT_FIELDS = ("initial", "final", "final_bg", "final_u", "new_from_bg",
                 "new_from_u", "continuous", "bg_return", "u_only_return")
AGREEMENT_FIELDS = ("all_agree", "all_compared", "joint_agree", "joint_compared")
OVERLAP_FIELDS = ("minimum_shared_fraction", "minimum_size_bound")


def _check_table(rows, filename, keys, fields):
    """Compare each entry to the independently transcribed printed table."""
    with (ROOT / "expected" / filename).open(encoding="utf-8", newline="") as f:
        expected = list(csv.DictReader(f))
    assert len(rows) == len(expected), filename
    for row, reference in zip(rows, expected):
        assert all(row[k] == reference[k] for k in keys), (filename, row)
        for key in fields:
            if key in OVERLAP_FIELDS:
                assert f"{row[key]:.4f}" == reference[key], (reference, key, row[key])
            else:
                assert row[key] == int(reference[key]), (reference, key, row[key])


def _histories(labels, source):
    """Classify cells in the fixed initial Hilbert cohort, including time zero."""
    trace = labels[:, source]
    endpoint = trace[-1]
    has_bg = (trace == 0).any(axis=0)
    has_u = (trace < 0).any(axis=0)
    masks = ((trace > 0).all(axis=0), (endpoint > 0) & has_bg,
             (endpoint > 0) & ~has_bg & has_u, endpoint == 0, endpoint < 0)
    membership = np.stack(masks)
    assert np.all(membership.sum(axis=0) == 1)
    return np.argmax(membership, axis=0)


def _extract(phases, valid):
    return np.array([core.extract(theta, mask, kappa=18., branch_fraction=.5)
                     for theta, mask in zip(phases, valid)])


def _overlaps(name, labels, valid, times):
    occupied = labels > 0
    sizes = occupied.sum(axis=1)
    shared = (occupied[:-1] & occupied[1:]).sum(axis=1)
    union_valid = (valid[:-1] | valid[1:]).sum(axis=1)
    denominator = np.maximum(sizes[:-1], sizes[1:])
    observed = shared / denominator
    bound = np.maximum(0, sizes[:-1] + sizes[1:] - union_valid) / denominator
    assert np.all(observed >= bound) and np.all(bound > .5)
    links = [dict(recording=name, start_h=float(t1), end_h=float(t2),
                  first_size=int(a), second_size=int(b), valid_union=int(v),
                  shared=int(s), shared_fraction=float(o), size_bound=float(l))
             for t1, t2, a, b, v, s, o, l in zip(times[:-1], times[1:],
                 sizes[:-1], sizes[1:], union_valid, shared, observed, bound)]
    return dict(recording=name, minimum_shared_fraction=float(observed.min()),
                minimum_size_bound=float(bound.min())), links


def run(output: Path, baseline_dir: Path | None = None):
    """Read full-support phase inputs; optionally reuse freshly reconstructed Hilbert labels."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cohort, agreement, overlaps, links, spacing = [], [], [], [], []
    for index in range(1, 6):
        name = f"SCN{index}"
        with np.load(DATA / f"{name}.npz") as data:
            times = data["after_wash"]
            hv, pv = data["valid"], data["peak_valid"]
            if baseline_dir is None:
                h = _extract(data["theta"], hv)
            else:
                with np.load(Path(baseline_dir) / f"{name}_baseline_labels.npz") as baseline:
                    np.testing.assert_array_equal(baseline["after_wash"], times)
                    h = baseline["labels"]
            p = _extract(data["peak_theta"], pv)
            np.testing.assert_array_equal(h, data["expected_labels"])
        np.testing.assert_array_equal(h >= 0, hv)
        np.testing.assert_array_equal(p >= 0, pv)
        np.testing.assert_array_equal(times, np.arange(24., 121.))

        for label, arr in (("H", h), ("P", p)):
            summary, _, _ = summarize(arr, times, name)
            assert summary["reaches_right_boundary"] and summary["duration_h"] == 96
            cohort.append(dict(recording=name, phase=label,
                               **{k: summary[k] for k in COHORT_FIELDS}))
        source = np.flatnonzero(h[0] > 0)
        hourly = _histories(h, source)
        agree = hourly == _histories(p, source)
        joint = (hv[:, source] & pv[:, source]).all(axis=0)
        agreement.append(dict(recording=name, all_agree=int(agree.sum()),
            all_compared=len(source), joint_agree=int(agree[joint].sum()),
            joint_compared=int(joint.sum()), all_agreement_percent=100 * agree.mean(),
            joint_agreement_percent=100 * agree[joint].mean()))

        minimum, per_link = _overlaps(name, h, hv, times)
        overlaps.append(minimum)
        links.extend(per_link)
        every_two = _histories(h[::2], source)
        np.testing.assert_array_equal(hourly == 0, every_two == 0)
        changed = (hourly != every_two)
        bg_to_u = (hourly == 1) & (every_two == 2)
        spacing.append(dict(recording=name, continuous_same_IDs=True,
            continuous=int((hourly == 0).sum()), hourly_bg_returns=int((hourly == 1).sum()),
            two_hour_bg_returns=int((every_two == 1).sum()), hourly_u_only=int((hourly == 2).sum()),
            two_hour_u_only=int((every_two == 2).sum()), changed_histories=int(changed.sum()),
            bg_to_u_only=int(bg_to_u.sum()),
            bg_to_u_only_cell_ids_1based=" ".join(str(i + 1) for i in source[bg_to_u])))
        np.savez_compressed(output / f"{name}_control_labels.npz",
                            hilbert_full=h, peak_full=p, after_wash=times)
        print(f"{name}: Hilbert and peak histories compared", flush=True)

    _check_table(cohort, "supplement_table_S2.csv", ("recording", "phase"), COHORT_FIELDS)
    _check_table(agreement, "supplement_table_S3.csv", ("recording",), AGREEMENT_FIELDS)
    _check_table(overlaps, "supplement_table_S4.csv", ("recording",), OVERLAP_FIELDS)
    last = spacing[-1]
    assert tuple(last[k] for k in ("changed_histories", "bg_to_u_only", "hourly_bg_returns",
        "two_hour_bg_returns", "hourly_u_only", "two_hour_u_only")) == (2, 2, 22, 20, 19, 21)
    for filename, rows in (("table_S2_phase_cohorts", cohort), ("table_S3_history_agreement", agreement),
                           ("table_S4_adjacent_overlap", overlaps), ("hourly_overlap", links),
                           ("two_hour_spacing", spacing)):
        _write_csv(output / (filename + ".csv"), rows)
    receipt = dict(S2_cohort_rows=10, S3_history_agreement_rows=5, S4_minimum_overlap_rows=5,
                   hourly_links_checked=len(links), continuous_IDs_match_at_two_hours=True,
                   SCN5_BG_return_to_U_only_cells=last["bg_to_u_only"])
    (output / "verification.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
    return receipt


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "scn_phase_control")
    args = parser.parse_args()
    print(json.dumps(run(args.output), indent=2))
