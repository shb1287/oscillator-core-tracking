"""Recompute Table 2 and the phase-availability comparison in Section 4.2.

After running the baseline SCN analysis, run
`python -m src.scn_intervals --scn-dir results/scn` from the package root.
"""
import argparse
from pathlib import Path

import numpy as np

from . import scn


# Percentages printed in Table 2, ordered by the starting hour of each interval.
TABLE_2 = {
    "SCN1": [84.0, 90.1, 89.5, 96.0],
    "SCN2": [85.6, 92.9, 92.9, 93.0],
    "SCN3": [88.2, 90.1, 92.6, 92.9],
    "SCN4": [58.4, 86.5, 91.5, 77.1],
    "SCN5": [69.9, 88.0, 96.4, 97.1],
}


def summarize(recording, labels, hours):
    """Count uninterrupted membership in each interval's own starting cohort."""
    np.testing.assert_array_equal(hours, np.arange(24, 121))
    if labels.ndim != 2 or len(labels) != len(hours):
        raise ValueError(f"{recording}: expected an hourly label vector for every cell")
    # Each explant has a single core at each observation and all 96 links
    # pass the overlap rule. Code 0 denotes observed background and -1 missing phase.
    if not np.isin(labels, [-1, 0, 1]).all():
        raise ValueError(f"{recording}: labels outside the one-core SCN convention")
    links = scn._successors(labels, 0.5)
    if not all(links.get((i, 1)) == (i + 1, 1) for i in range(len(hours) - 1)):
        raise ValueError(f"{recording}: the baseline path does not span the analysis window")

    rows = []
    for start in (24, 48, 72, 96):
        interval = labels[(hours >= start) & (hours <= start + 24)]
        cohort = interval[:, interval[0] == 1]
        persistent = int((cohort == 1).all(axis=0).sum())
        visited_bg = (cohort == 0).any(axis=0)
        visited_u = (cohort == -1).any(axis=0)
        observed = int((~visited_u).sum())
        initial = cohort.shape[1]
        rows.append(dict(
            recording=recording, start_h=start, end_h=start + 24,
            observations=len(interval), start_core=initial, persistent=persistent,
            persistent_pct=100.0 * persistent / initial,
            valid_throughout=observed, persistent_pct_valid_throughout=100.0 * persistent / observed,
            interrupted_bg_only=int((visited_bg & ~visited_u).sum()),
            interrupted_u_only=int((~visited_bg & visited_u).sum()),
            interrupted_bg_and_u=int((visited_bg & visited_u).sum()),
        ))
    return rows


def run(scn_dir):
    """Read the regenerated labels and write counts and percentages for 20 intervals."""
    scn_dir = Path(scn_dir)
    all_rows = []
    for recording, published in TABLE_2.items():
        with np.load(scn_dir / f"{recording}_baseline_labels.npz") as result:
            rows = summarize(recording, result["labels"], result["after_wash"])
        assert [round(row["persistent_pct"], 1) for row in rows] == published
        for row in rows:
            assert row["observations"] == 25
            assert row["start_core"] == (row["persistent"] + row["interrupted_bg_only"]
                                         + row["interrupted_u_only"] + row["interrupted_bg_and_u"])
            assert row["valid_throughout"] == row["persistent"] + row["interrupted_bg_only"]
        for key in ("persistent_pct", "persistent_pct_valid_throughout"):
            assert rows[0][key] < min(row[key] for row in rows[1:])
        if recording == "SCN3":
            assert all(row["interrupted_u_only"] == 0 for row in rows)
        if recording in {"SCN4", "SCN5"}:
            assert rows[0]["interrupted_u_only"] > 0
        if recording == "SCN4":
            for key, expected_gap in (("persistent_pct", 18.7), ("persistent_pct_valid_throughout", 6.9)):
                assert round(rows[-1][key] - rows[0][key], 1) == expected_gap
        all_rows.extend(rows)
    scn._write_csv(scn_dir / "table2_intervals.csv", all_rows)
    return {"table2_cells_verified": len(all_rows), "section_4_2_phase_availability_verified": True}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scn-dir", type=Path, default=Path("results/scn"))
    print(run(parser.parse_args().scn_dir))
