"""Regression against values reported in the manuscript, not regenerated targets."""
from pathlib import Path
import csv
import json
from decimal import Decimal, ROUND_HALF_UP
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def verify_results(output, sensitivity=True):
    output = Path(output)
    expected = json.loads((ROOT / 'expected' / 'manuscript.json').read_text())
    rows = list(csv.DictReader((output / 'scn' / 'baseline_summary.csv').open()))
    for row, target in zip(rows, expected['scn_baseline']):
        assert row['recording'] == target['recording']
        for key, value in target.items():
            if key != 'recording':
                assert float(row[key]) == value, (row['recording'], key, row[key], value)
    assert len(rows) == 5
    if sensitivity:
        ranges = list(csv.DictReader((output / 'scn' / 'sensitivity_ranges.csv').open()))
        for row, target in zip(ranges, expected['appendix_b']):
            for field, values in target.items():
                if field == 'recording':
                    assert row[field] == values
                    continue
                computed = [float(row[field + '_min']), float(row[field + '_max'])]
                if field.endswith('_fraction'):
                    computed = [float(Decimal(str(100 * x)).quantize(Decimal('0.1'), rounding=ROUND_HALF_UP)) for x in computed]
                np.testing.assert_allclose(computed, values, rtol=0, atol=1e-10)
        assert len(ranges) == 5
    # Adaptive checks (all initial paths, longest path, population-specific pair
    # outcomes) are performed directly by adaptive.run against fixed references.
    return dict(scn_baseline_exact=True, appendix_b_exact=sensitivity,
                source='expected/manuscript.json; adaptive.run fixed reference checks')
