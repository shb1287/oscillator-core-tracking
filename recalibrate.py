"""Independently rebuild the archived uniform-phase prominence cutoffs."""
from pathlib import Path
import argparse
import json
import numpy as np
from src import core


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).parent / 'results' / 'recalibration')
    args = parser.parse_args()
    reference_dir = core.HERE
    args.output.mkdir(parents=True, exist_ok=True)
    if list(args.output.glob('null*.json')):
        parser.error('Choose an empty output folder; existing tables must not substitute for fresh calibration.')
    core.HERE = args.output
    checks = {}
    for kappa in (12., 18., 27.):
        rebuilt = core.calibrate(nmax=800, draws=1024, kappa=kappa, seed=20261103)
        original = json.loads((reference_dir / f'null_k{kappa:g}_G720_B1024_seed20261103.json').read_text())
        a = np.array([rebuilt['thresholds'][str(n)] for n in range(3, 801)])
        b = np.array([original['thresholds'][str(n)] for n in range(3, 801)])
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-12)
        checks[str(kappa)] = float(np.max(abs(a - b)))
    (args.output / 'verification.json').write_text(json.dumps(checks, indent=2) + '\n')
    print('Fresh calibration agrees with archived tables:', checks)
