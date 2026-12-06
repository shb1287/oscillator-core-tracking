"""Small scientific checks for moment identities and participation semantics."""
import numpy as np
from scipy.special import iv
from src import core
from src.scn import _successors, summarize
from src.adaptive import initial_path


def main():
    theta = np.array([-3.1, -.5, .2, .4, 1.7])
    f = core.density(theta)
    step = 2 * np.pi / core.GRID
    np.testing.assert_allclose(f.sum() * step, 1, atol=1e-13, rtol=0)
    for ell in (1, 2, 3):
        moment = (np.exp(1j * ell * core.GRID_X) * f).sum() * step
        reference = iv(ell, 18) / iv(0, 18) * np.exp(1j * ell * theta).mean()
        np.testing.assert_allclose(moment, reference, atol=1e-13, rtol=0)
    np.testing.assert_array_equal(core.extract([0., np.nan]), [0, -1])
    # Numeric labels are snapshot-local: tied overlaps must not create a path.
    assert _successors(np.array([[1, 1, 2, 2], [1, 2, 1, 2]]), .5) == {}
    labels = np.array([[1, 1, 1, 0], [1, 1, 0, 1], [1, 0, 1, 1]])
    row, curve, _ = summarize(labels, [0, 1, 2], 'synthetic')
    assert row['continuous'] == 1 and row['endpoint_shared'] == 2
    assert row['bg_return'] == 1 and row['duration_h'] == 2
    labels = np.array([[1, 1, 1, 0], [1, 1, -1, 1], [1, 1, 1, 0]])
    row, _, _ = summarize(labels, [0, 1, 2], 'synthetic')
    assert row['continuous'] == 2 and row['u_only_return'] == 1 and row['bg_return'] == 0
    labels = np.array([[1, 1, 1], [0, 0, 0]])
    row = initial_path(labels, np.array([0, 1]), group=1, run=0, seed=0)
    assert row['duration'] == 0 and row['persistent'] == 3 and row['observations'] == 1
    print('Moment identities, tied links, BG returns, U-only interruptions and singleton spans passed.')


if __name__ == '__main__':
    main()
