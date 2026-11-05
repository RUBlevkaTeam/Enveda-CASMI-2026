"""Mass weights: bin shares equal the target, an empty target bin is dropped, ranks stop at 25."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import offline_mass_anchor as oma


def test_weights_reach_target():
    mass = np.array([100.0, 300.0, 300.0, 400.0, 600.0, 800.0])
    target = np.array([0.1, 0.2, 0.3, 0.3, 0.1])
    w = oma.mol_weights(mass, target)
    assert np.allclose(np.bincount(np.digitize(mass, oma.BINS) - 1, weights=w, minlength=5), target)


def test_empty_bin_renormalised():
    w = oma.mol_weights(np.array([100.0, 900.0]), np.array([0.5, 0.25, 0.0, 0.0, 0.25]))
    assert np.allclose(w, [2 / 3 * 1.0 + 0.0, 1 / 3]) and abs(w.sum() - 1) < 1e-12


def test_rank_of_stops_at_25():
    assert oma.rank_of(["a", "b"], "b") == 2 and oma.rank_of(["x"] * 25 + ["a"], "a") == 0
