"""Independent small checks of auxiliary lifting and constraint diagnostics."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest
from scipy.sparse import csr_matrix

spec = importlib.util.spec_from_file_location('investigation',
    Path(__file__).resolve().parents[1]/'scripts/investigate_melanoma_fluxes.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


@pytest.mark.parametrize('implementation', ['upstream', 'rebuild'])
def test_lift_score_matches_weighted_cfr(implementation):
    flux = np.array([.001, -.003, .0002, -2., 4.])
    on, off, pfba = np.array([0, 1, 2]), np.array([3]), np.array([0, 1, 2, 4])
    lifted = module.canonical_lift(flux, implementation, on, off, pfba)
    if implementation == 'upstream':
        weights = np.r_[np.zeros(5), np.full(6, .01), np.full(2, -.01), np.full(8, -1e-6)]
        np.testing.assert_array_equal(lifted[5:11], [1, 0, 0, 1, 0, 0])
        np.testing.assert_array_equal(lifted[11:13], [2, 0])
    else:
        weights = np.r_[np.zeros(5), np.full(6, .01), -.01, np.full(4, -1e-6)]
        np.testing.assert_array_equal(lifted[5:11], [1, 0, 0, 0, 1, 0])
    assert weights @ lifted == pytest.approx(.02 - .02 - 1e-6*4.0042, abs=1e-15)


def test_constraint_senses_and_bounds():
    result = module.violations(csr_matrix(np.eye(3)), np.array([2., 0., -3.]),
        np.array(['<', '>', '=']), np.array([1., 2., -1.]),
        np.array([-2., -2., -2.]), np.ones(3))
    assert result == dict(constraint_violation=2., bound_violation=1.)


def test_activity_tolerance_is_explicit():
    flux = np.array([.001-5e-8])
    indices, empty = np.array([0]), np.array([], dtype=int)
    assert module.canonical_lift(flux, 'rebuild', indices, empty, empty)[1] == 1
    assert module.canonical_lift(flux, 'rebuild', indices, empty, empty, 0)[1] == 0
