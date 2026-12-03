"""Analytic tests for benchmark metrics; no solver or dataset required."""
import numpy as np
import pytest

from scripts.benchmark_melanoma import compare_fluxes


def test_identical_fluxes():
    vector = np.array([0., 1., -2., 3.])
    result = compare_fluxes(vector, vector.copy(), np.array([True, True, False, False]))
    assert result["flux_relative_l1"] == 0
    assert result["flux_cosine"] == pytest.approx(1)
    assert result["active_flux_agreement_fraction"] == 1
    assert result["activity_jaccard"] == 1
    assert result["sign_flip_count"] == 0


def test_shared_zeros_do_not_inflate_active_agreement():
    old = np.array([0., 0., 0., 1.])
    new = np.array([0., 0., 0., 2.])
    result = compare_fluxes(old, new, np.zeros(4, dtype=bool))
    assert result["flux_agreement_fraction"] == .75
    assert result["active_flux_agreement_fraction"] == 0
    assert result["flux_relative_l1"] == .5
    assert result["flux_max_abs_difference"] == 1
    assert result["active_flux_pearson"] is None


def test_all_zero_and_one_zero_vectors():
    zero = np.zeros(3)
    exchange = np.array([True, False, False])
    result = compare_fluxes(zero, zero, exchange)
    assert result["flux_relative_l1"] == 0 and result["flux_cosine"] == 1
    assert result["flux_pearson"] is None and result["activity_jaccard"] == 1
    result = compare_fluxes(zero, np.ones(3), exchange)
    assert result["flux_relative_l1"] == 1 and result["flux_cosine"] == 0
    assert result["activity_jaccard"] == 0 and result["exchange_relative_l1"] == 1


def test_sign_flip_and_exchange_subset():
    result = compare_fluxes(np.array([1., -2., 0.]), np.array([-1., -2., 4.]), np.array([False, True, False]))
    assert result["sign_flip_count"] == 1
    assert result["n_active_union"] == 3
    assert result["activity_jaccard"] == pytest.approx(2/3)
    assert result["exchange_relative_l1"] == 0
    assert result["flux_relative_l1"] == pytest.approx(6/7)


@pytest.mark.parametrize("old,new,mask", [
    ([1,2], [1], [True,False]), ([np.nan], [0], [True]),
    ([0], [np.inf], [True]), ([], [], []), ([1], [1], [True,False])])
def test_misaligned_or_invalid_arrays_are_rejected(old, new, mask):
    with pytest.raises(ValueError):
        compare_fluxes(np.asarray(old), np.asarray(new), np.asarray(mask))
