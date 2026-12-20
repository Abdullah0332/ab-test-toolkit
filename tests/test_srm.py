import pytest
from scipy import stats

from abtoolkit import srm_check


def test_matches_scipy_chisquare():
    result = srm_check([5000, 5210])
    ref = stats.chisquare([5000, 5210])
    assert result.chi2 == pytest.approx(ref.statistic)
    assert result.p_value == pytest.approx(ref.pvalue)


def test_small_imbalance_is_not_flagged():
    assert not srm_check([10_000, 10_150]).mismatch


def test_large_imbalance_is_flagged():
    assert srm_check([10_000, 10_600]).mismatch


def test_custom_ratio_and_three_arms():
    assert not srm_check([9020, 980], expected_ratio=[90, 10]).mismatch
    assert srm_check([9020, 980]).mismatch
    result = srm_check([3300, 3350, 3350], expected_ratio=[1, 1, 1])
    assert result.df == 2
    assert result.expected == pytest.approx((10_000 / 3,) * 3)


@pytest.mark.parametrize(
    "observed, ratio",
    [([100], None), ([100, -1], None), ([0, 0], None), ([100, 100], [1]), ([100, 100], [1, 0])],
)
def test_invalid_inputs_raise(observed, ratio):
    with pytest.raises(ValueError):
        srm_check(observed, ratio)
