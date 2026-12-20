import math

import numpy as np
import pytest
from scipy import stats

from abtoolkit import two_proportion_ztest, welch_ttest, welch_ttest_from_stats, wilson_interval


def test_ztest_matches_chi_square_test():
    # A pooled two-sided z-test is equivalent to the 2x2 chi-square test without continuity correction.
    result = two_proportion_ztest(480, 5000, 540, 5000)
    table = [[480, 5000 - 480], [540, 5000 - 540]]
    chi2, p, _, _ = stats.chi2_contingency(table, correction=False)
    assert result.statistic**2 == pytest.approx(chi2)
    assert result.p_value == pytest.approx(p)


def test_ztest_estimates_and_interval():
    result = two_proportion_ztest(100, 1000, 130, 1000)
    assert result.difference == pytest.approx(0.03)
    assert result.relative_lift == pytest.approx(0.30)
    se = math.sqrt(0.1 * 0.9 / 1000 + 0.13 * 0.87 / 1000)
    assert result.ci_low == pytest.approx(0.03 - 1.959964 * se, abs=1e-6)
    assert result.ci_high == pytest.approx(0.03 + 1.959964 * se, abs=1e-6)
    assert result.significant


def test_ztest_one_sided_p_values_sum_to_one():
    larger = two_proportion_ztest(100, 1000, 115, 1000, alternative="larger")
    smaller = two_proportion_ztest(100, 1000, 115, 1000, alternative="smaller")
    two_sided = two_proportion_ztest(100, 1000, 115, 1000)
    assert larger.p_value + smaller.p_value == pytest.approx(1.0)
    assert larger.p_value == pytest.approx(two_sided.p_value / 2)
    assert larger.ci_high == math.inf and smaller.ci_low == -math.inf


def test_ztest_with_no_conversions_is_not_significant():
    result = two_proportion_ztest(0, 500, 0, 500)
    assert result.statistic == 0
    assert result.p_value == 1
    assert result.relative_lift is None


@pytest.mark.parametrize("args", [(5, 0, 5, 10), (11, 10, 5, 10), (-1, 10, 5, 10)])
def test_ztest_rejects_impossible_counts(args):
    with pytest.raises(ValueError):
        two_proportion_ztest(*args)


def test_ztest_rejects_unknown_alternative():
    with pytest.raises(ValueError):
        two_proportion_ztest(1, 10, 2, 10, alternative="greater")


def test_welch_matches_scipy():
    rng = np.random.default_rng(1)
    a = rng.normal(10, 2, size=300)
    b = rng.normal(10.5, 5, size=450)
    ours = welch_ttest(a, b)
    ref = stats.ttest_ind(b, a, equal_var=False)
    ci = ref.confidence_interval(0.95)
    assert ours.statistic == pytest.approx(ref.statistic)
    assert ours.p_value == pytest.approx(ref.pvalue)
    assert ours.df == pytest.approx(ref.df)
    assert (ours.ci_low, ours.ci_high) == pytest.approx((ci.low, ci.high))


def test_welch_from_stats_matches_raw_data():
    rng = np.random.default_rng(2)
    a, b = rng.exponential(20, 200), rng.exponential(22, 180)
    raw = welch_ttest(a, b, alternative="larger")
    summary = welch_ttest_from_stats(
        a.mean(), a.std(ddof=1), a.size, b.mean(), b.std(ddof=1), b.size, alternative="larger"
    )
    assert summary.p_value == pytest.approx(raw.p_value)


def test_welch_rejects_degenerate_input():
    with pytest.raises(ValueError):
        welch_ttest([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        welch_ttest_from_stats(1, 0, 10, 2, 0, 10)


def test_wilson_matches_scipy():
    low, high = wilson_interval(37, 420)
    ref = stats.binomtest(37, 420).proportion_ci(confidence_level=0.95, method="wilson")
    assert (low, high) == pytest.approx((ref.low, ref.high))


def test_wilson_stays_inside_unit_interval():
    assert wilson_interval(0, 20)[0] == 0
    assert wilson_interval(20, 20)[1] == 1
