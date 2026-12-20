"""Hypothesis tests and confidence intervals for two-arm experiments."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Sequence

import numpy as np
from scipy import stats

ALTERNATIVES = ("two-sided", "larger", "smaller")


@dataclass(frozen=True)
class ComparisonResult:
    """Outcome of a two-arm comparison. The effect is always B minus A."""

    test: str
    estimate_a: float
    estimate_b: float
    difference: float
    relative_lift: float | None  # None when the control estimate is 0
    statistic: float
    df: float | None  # None for z-tests
    p_value: float
    ci_low: float
    ci_high: float
    alpha: float
    alternative: str

    @property
    def significant(self) -> bool:
        return self.p_value < self.alpha

    def to_dict(self) -> dict:
        return {**asdict(self), "significant": self.significant}


def check_alpha(alpha: float) -> None:
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")


def _check_alternative(alternative: str) -> None:
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative must be one of {ALTERNATIVES}, got {alternative!r}")


def _p_value(statistic: float, dist, alternative: str) -> float:
    if alternative == "two-sided":
        return float(2 * dist.sf(abs(statistic)))
    if alternative == "larger":
        return float(dist.sf(statistic))
    return float(dist.cdf(statistic))


def _interval(difference: float, se: float, dist, alpha: float, alternative: str) -> tuple[float, float]:
    """Confidence interval matching the alternative (one-sided tests get a one-sided bound)."""
    if alternative == "two-sided":
        margin = dist.ppf(1 - alpha / 2) * se
        return difference - margin, difference + margin
    margin = dist.ppf(1 - alpha) * se
    if alternative == "larger":
        return difference - margin, math.inf
    return -math.inf, difference + margin


def pooled_z(x_a, n_a, x_b, n_b):
    """z-statistic of the pooled two-proportion test, for scalars or numpy arrays."""
    x_a, n_a, x_b, n_b = (np.asarray(v, dtype=float) for v in (x_a, n_a, x_b, n_b))
    pooled = (x_a + x_b) / (n_a + n_b)
    se = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    diff = x_b / n_b - x_a / n_a
    # Zero pooled variance carries no evidence of a difference, so z is 0 there.
    return np.divide(diff, se, out=np.zeros_like(diff), where=se > 0)


def two_proportion_ztest(
    conversions_a: int,
    n_a: int,
    conversions_b: int,
    n_b: int,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> ComparisonResult:
    """Pooled z-test for a difference between two conversion rates."""
    check_alpha(alpha)
    _check_alternative(alternative)
    for name, x, n in (("A", conversions_a, n_a), ("B", conversions_b, n_b)):
        if n <= 0:
            raise ValueError(f"arm {name}: sample size must be positive, got {n}")
        if not 0 <= x <= n:
            raise ValueError(f"arm {name}: conversions must be between 0 and n, got {x} of {n}")

    p_a, p_b = conversions_a / n_a, conversions_b / n_b
    diff = p_b - p_a
    z = float(pooled_z(conversions_a, n_a, conversions_b, n_b))
    # The interval uses the unpooled (Wald) standard error because it should not assume H0.
    se_unpooled = math.sqrt(p_a * (1 - p_a) / n_a + p_b * (1 - p_b) / n_b)
    ci_low, ci_high = _interval(diff, se_unpooled, stats.norm, alpha, alternative)
    return ComparisonResult(
        test="two-proportion z-test",
        estimate_a=p_a,
        estimate_b=p_b,
        difference=diff,
        relative_lift=diff / p_a if p_a > 0 else None,
        statistic=z,
        df=None,
        p_value=_p_value(z, stats.norm, alternative),
        ci_low=ci_low,
        ci_high=ci_high,
        alpha=alpha,
        alternative=alternative,
    )


def welch_ttest_from_stats(
    mean_a: float,
    sd_a: float,
    n_a: int,
    mean_b: float,
    sd_b: float,
    n_b: int,
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> ComparisonResult:
    """Welch's t-test from summary statistics (sample standard deviations, ddof=1)."""
    check_alpha(alpha)
    _check_alternative(alternative)
    if n_a < 2 or n_b < 2:
        raise ValueError("each arm needs at least 2 observations")
    if sd_a < 0 or sd_b < 0:
        raise ValueError("standard deviations cannot be negative")

    var_a, var_b = sd_a**2 / n_a, sd_b**2 / n_b
    se = math.sqrt(var_a + var_b)
    if se == 0:
        raise ValueError("both arms have zero variance; a t-test is undefined")
    # Welch-Satterthwaite approximation.
    df = (var_a + var_b) ** 2 / (var_a**2 / (n_a - 1) + var_b**2 / (n_b - 1))
    diff = mean_b - mean_a
    t = diff / se
    dist = stats.t(df)
    ci_low, ci_high = _interval(diff, se, dist, alpha, alternative)
    return ComparisonResult(
        test="Welch t-test",
        estimate_a=mean_a,
        estimate_b=mean_b,
        difference=diff,
        relative_lift=diff / mean_a if mean_a != 0 else None,
        statistic=t,
        df=df,
        p_value=_p_value(t, dist, alternative),
        ci_low=ci_low,
        ci_high=ci_high,
        alpha=alpha,
        alternative=alternative,
    )


def welch_ttest(
    a: Sequence[float],
    b: Sequence[float],
    alpha: float = 0.05,
    alternative: str = "two-sided",
) -> ComparisonResult:
    """Welch's t-test on raw observations of a continuous metric (e.g. revenue per user)."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.size < 2 or b.size < 2:
        raise ValueError("each arm needs at least 2 observations")
    return welch_ttest_from_stats(
        float(a.mean()), float(a.std(ddof=1)), a.size,
        float(b.mean()), float(b.std(ddof=1)), b.size,
        alpha=alpha, alternative=alternative,
    )


def wilson_interval(conversions: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score interval for one conversion rate; unlike Wald it stays inside [0, 1]."""
    check_alpha(alpha)
    if n <= 0:
        raise ValueError(f"sample size must be positive, got {n}")
    if not 0 <= conversions <= n:
        raise ValueError(f"conversions must be between 0 and n, got {conversions} of {n}")
    z = stats.norm.ppf(1 - alpha / 2)
    p = conversions / n
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, centre - margin), min(1.0, centre + margin)
