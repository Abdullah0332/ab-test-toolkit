"""Sample-size and power calculations (normal approximation, two-sided tests); `ratio` is n_b / n_a."""

from __future__ import annotations

import math

from scipy import stats

from .inference import check_alpha


def _check_common(alpha: float, ratio: float) -> None:
    check_alpha(alpha)
    if ratio <= 0:
        raise ValueError(f"ratio must be positive, got {ratio}")


def _check_power(power: float) -> None:
    if not 0 < power < 1:
        raise ValueError(f"power must be between 0 and 1, got {power}")


def _proportion_sds(p_a: float, p_b: float, ratio: float) -> tuple[float, float]:
    """Standard deviation of (p_b_hat - p_a_hat) * sqrt(n_a) under H0 (pooled rate) and under H1."""
    pooled = (p_a + ratio * p_b) / (1 + ratio)
    sd_null = math.sqrt(pooled * (1 - pooled) * (1 + 1 / ratio))
    sd_alt = math.sqrt(p_a * (1 - p_a) + p_b * (1 - p_b) / ratio)
    return sd_null, sd_alt


def _check_rates(p_a: float, p_b: float) -> None:
    for name, p in (("baseline rate", p_a), ("treatment rate", p_b)):
        if not 0 < p < 1:
            raise ValueError(f"{name} must be between 0 and 1, got {p}")
    if p_a == p_b:
        raise ValueError("the two rates are equal; the minimum detectable effect must be non-zero")


def sample_size_proportions(
    baseline: float,
    treatment: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
) -> int:
    """Users needed in arm A to detect baseline -> treatment with a pooled z-test."""
    _check_common(alpha, ratio)
    _check_power(power)
    _check_rates(baseline, treatment)
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    sd_null, sd_alt = _proportion_sds(baseline, treatment, ratio)
    n = ((z_alpha * sd_null + z_beta * sd_alt) / (treatment - baseline)) ** 2
    return math.ceil(n)


def power_proportions(
    baseline: float,
    treatment: float,
    n_a: int,
    alpha: float = 0.05,
    ratio: float = 1.0,
) -> float:
    """Power of the pooled two-sided z-test with n_a users in arm A."""
    _check_common(alpha, ratio)
    _check_rates(baseline, treatment)
    if n_a <= 0:
        raise ValueError(f"n_a must be positive, got {n_a}")
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    sd_null, sd_alt = _proportion_sds(baseline, treatment, ratio)
    effect = abs(treatment - baseline) * math.sqrt(n_a)
    # Ignores rejection in the wrong direction, negligible unless power is close to alpha.
    return float(stats.norm.cdf((effect - z_alpha * sd_null) / sd_alt))


def sample_size_means(
    mde: float,
    sd: float,
    alpha: float = 0.05,
    power: float = 0.8,
    ratio: float = 1.0,
) -> int:
    """Users needed in arm A to detect an absolute difference in means of `mde`, with equal `sd` in both arms."""
    _check_common(alpha, ratio)
    _check_power(power)
    if mde == 0:
        raise ValueError("the minimum detectable effect must be non-zero")
    if sd <= 0:
        raise ValueError(f"sd must be positive, got {sd}")
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    # z quantiles undercount by a user or two against an exact t-based calculation at small n.
    n = (1 + 1 / ratio) * ((z_alpha + z_beta) * sd / mde) ** 2
    return math.ceil(n)


def power_means(
    mde: float,
    sd: float,
    n_a: int,
    alpha: float = 0.05,
    ratio: float = 1.0,
) -> float:
    """Power to detect an absolute difference in means of `mde` with n_a users in arm A."""
    _check_common(alpha, ratio)
    if sd <= 0:
        raise ValueError(f"sd must be positive, got {sd}")
    if n_a <= 0:
        raise ValueError(f"n_a must be positive, got {n_a}")
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    se = sd * math.sqrt((1 + 1 / ratio) / n_a)
    return float(stats.norm.cdf(abs(mde) / se - z_alpha))
