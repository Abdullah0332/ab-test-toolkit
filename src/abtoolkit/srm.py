"""Sample-ratio-mismatch (SRM) check: a broken split invalidates the metric test."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Sequence

from scipy import stats

# Stricter than metric tests: the check runs on every experiment and a false alarm stops an analysis.
DEFAULT_SRM_ALPHA = 0.001


@dataclass(frozen=True)
class SrmResult:
    observed: tuple[int, ...]
    expected: tuple[float, ...]
    chi2: float
    df: int
    p_value: float
    alpha: float

    @property
    def mismatch(self) -> bool:
        return self.p_value < self.alpha

    def to_dict(self) -> dict:
        return {**asdict(self), "mismatch": self.mismatch}


def srm_check(
    observed: Sequence[int],
    expected_ratio: Sequence[float] | None = None,
    alpha: float = DEFAULT_SRM_ALPHA,
) -> SrmResult:
    """Chi-square goodness-of-fit test of observed arm sizes against the planned split (default equal)."""
    if len(observed) < 2:
        raise ValueError("need user counts for at least two arms")
    if any(count < 0 for count in observed):
        raise ValueError("user counts cannot be negative")
    total = sum(observed)
    if total == 0:
        raise ValueError("no users observed")
    if expected_ratio is None:
        expected_ratio = [1.0] * len(observed)
    if len(expected_ratio) != len(observed):
        raise ValueError("expected_ratio must have one entry per arm")
    if any(r <= 0 for r in expected_ratio):
        raise ValueError("expected_ratio entries must be positive")
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be between 0 and 1, got {alpha}")

    ratio_total = sum(expected_ratio)
    expected = [total * r / ratio_total for r in expected_ratio]
    chi2 = sum((o - e) ** 2 / e for o, e in zip(observed, expected))
    df = len(observed) - 1
    return SrmResult(
        observed=tuple(int(o) for o in observed),
        expected=tuple(expected),
        chi2=chi2,
        df=df,
        p_value=float(stats.chi2.sf(chi2, df)),
        alpha=alpha,
    )
