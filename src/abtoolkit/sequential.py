"""False-positive rate under repeated looks and corrected thresholds, by Monte Carlo on a random walk."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

from .inference import check_alpha

DEFAULT_PATHS = 200_000
_CHUNK = 50_000  # paths generated at a time, to bound memory for large K


def _null_z_paths(n_looks: int, n_paths: int, seed: int) -> np.ndarray:
    """|Z_k| at each look for `n_paths` experiments with no true effect. Shape (n_paths, n_looks)."""
    # Under H0, Z_k = S_k / sqrt(k) where S_k is a sum of k independent N(0, 1) increments.
    rng = np.random.default_rng(seed)
    scale = np.sqrt(np.arange(1, n_looks + 1))
    chunks = []
    remaining = n_paths
    while remaining > 0:
        size = min(_CHUNK, remaining)
        walk = rng.standard_normal((size, n_looks)).cumsum(axis=1)
        chunks.append(np.abs(walk / scale))
        remaining -= size
    return np.concatenate(chunks)


@dataclass(frozen=True)
class PeekingReport:
    """Type I error under naive peeking, and the |z| a look must exceed under three corrected rules."""

    n_looks: int
    alpha: float
    naive_z: float
    naive_false_positive_rate: float
    bonferroni_z: float
    pocock_z: float
    obrien_fleming_z: tuple[float, ...]  # one threshold per look, strict early and loose late

    @property
    def inflated(self) -> bool:
        return self.n_looks > 1

    def warning(self) -> str | None:
        if not self.inflated:
            return None
        pocock_p = 2 * stats.norm.sf(self.pocock_z)
        return (
            f"Peeking warning: stopping at the first of {self.n_looks} looks with p < {self.alpha:g} "
            f"gives a false-positive rate of about {self.naive_false_positive_rate:.1%}, not {self.alpha:.0%}. "
            f"To keep {self.alpha:.0%} overall, require p < {pocock_p:.4f} (|z| > {self.pocock_z:.3f}) "
            f"at every look (Pocock), or decide only at the final look."
        )

    def to_dict(self) -> dict:
        return {**asdict(self), "warning": self.warning()}


def peeking_report(
    n_looks: int,
    alpha: float = 0.05,
    n_paths: int = DEFAULT_PATHS,
    seed: int = 0,
) -> PeekingReport:
    """False-positive rate of `n_looks` equally spaced two-sided looks, and the corrected thresholds."""
    check_alpha(alpha)
    if n_looks < 1:
        raise ValueError(f"n_looks must be at least 1, got {n_looks}")
    naive_z = float(stats.norm.ppf(1 - alpha / 2))
    if n_looks == 1:
        # A single look is the ordinary fixed-horizon test; no simulation needed.
        return PeekingReport(1, alpha, naive_z, alpha, naive_z, naive_z, (naive_z,))

    abs_z = _null_z_paths(n_looks, n_paths, seed)
    max_abs_z = abs_z.max(axis=1)

    # Pocock: one constant threshold whose chance of being crossed at any look under H0 is alpha.
    pocock_z = float(np.quantile(max_abs_z, 1 - alpha))

    # O'Brien-Fleming: threshold c * sqrt(K / k) at look k, calibrated after rescaling each look by sqrt(k / K).
    info_fraction = np.arange(1, n_looks + 1) / n_looks
    obf_c = float(np.quantile((abs_z * np.sqrt(info_fraction)).max(axis=1), 1 - alpha))

    return PeekingReport(
        n_looks=n_looks,
        alpha=alpha,
        naive_z=naive_z,
        naive_false_positive_rate=float((max_abs_z > naive_z).mean()),
        bonferroni_z=float(stats.norm.ppf(1 - alpha / (2 * n_looks))),
        pocock_z=pocock_z,
        obrien_fleming_z=tuple(float(obf_c / np.sqrt(f)) for f in info_fraction),
    )
