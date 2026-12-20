"""Simulated experiments on synthetic Bernoulli data, analysed with and without peeking."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from .inference import check_alpha, pooled_z
from .sequential import peeking_report

RULES = ("naive", "bonferroni", "pocock", "obrien_fleming")


@dataclass(frozen=True)
class SimulationRow:
    n_looks: int
    rule: str
    rejection_rate: float
    std_error: float

    def to_dict(self) -> dict:
        return asdict(self)


def _thresholds(n_looks: int, alpha: float) -> dict[str, np.ndarray]:
    # Calibrated on peeking_report's own random stream, separate from the one that generates the experiments.
    report = peeking_report(n_looks, alpha)
    return {
        "naive": np.full(n_looks, report.naive_z),
        "bonferroni": np.full(n_looks, report.bonferroni_z),
        "pocock": np.full(n_looks, report.pocock_z),
        "obrien_fleming": np.array(report.obrien_fleming_z),
    }


def simulate_peeking(
    base_rate: float = 0.10,
    lift: float = 0.0,
    n_per_arm: int = 10_000,
    looks: Sequence[int] = (1, 2, 5, 10, 20, 50),
    alpha: float = 0.05,
    n_sims: int = 20_000,
    seed: int = 42,
) -> list[SimulationRow]:
    """Rejection rate of each stopping rule per number of looks; `lift` is absolute, 0 simulates A/A tests."""
    check_alpha(alpha)
    if not 0 < base_rate < 1 or not 0 < base_rate + lift < 1:
        raise ValueError("base_rate and base_rate + lift must be between 0 and 1")
    if n_sims < 1:
        raise ValueError("n_sims must be at least 1")
    if any(k < 1 or k > n_per_arm for k in looks):
        raise ValueError("each number of looks must be between 1 and n_per_arm")

    rng = np.random.default_rng(seed)
    rows = []
    for n_looks in looks:
        n_at_look = np.round(n_per_arm * np.arange(1, n_looks + 1) / n_looks).astype(int)
        batch_sizes = np.diff(n_at_look, prepend=0)

        conv_a = rng.binomial(batch_sizes, base_rate, size=(n_sims, n_looks)).cumsum(axis=1)
        conv_b = rng.binomial(batch_sizes, base_rate + lift, size=(n_sims, n_looks)).cumsum(axis=1)
        abs_z = np.abs(pooled_z(conv_a, n_at_look, conv_b, n_at_look))

        for rule, threshold in _thresholds(n_looks, alpha).items():
            rate = float((abs_z > threshold).any(axis=1).mean())
            rows.append(SimulationRow(n_looks, rule, rate, float(np.sqrt(rate * (1 - rate) / n_sims))))
    return rows


# Colours are slots 1-4 of a colourblind-checked categorical palette.
_STYLE = {
    "naive": ("Stop at first p < alpha", "#257de0"),
    "bonferroni": ("Bonferroni", "#f47230"),
    "pocock": ("Pocock", "#00b894"),
    "obrien_fleming": ("O'Brien-Fleming", "#f2a600"),
}


def plot_rejection_rates(rows: Sequence[SimulationRow], path: str | Path, title: str, alpha: float) -> None:
    """Line chart of rejection rate against number of looks, one line per stopping rule."""
    import matplotlib

    matplotlib.use("Agg")  # write files without needing a display
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for rule in RULES:
        points = sorted((r for r in rows if r.rule == rule), key=lambda r: r.n_looks)
        label, colour = _STYLE[rule]
        ax.plot(
            [p.n_looks for p in points],
            [p.rejection_rate for p in points],
            marker="o", markersize=5, linewidth=2, color=colour, label=label,
        )
    ax.axhline(alpha, color="#666666", linewidth=1, linestyle="--", label=f"Nominal alpha = {alpha:g}")
    ax.set_xscale("log")
    look_counts = sorted({r.n_looks for r in rows})
    ax.set_xticks(look_counts, [str(k) for k in look_counts])
    ax.minorticks_off()
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax.set_ylim(bottom=0)
    ax.set_xlabel("Number of looks at the data")
    ax.set_ylabel("Experiments declared significant")
    ax.set_title(title, loc="left", fontsize=11)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
