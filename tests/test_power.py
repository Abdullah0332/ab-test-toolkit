import numpy as np
import pytest

from abtoolkit import power_means, power_proportions, sample_size_means, sample_size_proportions
from abtoolkit.inference import pooled_z


def test_sample_size_proportions_textbook_value():
    # 10% -> 12%, alpha 0.05, power 0.8 with the pooled-variance formula gives 3,841 per arm.
    assert sample_size_proportions(0.10, 0.12) == 3841


def test_sample_size_is_symmetric_in_direction_of_effect():
    assert sample_size_proportions(0.12, 0.10) == sample_size_proportions(0.10, 0.12)


def test_power_and_sample_size_are_inverse():
    n = sample_size_proportions(0.05, 0.06, alpha=0.01, power=0.9)
    assert power_proportions(0.05, 0.06, n, alpha=0.01) >= 0.9
    assert power_proportions(0.05, 0.06, n - 1, alpha=0.01) < 0.9


def test_power_proportions_agrees_with_simulation():
    p_a, p_b, n_a, ratio, sims = 0.10, 0.12, 3000, 2.0, 40_000
    n_b = int(n_a * ratio)
    rng = np.random.default_rng(7)
    z = pooled_z(rng.binomial(n_a, p_a, sims), n_a, rng.binomial(n_b, p_b, sims), n_b)
    simulated = (np.abs(z) > 1.959964).mean()
    assert power_proportions(p_a, p_b, n_a, ratio=ratio) == pytest.approx(simulated, abs=0.01)


def test_unequal_split_needs_more_users_in_total():
    balanced = 2 * sample_size_proportions(0.10, 0.12)
    n_a = sample_size_proportions(0.10, 0.12, ratio=0.25)
    assert n_a + n_a * 0.25 > balanced


def test_sample_size_means_textbook_value():
    # 2 * ((1.96 + 0.8416) * 10 / 1)^2 = 1569.8
    assert sample_size_means(mde=1, sd=10) == 1570


def test_power_means_inverse_of_sample_size():
    n = sample_size_means(mde=0.5, sd=4, power=0.85, ratio=1.5)
    assert power_means(0.5, 4, n, ratio=1.5) >= 0.85
    assert power_means(0.5, 4, n - 1, ratio=1.5) < 0.85


def test_more_users_means_more_power():
    assert power_means(1, 10, 2000) > power_means(1, 10, 1000)


@pytest.mark.parametrize(
    "call",
    [
        lambda: sample_size_proportions(0.1, 0.1),
        lambda: sample_size_proportions(0.0, 0.1),
        lambda: sample_size_proportions(0.1, 1.2),
        lambda: sample_size_proportions(0.1, 0.12, alpha=1.5),
        lambda: sample_size_proportions(0.1, 0.12, power=0),
        lambda: sample_size_proportions(0.1, 0.12, ratio=0),
        lambda: sample_size_means(0, 1),
        lambda: sample_size_means(1, -1),
        lambda: power_proportions(0.1, 0.12, 0),
    ],
)
def test_invalid_design_inputs_raise(call):
    with pytest.raises(ValueError):
        call()
