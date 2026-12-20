import pytest

from abtoolkit import peeking_report, simulate_peeking

# Published critical values for two-sided alpha = 0.05 (Jennison & Turnbull,
# "Group Sequential Methods with Applications to Clinical Trials", chapter 2).
POCOCK = {2: 2.178, 5: 2.413, 10: 2.555}
OBRIEN_FLEMING_FINAL = {2: 1.977, 5: 2.040, 10: 2.087}


def test_single_look_is_the_ordinary_test():
    report = peeking_report(1)
    assert report.naive_false_positive_rate == 0.05
    assert report.pocock_z == pytest.approx(1.959964)
    assert report.warning() is None


@pytest.mark.parametrize("n_looks, expected", POCOCK.items())
def test_pocock_matches_published_values(n_looks, expected):
    assert peeking_report(n_looks).pocock_z == pytest.approx(expected, abs=0.02)


@pytest.mark.parametrize("n_looks, expected", OBRIEN_FLEMING_FINAL.items())
def test_obrien_fleming_matches_published_values(n_looks, expected):
    assert peeking_report(n_looks).obrien_fleming_z[-1] == pytest.approx(expected, abs=0.02)


def test_obrien_fleming_thresholds_decrease_over_time():
    thresholds = peeking_report(5).obrien_fleming_z
    assert list(thresholds) == sorted(thresholds, reverse=True)


def test_five_looks_inflate_error_to_about_fourteen_percent():
    # Armitage, McPherson & Rowe (1969) give 0.142 for 5 looks at alpha = 0.05.
    assert peeking_report(5).naive_false_positive_rate == pytest.approx(0.142, abs=0.005)


def test_false_positive_rate_grows_with_looks():
    rates = [peeking_report(k, n_paths=50_000).naive_false_positive_rate for k in (1, 2, 5, 20)]
    assert rates == sorted(rates)


def test_bonferroni_is_stricter_than_pocock():
    report = peeking_report(10)
    assert report.bonferroni_z > report.pocock_z > report.naive_z


def test_warning_mentions_looks_and_inflated_rate():
    text = peeking_report(10).warning()
    assert "10 looks" in text and "Pocock" in text


def test_report_is_reproducible_for_a_seed():
    assert peeking_report(4, seed=3) == peeking_report(4, seed=3)


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        peeking_report(0)
    with pytest.raises(ValueError):
        peeking_report(3, alpha=0)


def _rates(rows):
    return {(r.n_looks, r.rule): r.rejection_rate for r in rows}


def test_simulated_aa_tests_show_inflation_and_corrections_hold_alpha():
    rates = _rates(simulate_peeking(looks=(1, 10), n_per_arm=5000, n_sims=10_000, seed=11))
    assert rates[(1, "naive")] == pytest.approx(0.05, abs=0.01)
    assert rates[(10, "naive")] > 0.15
    for rule in ("bonferroni", "pocock", "obrien_fleming"):
        assert rates[(10, rule)] < 0.065


def test_simulated_ab_test_has_planned_power_at_one_look():
    # 3,841 per arm is the sample size for 80% power at 10% -> 12%.
    rates = _rates(simulate_peeking(lift=0.02, n_per_arm=3841, looks=(1,), n_sims=10_000, seed=5))
    assert rates[(1, "naive")] == pytest.approx(0.80, abs=0.02)


def test_simulation_is_reproducible_and_validates_input():
    kwargs = dict(looks=(3,), n_per_arm=600, n_sims=500)
    assert simulate_peeking(seed=1, **kwargs) == simulate_peeking(seed=1, **kwargs)
    with pytest.raises(ValueError):
        simulate_peeking(base_rate=0.99, lift=0.02)
    with pytest.raises(ValueError):
        simulate_peeking(looks=(0,))
