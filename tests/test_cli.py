import json

import pytest

from abtoolkit.cli import main


def run(capsys, *argv):
    code = main(list(argv))
    return code, capsys.readouterr()


def test_sample_size_json(capsys):
    code, out = run(capsys, "--json", "sample-size", "--baseline", "0.10", "--mde", "0.02")
    assert code == 0
    assert json.loads(out.out) == {"n_a": 3841, "n_b": 3841, "total": 7682, "alpha": 0.05, "power": 0.8}


def test_sample_size_relative_mde_and_mean_metric(capsys):
    _, relative = run(capsys, "--json", "sample-size", "--baseline", "0.10", "--mde", "0.2", "--relative")
    assert json.loads(relative.out)["n_a"] == 3841
    _, mean = run(capsys, "--json", "sample-size", "--sd", "10", "--mde", "1")
    assert json.loads(mean.out)["n_a"] == 1570


def test_power(capsys):
    _, out = run(capsys, "--json", "power", "--baseline", "0.10", "--mde", "0.02", "--n", "3841")
    assert json.loads(out.out)["power"] == pytest.approx(0.80, abs=0.001)


def test_ztest_text_output(capsys):
    code, out = run(capsys, "ztest", "--a", "480", "5000", "--b", "540", "5000")
    assert code == 0
    assert "two-proportion z-test" in out.out
    assert "SRM warning" not in out.out and "Peeking warning" not in out.out


def test_ztest_warns_about_srm_and_peeking(capsys):
    _, out = run(capsys, "ztest", "--a", "480", "5000", "--b", "600", "5600", "--looks", "10")
    assert "SRM warning" in out.out
    assert "Peeking warning" in out.out


def test_ttest(capsys):
    _, out = run(capsys, "--json", "ttest", "--a", "20", "8", "400", "--b", "21.5", "9", "410")
    result = json.loads(out.out)["test"]
    assert result["difference"] == pytest.approx(1.5)
    assert result["significant"] is True


def test_srm(capsys):
    _, out = run(capsys, "srm", "--observed", "10000", "10600")
    assert "Sample ratio mismatch" in out.out


def test_peeking(capsys):
    _, out = run(capsys, "--json", "peeking", "--looks", "5")
    assert json.loads(out.out)["pocock_z"] == pytest.approx(2.413, abs=0.02)


def test_simulate_writes_json_and_chart(capsys, tmp_path):
    prefix = tmp_path / "out" / "aa"
    code, out = run(
        capsys, "simulate", "--sims", "300", "--n-per-arm", "400", "--looks", "1", "4", "--out", str(prefix)
    )
    assert code == 0
    assert "Synthetic data" in out.out
    saved = json.loads(prefix.with_suffix(".json").read_text())
    assert saved["params"]["data"].startswith("synthetic")
    assert len(saved["rows"]) == 8  # 2 look counts x 4 stopping rules
    assert prefix.with_suffix(".png").stat().st_size > 0


def test_invalid_input_exits_with_error_message(capsys):
    code, out = run(capsys, "ztest", "--a", "50", "10", "--b", "5", "10")
    assert code == 2
    assert out.err.startswith("error:")
