# ab-test-toolkit

A small Python library and command-line tool (`abtk`) for planning and analysing A/B tests. It exists to show what peeking costs: a simulation runs thousands of A/A tests, where there is no difference to find, and counts how often an analyst who checks early and stops at the first p < 0.05 declares a winner anyway.

Three mistakes account for a lot of wrong A/B test conclusions: the test was too small to detect the effect, the traffic split was broken, or someone checked the dashboard every day and stopped as soon as p dropped below 0.05. The toolkit has a function for each step where those mistakes happen:

| Step | Function | CLI |
|---|---|---|
| Plan the number of users | `sample_size_proportions`, `sample_size_means`, `power_proportions`, `power_means` | `abtk sample-size`, `abtk power` |
| Check the split before reading the metric | `srm_check` (chi-square sample-ratio-mismatch test) | `abtk srm` |
| Test a conversion rate | `two_proportion_ztest`, `wilson_interval` | `abtk ztest` |
| Test a continuous metric (revenue, time on page) | `welch_ttest`, `welch_ttest_from_stats` | `abtk ttest` |
| Know the cost of peeking | `peeking_report` (inflated false-positive rate, plus Bonferroni, Pocock and O'Brien-Fleming thresholds) | `abtk peeking`, `abtk ztest --looks N` |
| See it happen | `simulate_peeking` on synthetic data | `abtk simulate` |

## How it works

```
src/abtoolkit/
  power.py        sample size and power, normal approximation
  inference.py    pooled z-test, Welch t-test, Wilson interval
  srm.py          chi-square goodness-of-fit on arm sizes
  sequential.py   Monte Carlo on a Gaussian random walk:
                  false-positive rate for K looks, Pocock and
                  O'Brien-Fleming thresholds
  simulation.py   simulated Bernoulli experiments with K looks,
                  rejection rate per stopping rule, chart
  cli.py          argparse front end, text or JSON output
```

```
            sequential.py                      simulation.py
  N(0,1) random walk under H0        Bernoulli conversions, two arms
            |                                    |
  thresholds per look  ------------->  z-test at each look (inference.pooled_z)
  (naive, Bonferroni,                  stop at first look over threshold
   Pocock, O'Brien-Fleming)                      |
                                       rejection rate per rule and K
```

Notes on the methods:

- The z-test uses the pooled standard error for the statistic and the unpooled one for the confidence interval. The sample-size formula uses the same two variances, so planning and analysis agree.
- Welch's t-test is implemented from the formulas (Welch-Satterthwaite degrees of freedom) and checked against `scipy.stats.ttest_ind` in the tests.
- The sequential thresholds are found by simulation, not numerical integration. Under the null hypothesis the z-statistics at K equally spaced looks are a random walk divided by the square root of the look number. The Pocock threshold is the 95th percentile of the largest |z| along 200,000 such walks. O'Brien-Fleming is the same idea with thresholds that start strict and relax. The tests compare the results with the published values in Jennison and Turnbull's *Group Sequential Methods* (for example 2.413 for Pocock with 5 looks) to within 0.02.
- The thresholds are calibrated on Gaussian walks and then applied to independently generated binomial data in `simulate_peeking`, so the simulation checks the thresholds on random numbers they were not fitted to.

## How to run

Needs Python 3.10 or later. Dependencies are numpy and scipy, with matplotlib for the chart. No API keys, accounts or downloads are needed. All data is generated locally.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Plan a test:

```
$ abtk sample-size --baseline 0.10 --mde 0.0125
To detect a change in conversion rate from 10.0000% to 11.2500%
with alpha = 0.05 (two-sided) and power = 0.8:
  arm A: 9,540 users
  arm B: 9,540 users
  total: 19,080 users
```

Analyse a result that was checked 10 times along the way:

```
$ abtk ztest --a 480 5000 --b 540 5000 --looks 10
two-proportion z-test
  A: 9.600%   B: 10.800%
  difference (B - A): 1.200%   relative lift: +12.50%
  95% CI for the difference: [0.014%, 2.386%]
  z = 1.982   p = 0.04742 (two-sided)
  significant at alpha = 0.05: yes
Peeking warning: stopping at the first of 10 looks with p < 0.05 gives a false-positive rate of about 19.3%, not 5%. To keep 5% overall, require p < 0.0105 (|z| > 2.558) at every look (Pocock), or decide only at the final look.
```

Check the traffic split:

```
$ abtk srm --observed 10000 10600
observed: 10,000, 10,600
expected: 10,300.0, 10,300.0
chi2 = 17.476 (df = 1)   p = 2.91e-05   threshold = 0.001
Sample ratio mismatch: do not trust the experiment until the cause is found.
```

`abtk ztest` runs the same SRM check on its own input and prints a warning if it fails.

Other commands: `abtk power`, `abtk ttest --a MEAN SD N --b MEAN SD N`, `abtk peeking --looks K`. Put `--json` before the command for JSON output, for example `abtk --json srm --observed 10000 10600`.

From Python:

```python
from abtoolkit import two_proportion_ztest, srm_check, welch_ttest

result = two_proportion_ztest(480, 5000, 540, 5000)
print(result.p_value, result.ci_low, result.ci_high)

srm_check([9020, 980], expected_ratio=[90, 10]).mismatch   # False
welch_ttest(revenue_control, revenue_treatment)            # arrays of per-user values
```

## Tests

```bash
pytest -q
```

66 tests, under 10 seconds on a laptop. They check the implementations against scipy (`ttest_ind`, `chi2_contingency`, `chisquare`, `binomtest`), against textbook values (3,841 users per arm for 10% to 12% at 80% power; Pocock and O'Brien-Fleming critical values), and against simulation (the power formula has to agree with the simulated rejection rate to within one percentage point). The CLI tests call `main()` directly.

## Results

All numbers in this section come from synthetic data: Bernoulli conversions generated by numpy with a fixed seed. They show how the statistics behave. They say nothing about any real product or experiment.

Both commands below were run on Python 3.13.9 with numpy 2.5.5 and scipy 1.18.1. Each took under 20 seconds on a laptop. The raw output is in `results/*.json`.

### False-positive rate when there is no effect

Setup: both arms convert at 10%, 10,000 users per arm, 100,000 simulated experiments per row. The analyst looks K times at equal intervals and stops at the first look that crosses the threshold.

```bash
abtk simulate --sims 100000 --looks 1 2 5 10 20 50 100 --out results/aa_peeking
```

| Looks | Stop at first p < 0.05 | Bonferroni | Pocock | O'Brien-Fleming |
|---:|---:|---:|---:|---:|
| 1 | 4.90% | 4.90% | 4.90% | 4.90% |
| 2 | 8.38% | 4.39% | 5.08% | 5.06% |
| 5 | 14.07% | 3.25% | 4.91% | 4.97% |
| 10 | 19.28% | 2.47% | 4.86% | 5.02% |
| 20 | 24.73% | 1.84% | 5.05% | 5.00% |
| 50 | 31.83% | 1.14% | 5.03% | 4.92% |
| 100 | 37.16% | 0.75% | 4.95% | 5.04% |

The binomial standard error is at most 0.16 percentage points per cell, in this table and the next.

![False-positive rate against number of looks, synthetic A/A tests](results/aa_peeking.png)

With one look the test does what it says: about 5% false positives. Checking 20 times and stopping at the first p < 0.05 gives a false winner in about one experiment out of four, with no change to the product at all. Pocock and O'Brien-Fleming thresholds hold the rate at 5% for any number of looks. Bonferroni also keeps it under 5% but overshoots, because it treats the looks as independent when each look reuses the data of the one before.

The naive column agrees with the classic figures from Armitage, McPherson and Rowe (1969): 14.2% for 5 looks and 19.3% for 10.

### Power when there is a real effect

Same setup, but arm B converts at 11.25% (a true lift of 1.25 percentage points). The formula in `abtk power` predicts 81.8% power for a single look at this size.

```bash
abtk simulate --sims 100000 --looks 1 2 5 10 20 50 100 --lift 0.0125 --out results/ab_power
```

| Looks | Stop at first p < 0.05 | Bonferroni | Pocock | O'Brien-Fleming |
|---:|---:|---:|---:|---:|
| 1 | 81.84% | 81.84% | 81.84% | 81.84% |
| 2 | 83.85% | 75.74% | 77.62% | 81.59% |
| 5 | 86.32% | 67.00% | 72.75% | 80.58% |
| 10 | 87.86% | 60.06% | 69.92% | 80.10% |
| 20 | 89.60% | 53.58% | 67.87% | 80.12% |
| 50 | 91.21% | 44.43% | 65.53% | 80.12% |
| 100 | 92.02% | 37.34% | 63.26% | 79.75% |

Chart: `results/ab_power.png`.

The single-look row matches the formula (81.84% simulated, 81.8% predicted). The naive rule looks like it has the most power, but that is the same looseness that produced 37% false positives in the first table. Among the rules that hold the 5% error rate, O'Brien-Fleming loses about 2 points of power at 100 looks, Pocock loses about 19 and Bonferroni about 45. O'Brien-Fleming is the one to use for looking early while keeping the planned sample size. Pocock makes sense only if stopping early is worth more than power at the end.

## Not run yet

- The GitHub Actions workflow in `.github/workflows/tests.yml`, which runs `pytest -q` on Python 3.10 and 3.13. The file is in the repo but the repo has not been pushed, so the workflow has never run. It needs a GitHub repository with Actions enabled.
- Python 3.10 to 3.12. The tests have only been run on Python 3.13.9 on macOS. The CI matrix includes 3.10, and the code is not known to use anything newer than 3.10 syntax, but that is untested until the workflow runs.
- Real experiment data. Every result above is synthetic. Running the tools on a real experiment needs conversion counts or per-user metric values from a real product.
- Installing from a built wheel or from PyPI. Only the editable install (`pip install -e .`) has been used.

## Limitations

- The z-test and all power calculations use the normal approximation. For very low conversion rates or a few hundred users, use an exact test.
- `sample_size_means` uses z quantiles, which gives a slightly smaller number than a t-based calculation when n is small.
- The sequential thresholds come from 200,000 simulated paths, so they carry Monte Carlo error of about 0.01 in the critical value. They assume equally spaced looks and a number of looks fixed in advance. Irregular looks need an alpha-spending function (Lan-DeMets), which is not implemented.
- After a sequential stop, the reported effect size and confidence interval are not adjusted. An experiment stopped early on a threshold crossing overestimates the effect on average.
- The tests compare two arms. With more variants or several metrics, the correction for multiple comparisons is left to the user. Only the SRM check accepts more than two arms.
- Welch's t-test on heavy-tailed metrics such as revenue per user needs a large sample before the p-value is reliable. Ratio metrics such as clicks per session, where the randomisation unit is the user, need the delta method or a bootstrap. Neither is here.
- No variance reduction (CUPED) and no Bayesian analysis.
- The CLI takes summary numbers only. To test raw per-user values, call `welch_ttest` from Python.

## Next steps

- Lan-DeMets alpha spending, so looks do not have to be equally spaced or planned in advance.
- A CSV input for the CLI (`--csv file --group-col variant --value-col revenue`).
- Delta-method variance for ratio metrics.
- CUPED with a pre-experiment covariate, with a simulation showing the variance reduction.
- Run the analysis on a public experiment dataset and write it up next to the synthetic results.

## License

MIT. See `LICENSE`.
