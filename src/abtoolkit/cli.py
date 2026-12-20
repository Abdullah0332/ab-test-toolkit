"""Command-line interface: `abtk <command> --help`."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

from .inference import ALTERNATIVES, ComparisonResult, two_proportion_ztest, welch_ttest_from_stats
from .power import power_means, power_proportions, sample_size_means, sample_size_proportions
from .sequential import peeking_report
from .simulation import RULES, plot_rejection_rates, simulate_peeking
from .srm import DEFAULT_SRM_ALPHA, srm_check


def _emit(args: argparse.Namespace, payload: dict, lines: list[str]) -> None:
    print(json.dumps(payload, indent=2) if args.json else "\n".join(lines))


def _treatment_rate(args: argparse.Namespace) -> float:
    return args.baseline * (1 + args.mde) if args.relative else args.baseline + args.mde


def _check_design_args(args: argparse.Namespace) -> None:
    if args.relative and args.sd is not None:
        raise ValueError("--relative only applies to conversion metrics (--baseline)")


def _cmd_sample_size(args: argparse.Namespace) -> None:
    _check_design_args(args)
    if args.sd is not None:
        n_a = sample_size_means(args.mde, args.sd, args.alpha, args.power, args.ratio)
        target = f"a difference in means of {args.mde:g} (sd {args.sd:g})"
    else:
        treatment = _treatment_rate(args)
        n_a = sample_size_proportions(args.baseline, treatment, args.alpha, args.power, args.ratio)
        target = f"a change in conversion rate from {args.baseline:.4%} to {treatment:.4%}"
    n_b = math.ceil(n_a * args.ratio)
    _emit(
        args,
        {"n_a": n_a, "n_b": n_b, "total": n_a + n_b, "alpha": args.alpha, "power": args.power},
        [
            f"To detect {target}",
            f"with alpha = {args.alpha:g} (two-sided) and power = {args.power:g}:",
            f"  arm A: {n_a:,} users",
            f"  arm B: {n_b:,} users",
            f"  total: {n_a + n_b:,} users",
        ],
    )


def _cmd_power(args: argparse.Namespace) -> None:
    _check_design_args(args)
    if args.sd is not None:
        power = power_means(args.mde, args.sd, args.n, args.alpha, args.ratio)
    else:
        power = power_proportions(args.baseline, _treatment_rate(args), args.n, args.alpha, args.ratio)
    _emit(args, {"power": power, "n_a": args.n, "alpha": args.alpha}, [f"Power: {power:.1%}"])


def _comparison_lines(result: ComparisonResult, as_percent: bool) -> list[str]:
    fmt = (lambda v: f"{v:.3%}") if as_percent else (lambda v: f"{v:.4g}")
    stat_name = "z" if result.df is None else f"t (df = {result.df:.1f})"
    lift = "n/a" if result.relative_lift is None else f"{result.relative_lift:+.2%}"
    confidence = 1 - result.alpha
    return [
        result.test,
        f"  A: {fmt(result.estimate_a)}   B: {fmt(result.estimate_b)}",
        f"  difference (B - A): {fmt(result.difference)}   relative lift: {lift}",
        f"  {confidence:.0%} CI for the difference: [{fmt(result.ci_low)}, {fmt(result.ci_high)}]",
        f"  {stat_name} = {result.statistic:.3f}   p = {result.p_value:.4g} ({result.alternative})",
        f"  significant at alpha = {result.alpha:g}: {'yes' if result.significant else 'no'}",
    ]


def _cmd_ztest(args: argparse.Namespace) -> None:
    result = two_proportion_ztest(*args.a, *args.b, alpha=args.alpha, alternative=args.alternative)
    payload = {"test": result.to_dict()}
    lines = _comparison_lines(result, as_percent=True)

    # The split is always checked: a broken split invalidates the metric test.
    srm = srm_check([args.a[1], args.b[1]], args.expected_ratio)
    payload["srm"] = srm.to_dict()
    if srm.mismatch:
        lines.append(
            f"SRM warning: arm sizes {srm.observed} do not match the planned split "
            f"(p = {srm.p_value:.2g}). Fix assignment or logging before trusting this result."
        )

    if args.looks > 1:
        report = peeking_report(args.looks, args.alpha)
        payload["peeking"] = report.to_dict()
        lines.append(report.warning())
    _emit(args, payload, lines)


def _cmd_ttest(args: argparse.Namespace) -> None:
    result = welch_ttest_from_stats(*_stats(args.a), *_stats(args.b), alpha=args.alpha, alternative=args.alternative)
    _emit(args, {"test": result.to_dict()}, _comparison_lines(result, as_percent=False))


def _stats(values: list[float]) -> tuple[float, float, int]:
    mean, sd, n = values
    if n != int(n):
        raise ValueError(f"sample size must be a whole number, got {n}")
    return mean, sd, int(n)


def _cmd_srm(args: argparse.Namespace) -> None:
    result = srm_check(args.observed, args.expected_ratio, args.alpha)
    expected = ", ".join(f"{e:,.1f}" for e in result.expected)
    verdict = (
        "Sample ratio mismatch: do not trust the experiment until the cause is found."
        if result.mismatch
        else "No sample ratio mismatch detected."
    )
    _emit(
        args,
        result.to_dict(),
        [
            f"observed: {', '.join(f'{o:,}' for o in result.observed)}",
            f"expected: {expected}",
            f"chi2 = {result.chi2:.3f} (df = {result.df})   p = {result.p_value:.4g}   threshold = {result.alpha:g}",
            verdict,
        ],
    )


def _cmd_peeking(args: argparse.Namespace) -> None:
    report = peeking_report(args.looks, args.alpha, seed=args.seed)
    obf = ", ".join(f"{z:.3f}" for z in report.obrien_fleming_z)
    lines = [
        f"{report.n_looks} equally spaced looks, two-sided alpha = {report.alpha:g}",
        f"  stop at first |z| > {report.naive_z:.3f}: false-positive rate about {report.naive_false_positive_rate:.1%}",
        "  thresholds that keep the overall rate at alpha:",
        f"    Bonferroni       |z| > {report.bonferroni_z:.3f} at every look (conservative)",
        f"    Pocock           |z| > {report.pocock_z:.3f} at every look",
        f"    O'Brien-Fleming  |z| > {obf}",
    ]
    _emit(args, report.to_dict(), lines)


def _cmd_simulate(args: argparse.Namespace) -> None:
    rows = simulate_peeking(
        base_rate=args.base_rate, lift=args.lift, n_per_arm=args.n_per_arm,
        looks=args.looks, alpha=args.alpha, n_sims=args.sims, seed=args.seed,
    )
    params = {
        "data": "synthetic Bernoulli conversions",
        "base_rate": args.base_rate, "lift": args.lift, "n_per_arm": args.n_per_arm,
        "alpha": args.alpha, "n_sims": args.sims, "seed": args.seed,
    }
    payload = {"params": params, "rows": [r.to_dict() for r in rows]}

    kind = "false-positive rate (no true effect)" if args.lift == 0 else f"power (true lift {args.lift:+.4f})"
    by_cell = {(r.n_looks, r.rule): r for r in rows}
    lines = [
        f"Synthetic data: {args.sims:,} simulated experiments per row, {args.n_per_arm:,} users per arm, "
        f"base rate {args.base_rate:g}, seed {args.seed}",
        f"Rejection rate = {kind}",
        "",
        f"{'looks':>5}  " + "  ".join(f"{rule:>14}" for rule in RULES),
    ]
    for n_looks in args.looks:
        cells = "  ".join(f"{by_cell[(n_looks, rule)].rejection_rate:>14.2%}" for rule in RULES)
        lines.append(f"{n_looks:>5}  {cells}")

    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.with_suffix(".json").write_text(json.dumps(payload, indent=2) + "\n")
        title = f"Synthetic {'A/A' if args.lift == 0 else 'A/B'} tests: {kind}, {args.sims:,} simulations per point"
        plot_rejection_rates(rows, out.with_suffix(".png"), title, args.alpha)
        lines += ["", f"wrote {out.with_suffix('.json')} and {out.with_suffix('.png')}"]
    _emit(args, payload, lines)


def _add_design_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--mde", type=float, required=True, help="minimum detectable effect (absolute unless --relative)")
    metric = parser.add_mutually_exclusive_group(required=True)
    metric.add_argument("--baseline", type=float, help="control conversion rate, for a conversion metric")
    metric.add_argument("--sd", type=float, help="standard deviation of the metric, for a continuous metric")
    parser.add_argument("--relative", action="store_true", help="treat --mde as a relative lift on --baseline")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--ratio", type=float, default=1.0, help="n_b / n_a (default 1)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="abtk", description="A/B test planning and analysis.")
    parser.add_argument("--json", action="store_true", help="print JSON")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("sample-size", help="users needed per arm")
    _add_design_args(p)
    p.add_argument("--power", type=float, default=0.8)
    p.set_defaults(func=_cmd_sample_size)

    p = sub.add_parser("power", help="power of a planned test")
    _add_design_args(p)
    p.add_argument("--n", type=int, required=True, help="users in arm A")
    p.set_defaults(func=_cmd_power)

    p = sub.add_parser("ztest", help="two-proportion z-test with SRM check")
    p.add_argument("--a", type=int, nargs=2, required=True, metavar=("CONVERSIONS", "USERS"))
    p.add_argument("--b", type=int, nargs=2, required=True, metavar=("CONVERSIONS", "USERS"))
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--alternative", choices=ALTERNATIVES, default="two-sided")
    p.add_argument("--expected-ratio", type=float, nargs=2, default=None, metavar=("A", "B"),
                   help="planned split for the SRM check (default 1 1)")
    p.add_argument("--looks", type=int, default=1,
                   help="how many times results are checked before the experiment ends; above 1 prints a peeking warning")
    p.set_defaults(func=_cmd_ztest)

    p = sub.add_parser("ttest", help="Welch t-test from summary statistics")
    p.add_argument("--a", type=float, nargs=3, required=True, metavar=("MEAN", "SD", "N"))
    p.add_argument("--b", type=float, nargs=3, required=True, metavar=("MEAN", "SD", "N"))
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--alternative", choices=ALTERNATIVES, default="two-sided")
    p.set_defaults(func=_cmd_ttest)

    p = sub.add_parser("srm", help="sample-ratio-mismatch check")
    p.add_argument("--observed", type=int, nargs="+", required=True, help="users per arm")
    p.add_argument("--expected-ratio", type=float, nargs="+", default=None, help="planned split (default equal)")
    p.add_argument("--alpha", type=float, default=DEFAULT_SRM_ALPHA)
    p.set_defaults(func=_cmd_srm)

    p = sub.add_parser("peeking", help="false-positive rate under peeking and corrected thresholds")
    p.add_argument("--looks", type=int, required=True)
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=_cmd_peeking)

    p = sub.add_parser("simulate", help="simulate experiments on synthetic data with repeated looks")
    p.add_argument("--base-rate", type=float, default=0.10)
    p.add_argument("--lift", type=float, default=0.0, help="absolute true lift of arm B (0 = A/A test)")
    p.add_argument("--n-per-arm", type=int, default=10_000)
    p.add_argument("--looks", type=int, nargs="+", default=[1, 2, 5, 10, 20, 50])
    p.add_argument("--alpha", type=float, default=0.05)
    p.add_argument("--sims", type=int, default=20_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", help="path prefix; writes <prefix>.json and <prefix>.png (needs matplotlib)")
    p.set_defaults(func=_cmd_simulate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except ValueError as exc:
        # Input validation errors from the library; show the message, not a traceback.
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
