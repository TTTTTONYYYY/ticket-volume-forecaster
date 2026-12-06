"""Command-line interface for the white-box weekly ticket volume forecaster."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

from forecaster.config import load_profiles
from forecaster.data_loader import load_inputs
from forecaster.forecaster import run_forecast
from forecaster.mock_data import generate_demo_workbook
from forecaster.reporter import export_report
from forecaster.template_generator import generate_blank_template


def _print_result_summary(result, run_dir: Path) -> None:
    print(f"\n=== Profile: {result.profile_name} ===")
    print(f"Archive directory: {run_dir}")
    print("\nHorizon Totals:")
    print(result.horizons.to_string(index=False))
    if not result.baseline_backtest.empty:
        mean_mape = result.baseline_backtest["mape"].mean()
        print(
            f"\nClean-Week Rolling Backtest ({len(result.baseline_backtest)} folds, 4w cumulative): "
            f"mean MAPE = {mean_mape:.2f}%"
        )
    if not result.benchmark.empty:
        print("\nLeak-Free 3-Way Benchmark (Includes Event Weeks):")
        print(result.benchmark.to_string(index=False))
    if result.warnings:
        print(f"\nValidation Warnings ({len(result.warnings)}):")
        for w in result.warnings:
            print(f"  [{w.level}] {w.category}: {w.message}")


def cmd_profiles(args: argparse.Namespace) -> int:
    profiles = load_profiles(args.config)
    for name, prof in profiles.items():
        s = prof.settings
        print(
            f"- {name}: {prof.description} "
            f"(seasonality={s.seasonality_mode}, changepoint={s.changepoint_prior_scale}, m_decay={s.m_decay})"
        )
    return 0


def cmd_generate_template(args: argparse.Namespace) -> int:
    profiles = load_profiles(args.config)
    if args.profile not in profiles:
        print(f"Unknown profile: {args.profile}", file=sys.stderr)
        return 1
    out = generate_blank_template(profiles[args.profile], args.output)
    print(f"Template written to {out}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    profiles = load_profiles(args.config)
    if args.profile not in profiles:
        print(f"Unknown profile: {args.profile}", file=sys.stderr)
        return 1
    profile = profiles[args.profile]
    input_path = Path(args.input) if args.input else profile.default_input
    inputs = load_inputs(input_path, profile)
    result = run_forecast(inputs, profile, run_benchmark=not args.no_benchmark)
    out_root = Path(args.output_dir) if args.output_dir else profile.output_root
    run_dir = export_report(result, output_root=out_root)
    _print_result_summary(result, run_dir)
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    profiles = load_profiles(args.config)
    repo_root = Path(__file__).resolve().parent.parent
    assets_dir = repo_root / "assets"

    for name, profile in profiles.items():
        print(f"[1/3] Generating synthetic workbook for {name}...")
        input_path = generate_demo_workbook(profile, seed=42)
        print(f"[2/3] Fitting Prophet baseline & running forecast for {name}...")
        inputs = load_inputs(input_path, profile)
        result = run_forecast(inputs, profile, run_benchmark=True)
        print(f"[3/3] Exporting Excel dashboard & PNG charts for {name}...")
        run_dir = export_report(result, output_root=profile.output_root)
        _print_result_summary(result, run_dir)

        if args.export_assets:
            assets_dir.mkdir(parents=True, exist_ok=True)
            if name == "general_support":
                for fname in (
                    "chart_overview.png",
                    "chart_future_forecast.png",
                    "chart_backtest.png",
                ):
                    shutil.copy2(run_dir / fname, assets_dir / fname)
            elif name == "technical_support":
                shutil.copy2(
                    run_dir / "chart_overview.png",
                    assets_dir / "chart_technical_overview.png",
                )

    if args.export_assets:
        print(f"\nExported README chart assets to {assets_dir}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m forecaster",
        description="White-box weekly ticket volume forecasting CLI.",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional path to profiles.yaml (defaults to config/profiles.yaml).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_prof = sub.add_parser("profiles", help="List configured business-line profiles.")
    p_prof.set_defaults(func=cmd_profiles)

    p_tpl = sub.add_parser("generate-template", help="Create a starter 4-sheet input workbook.")
    p_tpl.add_argument("--profile", required=True)
    p_tpl.add_argument("--output", required=True)
    p_tpl.set_defaults(func=cmd_generate_template)

    p_run = sub.add_parser("run", help="Run forecasting pipeline for a profile.")
    p_run.add_argument("--profile", required=True)
    p_run.add_argument("--input", default=None)
    p_run.add_argument("--output-dir", default=None)
    p_run.add_argument("--no-benchmark", action="store_true")
    p_run.set_defaults(func=cmd_run)

    p_demo = sub.add_parser("demo", help="Generate synthetic data and run both profiles end-to-end.")
    p_demo.add_argument(
        "--export-assets",
        action="store_true",
        help="Copy generated charts to assets/ for documentation.",
    )
    p_demo.set_defaults(func=cmd_demo)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
