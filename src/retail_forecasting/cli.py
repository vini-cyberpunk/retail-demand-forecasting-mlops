"""Command-line entry point."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from retail_forecasting.boosting import export_kaggle_submission, run_quantile_experiment
from retail_forecasting.data import materialize_data, profile_data, validate_data
from retail_forecasting.explain import explain_promoted_model
from retail_forecasting.modeling import run_baseline_experiment
from retail_forecasting.monitoring import monitor_favorita_drift


def main() -> None:
    parser = argparse.ArgumentParser(prog="retail-forecast")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser(
        "prepare-data", help="Validate and convert source CSVs to Parquet"
    )
    validate = commands.add_parser("validate-data", help="Validate the Favorita source CSV files")
    profile = commands.add_parser("profile-data", help="Validate and profile real Favorita data")
    baselines = commands.add_parser(
        "evaluate-baselines", help="Run Seasonal Naive and Ridge walk-forward experiments"
    )
    quantiles = commands.add_parser(
        "evaluate-quantiles", help="Train/evaluate LightGBM quantiles and apply promotion gates"
    )
    drift = commands.add_parser(
        "monitor-drift", help="Compare the latest observed window with the test horizon"
    )
    explain = commands.add_parser(
        "explain-model", help="Generate SHAP explanations for the promoted P50 model"
    )
    submission = commands.add_parser(
        "export-submission", help="Export the competition's ID/sales P50 schema"
    )
    for command in (prepare, validate, profile, baselines, quantiles, drift, explain):
        command.add_argument("--data-dir", type=Path, default=Path("data/raw"))
    prepare.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    profile.add_argument("--output-dir", type=Path, default=Path("reports"))
    baselines.add_argument("--output-dir", type=Path, default=Path("reports"))
    quantiles.add_argument("--output-dir", type=Path, default=Path("reports"))
    quantiles.add_argument("--models-dir", type=Path, default=Path("models"))
    drift.add_argument("--output-dir", type=Path, default=Path("reports"))
    explain.add_argument("--output-dir", type=Path, default=Path("reports"))
    explain.add_argument("--model-path", type=Path, default=Path("models/latest.joblib"))
    explain.add_argument("--sample-size", type=int, default=1000)
    submission.add_argument(
        "--forecast-path", type=Path, default=Path("reports/test_forecasts.csv")
    )
    submission.add_argument("--output-path", type=Path, default=Path("reports/submission.csv"))
    quantiles.add_argument(
        "--target-transform", choices=("identity", "log1p"), default="identity"
    )
    args = parser.parse_args()

    if args.command == "prepare-data":
        result = materialize_data(args.data_dir, args.output_dir)
    elif args.command == "validate-data":
        result = validate_data(args.data_dir)
    elif args.command == "evaluate-baselines":
        result = run_baseline_experiment(args.data_dir, args.output_dir)
    elif args.command == "evaluate-quantiles":
        result = run_quantile_experiment(
            args.data_dir,
            args.output_dir,
            models_dir=args.models_dir,
            target_transform=args.target_transform,
        )
    elif args.command == "monitor-drift":
        result = monitor_favorita_drift(args.data_dir, args.output_dir)
    elif args.command == "explain-model":
        result = explain_promoted_model(
            args.model_path,
            args.data_dir,
            args.output_dir,
            args.sample_size,
        )
    elif args.command == "export-submission":
        result = export_kaggle_submission(args.forecast_path, args.output_path)
    else:
        result = profile_data(args.data_dir, args.output_dir)
    print(json.dumps(result, indent=2, default=str))
    if args.command in {"prepare-data", "validate-data"} and result["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
