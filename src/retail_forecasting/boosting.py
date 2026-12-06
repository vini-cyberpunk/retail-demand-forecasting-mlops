"""LightGBM quantile experiments, inventory-aware promotion, and final refit."""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from retail_forecasting.features import (
    CATEGORICAL_FEATURES,
    HORIZON_DAYS,
    MODEL_FEATURES,
    ForecastDataset,
    build_feature_window,
    build_training_examples,
    load_favorita_dataset,
)
from retail_forecasting.metrics import inventory_cost, pinball_loss
from retail_forecasting.modeling import (
    OVERSTOCK_COST,
    ROLLING_ORIGIN_DATES,
    STOCKOUT_COST,
    _demand_slices,
    _score_slice,
    _slice_masks,
)

QUANTILES = (0.1, 0.5, 0.9)
MODEL_NAME = "favorita-demand-quantiles"
LIGHTGBM_PARAMETERS: dict[str, Any] = {
    "objective": "quantile",
    "n_estimators": 100,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "max_bin": 127,
    "min_child_samples": 80,
    "colsample_bytree": 0.8,
    "subsample": 0.8,
    "subsample_freq": 1,
    "reg_lambda": 1.0,
    "n_jobs": 4,
    "random_state": 42,
    "verbosity": -1,
    "deterministic": True,
    "force_col_wise": True,
}


def _new_quantile_model(quantile: float) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(alpha=quantile, **LIGHTGBM_PARAMETERS)


def _fit_quantile_models(
    training: pd.DataFrame, target_transform: str
) -> dict[float, lgb.LGBMRegressor]:
    features = training[list(MODEL_FEATURES)]
    target = training["target"].to_numpy(dtype=np.float32)
    if target_transform == "log1p":
        target = np.log1p(target)
    elif target_transform != "identity":
        raise ValueError(f"Unsupported target transform: {target_transform}")
    models: dict[float, lgb.LGBMRegressor] = {}
    for quantile in QUANTILES:
        model = _new_quantile_model(quantile)
        model.fit(
            features,
            target,
            categorical_feature=list(CATEGORICAL_FEATURES),
        )
        models[quantile] = model
    return models


def _predict_quantiles(
    models: dict[float, lgb.LGBMRegressor],
    frame: pd.DataFrame,
    target_transform: str = "log1p",
) -> tuple[np.ndarray, int, int]:
    features = frame[list(MODEL_FEATURES)]
    transformed = np.column_stack(
        [models[quantile].predict(features) for quantile in QUANTILES]
    )
    if target_transform == "log1p":
        raw = np.expm1(transformed)
    elif target_transform == "identity":
        raw = transformed
    else:
        raise ValueError(f"Unsupported target transform: {target_transform}")
    raw = np.maximum(raw, 0)
    crossing_rows = int(((raw[:, 0] > raw[:, 1]) | (raw[:, 1] > raw[:, 2])).sum())
    adjusted = np.maximum.accumulate(raw, axis=1)
    adjusted_rows = int(np.any(np.abs(adjusted - raw) > 1e-8, axis=1).sum())
    return adjusted.astype(np.float32), crossing_rows, adjusted_rows


def _quantile_metrics(
    frame: pd.DataFrame,
    quantile_values: np.ndarray,
    *,
    fold: str,
    crossing_rows: int,
    adjusted_rows: int,
) -> dict[str, Any]:
    actual = frame["target"].to_numpy(dtype=np.float64)
    p10, p50, p90 = quantile_values.T
    point_result = _score_slice(
        frame,
        p50,
        np.ones(len(frame), dtype=bool),
        model="LightGBM-P50",
        fold=fold,
    )
    p90_cost = inventory_cost(
        actual,
        p90,
        stockout_cost=STOCKOUT_COST,
        overstock_cost=OVERSTOCK_COST,
    )
    p50_inventory_cost = point_result.pop("inventory_cost_total")
    p50_inventory_cost_per_day = point_result.pop("inventory_cost_per_series_day")
    return {
        **point_result,
        "pinball_p10": pinball_loss(actual, p10, 0.1),
        "pinball_p50": pinball_loss(actual, p50, 0.5),
        "pinball_p90": pinball_loss(actual, p90, 0.9),
        "p50_inventory_cost_total": p50_inventory_cost,
        "p50_inventory_cost_per_series_day": p50_inventory_cost_per_day,
        "p90_inventory_cost_total": p90_cost["inventory_cost_total"],
        "p90_inventory_cost_per_series_day": p90_cost["inventory_cost_per_series_day"],
        "p90_stockout_units": p90_cost["stockout_units"],
        "p90_overstock_units": p90_cost["overstock_units"],
        "quantile_crossing_rows": crossing_rows,
        "monotonic_adjusted_rows": adjusted_rows,
    }


def _quantile_slice_metrics(
    frame: pd.DataFrame,
    quantile_values: np.ndarray,
    *,
    fold: str,
) -> list[dict[str, Any]]:
    scores: list[dict[str, Any]] = []
    for quantile_index, quantile in ((1, 0.5), (2, 0.9)):
        model_name = f"LightGBM-P{int(quantile * 100)}"
        for slice_name, mask in _slice_masks(frame).items():
            result = _score_slice(
                frame,
                quantile_values[:, quantile_index],
                mask,
                model=model_name,
                fold=fold,
            )
            result["slice"] = slice_name
            result["decision_quantile"] = quantile
            scores.append(result)
    return scores


def _write_iteration_summary(output_dir: Path) -> Path:
    sources = (
        ("ridge_raw_numeric_v1", "iteration_v1_metrics.csv"),
        ("ridge_log_features_v2", "baseline_metrics.csv"),
        ("lightgbm_log_target_v1", "iteration_lgbm_log_target_v1.csv"),
        ("lightgbm_identity_v2", "quantile_metrics.csv"),
    )
    records: list[dict[str, Any]] = []
    for revision, filename in sources:
        path = output_dir / filename
        if not path.is_file():
            continue
        metrics = pd.read_csv(path)
        selected_mask = metrics["fold"].astype(str) == "all"
        if "slice" in metrics:
            selected_mask &= metrics["slice"] == "all"
        selected = metrics.loc[selected_mask]
        for row in selected.to_dict(orient="records"):
            records.append(
                {
                    "revision": revision,
                    "model": row["model"],
                    "wape": row["wape"],
                    "rmsle": row["rmsle"],
                    "mae": row["mae"],
                    "p50_inventory_cost": row.get(
                        "p50_inventory_cost_total", row.get("inventory_cost_total")
                    ),
                    "p90_inventory_cost": row.get("p90_inventory_cost_total"),
                    "source_artifact": filename,
                }
            )
    path = output_dir / "experiment_iterations.csv"
    pd.DataFrame.from_records(records).to_csv(path, index=False)
    return path


def export_kaggle_submission(
    forecast_path: Path,
    output_path: Path = Path("reports/submission.csv"),
) -> dict[str, Any]:
    """Write the competition's required ID/sales schema from P50 test forecasts."""
    forecasts = pd.read_csv(forecast_path, usecols=["id", "p50"])
    if forecasts.empty or forecasts["id"].duplicated().any():
        raise ValueError("Submission forecasts must contain unique, non-empty IDs.")
    sales = forecasts["p50"].to_numpy(dtype=np.float64)
    if not np.isfinite(sales).all() or (sales < 0).any():
        raise ValueError("Submission forecasts must be finite and non-negative.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    forecasts.rename(columns={"p50": "sales"}).to_csv(output_path, index=False)
    return {
        "status": "passed",
        "rows": len(forecasts),
        "columns": ["id", "sales"],
        "path": str(output_path),
    }


def _fold(
    dataset: ForecastDataset,
    cutoff_date: str,
    target_transform: str,
) -> tuple[pd.DataFrame, dict[str, Any], list[dict[str, Any]]]:
    cutoff_index = dataset.dates.get_loc(pd.Timestamp(cutoff_date))
    training = build_training_examples(dataset, cutoff_index)
    target_indices = np.arange(
        cutoff_index + 1,
        cutoff_index + HORIZON_DAYS + 1,
        dtype=np.int32,
    )
    evaluation = build_feature_window(
        dataset,
        cutoff_index,
        target_indices,
        include_target=True,
    )
    evaluation = evaluation.loc[evaluation["is_observed"]].drop(columns="is_observed").copy()
    evaluation["demand_class"] = _demand_slices(training, evaluation)

    models = _fit_quantile_models(training, target_transform)
    values, crossing_rows, adjusted_rows = _predict_quantiles(
        models, evaluation, target_transform
    )
    predictions = evaluation[
        ["date", "origin_date", "store_nbr", "family", "horizon", "onpromotion", "target"]
    ].copy()
    predictions["demand_class"] = evaluation["demand_class"].to_numpy()
    predictions[["p10", "p50", "p90"]] = values
    predictions["fold"] = cutoff_date

    metrics = _quantile_metrics(
        evaluation,
        values,
        fold=cutoff_date,
        crossing_rows=crossing_rows,
        adjusted_rows=adjusted_rows,
    )
    slices = _quantile_slice_metrics(evaluation, values, fold=cutoff_date)
    del models, training, evaluation
    gc.collect()
    return predictions, metrics, slices


def _promote_final_model(
    dataset: ForecastDataset,
    data_dir: Path,
    models_path: Path,
    predictions_path: Path,
    output_dir: Path,
    metric_row: dict[str, Any],
    target_transform: str,
) -> tuple[dict[str, Any], dict[float, lgb.LGBMRegressor]]:
    last_observed_date = dataset.dates[np.flatnonzero(dataset.observed.any(axis=0))[-1]]
    cutoff_index = dataset.dates.get_loc(last_observed_date)
    training = build_training_examples(dataset, cutoff_index)
    models = _fit_quantile_models(training, target_transform)
    target_indices = np.arange(
        cutoff_index + 1,
        cutoff_index + HORIZON_DAYS + 1,
        dtype=np.int32,
    )
    forecast_features = build_feature_window(dataset, cutoff_index, target_indices)
    quantile_values, crossing_rows, adjusted_rows = _predict_quantiles(
        models, forecast_features, target_transform
    )

    models_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "models": models,
            "categories": dataset.categories,
            "feature_names": list(MODEL_FEATURES),
            "quantiles": list(QUANTILES),
            "target_transform": target_transform,
            "training_end_date": str(last_observed_date.date()),
            "inventory_cost": {
                "stockout_cost": STOCKOUT_COST,
                "overstock_cost": OVERSTOCK_COST,
                "decision_quantile": 0.9,
            },
            "validation_metrics": metric_row,
        },
        models_path,
        compress=3,
    )

    test = pd.read_csv(
        data_dir / "test.csv",
        usecols=["id", "date", "store_nbr", "family", "onpromotion"],
    )
    test["date"] = pd.to_datetime(test["date"])
    test["store_nbr"] = test["store_nbr"].astype(str)
    test["family"] = test["family"].astype(str)
    forecast = forecast_features[["date", "store_nbr", "family"]].copy()
    forecast["store_nbr"] = forecast["store_nbr"].astype(str)
    forecast["family"] = forecast["family"].astype(str)
    forecast[["p10", "p50", "p90"]] = quantile_values
    submission = test.merge(
        forecast,
        on=["date", "store_nbr", "family"],
        how="left",
        validate="one_to_one",
        sort=False,
    )
    if submission[["p10", "p50", "p90"]].isna().any().any():
        raise ValueError("Forecast features did not produce predictions for every test row.")
    if len(submission) != len(test):
        raise ValueError("Test forecast row count differs from the original test input.")
    submission.to_csv(predictions_path, index=False)
    export_kaggle_submission(predictions_path, output_dir / "submission.csv")
    return (
        {
            "models_path": str(models_path),
            "test_forecasts_path": str(predictions_path),
            "test_forecast_rows": len(submission),
            "training_end_date": str(last_observed_date.date()),
            "test_start_date": str(submission["date"].min().date()),
            "test_end_date": str(submission["date"].max().date()),
            "final_quantile_crossing_rows": crossing_rows,
            "final_monotonic_adjusted_rows": adjusted_rows,
        },
        models,
    )


def run_quantile_experiment(
    data_dir: Path = Path("data/raw"),
    output_dir: Path = Path("reports"),
    cutoff_dates: tuple[str, ...] = ROLLING_ORIGIN_DATES,
    models_dir: Path = Path("models"),
    target_transform: str = "identity",
) -> dict[str, Any]:
    """Evaluate quantile LightGBM on the baseline folds, then promote by explicit gates."""
    baseline_path = output_dir / "baseline_metrics.csv"
    if not baseline_path.is_file():
        raise FileNotFoundError(
            f"{baseline_path} is missing; run `uv run retail-forecast evaluate-baselines` first."
        )
    baseline_metrics = pd.read_csv(baseline_path)
    dataset = load_favorita_dataset(data_dir)
    predictions_by_fold: list[pd.DataFrame] = []
    metric_rows: list[dict[str, Any]] = []
    slice_rows: list[dict[str, Any]] = []
    for cutoff_date in cutoff_dates:
        predictions, metrics, slices = _fold(dataset, cutoff_date, target_transform)
        predictions_by_fold.append(predictions)
        metric_rows.append(metrics)
        slice_rows.extend(slices)

    predictions = pd.concat(predictions_by_fold, ignore_index=True)
    pooled_values = predictions[["p10", "p50", "p90"]].to_numpy(dtype=np.float32)
    pooled_metric = _quantile_metrics(
        predictions,
        pooled_values,
        fold="all",
        crossing_rows=sum(row["quantile_crossing_rows"] for row in metric_rows),
        adjusted_rows=sum(row["monotonic_adjusted_rows"] for row in metric_rows),
    )
    metric_rows.append(pooled_metric)
    slice_rows.extend(_quantile_slice_metrics(predictions, pooled_values, fold="all"))
    revision = f"lightgbm_quantile_{target_transform}_v2"
    for row in metric_rows + slice_rows:
        row["revision"] = revision

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "quantile_metrics.csv"
    slices_path = output_dir / "quantile_slice_metrics.csv"
    predictions_path = output_dir / "quantile_predictions.parquet"
    promotion_path = output_dir / "model_promotion.json"
    pd.DataFrame(metric_rows).to_csv(metrics_path, index=False)
    pd.DataFrame(slice_rows).to_csv(slices_path, index=False)
    predictions.to_parquet(predictions_path, index=False)
    iterations_path = _write_iteration_summary(output_dir)

    baseline_overall = baseline_metrics.loc[
        (baseline_metrics["fold"] == "all")
        & (baseline_metrics["slice"] == "all")
    ]
    if baseline_overall.empty:
        raise ValueError("Baseline metrics do not contain pooled overall rows.")
    best_baseline = baseline_overall.loc[baseline_overall["wape"].idxmin()]
    candidate = next(row for row in metric_rows if row["fold"] == "all")
    criteria = {
        "p50_wape_beats_best_baseline": bool(
            candidate["wape"] < best_baseline["wape"]
        ),
        "p50_rmsle_beats_best_baseline": bool(
            candidate["rmsle"] < best_baseline["rmsle"]
        ),
        "p90_inventory_cost_beats_best_baseline_policy": (
            bool(
                candidate["p90_inventory_cost_total"]
                < best_baseline["inventory_cost_total"]
            )
        ),
    }
    promoted = all(criteria.values())
    promotion: dict[str, Any] = {
        "status": "promoted" if promoted else "not_promoted",
        "candidate": "LightGBM quantile",
        "baseline_model": best_baseline["model"],
        "criteria": criteria,
        "candidate_metrics": {
            "p50_wape": candidate["wape"],
            "p50_rmsle": candidate["rmsle"],
            "p90_inventory_cost_total": candidate["p90_inventory_cost_total"],
        },
        "baseline_metrics": {
            "wape": float(best_baseline["wape"]),
            "rmsle": float(best_baseline["rmsle"]),
            "inventory_cost_total": float(best_baseline["inventory_cost_total"]),
        },
        "target_transform": target_transform,
        "stockout_cost": STOCKOUT_COST,
        "overstock_cost": OVERSTOCK_COST,
        "inventory_decision_quantile": 0.9,
    }
    final_model: dict[str, Any] = {}
    final_models: dict[float, lgb.LGBMRegressor] = {}
    if promoted:
        final_model, final_models = _promote_final_model(
            dataset,
            data_dir,
            models_dir / "latest.joblib",
            output_dir / "test_forecasts.csv",
            output_dir,
            candidate,
            target_transform,
        )
        promotion["final_model"] = final_model
    promotion_path.write_text(json.dumps(promotion, indent=2) + "\n", encoding="utf-8")

    import mlflow

    tracking_path = Path("mlflow.db").resolve().as_posix()
    mlflow.set_tracking_uri(f"sqlite:///{tracking_path}")
    mlflow.set_experiment("favorita-retail-forecasting")
    with mlflow.start_run(run_name="lightgbm-quantile-walk-forward"):
        mlflow.log_params(
            {
                "horizon_days": HORIZON_DAYS,
                "fold_cutoffs": ",".join(cutoff_dates),
                "quantiles": ",".join(map(str, QUANTILES)),
                "target_transform": target_transform,
                "stockout_cost": STOCKOUT_COST,
                "overstock_cost": OVERSTOCK_COST,
                "promotion_gate_passed": promoted,
                **{
                    f"lightgbm_{key}": value
                    for key, value in LIGHTGBM_PARAMETERS.items()
                    if isinstance(value, (str, int, float, bool))
                },
            }
        )
        for row in metric_rows:
            prefix = f"{row['fold']}_lightgbm"
            for metric in (
                "wape",
                "rmsle",
                "mae",
                "pinball_p10",
                "pinball_p50",
                "pinball_p90",
                "p90_inventory_cost_total",
            ):
                mlflow.log_metric(f"{prefix}_{metric}", float(row[metric]))
        if promoted:
            mlflow.log_artifact(final_model["models_path"])
            mlflow.lightgbm.log_model(
                final_models[0.5],
                name="model_p50",
                registered_model_name=MODEL_NAME,
            )
            from mlflow.tracking import MlflowClient

            client = MlflowClient()
            registered = client.get_registered_model(MODEL_NAME)
            version = str(max(int(item.version) for item in registered.latest_versions))
            client.set_registered_model_alias(MODEL_NAME, "champion", version)
            promotion["registry"] = {
                "model_name": MODEL_NAME,
                "version": version,
                "alias": "champion",
            }
            promotion_path.write_text(
                json.dumps(promotion, indent=2) + "\n", encoding="utf-8"
            )
            mlflow.log_artifact(str(output_dir / "test_forecasts.csv"))
            mlflow.log_artifact(str(output_dir / "submission.csv"))
        for path in (metrics_path, slices_path, promotion_path):
            mlflow.log_artifact(str(path))
        mlflow.log_artifact(str(iterations_path))

    return {
        "status": "passed",
        "fold_cutoffs": list(cutoff_dates),
        "forecast_horizon_days": HORIZON_DAYS,
        "metrics_path": str(metrics_path),
        "slice_metrics_path": str(slices_path),
        "predictions_path": str(predictions_path),
        "promotion_path": str(promotion_path),
        "promotion": promotion,
        "revision": revision,
        "metrics": metric_rows,
    }
