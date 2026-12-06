"""Chronological baseline experiments and shared evaluation helpers."""

from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from retail_forecasting.features import (
    CATEGORICAL_FEATURES,
    HORIZON_DAYS,
    MODEL_FEATURES,
    NUMERIC_FEATURES,
    ForecastDataset,
    build_feature_window,
    build_training_examples,
    load_favorita_dataset,
)
from retail_forecasting.metrics import inventory_cost, pinball_loss, point_metrics

ROLLING_ORIGIN_DATES = ("2017-06-29", "2017-07-15", "2017-07-30")
STOCKOUT_COST = 9.0
OVERSTOCK_COST = 1.0
LOG_NUMERIC_FEATURES = (
    "onpromotion",
    "origin_sales",
    "origin_lag_7",
    "origin_lag_14",
    "origin_lag_28",
    "origin_lag_364",
    "rolling_mean_7",
    "rolling_mean_28",
    "rolling_mean_56",
    "transactions_origin",
    "transactions_lag_7",
    "transactions_mean_7",
    "oil_last",
    "oil_age_days",
)
STANDARD_NUMERIC_FEATURES = tuple(
    feature
    for feature in NUMERIC_FEATURES
    if feature not in LOG_NUMERIC_FEATURES
)


def _ridge_pipeline() -> Pipeline:
    preprocessing = ColumnTransformer(
        [
            (
                "log_numeric",
                Pipeline(
                    [
                        ("log1p", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                        ("scale", StandardScaler()),
                    ]
                ),
                list(LOG_NUMERIC_FEATURES),
            ),
            ("calendar", StandardScaler(), list(STANDARD_NUMERIC_FEATURES)),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", dtype=np.float32),
                list(CATEGORICAL_FEATURES),
            ),
        ],
        sparse_threshold=1.0,
    )
    return Pipeline(
        [
            ("preprocessing", preprocessing),
            ("regressor", Ridge(alpha=10.0, solver="lsqr")),
        ]
    )


def _demand_slices(training: pd.DataFrame, evaluation: pd.DataFrame) -> pd.Series:
    family_stats = training.groupby("family", observed=True)["target"].agg(
        mean_demand="mean",
        positive_share=lambda values: (values > 0).mean(),
    )
    high_volume_threshold = family_stats["mean_demand"].quantile(0.75)
    class_by_family = {
        family: (
            "intermittent"
            if row.positive_share < 0.5
            else "high_volume"
            if row.mean_demand >= high_volume_threshold
            else "other"
        )
        for family, row in family_stats.iterrows()
    }
    return evaluation["family"].astype(str).map(class_by_family).fillna("other")


def _slice_masks(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    demand_class = frame["demand_class"].to_numpy()
    promoted = frame["onpromotion"].to_numpy() > 0
    return {
        "all": np.ones(len(frame), dtype=bool),
        "high_volume": demand_class == "high_volume",
        "intermittent": demand_class == "intermittent",
        "other_families": demand_class == "other",
        "promo": promoted,
        "non_promo": ~promoted,
    }


def _score_slice(
    frame: pd.DataFrame,
    prediction: np.ndarray,
    mask: np.ndarray,
    *,
    model: str,
    fold: str,
    stockout_cost: float = STOCKOUT_COST,
    overstock_cost: float = OVERSTOCK_COST,
) -> dict[str, Any]:
    actual = frame.loc[mask, "target"].to_numpy(dtype=np.float64)
    predicted = np.asarray(prediction, dtype=np.float64)[mask]
    if actual.size == 0:
        return {
            "fold": fold,
            "model": model,
            "slice": "empty",
            "rows": 0,
        }
    base = (
        point_metrics(actual, predicted)
        if actual.sum() > 0
        else {
            "wape": None,
            "rmsle": float(
                np.sqrt(np.mean(np.square(np.log1p(actual) - np.log1p(np.maximum(predicted, 0)))))
            ),
            "mae": float(np.mean(np.abs(actual - np.maximum(predicted, 0)))),
        }
    )
    costs = inventory_cost(
        actual,
        predicted,
        stockout_cost=stockout_cost,
        overstock_cost=overstock_cost,
    )
    return {
        "fold": fold,
        "model": model,
        "rows": int(actual.size),
        "wape": base["wape"],
        "rmsle": base["rmsle"],
        "mae": base["mae"],
        "pinball_p50": pinball_loss(actual, predicted, 0.5),
        **costs,
    }


def _evaluate_fold(
    dataset: ForecastDataset,
    cutoff_date: str,
) -> tuple[pd.DataFrame, list[dict[str, Any]], list[dict[str, Any]]]:
    cutoff_index = dataset.dates.get_loc(pd.Timestamp(cutoff_date))
    if cutoff_index + HORIZON_DAYS >= len(dataset.dates):
        raise ValueError(f"Insufficient future observations after cutoff {cutoff_date}.")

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

    ridge = _ridge_pipeline()
    ridge.fit(training[list(MODEL_FEATURES)], np.log1p(training["target"].to_numpy()))
    ridge_prediction = np.maximum(
        np.expm1(ridge.predict(evaluation[list(MODEL_FEATURES)])), 0
    )
    predictions = evaluation[
        ["date", "origin_date", "store_nbr", "family", "horizon", "onpromotion", "target"]
    ].copy()
    predictions["demand_class"] = evaluation["demand_class"].to_numpy()
    predictions["seasonal_naive"] = evaluation["seasonal_naive"].to_numpy(dtype=np.float32)
    predictions["ridge"] = ridge_prediction.astype(np.float32)

    fold_metrics: list[dict[str, Any]] = []
    slice_metrics: list[dict[str, Any]] = []
    for model_name, values in (
        ("Seasonal Naive", predictions["seasonal_naive"].to_numpy()),
        ("Ridge", predictions["ridge"].to_numpy()),
    ):
        for slice_name, mask in _slice_masks(evaluation).items():
            result = _score_slice(
                evaluation,
                values,
                mask,
                model=model_name,
                fold=cutoff_date,
            )
            result["slice"] = slice_name
            slice_metrics.append(result)
            if slice_name == "all":
                fold_metrics.append(result)

    predictions["fold"] = cutoff_date
    del training, ridge, evaluation
    gc.collect()
    return predictions, fold_metrics, slice_metrics


def run_baseline_experiment(
    data_dir: Path = Path("data/raw"),
    output_dir: Path = Path("reports"),
    cutoff_dates: tuple[str, ...] = ROLLING_ORIGIN_DATES,
) -> dict[str, Any]:
    """Run Seasonal Naive and Ridge on identical 16-day rolling-origin folds."""
    dataset = load_favorita_dataset(data_dir)
    prediction_frames: list[pd.DataFrame] = []
    fold_metrics: list[dict[str, Any]] = []
    slice_metrics: list[dict[str, Any]] = []
    for cutoff_date in cutoff_dates:
        fold_predictions, fold_scores, fold_slices = _evaluate_fold(dataset, cutoff_date)
        prediction_frames.append(fold_predictions)
        fold_metrics.extend(fold_scores)
        slice_metrics.extend(fold_slices)

    predictions = pd.concat(prediction_frames, ignore_index=True)
    all_fold = predictions.copy()
    all_fold["fold"] = "all"
    aggregate_metrics: list[dict[str, Any]] = []
    for model_name, column in (
        ("Seasonal Naive", "seasonal_naive"),
        ("Ridge", "ridge"),
    ):
        for slice_name, mask in _slice_masks(all_fold).items():
            result = _score_slice(
                all_fold,
                all_fold[column].to_numpy(),
                mask,
                model=model_name,
                fold="all",
            )
            result["slice"] = slice_name
            aggregate_metrics.append(result)
            if slice_name == "all":
                fold_metrics.append(result)
    slice_metrics.extend(aggregate_metrics)
    for result in fold_metrics + slice_metrics:
        result["revision"] = "ridge_log_features_v2"

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "baseline_metrics.csv"
    slices_path = output_dir / "baseline_slice_metrics.csv"
    predictions_path = output_dir / "baseline_predictions.parquet"
    pd.DataFrame(fold_metrics).to_csv(metrics_path, index=False)
    pd.DataFrame(slice_metrics).to_csv(slices_path, index=False)
    predictions.to_parquet(predictions_path, index=False)

    try:
        import mlflow

        tracking_path = Path("mlflow.db").resolve().as_posix()
        mlflow.set_tracking_uri(f"sqlite:///{tracking_path}")
        mlflow.set_experiment("favorita-retail-forecasting")
        with mlflow.start_run(run_name="seasonal-naive-and-ridge-log-features"):
            mlflow.log_params(
                {
                    "horizon_days": HORIZON_DAYS,
                    "fold_cutoffs": ",".join(cutoff_dates),
                    "ridge_alpha": 10.0,
                    "ridge_input_transform": "log1p-skewed-numerics",
                    "target_transform": "log1p",
                    "stockout_cost": STOCKOUT_COST,
                    "overstock_cost": OVERSTOCK_COST,
                }
            )
            for result in fold_metrics:
                prefix = f"{result['fold']}_{result['model'].lower().replace(' ', '_')}"
                for metric in ("wape", "rmsle", "mae", "pinball_p50", "inventory_cost_total"):
                    value = result.get(metric)
                    if value is not None:
                        mlflow.log_metric(f"{prefix}_{metric}", float(value))
            for path in (metrics_path, slices_path):
                mlflow.log_artifact(str(path))
    except ImportError as error:
        raise RuntimeError("MLflow is required to track baseline experiments.") from error

    return {
        "status": "passed",
        "fold_cutoffs": list(cutoff_dates),
        "forecast_horizon_days": HORIZON_DAYS,
        "metrics_path": str(metrics_path),
        "slice_metrics_path": str(slices_path),
        "predictions_path": str(predictions_path),
        "revision": "ridge_log_features_v2",
        "metrics": fold_metrics,
    }
