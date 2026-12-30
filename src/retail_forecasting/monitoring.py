"""Numerical feature drift checks using PSI and Kolmogorov-Smirnov statistics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from retail_forecasting.features import (
    HORIZON_DAYS,
    NUMERIC_FEATURES,
    build_feature_window,
    load_favorita_dataset,
)

PSI_ALERT_THRESHOLD = 0.2
KS_ALERT_THRESHOLD = 0.1
RETRAIN_ALERT_FEATURE_COUNT = 3
KNOWN_CALENDAR_FEATURES = {
    "horizon",
    "day_of_week",
    "month",
    "day_of_month",
    "day_of_year_sin",
    "day_of_year_cos",
    "is_weekend",
    "is_payday",
    "days_after_earthquake",
}
WINDOW_SCALAR_FEATURES = {
    "oil_last",
    "oil_age_days",
}


def _psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)[1:-1]))
    reference_counts = np.histogram(reference, bins=np.r_[-np.inf, edges, np.inf])[0]
    current_counts = np.histogram(current, bins=np.r_[-np.inf, edges, np.inf])[0]
    reference_share = np.clip(reference_counts / reference.size, 1e-6, None)
    current_share = np.clip(current_counts / current.size, 1e-6, None)
    divergence = (current_share - reference_share) * np.log(current_share / reference_share)
    return float(np.sum(divergence))


def feature_drift_report(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    *,
    psi_threshold: float = PSI_ALERT_THRESHOLD,
    ks_threshold: float = KS_ALERT_THRESHOLD,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Compare aligned numeric feature samples and return explicit drift alerts."""
    missing_columns = sorted(set(reference.columns) - set(current.columns))
    if missing_columns:
        raise ValueError(f"Current features are missing reference columns: {missing_columns}")
    if reference.empty or current.empty:
        raise ValueError("Drift analysis requires non-empty reference and current samples.")

    records: list[dict[str, Any]] = []
    for column in reference.columns:
        if not pd.api.types.is_numeric_dtype(
            reference[column]
        ) or not pd.api.types.is_numeric_dtype(current[column]):
            raise TypeError(f"Drift feature {column!r} must be numeric.")
        baseline = reference[column].to_numpy(dtype=np.float64)
        observed = current[column].to_numpy(dtype=np.float64)
        if not np.isfinite(baseline).all() or not np.isfinite(observed).all():
            raise ValueError(f"Drift feature {column!r} contains non-finite values.")
        psi = _psi(baseline, observed)
        ks_statistic = float(ks_2samp(baseline, observed).statistic)
        records.append(
            {
                "feature": column,
                "reference_rows": int(baseline.size),
                "current_rows": int(observed.size),
                "psi": psi,
                "ks_statistic": ks_statistic,
                "psi_alert": psi >= psi_threshold,
                "ks_alert": ks_statistic >= ks_threshold,
                "drift_alert": psi >= psi_threshold or ks_statistic >= ks_threshold,
            }
        )

    report = pd.DataFrame.from_records(records).sort_values(
        ["drift_alert", "psi"], ascending=[False, False]
    )
    alert_count = int(report["drift_alert"].sum())
    summary = {
        "status": "alert" if alert_count >= RETRAIN_ALERT_FEATURE_COUNT else "within_threshold",
        "alert_features": report.loc[report["drift_alert"], "feature"].tolist(),
        "alert_feature_count": alert_count,
        "retrain_recommended": alert_count >= RETRAIN_ALERT_FEATURE_COUNT,
        "psi_alert_threshold": psi_threshold,
        "ks_alert_threshold": ks_threshold,
        "retrain_alert_feature_count": RETRAIN_ALERT_FEATURE_COUNT,
    }
    return report, summary


def monitor_favorita_drift(
    data_dir: Path = Path("data/raw"),
    output_dir: Path = Path("reports"),
) -> dict[str, Any]:
    """Compare the final observed forecast window with the next real test horizon."""
    dataset = load_favorita_dataset(data_dir)
    last_observed_index = int(np.flatnonzero(dataset.observed.any(axis=0))[-1])
    current_targets = np.arange(
        last_observed_index + 1,
        last_observed_index + HORIZON_DAYS + 1,
        dtype=np.int32,
    )
    current_start = dataset.dates[current_targets[0]]
    reference_windows: list[pd.DataFrame] = []
    reference_years: list[int] = []
    first_reference_year = max(dataset.dates[0].year + 1, current_start.year - 3)
    for year in range(first_reference_year, current_start.year):
        try:
            start = pd.Timestamp(year, current_start.month, current_start.day)
        except ValueError:
            start = pd.Timestamp(year, current_start.month, 28)
        origin_index = dataset.dates.get_loc(start - pd.Timedelta(days=1))
        target_indices = np.arange(
            origin_index + 1,
            origin_index + HORIZON_DAYS + 1,
            dtype=np.int32,
        )
        if target_indices[-1] > last_observed_index:
            continue
        reference_windows.append(build_feature_window(dataset, origin_index, target_indices))
        reference_years.append(year)
    if not reference_windows:
        raise ValueError("No complete same-season reference windows are available.")
    reference = pd.concat(reference_windows, ignore_index=True)
    current = build_feature_window(dataset, last_observed_index, current_targets)
    drift_features = [
        feature
        for feature in NUMERIC_FEATURES
        if feature not in KNOWN_CALENDAR_FEATURES and feature not in WINDOW_SCALAR_FEATURES
    ]
    report, summary = feature_drift_report(
        reference[drift_features],
        current[drift_features],
    )
    window_scalars = {
        col: {
            "reference_values": sorted({float(v) for v in reference[col].unique()}),
            "current_value": float(current[col].iloc[0]),
        }
        for col in sorted(WINDOW_SCALAR_FEATURES)
        if col in reference.columns and col in current.columns
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "drift_report.csv"
    summary_path = output_dir / "drift_summary.json"
    report.to_csv(report_path, index=False)
    summary.update(
        {
            "reference_years": reference_years,
            "current_start_date": str(dataset.dates[current_targets[0]].date()),
            "current_end_date": str(dataset.dates[current_targets[-1]].date()),
            "report_path": str(report_path),
            "window_scalars_excluded_from_row_psi": window_scalars,
            "reference_method": (
                "pooled same-season 16-day windows; "
                "deterministic calendar and window-scalar features excluded"
            ),
        }
    )
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
