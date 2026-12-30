from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from retail_forecasting.features import (
    CATEGORICAL_FEATURES,
    MAX_HISTORY_DAYS,
    MODEL_FEATURES,
    ForecastDataset,
    build_feature_window,
    build_training_examples,
)


def _dataset(days: int = 400) -> ForecastDataset:
    series = pd.DataFrame(
        {
            "store_nbr": [1],
            "family": ["GROCERY I"],
            "city": ["Quito"],
            "state": ["Pichincha"],
            "type": ["A"],
            "cluster": [1],
        }
    )
    categories = {
        column: sorted(series[column].astype(str).unique().tolist())
        for column in CATEGORICAL_FEATURES
    }
    sales = np.arange(days, dtype=np.float32).reshape(1, -1)
    return ForecastDataset(
        dates=pd.date_range("2013-01-01", periods=days),
        series=series,
        series_store_ids=np.array([0], dtype=np.int32),
        sales=sales,
        observed=np.ones((1, days), dtype=bool),
        promotion=np.zeros((1, days), dtype=np.int16),
        transactions=np.ones((1, days), dtype=np.float32),
        oil_values=np.ones(days, dtype=np.float32),
        oil_age_days=np.zeros(days, dtype=np.int16),
        holiday_flags=np.zeros((3, 1, days), dtype=np.uint8),
        categories=categories,
    )


def test_features_are_invariant_to_future_target_perturbations() -> None:
    origin = MAX_HISTORY_DAYS
    targets = np.arange(origin + 1, origin + 17)
    original = _dataset()
    perturbed = replace(original, sales=original.sales.copy())
    perturbed.sales[:, targets[0] :] = 1_000_000

    before = build_feature_window(original, origin, targets)
    after = build_feature_window(perturbed, origin, targets)

    assert_frame_equal(before[list(MODEL_FEATURES)], after[list(MODEL_FEATURES)])
    assert before["origin_sales"].eq(origin).all()
    assert before["origin_lag_7"].eq(origin - 7).all()
    # seasonal_naive must match the most recent same weekday at or before origin
    for horizon in range(1, 17):
        target_idx = origin + horizon
        sn_val = float(before.loc[before["horizon"] == horizon, "seasonal_naive"].iloc[0])
        assert sn_val <= origin
        assert (target_idx - int(sn_val)) % 7 == 0
        assert (target_idx - int(sn_val)) in (7, 14, 21)


def test_training_examples_never_cross_cutoff_or_label_closed_days() -> None:
    dataset = _dataset()
    dataset.observed[0, 380] = False
    dataset.sales[0, 380] = 0
    cutoff = len(dataset.dates) - 1

    examples = build_training_examples(dataset, cutoff)

    assert examples["date"].max() <= dataset.dates[cutoff].to_datetime64()
    assert not examples["date"].eq(dataset.dates[380].to_datetime64()).any()
    assert (examples["origin_date"] < examples["date"]).all()
