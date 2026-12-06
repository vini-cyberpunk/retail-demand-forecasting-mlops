from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from retail_forecasting.boosting import (
    _predict_quantiles,
    _write_iteration_summary,
    export_kaggle_submission,
)
from retail_forecasting.features import MODEL_FEATURES


class _FixedModel:
    def __init__(self, value: float) -> None:
        self.value = value

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return np.full(len(features), self.value, dtype=np.float32)


def test_quantile_crossings_are_counted_and_corrected_monotonically() -> None:
    models = {
        0.1: _FixedModel(2.0),
        0.5: _FixedModel(1.0),
        0.9: _FixedModel(3.0),
    }
    frame = pd.DataFrame({name: [0.0, 1.0] for name in MODEL_FEATURES})

    values, crossing_rows, adjusted_rows = _predict_quantiles(models, frame)

    assert crossing_rows == 2
    assert adjusted_rows == 2
    assert np.all(values[:, 0] <= values[:, 1])
    assert np.all(values[:, 1] <= values[:, 2])


def test_identity_target_transform_keeps_nonnegative_predictions_on_sales_scale() -> None:
    models = {
        0.1: _FixedModel(2.0),
        0.5: _FixedModel(3.0),
        0.9: _FixedModel(4.0),
    }
    frame = pd.DataFrame({name: [0.0] for name in MODEL_FEATURES})

    values, crossing_rows, adjusted_rows = _predict_quantiles(
        models, frame, target_transform="identity"
    )

    assert values.tolist() == [[2.0, 3.0, 4.0]]
    assert crossing_rows == adjusted_rows == 0


def test_iteration_summary_accepts_quantile_metrics_without_slice_column(
    tmp_path,
) -> None:
    pd.DataFrame(
        [
            {
                "fold": "all",
                "model": "LightGBM-P50",
                "wape": 0.2,
                "rmsle": 0.4,
                "mae": 10.0,
                "p50_inventory_cost_total": 100.0,
                "p90_inventory_cost_total": 50.0,
            }
        ]
    ).to_csv(tmp_path / "iteration_lgbm_log_target_v1.csv", index=False)

    summary_path = _write_iteration_summary(tmp_path)
    summary = pd.read_csv(summary_path)

    assert summary.loc[0, "revision"] == "lightgbm_log_target_v1"
    assert summary.loc[0, "p50_inventory_cost"] == 100.0
    assert summary.loc[0, "p90_inventory_cost"] == 50.0


def test_submission_export_validates_and_writes_kaggle_schema(tmp_path) -> None:
    forecast_path = tmp_path / "forecasts.csv"
    output_path = tmp_path / "submission.csv"
    pd.DataFrame({"id": [1, 2], "p50": [0.0, 3.5], "p10": [0.0, 2.0]}).to_csv(
        forecast_path, index=False
    )

    result = export_kaggle_submission(forecast_path, output_path)

    assert result["rows"] == 2
    assert pd.read_csv(output_path).to_dict(orient="list") == {
        "id": [1, 2],
        "sales": [0.0, 3.5],
    }


@pytest.mark.parametrize("p50", [-1.0, np.nan, np.inf])
def test_submission_export_rejects_invalid_forecasts(tmp_path, p50) -> None:
    forecast_path = tmp_path / "forecasts.csv"
    pd.DataFrame({"id": [1], "p50": [p50]}).to_csv(forecast_path, index=False)

    with pytest.raises(ValueError, match="finite and non-negative"):
        export_kaggle_submission(forecast_path, tmp_path / "submission.csv")
