from __future__ import annotations

import asyncio
from datetime import date
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient
from pydantic import ValidationError

from retail_forecasting.api import ForecastFeatures, create_app


def _valid_features() -> dict[str, object]:
    return {
        "origin_date": date(2017, 8, 15),
        "target_date": date(2017, 8, 16),
        "store_nbr": 1,
        "family": "GROCERY I",
        "city": "Quito",
        "state": "Pichincha",
        "type": "A",
        "cluster": "1",
        "horizon": 1,
        "onpromotion": 0,
        "origin_sales": 10.0,
        "origin_lag_7": 9.0,
        "origin_lag_14": 8.0,
        "origin_lag_28": 7.0,
        "origin_lag_364": 6.0,
        "rolling_mean_7": 9.0,
        "rolling_mean_28": 8.0,
        "rolling_mean_56": 7.0,
        "transactions_origin": 100.0,
        "transactions_lag_7": 90.0,
        "transactions_mean_7": 95.0,
        "oil_last": 60.0,
        "oil_age_days": 1,
        "day_of_week": 2,
        "month": 8,
        "day_of_month": 16,
        "day_of_year_sin": 0.9,
        "day_of_year_cos": -0.3,
        "is_weekend": 0,
        "is_payday": 0,
        "days_after_earthquake": 487,
        "holiday_national": 0,
        "holiday_regional": 0,
        "holiday_local": 0,
    }


def test_feature_request_rejects_target_horizon_mismatch() -> None:
    request = _valid_features()
    request["target_date"] = date(2017, 8, 17)

    with pytest.raises(ValidationError, match="horizon days"):
        ForecastFeatures.model_validate(request)


def test_feature_request_rejects_non_finite_and_bad_calendar() -> None:
    nan_req = _valid_features()
    nan_req["origin_sales"] = float("nan")
    with pytest.raises(ValidationError):
        ForecastFeatures.model_validate(nan_req)

    inf_req = _valid_features()
    inf_req["oil_last"] = float("inf")
    with pytest.raises(ValidationError):
        ForecastFeatures.model_validate(inf_req)

    bad_dow = _valid_features()
    bad_dow["day_of_week"] = 0  # 2017-08-16 is Wednesday (2)
    with pytest.raises(ValidationError, match="day_of_week"):
        ForecastFeatures.model_validate(bad_dow)

    bad_weekend = _valid_features()
    bad_weekend["is_weekend"] = 1
    with pytest.raises(ValidationError, match="is_weekend"):
        ForecastFeatures.model_validate(bad_weekend)


class _ConstModel:
    def __init__(self, val: float) -> None:
        self.val = val

    def predict(self, frame):
        import numpy as np

        return np.full(len(frame), self.val, dtype=np.float32)


def test_predict_returns_monotonic_quantiles_with_loaded_bundle(tmp_path: Path) -> None:
    import joblib

    from retail_forecasting.features import MODEL_FEATURES

    bundle = {
        "models": {0.1: _ConstModel(2.0), 0.5: _ConstModel(1.5), 0.9: _ConstModel(4.0)},
        "categories": {
            "store_nbr": ["1"],
            "family": ["GROCERY I"],
            "city": ["Quito"],
            "state": ["Pichincha"],
            "type": ["A"],
            "cluster": ["1"],
        },
        "feature_names": list(MODEL_FEATURES),
        "target_transform": "identity",
        "training_end_date": "2017-08-15",
        "quantiles": [0.1, 0.5, 0.9],
        "validation_metrics": {},
        "inventory_cost": {},
    }
    model_path = tmp_path / "latest.joblib"
    joblib.dump(bundle, model_path)

    async def post_predict():
        payload = _valid_features()
        payload["origin_date"] = payload["origin_date"].isoformat()
        payload["target_date"] = payload["target_date"].isoformat()
        async with AsyncClient(
            transport=ASGITransport(app=create_app(model_path=model_path)),
            base_url="http://test",
        ) as client:
            return await client.post("/predict", json={"items": [payload]})

    response = asyncio.run(post_predict())
    assert response.status_code == 200
    body = response.json()
    assert body["training_end_date"] == "2017-08-15"
    fc = body["forecasts"][0]
    assert fc["p10"] <= fc["p50"] <= fc["p90"]
    assert fc["p10"] == 2.0 and fc["p50"] == 2.0 and fc["p90"] == 4.0


def test_unavailable_model_is_reported_as_not_ready() -> None:
    async def get_health():
        async with AsyncClient(
            transport=ASGITransport(app=create_app(model_path=Path("missing.joblib"))),
            base_url="http://test",
        ) as client:
            return await client.get("/health")

    response = asyncio.run(get_health())
    assert response.status_code == 503
    assert "No promoted model artifact" in response.json()["detail"]
