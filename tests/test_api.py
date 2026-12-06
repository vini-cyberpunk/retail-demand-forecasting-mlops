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
