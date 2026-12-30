"""Validated FastAPI inference surface for promoted quantile forecasts."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from retail_forecasting.boosting import _predict_quantiles
from retail_forecasting.features import CATEGORICAL_FEATURES, MODEL_FEATURES


class ForecastFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    origin_date: date
    target_date: date
    store_nbr: int = Field(gt=0)
    family: str = Field(min_length=1)
    city: str = Field(min_length=1)
    state: str = Field(min_length=1)
    type: str = Field(min_length=1)
    cluster: str = Field(min_length=1)
    horizon: int = Field(ge=1, le=16)
    onpromotion: int = Field(ge=0)
    origin_sales: float = Field(ge=0, allow_inf_nan=False)
    origin_lag_7: float = Field(ge=0, allow_inf_nan=False)
    origin_lag_14: float = Field(ge=0, allow_inf_nan=False)
    origin_lag_28: float = Field(ge=0, allow_inf_nan=False)
    origin_lag_364: float = Field(ge=0, allow_inf_nan=False)
    rolling_mean_7: float = Field(ge=0, allow_inf_nan=False)
    rolling_mean_28: float = Field(ge=0, allow_inf_nan=False)
    rolling_mean_56: float = Field(ge=0, allow_inf_nan=False)
    transactions_origin: float = Field(ge=0, allow_inf_nan=False)
    transactions_lag_7: float = Field(ge=0, allow_inf_nan=False)
    transactions_mean_7: float = Field(ge=0, allow_inf_nan=False)
    oil_last: float = Field(ge=0, allow_inf_nan=False)
    oil_age_days: int = Field(ge=0)
    day_of_week: int = Field(ge=0, le=6)
    month: int = Field(ge=1, le=12)
    day_of_month: int = Field(ge=1, le=31)
    day_of_year_sin: float = Field(ge=-1, le=1, allow_inf_nan=False)
    day_of_year_cos: float = Field(ge=-1, le=1, allow_inf_nan=False)
    is_weekend: int = Field(ge=0, le=1)
    is_payday: int = Field(ge=0, le=1)
    days_after_earthquake: int = Field(ge=0)
    holiday_national: int = Field(ge=0, le=1)
    holiday_regional: int = Field(ge=0, le=1)
    holiday_local: int = Field(ge=0, le=1)

    @model_validator(mode="after")
    def target_must_match_horizon(self) -> ForecastFeatures:
        if (self.target_date - self.origin_date).days != self.horizon:
            raise ValueError("target_date must be horizon days after origin_date.")
        if self.day_of_week != self.target_date.weekday():
            raise ValueError("day_of_week must match target_date.weekday().")
        if self.month != self.target_date.month:
            raise ValueError("month must match target_date.month.")
        if self.day_of_month != self.target_date.day:
            raise ValueError("day_of_month must match target_date.day.")
        expected_weekend = int(self.target_date.weekday() >= 5)
        if self.is_weekend != expected_weekend:
            raise ValueError("is_weekend must match target_date.")
        return self


class ForecastRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[ForecastFeatures] = Field(min_length=1, max_length=1000)


class ForecastValue(BaseModel):
    target_date: date
    store_nbr: int
    family: str
    p10: float
    p50: float
    p90: float


class ForecastResponse(BaseModel):
    training_end_date: str
    forecasts: list[ForecastValue]


def create_app(model_path: Path = Path("models/latest.joblib")) -> FastAPI:
    application = FastAPI(
        title="Retail Demand Forecast API",
        version="1.0.0",
        description="Point-in-time validated 16-day quantile forecasts.",
    )
    bundle: dict[str, Any] | None = None
    if model_path.is_file():
        loaded = joblib.load(model_path)
        if (
            "models" not in loaded
            or "categories" not in loaded
            or "feature_names" not in loaded
            or tuple(loaded["feature_names"]) != tuple(MODEL_FEATURES)
        ):
            raise ValueError(f"Model artifact at {model_path} has an incompatible schema.")
        if any(quantile not in loaded["models"] for quantile in (0.1, 0.5, 0.9)):
            raise ValueError(f"Model artifact at {model_path} is missing a required quantile.")
        bundle = loaded

    application.state.model_bundle = bundle

    @application.get("/health")
    def health() -> dict[str, str]:
        if application.state.model_bundle is None:
            raise HTTPException(
                status_code=503,
                detail="No promoted model artifact is available; run the training pipeline first.",
            )
        return {"status": "ok"}

    @application.get("/model-info")
    def model_info() -> dict[str, Any]:
        active_bundle = application.state.model_bundle
        if active_bundle is None:
            raise HTTPException(status_code=503, detail="No promoted model artifact is available.")
        return {
            "training_end_date": active_bundle["training_end_date"],
            "quantiles": active_bundle["quantiles"],
            "validation_metrics": active_bundle["validation_metrics"],
            "inventory_cost": active_bundle["inventory_cost"],
            "feature_count": len(active_bundle["feature_names"]),
        }

    @application.post("/predict", response_model=ForecastResponse)
    def predict(request: ForecastRequest) -> ForecastResponse:
        active_bundle = application.state.model_bundle
        if active_bundle is None:
            raise HTTPException(status_code=503, detail="No promoted model artifact is available.")

        rows = [item.model_dump(exclude={"origin_date", "target_date"}) for item in request.items]
        frame = pd.DataFrame(rows)
        frame["store_nbr"] = frame["store_nbr"].astype(str)
        for column in CATEGORICAL_FEATURES:
            categories = active_bundle["categories"][column]
            frame[column] = pd.Categorical(frame[column], categories=categories)
            if frame[column].isna().any():
                raise HTTPException(
                    status_code=422,
                    detail=f"Request contains an unseen value for categorical feature {column!r}.",
                )
        quantiles, _, _ = _predict_quantiles(
            active_bundle["models"],
            frame[list(MODEL_FEATURES)],
            active_bundle["target_transform"],
        )
        forecasts = [
            ForecastValue(
                target_date=item.target_date,
                store_nbr=item.store_nbr,
                family=item.family,
                p10=float(values[0]),
                p50=float(values[1]),
                p90=float(values[2]),
            )
            for item, values in zip(request.items, quantiles, strict=True)
        ]
        return ForecastResponse(
            training_end_date=active_bundle["training_end_date"],
            forecasts=forecasts,
        )

    return application


app = create_app()
