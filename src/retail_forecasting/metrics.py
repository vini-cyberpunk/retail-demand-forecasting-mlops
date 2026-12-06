"""Forecast accuracy, quantile, and asymmetric inventory-cost metrics."""

from __future__ import annotations

import numpy as np


def _validated_arrays(actual: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    truth = np.asarray(actual, dtype=np.float64)
    forecast = np.asarray(predicted, dtype=np.float64)
    if truth.shape != forecast.shape:
        raise ValueError(f"Shape mismatch: actual {truth.shape}, predicted {forecast.shape}.")
    if truth.size == 0:
        raise ValueError("Metrics require at least one observation.")
    if not np.isfinite(truth).all() or not np.isfinite(forecast).all():
        raise ValueError("Metrics require finite actual and forecast values.")
    if (truth < 0).any():
        raise ValueError("Favorita demand labels must be non-negative.")
    return truth, np.maximum(forecast, 0)


def point_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Return WAPE, RMSLE, and MAE for non-negative demand forecasts."""
    truth, forecast = _validated_arrays(actual, predicted)
    total_demand = float(truth.sum())
    if total_demand <= 0:
        raise ValueError("WAPE is undefined when the slice has no actual demand.")
    return {
        "wape": float(np.abs(truth - forecast).sum() / total_demand),
        "rmsle": float(np.sqrt(np.mean(np.square(np.log1p(truth) - np.log1p(forecast))))),
        "mae": float(np.mean(np.abs(truth - forecast))),
    }


def pinball_loss(actual: np.ndarray, predicted: np.ndarray, quantile: float) -> float:
    """Return mean pinball loss for a forecast quantile in (0, 1)."""
    if not 0 < quantile < 1:
        raise ValueError("quantile must be strictly between zero and one.")
    truth, forecast = _validated_arrays(actual, predicted)
    error = truth - forecast
    return float(np.maximum(quantile * error, (quantile - 1) * error).mean())


def inventory_cost(
    actual: np.ndarray,
    order_quantity: np.ndarray,
    *,
    stockout_cost: float = 9.0,
    overstock_cost: float = 1.0,
) -> dict[str, float]:
    """Score demand shortfalls and excess inventory under explicit unit costs."""
    if stockout_cost <= 0 or overstock_cost <= 0:
        raise ValueError("Inventory costs must be positive.")
    truth, order = _validated_arrays(actual, order_quantity)
    stockout_units = np.maximum(truth - order, 0)
    overstock_units = np.maximum(order - truth, 0)
    total_cost = stockout_cost * stockout_units.sum() + overstock_cost * overstock_units.sum()
    return {
        "stockout_units": float(stockout_units.sum()),
        "overstock_units": float(overstock_units.sum()),
        "inventory_cost_total": float(total_cost),
        "inventory_cost_per_series_day": float(total_cost / truth.size),
    }
