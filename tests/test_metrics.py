from __future__ import annotations

import numpy as np
import pytest

from retail_forecasting.metrics import inventory_cost, pinball_loss, point_metrics


def test_point_metrics_match_hand_calculated_example() -> None:
    result = point_metrics(np.array([0.0, 2.0]), np.array([1.0, 1.0]))

    assert result["wape"] == pytest.approx(1.0)
    assert result["rmsle"] == pytest.approx(
        np.sqrt((np.log1p(1) ** 2 + (np.log1p(2) - np.log1p(1)) ** 2) / 2)
    )
    assert result["mae"] == pytest.approx(1.0)


def test_pinball_and_inventory_cost_reflect_asymmetric_stockout_penalty() -> None:
    actual = np.array([0.0, 10.0])
    order = np.array([2.0, 6.0])

    assert pinball_loss(actual, order, 0.9) == pytest.approx(1.9)
    result = inventory_cost(actual, order, stockout_cost=9, overstock_cost=1)
    assert result["stockout_units"] == pytest.approx(4.0)
    assert result["overstock_units"] == pytest.approx(2.0)
    assert result["inventory_cost_total"] == pytest.approx(38.0)


def test_metrics_reject_negative_observations_and_invalid_quantiles() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        point_metrics(np.array([-1.0]), np.array([0.0]))
    with pytest.raises(ValueError, match="strictly between"):
        pinball_loss(np.array([1.0]), np.array([1.0]), 1.0)
