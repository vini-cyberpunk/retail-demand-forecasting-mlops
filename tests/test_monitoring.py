from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from retail_forecasting.monitoring import feature_drift_report


def test_identical_distributions_do_not_trigger_drift() -> None:
    reference = pd.DataFrame({"feature": np.arange(100, dtype=float)})

    report, summary = feature_drift_report(reference, reference.copy())

    assert report.loc[0, "psi"] == pytest.approx(0)
    assert report.loc[0, "ks_statistic"] == pytest.approx(0)
    assert summary["status"] == "within_threshold"
    assert not summary["retrain_recommended"]


def test_shifted_distributions_trigger_explicit_drift_alerts() -> None:
    reference = pd.DataFrame({"feature": np.arange(100, dtype=float)})
    current = pd.DataFrame({"feature": np.arange(100, dtype=float) + 100})

    report, summary = feature_drift_report(reference, current)

    assert report.loc[0, "drift_alert"]
    assert summary["alert_feature_count"] == 1
    assert not summary["retrain_recommended"]


def test_drift_rejects_misaligned_or_nonfinite_features() -> None:
    with pytest.raises(ValueError, match="missing reference columns"):
        feature_drift_report(pd.DataFrame({"feature": [1.0]}), pd.DataFrame({"other": [1.0]}))
    with pytest.raises(ValueError, match="non-finite"):
        feature_drift_report(pd.DataFrame({"feature": [np.nan]}), pd.DataFrame({"feature": [1.0]}))
