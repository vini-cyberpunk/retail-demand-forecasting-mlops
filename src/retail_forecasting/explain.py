"""SHAP explanations for real test-horizon features and the promoted P50 model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from retail_forecasting.features import (
    HORIZON_DAYS,
    MODEL_FEATURES,
    build_feature_window,
    load_favorita_dataset,
)


def explain_promoted_model(
    model_path: Path = Path("models/latest.joblib"),
    data_dir: Path = Path("data/raw"),
    output_dir: Path = Path("reports"),
    sample_size: int = 1000,
) -> dict[str, Any]:
    """Compute global mean absolute SHAP values on known future forecast features."""
    if sample_size < 1:
        raise ValueError("sample_size must be positive.")
    plt.switch_backend("Agg")
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Promoted model artifact not found at {model_path}; train and promote a model first."
        )
    bundle = joblib.load(model_path)
    if 0.5 not in bundle.get("models", {}):
        raise ValueError("Model artifact does not contain a P50 model.")

    dataset = load_favorita_dataset(data_dir)
    last_observed_index = int(np.flatnonzero(dataset.observed.any(axis=0))[-1])
    target_indices = np.arange(
        last_observed_index + 1,
        last_observed_index + HORIZON_DAYS + 1,
        dtype=np.int32,
    )
    future = build_feature_window(dataset, last_observed_index, target_indices)
    sample = future[list(MODEL_FEATURES)].sample(
        n=min(sample_size, len(future)),
        random_state=42,
    )
    explainer = shap.TreeExplainer(bundle["models"][0.5])
    shap_values = np.asarray(explainer.shap_values(sample, check_additivity=False))
    if shap_values.ndim != 2 or shap_values.shape[1] != len(MODEL_FEATURES):
        raise ValueError(f"Unexpected SHAP output shape: {shap_values.shape}.")

    importance = pd.DataFrame(
        {
            "feature": list(MODEL_FEATURES),
            "mean_absolute_shap": np.abs(shap_values).mean(axis=0),
        }
    ).sort_values("mean_absolute_shap", ascending=False)
    output_dir.mkdir(parents=True, exist_ok=True)
    importance_path = output_dir / "shap_feature_importance.csv"
    chart_path = output_dir / "shap_feature_importance.png"
    summary_path = output_dir / "shap_summary.json"
    importance.to_csv(importance_path, index=False)

    top = importance.head(20).sort_values("mean_absolute_shap")
    figure, axis = plt.subplots(figsize=(9, 7))
    axis.barh(top["feature"], top["mean_absolute_shap"], color="#2563eb")
    axis.set_xlabel("Mean absolute SHAP value")
    axis.set_title("P50 forecast feature importance")
    figure.tight_layout()
    figure.savefig(chart_path, dpi=160)
    plt.close(figure)

    result: dict[str, Any] = {
        "status": "passed",
        "model_training_end_date": bundle["training_end_date"],
        "explained_target_dates": [
            str(dataset.dates[target_indices[0]].date()),
            str(dataset.dates[target_indices[-1]].date()),
        ],
        "sample_rows": len(sample),
        "method": "mean absolute TreeSHAP; P50 model; real known test-horizon features",
        "top_features": importance.head(10).to_dict(orient="records"),
        "importance_path": str(importance_path),
        "chart_path": str(chart_path),
    }
    summary_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
