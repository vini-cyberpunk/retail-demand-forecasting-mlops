"""Streamlit diagnostics for saved real-data forecasts and validation artifacts."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st


def main() -> None:
    st.set_page_config(page_title="Retail Forecast Diagnostics", layout="wide")
    st.title("Retail Demand Forecast Diagnostics")
    st.caption("Real Favorita rolling-origin predictions, uncertainty, and error slices.")

    prediction_path = Path("reports/quantile_predictions.parquet")
    metrics_path = Path("reports/quantile_metrics.csv")
    slice_path = Path("reports/quantile_slice_metrics.csv")
    if not prediction_path.is_file() or not metrics_path.is_file():
        st.error("Run `uv run retail-forecast evaluate-quantiles` before opening the dashboard.")
        st.stop()

    predictions = pd.read_parquet(prediction_path)
    metrics = pd.read_csv(metrics_path)
    slices = pd.read_csv(slice_path) if slice_path.is_file() else pd.DataFrame()
    predictions["date"] = pd.to_datetime(predictions["date"])
    folds = sorted(predictions["fold"].astype(str).unique())

    fold = st.selectbox("Walk-forward origin", folds, index=len(folds) - 1)
    fold_predictions = predictions.loc[predictions["fold"].astype(str) == fold]
    families = sorted(fold_predictions["family"].astype(str).unique())
    family = st.selectbox("Family", families)
    family_predictions = fold_predictions.loc[
        fold_predictions["family"].astype(str) == family
    ]
    stores = sorted(family_predictions["store_nbr"].astype(str).unique())
    store = st.selectbox("Store", stores)
    series = family_predictions.loc[family_predictions["store_nbr"].astype(str) == store]
    series = series.sort_values("date")

    point_metric = metrics.loc[
        (metrics["fold"].astype(str) == fold) & (metrics["model"] == "LightGBM-P50")
    ]
    if not point_metric.empty:
        row = point_metric.iloc[0]
        columns = st.columns(4)
        columns[0].metric("WAPE", f"{row['wape']:.3f}")
        columns[1].metric("RMSLE", f"{row['rmsle']:.3f}")
        columns[2].metric("MAE", f"{row['mae']:.1f}")
        columns[3].metric("P90 inventory cost", f"{row['p90_inventory_cost_total']:,.0f}")

    chart = go.Figure()
    chart.add_trace(
        go.Scatter(
            x=series["date"],
            y=series["p90"],
            mode="lines",
            name="P90",
            line={"width": 0},
            showlegend=False,
        )
    )
    chart.add_trace(
        go.Scatter(
            x=series["date"],
            y=series["p10"],
            mode="lines",
            name="P10-P90 interval",
            fill="tonexty",
            fillcolor="rgba(31, 119, 180, 0.18)",
            line={"width": 0},
        )
    )
    chart.add_trace(
        go.Scatter(x=series["date"], y=series["p50"], mode="lines+markers", name="P50")
    )
    chart.add_trace(
        go.Scatter(x=series["date"], y=series["target"], mode="lines+markers", name="Actual")
    )
    chart.update_layout(
        title=f"{family} · Store {store}",
        xaxis_title="Target date",
        yaxis_title="Sales",
        hovermode="x unified",
    )
    st.plotly_chart(chart, use_container_width=True)

    left, right = st.columns(2)
    with left:
        st.subheader("Error slices")
        if not slices.empty:
            st.dataframe(
                slices.loc[
                    (slices["fold"].astype(str) == fold)
                    & (slices["model"] == "LightGBM-P50"),
                    ["slice", "rows", "wape", "rmsle", "mae"],
                ],
                use_container_width=True,
                hide_index=True,
            )
    with right:
        st.subheader("Drift status")
        summary_path = Path("reports/drift_summary.json")
        if summary_path.is_file():
            drift = json.loads(summary_path.read_text(encoding="utf-8"))
            st.write(f"Status: **{drift['status']}**")
            st.write(f"Retrain recommended: **{drift['retrain_recommended']}**")
            if drift["alert_features"]:
                st.write("Alert features:", ", ".join(drift["alert_features"]))
        else:
            st.info("Run `uv run retail-forecast monitor-drift` to calculate current drift.")

    st.subheader("Forecast rows")
    st.dataframe(
        series[
            ["date", "horizon", "onpromotion", "target", "p10", "p50", "p90"]
        ],
        use_container_width=True,
        hide_index=True,
    )


if __name__ == "__main__":
    main()
