# Retail Demand Forecasting & MLOps Engine

[![CI](https://github.com/vini-cyberpunk/retail-demand-forecasting-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/vini-cyberpunk/retail-demand-forecasting-mlops/actions/workflows/ci.yml)
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://retail-demand-forecasting-mlops.streamlit.app/)

**[Try the Live Dashboard](https://retail-demand-forecasting-mlops.streamlit.app/)**

Leakage-aware, CPU-friendly 16-day demand forecasts for the Kaggle
Corporación Favorita Store Sales dataset. The repository includes data checks,
chronological baselines and LightGBM quantiles, inventory-aware promotion,
MLflow tracking, drift monitoring, SHAP, a validated FastAPI service, and a
Streamlit diagnostics dashboard.

## Results from the real Favorita data

The committed reports were generated from the six real Kaggle CSVs. The
training data has 3,000,888 daily store-family rows across 54 stores, 33
families, and 1,782 series (2013-01-01 to 2017-08-15). The test horizon is
16 days and has 28,512 rows. In training, 31.3% of rows have zero sales and
20.4% are promoted. Four missing training dates are Christmas holidays, each
with a national holiday record; those unobserved closures are not treated as
zero-sales labels. The source covers five store types and 17 clusters. Its
profile records 28-day sales totals of 21.31M before and 24.66M after the 2016
earthquake; this is descriptive context, not a causal estimate. Days since the
event is available as a time-varying feature.

Three 16-day rolling-origin evaluations use origins 2017-06-29, 2017-07-15,
and 2017-07-30. On the pooled 85,536 forecast rows:

| Model / decision | WAPE | RMSLE | MAE | 9:1 inventory cost |
|---|---:|---:|---:|---:|
| Seasonal Naive | 0.2918 | 0.6308 | 140.32 | 65.23M |
| Ridge with fold-fitted log/scale preprocessing | 0.2195 | 0.4661 | 105.56 | 34.50M |
| LightGBM P50 | 0.1800 | 0.4230 | 86.56 | 47.20M |
| LightGBM P90 order policy | — | — | — | **18.12M** |

Inventory costs are modeled cost units, not currency, using stockout cost 9
and overstock cost 1. The P50 model
improves point accuracy but is not the best inventory decision at that cost
ratio; the P90 policy lowers the pooled validation cost by 47.5% versus the
Ridge point-forecast policy. Promotion required the candidate to beat the best
baseline on P50 WAPE, P50 RMSLE, and P90 inventory cost. All three gates passed.

Pooled quantile pinball losses are 32.46 (P10), 43.28 (P50), and 21.19 (P90).
These are quantile losses, not a claim that intervals are calibrated. Slice
analysis reveals an important limit: P50 WAPE is 0.175 for high-volume families
and 0.793 for intermittent families. Use the saved reports to inspect promo
and non-promo performance as well as fold-level variation.

The final model produces P10/P50/P90 forecasts for the Kaggle test horizon.
Test labels are not provided, so no test accuracy is reported. The exported
Kaggle submission uses P50 and contains 28,512 rows. Quantile outputs are
monotonically corrected when independent quantile models cross (381 validation
rows and 154 final test rows adjusted).

### Results and diagnostics

- [Data quality and EDA profile](reports/data_profile.json)
- [Experiment iteration comparison](reports/experiment_iterations.csv)
- [Baseline metrics](reports/baseline_metrics.csv) and [baseline slices](reports/baseline_slice_metrics.csv)
- [Quantile metrics](reports/quantile_metrics.csv) and [quantile slices](reports/quantile_slice_metrics.csv)
- [Promotion decision](reports/model_promotion.json)
- [Test-horizon forecasts](reports/test_forecasts.csv) and [Kaggle submission](reports/submission.csv)
- [Feature drift report](reports/drift_summary.json) and [drift details](reports/drift_report.csv)
- [SHAP summary](reports/shap_summary.json), [feature importance](reports/shap_feature_importance.csv), and chart:

![Mean absolute TreeSHAP feature importance for 1,000 real known test-horizon feature rows](reports/shap_feature_importance.png)

The drift monitor flags 10 numerical features against pooled same-season
16-day reference windows from 2014-2016 and recommends retraining. This is a
feature-distribution alert, not evidence of degraded forecast accuracy: test
labels are unavailable. SHAP importances describe model attribution, not
causal effects.

## Architecture and safeguards

1. **Validate and profile:** DuckDB checks CSV schemas, nulls, duplicate keys,
   complete store-family panels, the 16-day test horizon, and explained
   calendar gaps. It materializes local Parquet tables for efficient reuse.
2. **Build point-in-time features:** Lags, rolling statistics, transactions,
   and oil values end at each forecast origin. Future features are limited to
   known promotions, holidays, store metadata, and calendar values. A
   future-perturbation test changes target values after an origin and asserts
   that its features do not change.
3. **Evaluate chronologically:** Seasonal Naive and Ridge precede LightGBM.
   The Ridge preprocessing is fitted within each training fold. Validation
   reports WAPE, RMSLE, MAE, quantile pinball loss, asymmetric inventory cost,
   and high-volume/intermittent and promo/non-promo slices.
4. **Promote and monitor:** Three LightGBM quantile models are tracked in local
   MLflow. The model registry alias `champion` is assigned only after explicit
   baseline-relative gates pass. PSI and KS thresholds are reported with a
   retraining recommendation.
5. **Serve and inspect:** FastAPI validates request shape and forecast horizon;
   Streamlit explores saved validation predictions, uncertainty, slices, and
   drift.

The validation window is a short 2017 historical period, and model performance
may change across seasons, stores, or future regimes. The saved metrics are
descriptive of these rolling origins, not a guarantee of future performance.

## Setup and reproduce

Requires Linux/macOS, Python 3.12, `uv`, and the Kaggle dataset files. Download
the six CSVs from the Favorita competition and place them in `data/raw/`:
`train.csv`, `test.csv`, `stores.csv`, `oil.csv`, `holidays_events.csv`, and
`transactions.csv`. Data and model outputs are intentionally excluded from Git.

```bash
uv python install 3.12
uv sync --extra dev --python 3.12
uv run retail-forecast validate-data
uv run retail-forecast prepare-data
uv run retail-forecast profile-data
uv run retail-forecast evaluate-baselines
uv run retail-forecast evaluate-quantiles
uv run retail-forecast monitor-drift
uv run retail-forecast explain-model
uv run retail-forecast export-submission
```

`evaluate-baselines` and `evaluate-quantiles` write fold metrics, prediction
artifacts, and MLflow runs. Quantile training writes the local model bundle to
`models/latest.joblib` and registers the promoted model in `mlflow.db`. Raw
data, processed data, model bundles, MLflow files, and environment directories
are ignored by Git.

Run the test and lint suites:

```bash
uv run pytest -q
uv run ruff check .
uv lock --check
```

Tests and CI use small synthetic fixtures only; reported model results above
are generated from the real dataset. CI intentionally does not download
competition data or train models.

## API, dashboard, and container

After running the pipeline and producing `models/latest.joblib`, start the API:

```bash
uv run uvicorn retail_forecasting.api:app --host 127.0.0.1 --port 8000
```

The service provides `GET /health`, `GET /model-info`, and `POST /predict`.
The health endpoint returns 503 until a compatible promoted model is present.
The predict endpoint accepts up to 1,000 feature-complete items per request;
each item's target date must match its origin date plus its stated horizon.

Run the diagnostics dashboard in another terminal:

```bash
uv run streamlit run src/retail_forecasting/dashboard.py
```

Build and run the CPU-only API container, mounting the locally generated model:

```bash
docker build -t retail-demand-forecasting .
docker run --rm -p 8000:8000 \
  -v "$PWD/models:/app/models:ro" \
  retail-demand-forecasting
```

## Repository map

- `src/retail_forecasting/data.py` — validation, profiling, DuckDB/Parquet prep
- `src/retail_forecasting/features.py` — point-in-time features and data arrays
- `src/retail_forecasting/modeling.py` — chronological baselines and metrics
- `src/retail_forecasting/boosting.py` — LightGBM quantiles and promotion
- `src/retail_forecasting/monitoring.py` — PSI/KS feature drift
- `src/retail_forecasting/api.py` — validated inference API
- `src/retail_forecasting/dashboard.py` — Streamlit diagnostics
- `tests/` — data, leakage, metrics, model-output, monitoring, and API tests
