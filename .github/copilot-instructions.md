# Project guardrails

- Build a CPU-friendly, reproducible retail demand forecasting and MLOps system for the Favorita dataset.
- Use Python 3.12 and `uv`; keep data, credentials, local tracking databases, and run outputs out of Git.
- Validate forecasts with strictly chronological rolling-origin splits. Construct every lag and rolling feature using information available at its forecast origin; fit learned preprocessing inside each training fold.
- Establish Seasonal Naive and Ridge baselines before evaluating LightGBM point and quantile models.
- Report WAPE, RMSLE, MAE, quantile pinball loss, asymmetric inventory cost, and meaningful demand/promotion slices. Never publish metrics or findings that were not generated from real Favorita data by repository code.
- Track experiments with MLflow; make promotion criteria explicit. Keep serving input validation, monitoring, explainability, and dashboards focused and testable.
- Use synthetic data only for unit tests and CI, never for reported results. Test temporal leakage protections and preserve honest failure reporting.
- Keep the stack lean and CPU-compatible. Do not introduce Kubernetes, Airflow, Kafka, Spark, Redis, cloud infrastructure, or deep-learning forecasters.
- Run focused tests and Ruff checks for each change; run `uv run pytest -q` at milestones. Update directly related documentation and keep changes scoped.
