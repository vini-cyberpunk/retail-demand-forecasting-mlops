"""Point-in-time features for fixed-origin 16-day retail forecasts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from retail_forecasting.data import _csv, validate_data

HORIZON_DAYS = 16
MAX_HISTORY_DAYS = 364
CATEGORICAL_FEATURES = ("store_nbr", "family", "city", "state", "type", "cluster")
NUMERIC_FEATURES = (
    "horizon",
    "onpromotion",
    "origin_sales",
    "origin_lag_7",
    "origin_lag_14",
    "origin_lag_28",
    "origin_lag_364",
    "rolling_mean_7",
    "rolling_mean_28",
    "rolling_mean_56",
    "transactions_origin",
    "transactions_lag_7",
    "transactions_mean_7",
    "oil_last",
    "oil_age_days",
    "day_of_week",
    "month",
    "day_of_month",
    "day_of_year_sin",
    "day_of_year_cos",
    "is_weekend",
    "is_payday",
    "days_after_earthquake",
    "holiday_national",
    "holiday_regional",
    "holiday_local",
)
MODEL_FEATURES = (*CATEGORICAL_FEATURES, *NUMERIC_FEATURES)


@dataclass
class ForecastDataset:
    dates: pd.DatetimeIndex
    series: pd.DataFrame
    series_store_ids: np.ndarray
    sales: np.ndarray
    observed: np.ndarray
    promotion: np.ndarray
    transactions: np.ndarray
    oil_values: np.ndarray
    oil_age_days: np.ndarray
    holiday_flags: np.ndarray
    categories: dict[str, list[str]]


def _read_table(
    connection: duckdb.DuckDBPyConnection,
    data_dir: Path,
    filename: str,
    columns: str,
) -> pd.DataFrame:
    parquet_path = data_dir.parent / "processed" / f"{Path(filename).stem}.parquet"
    if parquet_path.is_file():
        path = parquet_path.resolve().as_posix().replace("'", "''")
        source = f"read_parquet('{path}')"
    else:
        source = _csv(data_dir / filename)
    return connection.execute(f"SELECT {columns} FROM {source}").fetchdf()


def load_favorita_dataset(data_dir: Path = Path("data/raw")) -> ForecastDataset:
    """Load Favorita data into compact daily arrays and point-in-time covariates."""
    validation = validate_data(data_dir)
    if validation["status"] != "passed":
        failed = [check for check in validation["checks"] if not check["passed"]]
        raise ValueError(f"Favorita data validation failed: {failed}")
    with duckdb.connect() as connection:
        train = _read_table(
            connection,
            data_dir,
            "train.csv",
            "date::DATE AS date, store_nbr::INTEGER AS store_nbr, "
            "family::VARCHAR AS family, sales::DOUBLE AS sales, "
            "onpromotion::INTEGER AS onpromotion",
        )
        test = _read_table(
            connection,
            data_dir,
            "test.csv",
            "date::DATE AS date, store_nbr::INTEGER AS store_nbr, "
            "family::VARCHAR AS family, onpromotion::INTEGER AS onpromotion",
        )
        stores = _read_table(
            connection,
            data_dir,
            "stores.csv",
            "store_nbr::INTEGER AS store_nbr, city::VARCHAR AS city, "
            "state::VARCHAR AS state, type::VARCHAR AS type, cluster::INTEGER AS cluster",
        )
        oil = _read_table(
            connection,
            data_dir,
            "oil.csv",
            "date::DATE AS date, dcoilwtico::DOUBLE AS dcoilwtico",
        )
        holidays = _read_table(
            connection,
            data_dir,
            "holidays_events.csv",
            "date::DATE AS date, type::VARCHAR AS type, locale::VARCHAR AS locale, "
            "locale_name::VARCHAR AS locale_name, transferred::BOOLEAN AS transferred",
        )
        transactions = _read_table(
            connection,
            data_dir,
            "transactions.csv",
            "date::DATE AS date, store_nbr::INTEGER AS store_nbr, "
            "transactions::DOUBLE AS transactions",
        )

    train["date"] = pd.to_datetime(train["date"])
    test["date"] = pd.to_datetime(test["date"])
    holidays["date"] = pd.to_datetime(holidays["date"])
    oil["date"] = pd.to_datetime(oil["date"])
    transactions["date"] = pd.to_datetime(transactions["date"])

    train_index = pd.MultiIndex.from_frame(train[["store_nbr", "family"]])
    series_codes, unique_series = pd.factorize(train_index, sort=True)
    series = unique_series.to_frame(index=False)
    series.columns = ["store_nbr", "family"]
    series = series.merge(stores, on="store_nbr", how="left", validate="many_to_one")
    if series[["city", "state", "type", "cluster"]].isna().any().any():
        raise ValueError("Store metadata is missing for at least one training series.")

    dates = pd.date_range(train["date"].min(), test["date"].max(), freq="D")
    date_indices = dates.get_indexer(train["date"])
    if (date_indices < 0).any():
        raise ValueError("A training date falls outside the generated daily calendar.")
    series_count = len(series)
    date_count = len(dates)
    sales = np.zeros((series_count, date_count), dtype=np.float32)
    observed = np.zeros((series_count, date_count), dtype=bool)
    promotion = np.zeros((series_count, date_count), dtype=np.int16)
    sales[series_codes, date_indices] = train["sales"].to_numpy(dtype=np.float32)
    observed[series_codes, date_indices] = True
    promotion[series_codes, date_indices] = train["onpromotion"].to_numpy(dtype=np.int16)

    store_numbers = pd.Index(sorted(stores["store_nbr"].unique()))
    store_index = pd.Series(np.arange(len(store_numbers)), index=store_numbers)
    series_store_ids = (
        series["store_nbr"].map(store_index).to_numpy(dtype=np.int32, copy=True)
    )
    test_index = pd.MultiIndex.from_frame(test[["store_nbr", "family"]])
    test_series_ids = pd.MultiIndex.from_frame(series[["store_nbr", "family"]]).get_indexer(
        test_index
    )
    test_date_indices = dates.get_indexer(test["date"])
    if (test_series_ids < 0).any() or (test_date_indices < 0).any():
        raise ValueError("Test rows do not align with known series and forecast dates.")
    promotion[test_series_ids, test_date_indices] = test["onpromotion"].to_numpy(
        dtype=np.int16
    )

    transaction_matrix = np.zeros((len(store_numbers), date_count), dtype=np.float32)
    transaction_store_ids = transactions["store_nbr"].map(store_index).to_numpy(dtype=np.int32)
    transaction_date_indices = dates.get_indexer(transactions["date"])
    transaction_matrix[transaction_store_ids, transaction_date_indices] = transactions[
        "transactions"
    ].fillna(0).to_numpy(dtype=np.float32)

    oil_values = np.full(date_count, np.nan, dtype=np.float32)
    oil_date_indices = dates.get_indexer(oil["date"])
    valid_oil = (oil_date_indices >= 0) & oil["dcoilwtico"].notna().to_numpy()
    oil_values[oil_date_indices[valid_oil]] = oil.loc[valid_oil, "dcoilwtico"].to_numpy(
        dtype=np.float32
    )
    oil_observed = np.isfinite(oil_values)
    last_observed = np.maximum.accumulate(np.where(oil_observed, np.arange(date_count), -1))
    oil_age_days = np.where(last_observed >= 0, np.arange(date_count) - last_observed, -1)
    oil_values = pd.Series(oil_values).ffill().fillna(0).to_numpy(dtype=np.float32)

    holiday_flags = np.zeros((3, series_count, date_count), dtype=np.uint8)
    store_cities = series["city"].to_numpy()
    store_states = series["state"].to_numpy()
    locale_flag = {"National": 0, "Regional": 1, "Local": 2}
    holiday_types = {"Holiday", "Additional", "Transfer", "Bridge"}
    for event in holidays.itertuples(index=False):
        if (
            bool(event.transferred)
            or event.locale not in locale_flag
            or event.type not in holiday_types
        ):
            continue
        event_date_idx = dates.get_indexer([event.date])[0]
        if event_date_idx < 0:
            continue
        if event.locale == "National":
            matching_series = np.ones(series_count, dtype=bool)
        elif event.locale == "Regional":
            matching_series = store_states == event.locale_name
        else:
            matching_series = store_cities == event.locale_name
        holiday_flags[locale_flag[event.locale], matching_series, event_date_idx] = 1

    categories = {
        column: sorted(series[column].astype(str).unique().tolist())
        for column in CATEGORICAL_FEATURES
    }
    return ForecastDataset(
        dates=dates,
        series=series,
        series_store_ids=series_store_ids,
        sales=sales,
        observed=observed,
        promotion=promotion,
        transactions=transaction_matrix,
        oil_values=oil_values,
        oil_age_days=oil_age_days.astype(np.int16),
        holiday_flags=holiday_flags,
        categories=categories,
    )


def build_feature_window(
    dataset: ForecastDataset,
    origin_index: int,
    target_indices: np.ndarray,
    *,
    include_target: bool = False,
) -> pd.DataFrame:
    """Build features using history at/before origin and covariates known for target dates."""
    targets = np.asarray(target_indices, dtype=np.int32)
    if targets.ndim != 1 or len(targets) == 0:
        raise ValueError("target_indices must be a non-empty one-dimensional sequence.")
    if origin_index < MAX_HISTORY_DAYS:
        raise ValueError(f"origin_index must be at least {MAX_HISTORY_DAYS} days.")
    if origin_index >= len(dataset.dates):
        raise ValueError("origin_index is outside the available calendar.")
    if (targets <= origin_index).any() or (targets >= len(dataset.dates)).any():
        raise ValueError("Every target date must be after the origin and inside the calendar.")
    if (np.diff(targets) != 1).any():
        raise ValueError("Forecast targets must be consecutive calendar dates.")

    series_count = len(dataset.series)
    target_count = len(targets)
    row_count = series_count * target_count
    features: dict[str, np.ndarray] = {
        "date": np.repeat(dataset.dates[targets].to_numpy(), series_count),
        "origin_date": np.repeat(dataset.dates[origin_index].to_datetime64(), row_count),
        "horizon": np.repeat(targets - origin_index, series_count),
        "onpromotion": dataset.promotion[:, targets].T.reshape(-1),
        "origin_sales": np.tile(dataset.sales[:, origin_index], target_count),
        "origin_lag_7": np.tile(dataset.sales[:, origin_index - 7], target_count),
        "origin_lag_14": np.tile(dataset.sales[:, origin_index - 14], target_count),
        "origin_lag_28": np.tile(dataset.sales[:, origin_index - 28], target_count),
        "origin_lag_364": np.tile(dataset.sales[:, origin_index - 364], target_count),
        "seasonal_naive": np.stack(
            [
                dataset.sales[
                    :,
                    origin_index - ((origin_index - target) % 7),
                ]
                for target in targets
            ],
            axis=0,
        ).reshape(-1),
        "rolling_mean_7": np.tile(
            dataset.sales[:, origin_index - 6 : origin_index + 1].mean(axis=1), target_count
        ),
        "rolling_mean_28": np.tile(
            dataset.sales[:, origin_index - 27 : origin_index + 1].mean(axis=1), target_count
        ),
        "rolling_mean_56": np.tile(
            dataset.sales[:, origin_index - 55 : origin_index + 1].mean(axis=1), target_count
        ),
        "transactions_origin": np.tile(
            dataset.transactions[dataset.series_store_ids, origin_index], target_count
        ),
        "transactions_lag_7": np.tile(
            dataset.transactions[dataset.series_store_ids, origin_index - 7], target_count
        ),
        "transactions_mean_7": np.tile(
            dataset.transactions[
                dataset.series_store_ids, origin_index - 6 : origin_index + 1
            ].mean(axis=1),
            target_count,
        ),
        "oil_last": np.full(row_count, dataset.oil_values[origin_index], dtype=np.float32),
        "oil_age_days": np.full(row_count, dataset.oil_age_days[origin_index], dtype=np.int16),
        "day_of_week": np.repeat(dataset.dates[targets].day_of_week.to_numpy(), series_count),
        "month": np.repeat(dataset.dates[targets].month.to_numpy(), series_count),
        "day_of_month": np.repeat(dataset.dates[targets].day.to_numpy(), series_count),
        "day_of_year_sin": np.repeat(
            np.sin(2 * np.pi * dataset.dates[targets].day_of_year.to_numpy() / 365.25),
            series_count,
        ),
        "day_of_year_cos": np.repeat(
            np.cos(2 * np.pi * dataset.dates[targets].day_of_year.to_numpy() / 365.25),
            series_count,
        ),
        "is_weekend": np.repeat(
            (dataset.dates[targets].day_of_week >= 5).astype(np.int8), series_count
        ),
        "is_payday": np.repeat(
            (
                (dataset.dates[targets].day == 15)
                | (dataset.dates[targets].day == dataset.dates[targets].days_in_month)
            ).astype(np.int8),
            series_count,
        ),
        "days_after_earthquake": np.repeat(
            np.maximum(
                (dataset.dates[targets] - pd.Timestamp("2016-04-16")).days, 0
            ).astype(np.int16),
            series_count,
        ),
        "holiday_national": dataset.holiday_flags[0][:, targets].T.reshape(-1),
        "holiday_regional": dataset.holiday_flags[1][:, targets].T.reshape(-1),
        "holiday_local": dataset.holiday_flags[2][:, targets].T.reshape(-1),
    }
    for column in CATEGORICAL_FEATURES:
        values = np.tile(dataset.series[column].astype(str).to_numpy(), target_count)
        features[column] = pd.Categorical(
            values, categories=dataset.categories[column], ordered=False
        )

    frame = pd.DataFrame(features)
    if include_target:
        frame["target"] = dataset.sales[:, targets].T.reshape(-1)
        frame["is_observed"] = dataset.observed[:, targets].T.reshape(-1)
    return frame


def build_training_examples(dataset: ForecastDataset, cutoff_index: int) -> pd.DataFrame:
    """Create non-overlapping historical 16-day forecast windows ending by a cutoff."""
    if cutoff_index <= MAX_HISTORY_DAYS + HORIZON_DAYS:
        raise ValueError("cutoff_index leaves insufficient history for training windows.")
    origins = np.arange(cutoff_index - HORIZON_DAYS, MAX_HISTORY_DAYS - 1, -HORIZON_DAYS)
    target_offsets = np.arange(1, HORIZON_DAYS + 1, dtype=np.int32)
    blocks = [
        build_feature_window(
            dataset,
            int(origin),
            origin + target_offsets,
            include_target=True,
        )
        for origin in origins
    ]
    examples = pd.concat(blocks, ignore_index=True)
    examples = examples.loc[examples["is_observed"]].drop(columns="is_observed")
    if examples["date"].max() > dataset.dates[cutoff_index].to_datetime64():
        raise AssertionError("Training labels crossed the requested chronological cutoff.")
    return examples
