"""Favorita source validation and real-data profiling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import duckdb

REQUIRED_COLUMNS: dict[str, set[str]] = {
    "train.csv": {"date", "store_nbr", "family", "sales", "onpromotion"},
    "test.csv": {"id", "date", "store_nbr", "family", "onpromotion"},
    "stores.csv": {"store_nbr", "city", "state", "type", "cluster"},
    "oil.csv": {"date", "dcoilwtico"},
    "holidays_events.csv": {
        "date",
        "type",
        "locale",
        "locale_name",
        "description",
        "transferred",
    },
    "transactions.csv": {"date", "store_nbr", "transactions"},
}


def _csv(path: Path) -> str:
    escaped_path = path.resolve().as_posix().replace("'", "''")
    return f"read_csv_auto('{escaped_path}', header = true, sample_size = -1)"


def _require_sources(data_dir: Path) -> dict[str, Path]:
    sources = {name: data_dir / name for name in REQUIRED_COLUMNS}
    missing = [str(path) for path in sources.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required Favorita CSV files are missing: {', '.join(missing)}")
    return sources


def _column_names(connection: duckdb.DuckDBPyConnection, path: Path) -> set[str]:
    return {row[0] for row in connection.execute(f"DESCRIBE SELECT * FROM {_csv(path)}").fetchall()}


def validate_data(data_dir: Path) -> dict[str, Any]:
    """Validate source schemas, keys, nulls, and chronological train/test boundary."""
    sources = _require_sources(data_dir)
    checks: list[dict[str, Any]] = []
    with duckdb.connect() as connection:
        for filename, path in sources.items():
            observed = _column_names(connection, path)
            missing_columns = sorted(REQUIRED_COLUMNS[filename] - observed)
            checks.append(
                {
                    "check": f"{filename} required columns",
                    "passed": not missing_columns,
                    "detail": "all required columns present"
                    if not missing_columns
                    else f"missing: {', '.join(missing_columns)}",
                }
            )
            if missing_columns:
                continue
            row_count = connection.execute(f"SELECT count(*) FROM {_csv(path)}").fetchone()[0]
            checks.append(
                {
                    "check": f"{filename} non-empty",
                    "passed": row_count > 0,
                    "detail": f"{row_count:,} rows",
                }
            )
    if not all(check["passed"] for check in checks):
        return {
            "status": "failed",
            "source_directory": str(data_dir),
            "checks": checks,
        }

    with duckdb.connect() as connection:
        train = _csv(sources["train.csv"])
        test = _csv(sources["test.csv"])
        train_quality = connection.execute(
            f"""
            SELECT
                count(*) FILTER (WHERE date IS NULL OR store_nbr IS NULL OR family IS NULL
                    OR sales IS NULL OR onpromotion IS NULL) AS null_rows,
                count(*) - count(DISTINCT (date, store_nbr, family)) AS duplicate_keys,
                min(date)::VARCHAR,
                max(date)::VARCHAR,
                count(DISTINCT date),
                count(DISTINCT store_nbr),
                count(DISTINCT family),
                count(*),
                count(*) FILTER (WHERE sales < 0)
            FROM {train}
            """
        ).fetchone()
        missing_calendar_dates = [
            row[0]
            for row in connection.execute(
                f"""
                WITH calendar AS (
                    SELECT CAST(day AS DATE) AS date
                    FROM generate_series(
                        (SELECT min(date) FROM {train}),
                        (SELECT max(date) FROM {train}),
                        INTERVAL 1 DAY
                    ) AS dates(day)
                )
                SELECT calendar.date::VARCHAR
                FROM calendar
                ANTI JOIN (SELECT DISTINCT date FROM {train}) observed USING (date)
                ORDER BY calendar.date
                """
            ).fetchall()
        ]
        national_holiday_dates = {
            row[0]
            for row in connection.execute(
                f"""
                SELECT DISTINCT date::VARCHAR
                FROM {_csv(sources["holidays_events.csv"])}
                WHERE locale = 'National' AND type = 'Holiday'
                """
            ).fetchall()
        }
        uncovered_calendar_gaps = sorted(set(missing_calendar_dates) - national_holiday_dates)
        checks.extend(
            [
                {
                    "check": "train critical fields non-null",
                    "passed": train_quality[0] == 0,
                    "detail": f"{train_quality[0]:,} rows with a null critical field",
                },
                {
                    "check": "train series-date key unique",
                    "passed": train_quality[1] == 0,
                    "detail": f"{train_quality[1]:,} duplicate keys",
                },
                {
                    "check": "train covers 54 stores and 33 families",
                    "passed": train_quality[5] == 54 and train_quality[6] == 33,
                    "detail": f"{train_quality[5]} stores, {train_quality[6]} families",
                },
                {
                    "check": "train sales are non-negative",
                    "passed": train_quality[8] == 0,
                    "detail": f"{train_quality[8]:,} negative sales rows",
                },
                {
                    "check": "training panel is complete for observed dates",
                    "passed": train_quality[7]
                    == train_quality[4] * train_quality[5] * train_quality[6],
                    "detail": (
                        f"{train_quality[7]:,} rows for "
                        f"{train_quality[4] * train_quality[5] * train_quality[6]:,} "
                        "expected series-date pairs"
                    ),
                },
                {
                    "check": "calendar gaps are recorded national holidays",
                    "passed": not uncovered_calendar_gaps,
                    "detail": (
                        f"{len(missing_calendar_dates)} missing dates; "
                        f"unmatched dates: {uncovered_calendar_gaps}"
                    ),
                },
            ]
        )
        test_quality = connection.execute(
            f"""
            SELECT
                count(*) FILTER (WHERE date IS NULL OR store_nbr IS NULL OR family IS NULL
                    OR onpromotion IS NULL OR id IS NULL) AS null_rows,
                count(*) - count(DISTINCT (date, store_nbr, family)) AS duplicate_keys,
                min(date)::VARCHAR,
                max(date)::VARCHAR,
                count(DISTINCT date),
                count(*) - count(DISTINCT id) AS duplicate_ids,
                count(DISTINCT (store_nbr, family)) AS series,
                count(*) AS rows
            FROM {test}
            """
        ).fetchone()
        checks.extend(
            [
                {
                    "check": "test critical fields non-null",
                    "passed": test_quality[0] == 0,
                    "detail": f"{test_quality[0]:,} rows with a null critical field",
                },
                {
                    "check": "test series-date key and ID unique",
                    "passed": test_quality[1] == 0 and test_quality[5] == 0,
                    "detail": (
                        f"{test_quality[1]:,} duplicate keys, "
                        f"{test_quality[5]:,} duplicate IDs"
                    ),
                },
                {
                    "check": "test horizon is 16 days",
                    "passed": test_quality[4] == 16,
                    "detail": f"{test_quality[4]} distinct dates",
                },
                {
                    "check": "test panel covers all training series",
                    "passed": test_quality[6] == train_quality[5] * train_quality[6]
                    and test_quality[7] == test_quality[4] * test_quality[6],
                    "detail": (
                        f"{test_quality[6]} series, {test_quality[7]:,} rows "
                        f"over {test_quality[4]} dates"
                    ),
                },
            ]
        )
        boundary = connection.execute(
            f"""
            SELECT
                (SELECT max(date) FROM {train}) + INTERVAL 1 DAY = (SELECT min(date) FROM {test}),
                (SELECT count(*) FROM {test})
            """
        ).fetchone()
        checks.append(
            {
                "check": "test starts the day after training",
                "passed": boundary[0],
                "detail": f"train ends {train_quality[3]}, test starts {test_quality[2]}",
            }
        )

    return {
        "status": "passed" if all(check["passed"] for check in checks) else "failed",
        "source_directory": str(data_dir),
        "tables": {
            "train": {
                "rows": train_quality[7],
                "start_date": train_quality[2],
                "end_date": train_quality[3],
                "dates": train_quality[4],
                "stores": train_quality[5],
                "families": train_quality[6],
                "missing_calendar_dates": missing_calendar_dates,
            },
            "test": {
                "start_date": test_quality[2],
                "end_date": test_quality[3],
                "dates": test_quality[4],
                "rows": boundary[1],
            },
        },
        "checks": checks,
    }


def materialize_data(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Convert validated source CSVs to compressed Parquet using DuckDB."""
    validation = validate_data(data_dir)
    if validation["status"] != "passed":
        failed = [check for check in validation["checks"] if not check["passed"]]
        raise ValueError(f"Favorita data validation failed: {failed}")
    sources = _require_sources(data_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    with duckdb.connect() as connection:
        for filename, source in sources.items():
            target = output_dir / f"{Path(filename).stem}.parquet"
            escaped_target = target.resolve().as_posix().replace("'", "''")
            connection.execute(
                f"COPY (SELECT * FROM {_csv(source)}) "
                f"TO '{escaped_target}' (FORMAT PARQUET, COMPRESSION ZSTD)"
            )
            written[filename] = str(target)
    return {"status": "passed", "parquet_files": written}


def profile_data(data_dir: Path, output_dir: Path) -> dict[str, Any]:
    """Generate compact EDA artifacts from the actual Favorita source files."""
    sources = _require_sources(data_dir)
    validation = validate_data(data_dir)
    if validation["status"] != "passed":
        failed = [check for check in validation["checks"] if not check["passed"]]
        raise ValueError(f"Favorita data validation failed: {failed}")

    with duckdb.connect() as connection:
        train = _csv(sources["train.csv"])
        stores = _csv(sources["stores.csv"])
        oil = _csv(sources["oil.csv"])
        holidays = _csv(sources["holidays_events.csv"])
        transactions = _csv(sources["transactions.csv"])
        train_summary = connection.execute(
            f"""
            SELECT
                count(*) AS rows,
                count(DISTINCT (store_nbr, family)) AS series,
                count(DISTINCT date) AS dates,
                min(date)::VARCHAR AS start_date,
                max(date)::VARCHAR AS end_date,
                avg((sales = 0)::INTEGER) AS zero_sales_share,
                avg((sales < 0)::INTEGER) AS negative_sales_share,
                avg((onpromotion > 0)::INTEGER) AS promoted_row_share,
                avg(sales) AS mean_sales,
                sum(sales) AS total_sales,
                date_diff('day', min(date), max(date)) + 1
                    - count(DISTINCT date) AS missing_calendar_days
            FROM {train}
            """
        ).fetchone()
        missing_calendar_dates = [
            row[0]
            for row in connection.execute(
                f"""
                WITH calendar AS (
                    SELECT CAST(day AS DATE) AS date
                    FROM generate_series(
                        (SELECT min(date) FROM {train}),
                        (SELECT max(date) FROM {train}),
                        INTERVAL 1 DAY
                    ) AS dates(day)
                )
                SELECT calendar.date::VARCHAR
                FROM calendar
                ANTI JOIN (SELECT DISTINCT date FROM {train}) observed USING (date)
                ORDER BY calendar.date
                """
            ).fetchall()
        ]
        missing_date_holidays = (
            connection.execute(
                f"""
                SELECT date::VARCHAR AS date, locale, locale_name, type, description
                FROM {holidays}
                WHERE date IN (
                    {", ".join(f"DATE '{date}'" for date in missing_calendar_dates)}
                )
                ORDER BY date, locale, locale_name
                """
            ).fetchdf()
            if missing_calendar_dates
            else connection.execute(
                f"SELECT date::VARCHAR, locale, locale_name, type, description "
                f"FROM {holidays} WHERE false"
            ).fetchdf()
        )
        family_rows = connection.execute(
            f"""
            SELECT
                family,
                count(*) AS observations,
                avg((sales = 0)::INTEGER) AS zero_sales_share,
                avg((sales > 0)::INTEGER) AS positive_sales_share,
                avg(sales) AS mean_sales,
                quantile_cont(sales, 0.5) AS median_sales,
                quantile_cont(sales, 0.9) AS p90_sales,
                avg((onpromotion > 0)::INTEGER) AS promoted_row_share
            FROM {train}
            GROUP BY family
            ORDER BY mean_sales DESC
            """
        ).fetchdf()
        promo_rows = connection.execute(
            f"""
            SELECT
                onpromotion > 0 AS promoted,
                count(*) AS observations,
                avg(sales) AS mean_sales,
                avg((sales = 0)::INTEGER) AS zero_sales_share,
                sum(sales) AS total_sales
            FROM {train}
            GROUP BY promoted
            ORDER BY promoted
            """
        ).fetchdf()
        calendar_rows = connection.execute(
            f"""
            SELECT
                date,
                sum(sales) AS daily_sales,
                avg(sales) AS mean_series_sales,
                sum(onpromotion) AS promotion_units,
                count(*) FILTER (WHERE onpromotion > 0) AS promoted_series
            FROM {train}
            GROUP BY date
            ORDER BY date
            """
        ).fetchdf()
        around_earthquake = connection.execute(
            f"""
            SELECT
                CASE
                    WHEN date < DATE '2016-04-16' THEN '28_days_before'
                    ELSE '28_days_after'
                END AS period,
                count(DISTINCT date) AS days,
                sum(daily_sales) AS total_sales,
                avg(daily_sales) AS mean_daily_sales
            FROM (
                SELECT date, sum(sales) AS daily_sales
                FROM {train}
                WHERE date BETWEEN DATE '2016-03-19' AND DATE '2016-05-14'
                    AND date <> DATE '2016-04-16'
                GROUP BY date
            )
            GROUP BY period
            ORDER BY period
            """
        ).fetchdf()
        store_profile = connection.execute(
            f"""
            SELECT type, cluster, count(*) AS stores
            FROM {stores}
            GROUP BY type, cluster
            ORDER BY type, cluster
            """
        ).fetchdf()
        holiday_profile = connection.execute(
            f"""
            SELECT locale, type, count(*) AS records,
                count(*) FILTER (WHERE transferred) AS transferred_records
            FROM {holidays}
            GROUP BY locale, type
            ORDER BY locale, type
            """
        ).fetchdf()
        oil_profile = connection.execute(
            f"""
            SELECT
                count(*) AS rows,
                min(date)::VARCHAR AS start_date,
                max(date)::VARCHAR AS end_date,
                count(*) FILTER (WHERE dcoilwtico IS NULL) AS missing_prices,
                avg(dcoilwtico) AS mean_price
            FROM {oil}
            """
        ).fetchone()
        transaction_profile = connection.execute(
            f"""
            SELECT
                count(*) AS rows,
                count(DISTINCT store_nbr) AS stores,
                min(date)::VARCHAR AS start_date,
                max(date)::VARCHAR AS end_date,
                avg(transactions) AS mean_transactions
            FROM {transactions}
            """
        ).fetchone()

    family_rows["intermittent_candidate"] = family_rows["positive_sales_share"] < 0.5
    earthquake_summary = around_earthquake.to_dict(orient="records")
    summary: dict[str, Any] = {
        "data_validation": validation,
        "train": {
            "rows": train_summary[0],
            "series": train_summary[1],
            "dates": train_summary[2],
            "start_date": train_summary[3],
            "end_date": train_summary[4],
            "zero_sales_share": train_summary[5],
            "negative_sales_share": train_summary[6],
            "promoted_row_share": train_summary[7],
            "mean_sales": train_summary[8],
            "total_sales": train_summary[9],
            "missing_calendar_days": train_summary[10],
            "missing_calendar_dates": missing_calendar_dates,
            "missing_dates_have_holiday_records": not missing_date_holidays.empty,
            "missing_date_holidays": missing_date_holidays.to_dict(orient="records"),
        },
        "promotion_comparison": promo_rows.to_dict(orient="records"),
        "earthquake_window_observed_sales": earthquake_summary,
        "stores": {
            "store_count": int(store_profile["stores"].sum()),
            "types": sorted(store_profile["type"].unique().tolist()),
            "clusters": int(store_profile["cluster"].nunique()),
            "type_cluster_counts": store_profile.to_dict(orient="records"),
        },
        "holidays": holiday_profile.to_dict(orient="records"),
        "oil": {
            "rows": oil_profile[0],
            "start_date": oil_profile[1],
            "end_date": oil_profile[2],
            "missing_prices": oil_profile[3],
            "mean_price": oil_profile[4],
        },
        "transactions": {
            "rows": transaction_profile[0],
            "stores": transaction_profile[1],
            "start_date": transaction_profile[2],
            "end_date": transaction_profile[3],
            "mean_transactions": transaction_profile[4],
        },
        "family_profile_path": "family_profile.csv",
        "daily_profile_path": "daily_profile.csv",
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    family_rows.to_csv(output_dir / "family_profile.csv", index=False)
    calendar_rows.to_csv(output_dir / "daily_profile.csv", index=False)
    (output_dir / "data_profile.json").write_text(
        json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return summary
