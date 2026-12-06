from __future__ import annotations

from pathlib import Path

import pytest

from retail_forecasting.data import validate_data


def test_missing_source_files_fail_explicitly(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Required Favorita CSV files are missing"):
        validate_data(tmp_path)


def test_actual_favorita_inputs_pass_schema_and_horizon_checks() -> None:
    data_dir = Path("data/raw")
    if not (data_dir / "train.csv").is_file():
        pytest.skip("local Favorita dataset is not present in this environment")

    result = validate_data(data_dir)

    assert result["status"] == "passed", result["checks"]
    assert result["tables"]["test"]["dates"] == 16
    assert result["tables"]["train"]["stores"] == 54
    assert result["tables"]["train"]["families"] == 33
