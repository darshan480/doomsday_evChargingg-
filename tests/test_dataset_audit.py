"""Tests for Phase 0 dataset audit and validation flags."""

import json
import pandas as pd

from backend.core import config
from backend.ml.preprocessing.dataset_audit import run_dataset_audit


def test_dataset_audit_and_flags():
    report = run_dataset_audit()
    assert report["record_count"] == 5000
    assert report["column_count"] == 17
    assert report["missing_values_total"] == 0
    assert report["duplicate_rows"] == 0
    assert report["duplicate_station_ids"] == 0
    assert report["invalid_coordinate_rows"] == 0
    assert report["synthetic_random_city_rows"] == 500
    assert report["validated_real_city_rows"] == 4500
    assert report["mumbai_demo_rows"] == 315
    assert report["ac_above_22kw_rows"] == 2595

    assert config.CLEANED_STATIONS_PATH.exists()
    assert config.MUMBAI_STATIONS_PATH.exists()
    assert config.QUALITY_REPORT_PATH.exists()

    mumbai = pd.read_csv(config.MUMBAI_STATIONS_PATH)
    assert len(mumbai) == 315
    with open(config.QUALITY_REPORT_PATH, "r", encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["record_count"] == 5000
