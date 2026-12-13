"""Tests for Phase 2 data validation and session normalization boundaries."""

import pandas as pd
import pytest

from backend.ml.preprocessing.data_foundation import audit_station_metadata, normalize_acn_sessions


def _station_rows() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Station ID": ["s1", "s2", "s3"],
            "Latitude": [19.07, 250.0, 19.08],
            "Longitude": [72.87, 72.88, 72.89],
            "Address": ["1 Main Rd, Mumbai", "Random Rd, City 4, Country", "3 Main Rd, Mumbai"],
            "Charger Type": ["AC Level 2", "AC Level 1", "DC Fast Charger"],
            "Cost (USD/kWh)": [0.3, 0.2, -0.1],
            "Availability": ["24/7", "unknown", "9:00-18:00"],
            "Charging Capacity (kW)": [22, 150, 22],
            "Connector Types": ["Type 2", "CCS", ""],
            "Installation Year": [2020, 2019, 1800],
            "Parking Spots": [2, 4, 1],
        }
    )


def test_station_audit_flags_without_removing_or_mutating_source_rows() -> None:
    raw = _station_rows()
    original = raw.copy(deep=True)
    validated, report = audit_station_metadata(raw)

    pd.testing.assert_frame_equal(raw, original)
    assert len(validated) == 3
    assert validated["phase2_flag_invalid_coordinates"].tolist() == [False, True, False]
    assert validated["phase2_flag_synthetic_address_pattern"].tolist() == [False, True, False]
    assert validated["phase2_flag_ac_capacity_over_22kw"].tolist() == [False, True, False]
    assert validated["phase2_flag_dc_capacity_at_or_below_22kw"].tolist() == [False, False, True]
    assert validated["phase2_flag_type2_label_over_43kw"].tolist() == [False, False, False]
    assert validated["phase2_flag_invalid_price"].tolist() == [False, False, True]
    assert report["rows"] == 3
    assert "All source rows retained" in report["record_policy"]


def test_station_audit_rejects_missing_schema() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        audit_station_metadata(pd.DataFrame({"Latitude": [0.0]}))


def test_acn_normalizer_parses_utc_and_flags_bad_session_rows() -> None:
    raw = pd.DataFrame(
        {
            "connectionTime": ["Wed, 01 May 2019 10:00:00 GMT", "invalid", "Wed, 01 May 2019 12:00:00 GMT"],
            "disconnectTime": ["Wed, 01 May 2019 11:30:00 GMT", "Wed, 01 May 2019 11:00:00 GMT", "Wed, 01 May 2019 12:00:00 GMT"],
            "kWhDelivered": [12.5, 4.0, -1.0],
            "stationID": ["evse1", "evse2", "evse3"],
            "siteID": ["caltech", "caltech", "jpl"],
        }
    )
    normalized = normalize_acn_sessions(raw)
    assert str(normalized.loc[0, "connectionTime_utc"].tz) == "UTC"
    assert normalized["session_duration_min"].iloc[0] == 90
    assert normalized["phase2_flag_invalid_timestamp"].tolist() == [False, True, False]
    assert normalized["phase2_flag_nonpositive_duration"].tolist() == [False, False, True]
    assert normalized["phase2_flag_invalid_energy"].tolist() == [False, False, True]
    assert len(normalized) == len(raw)


def test_acn_normalizer_requires_core_observation_fields() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        normalize_acn_sessions(pd.DataFrame({"connectionTime": []}))
