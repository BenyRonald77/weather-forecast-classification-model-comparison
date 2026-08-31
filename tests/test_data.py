import pandas as pd
import pytest

from src.config import MODEL_FEATURES, RAW_FEATURES
from src.data import (
    DataValidationError,
    build_model_features,
    clean_training_data,
    load_weather_data,
    remove_iqr_outliers,
    validate_prediction_frame,
)


def test_local_dataset_has_expected_schema_and_classes():
    frame = load_weather_data()

    assert list(frame.columns) == RAW_FEATURES + ["weather"]
    assert len(frame) == 1461
    assert set(frame["weather"]) == {"drizzle", "fog", "rain", "snow", "sun"}


def test_cleaning_removes_duplicates_and_missing_targets():
    frame = load_weather_data().head(3)
    duplicated = pd.concat([frame, frame.iloc[[0]]], ignore_index=True)
    duplicated.loc[1, "weather"] = None

    cleaned, report = clean_training_data(duplicated)

    assert len(cleaned) == 2
    assert report.rows_with_missing_target_removed == 1
    assert report.duplicate_rows_removed == 1


def test_feature_builder_creates_cyclical_month_and_temperature_range():
    observation = pd.DataFrame(
        [{"date": "2026-07-10", "precipitation": 0, "temp_max": 25, "temp_min": 14, "wind": 2.5}]
    )

    features = build_model_features(observation)

    assert list(features.columns) == MODEL_FEATURES
    assert features.loc[0, "temp_range"] == 11
    assert features.loc[0, "month_sin"] == pytest.approx(-0.5)


def test_prediction_validation_rejects_missing_columns():
    with pytest.raises(DataValidationError, match="Missing columns"):
        validate_prediction_frame(pd.DataFrame({"date": ["2026-01-01"]}))


def test_iqr_filter_removes_only_extreme_rows():
    features = pd.DataFrame(
        {
            "wind": [1.0, 1.1, 1.2, 1.3, 50.0],
            "temp_max": [10, 11, 12, 13, 14],
        }
    )
    target = pd.Series([0, 0, 1, 1, 1])

    filtered_x, filtered_y, bounds, removed = remove_iqr_outliers(
        features, target, columns=["wind"], factor=1.5
    )

    assert removed == 1
    assert len(filtered_x) == len(filtered_y) == 4
    assert "wind" in bounds
