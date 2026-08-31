from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_PATH, MODEL_FEATURES, RAW_FEATURES, TARGET


class DataValidationError(ValueError):
    """Raised when an input dataset does not satisfy the application schema."""


@dataclass(frozen=True)
class CleaningReport:
    original_rows: int
    cleaned_rows: int
    duplicate_rows_removed: int
    rows_with_missing_target_removed: int


def load_weather_data(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load and validate the local Seattle daily weather dataset."""
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(f"Dataset not found: {source}")

    frame = pd.read_csv(source)
    required = set(RAW_FEATURES + [TARGET])
    missing = required.difference(frame.columns)
    if missing:
        raise DataValidationError(
            "Dataset is missing required columns: " + ", ".join(sorted(missing))
        )
    return frame.loc[:, RAW_FEATURES + [TARGET]].copy()


def clean_training_data(frame: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Remove unusable target rows and exact duplicates without imputing predictors."""
    data = frame.copy()
    original_rows = len(data)
    missing_target = int(data[TARGET].isna().sum())
    data = data.dropna(subset=[TARGET])
    duplicate_rows = int(data.duplicated().sum())
    data = data.drop_duplicates().reset_index(drop=True)
    data[TARGET] = data[TARGET].astype(str).str.strip().str.lower()

    report = CleaningReport(
        original_rows=original_rows,
        cleaned_rows=len(data),
        duplicate_rows_removed=duplicate_rows,
        rows_with_missing_target_removed=missing_target,
    )
    return data, report


def validate_prediction_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Validate a user-uploaded prediction frame and coerce field types."""
    missing = set(RAW_FEATURES).difference(frame.columns)
    if missing:
        raise DataValidationError(
            "Missing columns: " + ", ".join(sorted(missing))
        )

    data = frame.loc[:, RAW_FEATURES].copy()
    dates = pd.to_datetime(data["date"], errors="coerce")
    invalid_dates = int(dates.isna().sum())
    if invalid_dates:
        raise DataValidationError(
            f"The date column contains {invalid_dates} invalid value(s). Use YYYY-MM-DD."
        )
    data["date"] = dates

    for column in RAW_FEATURES[1:]:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    if data[RAW_FEATURES[1:]].isna().all(axis=1).any():
        raise DataValidationError(
            "At least one row has no numerical weather measurements."
        )
    return data


def build_model_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-free numerical features from raw daily observations."""
    data = validate_prediction_frame(frame)
    month = data["date"].dt.month.astype(float)
    features = pd.DataFrame(index=data.index)
    features["precipitation"] = data["precipitation"]
    features["temp_max"] = data["temp_max"]
    features["temp_min"] = data["temp_min"]
    features["wind"] = data["wind"]
    features["temp_range"] = data["temp_max"] - data["temp_min"]
    features["month_sin"] = np.sin(2 * np.pi * month / 12.0)
    features["month_cos"] = np.cos(2 * np.pi * month / 12.0)
    return features.loc[:, MODEL_FEATURES]


def calculate_iqr_bounds(
    frame: pd.DataFrame, columns: list[str], factor: float = 3.0
) -> dict[str, tuple[float, float]]:
    """Calculate conservative IQR bounds from training data only."""
    bounds: dict[str, tuple[float, float]] = {}
    for column in columns:
        values = pd.to_numeric(frame[column], errors="coerce")
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        bounds[column] = (float(q1 - factor * iqr), float(q3 + factor * iqr))
    return bounds


def remove_iqr_outliers(
    features: pd.DataFrame,
    target: pd.Series,
    columns: list[str],
    factor: float = 3.0,
) -> tuple[pd.DataFrame, pd.Series, dict[str, tuple[float, float]], int]:
    """Remove rows outside any training-derived IQR bound."""
    bounds = calculate_iqr_bounds(features, columns, factor=factor)
    keep = pd.Series(True, index=features.index)
    for column, (lower, upper) in bounds.items():
        values = features[column]
        keep &= values.isna() | values.between(lower, upper)

    removed = int((~keep).sum())
    return features.loc[keep].copy(), target.loc[keep].copy(), bounds, removed


def make_batch_template() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "date": "2026-01-15",
                "precipitation": 8.2,
                "temp_max": 11.5,
                "temp_min": 5.2,
                "wind": 4.1,
            },
            {
                "date": "2026-07-18",
                "precipitation": 0.0,
                "temp_max": 27.0,
                "temp_min": 15.0,
                "wind": 2.3,
            },
        ]
    )

