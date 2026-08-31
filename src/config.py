from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ASSETS_DIR = PROJECT_ROOT / "assets"

DATA_PATH = DATA_DIR / "seattle_weather.csv"
TEMPLATE_PATH = DATA_DIR / "template_batch_prediction.csv"
MODEL_PATH = ARTIFACTS_DIR / "weather_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
COMPARISON_PATH = ARTIFACTS_DIR / "model_comparison.csv"
PREDICTIONS_PATH = ARTIFACTS_DIR / "test_predictions.csv"
IMPORTANCE_PATH = ARTIFACTS_DIR / "feature_importance.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

RAW_FEATURES = ["date", "precipitation", "temp_max", "temp_min", "wind"]
MODEL_FEATURES = [
    "precipitation",
    "temp_max",
    "temp_min",
    "wind",
    "temp_range",
    "month_sin",
    "month_cos",
]
TARGET = "weather"

# Precipitation is intentionally excluded: large values are valid heavy-rain events.
IQR_FILTER_FEATURES = ["temp_max", "temp_min", "wind", "temp_range"]

CLASS_LABELS = {
    "drizzle": "Drizzle",
    "fog": "Fog",
    "rain": "Rain",
    "snow": "Snow",
    "sun": "Sun",
}

CLASS_COLORS = {
    "drizzle": "#38A3A5",
    "fog": "#9AA3A8",
    "rain": "#1976A3",
    "snow": "#B7DCE8",
    "sun": "#F2B134",
}

DATASET_URL = "https://vega.github.io/vega-datasets/data/seattle-weather.csv"
DATASET_CATALOG_URL = "https://vega.github.io/vega-datasets/datapackage.html"

