import json

import numpy as np
import pandas as pd

from src.config import (
    COMPARISON_PATH,
    IMPORTANCE_PATH,
    METRICS_PATH,
    MODEL_PATH,
    PREDICTIONS_PATH,
)
from src.modeling import get_model_searches, load_model_bundle, predict_weather


def test_all_requested_model_families_are_configured():
    assert set(get_model_searches()) == {
        "Random Forest",
        "Logistic Regression",
        "Gradient Boosting",
        "Support Vector Machine",
    }


def test_generated_artifacts_are_present_and_consistent():
    for path in [MODEL_PATH, METRICS_PATH, COMPARISON_PATH, PREDICTIONS_PATH, IMPORTANCE_PATH]:
        assert path.exists()
        assert path.stat().st_size > 0

    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    comparison = pd.read_csv(COMPARISON_PATH)
    assert metrics["best_model"] in set(comparison["model"])
    assert len(comparison) == 4


def test_saved_model_returns_labels_and_normalized_probabilities():
    bundle = load_model_bundle()
    observations = pd.DataFrame(
        [
            {"date": "2026-01-15", "precipitation": 9.1, "temp_max": 10.0, "temp_min": 4.0, "wind": 4.2},
            {"date": "2026-07-15", "precipitation": 0.0, "temp_max": 27.0, "temp_min": 15.0, "wind": 2.0},
        ]
    )

    labels, probabilities = predict_weather(bundle, observations)

    assert len(labels) == 2
    assert probabilities.shape == (2, 5)
    assert np.allclose(probabilities.sum(axis=1).to_numpy(), 1.0)
    assert set(labels).issubset(set(probabilities.columns))

