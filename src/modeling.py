from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, SelectPercentile, f_classif
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from src.config import (
    ARTIFACTS_DIR,
    COMPARISON_PATH,
    CV_FOLDS,
    IMPORTANCE_PATH,
    IQR_FILTER_FEATURES,
    METRICS_PATH,
    MODEL_FEATURES,
    MODEL_PATH,
    PREDICTIONS_PATH,
    RANDOM_STATE,
    RAW_FEATURES,
    TARGET,
    TEST_SIZE,
)
from src.data import (
    build_model_features,
    clean_training_data,
    load_weather_data,
    make_batch_template,
    remove_iqr_outliers,
)


def get_model_searches() -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    return {
        "Random Forest": (
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("selector", SelectKBest(score_func=f_classif)),
                    (
                        "classifier",
                        RandomForestClassifier(
                            random_state=RANDOM_STATE,
                            class_weight="balanced",
                            n_jobs=1,
                        ),
                    ),
                ]
            ),
            {
                "selector__k": [4, "all"],
                "classifier__n_estimators": [150, 300],
                "classifier__max_depth": [None, 8],
                "classifier__min_samples_leaf": [1, 3],
            },
        ),
        "Logistic Regression": (
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("selector", SelectPercentile(score_func=f_classif)),
                    (
                        "classifier",
                        LogisticRegression(
                            max_iter=3000,
                            random_state=RANDOM_STATE,
                            class_weight="balanced",
                        ),
                    ),
                ]
            ),
            {
                "selector__percentile": [70, 100],
                "classifier__C": [0.1, 1.0, 10.0],
            },
        ),
        "Gradient Boosting": (
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("selector", SelectKBest(score_func=f_classif)),
                    ("classifier", GradientBoostingClassifier(random_state=RANDOM_STATE)),
                ]
            ),
            {
                "selector__k": [4, "all"],
                "classifier__n_estimators": [80, 150],
                "classifier__learning_rate": [0.05, 0.1],
                "classifier__max_depth": [1, 2],
            },
        ),
        "Support Vector Machine": (
            Pipeline(
                [
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    ("selector", SelectPercentile(score_func=f_classif)),
                    (
                        "classifier",
                        SVC(
                            probability=True,
                            random_state=RANDOM_STATE,
                            class_weight="balanced",
                        ),
                    ),
                ]
            ),
            {
                "selector__percentile": [70, 100],
                "classifier__C": [0.5, 2.0, 10.0],
                "classifier__gamma": ["scale", 0.1],
                "classifier__kernel": ["rbf"],
            },
        ),
    }


def evaluate_model(
    estimator: BaseEstimator,
    features: pd.DataFrame,
    target: np.ndarray,
    labels: list[int],
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    prediction = estimator.predict(features)
    metrics = {
        "accuracy": float(accuracy_score(target, prediction)),
        "precision_macro": float(
            precision_score(target, prediction, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(target, prediction, average="macro", zero_division=0)
        ),
        "f1_macro": float(f1_score(target, prediction, average="macro")),
        "f1_weighted": float(f1_score(target, prediction, average="weighted")),
    }
    matrix = confusion_matrix(target, prediction, labels=labels)
    return metrics, prediction, matrix


def train_and_save(verbose: bool = True) -> dict[str, Any]:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    raw = load_weather_data()
    cleaned, cleaning_report = clean_training_data(raw)
    features = build_model_features(cleaned[RAW_FEATURES])

    encoder = LabelEncoder()
    encoded_target = pd.Series(
        encoder.fit_transform(cleaned[TARGET]), index=cleaned.index, name=TARGET
    )

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        encoded_target,
        test_size=TEST_SIZE,
        stratify=encoded_target,
        random_state=RANDOM_STATE,
    )
    x_train_filtered, y_train_filtered, iqr_bounds, outliers_removed = (
        remove_iqr_outliers(
            x_train,
            y_train,
            columns=IQR_FILTER_FEATURES,
            factor=3.0,
        )
    )

    cv = StratifiedKFold(
        n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE
    )
    label_ids = list(range(len(encoder.classes_)))
    results: list[dict[str, Any]] = []
    fitted: dict[str, BaseEstimator] = {}
    predictions: dict[str, np.ndarray] = {}

    for name, (pipeline, parameter_grid) in get_model_searches().items():
        if verbose:
            print(f"Training {name}...")
        started = time.perf_counter()
        search = GridSearchCV(
            pipeline,
            parameter_grid,
            scoring="f1_macro",
            cv=cv,
            n_jobs=1,
            refit=True,
            return_train_score=False,
        )
        search.fit(x_train_filtered, y_train_filtered)
        elapsed = time.perf_counter() - started
        scores, prediction, matrix = evaluate_model(
            search.best_estimator_, x_test, y_test.to_numpy(), label_ids
        )
        result = {
            "model": name,
            **scores,
            "cv_f1_macro": float(search.best_score_),
            "fit_seconds": round(elapsed, 3),
            "best_params": search.best_params_,
            "confusion_matrix": matrix.tolist(),
        }
        results.append(result)
        fitted[name] = search.best_estimator_
        predictions[name] = prediction

    # Select using cross-validation so the holdout remains an unbiased final check.
    best_result = max(results, key=lambda row: row["cv_f1_macro"])
    best_name = str(best_result["model"])
    best_estimator = fitted[best_name]

    importance = permutation_importance(
        best_estimator,
        x_test,
        y_test,
        scoring="f1_macro",
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    importance_frame = pd.DataFrame(
        {
            "feature": MODEL_FEATURES,
            "importance_mean": importance.importances_mean,
            "importance_std": importance.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    importance_frame.to_csv(IMPORTANCE_PATH, index=False)

    bundle = {
        "model": best_estimator,
        "label_encoder": encoder,
        "raw_features": RAW_FEATURES,
        "model_features": MODEL_FEATURES,
        "best_model_name": best_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    joblib.dump(bundle, MODEL_PATH)

    comparison = pd.DataFrame(results).drop(columns=["confusion_matrix", "best_params"])
    comparison = comparison.sort_values("f1_macro", ascending=False).reset_index(drop=True)
    comparison.to_csv(COMPARISON_PATH, index=False)

    prediction_frame = cleaned.loc[x_test.index, RAW_FEATURES + [TARGET]].copy()
    prediction_frame["actual_label"] = encoder.inverse_transform(y_test.to_numpy())
    for name, prediction in predictions.items():
        column = name.lower().replace(" ", "_") + "_prediction"
        prediction_frame[column] = encoder.inverse_transform(prediction)
    prediction_frame.to_csv(PREDICTIONS_PATH, index=False)

    class_distribution = cleaned[TARGET].value_counts().sort_index().to_dict()
    metadata = {
        "project": "Weather Forecast Classification Model Comparison",
        "dataset": {
            "name": "Seattle Weather",
            "rows_raw": len(raw),
            "rows_cleaned": len(cleaned),
            "date_min": str(pd.to_datetime(cleaned["date"]).min().date()),
            "date_max": str(pd.to_datetime(cleaned["date"]).max().date()),
            "class_distribution": class_distribution,
            "missing_values_raw": int(raw.isna().sum().sum()),
            "duplicate_rows_raw": int(raw.duplicated().sum()),
        },
        "cleaning": {
            **cleaning_report.__dict__,
            "iqr_factor": 3.0,
            "iqr_columns": IQR_FILTER_FEATURES,
            "iqr_bounds": {
                key: [round(value[0], 4), round(value[1], 4)]
                for key, value in iqr_bounds.items()
            },
            "training_outliers_removed": outliers_removed,
        },
        "split": {
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
            "train_rows_before_iqr": len(x_train),
            "train_rows_after_iqr": len(x_train_filtered),
            "test_rows": len(x_test),
            "stratified": True,
        },
        "selection_metric": "f1_macro",
        "cv_folds": CV_FOLDS,
        "class_names": encoder.classes_.tolist(),
        "best_model": best_name,
        "models": results,
        "trained_at_utc": bundle["trained_at_utc"],
    }
    METRICS_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    make_batch_template().to_csv(
        METRICS_PATH.parent.parent / "data" / "template_batch_prediction.csv",
        index=False,
    )

    if verbose:
        print(f"Best model: {best_name} (holdout macro F1={best_result['f1_macro']:.3f})")
        print(f"Saved artifacts to {ARTIFACTS_DIR}")
    return metadata


def load_model_bundle(path=MODEL_PATH) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run `python train_model.py`."
        )
    return joblib.load(path)


def predict_weather(
    bundle: dict[str, Any], raw_observations: pd.DataFrame
) -> tuple[np.ndarray, pd.DataFrame]:
    features = build_model_features(raw_observations)
    model = bundle["model"]
    encoder: LabelEncoder = bundle["label_encoder"]
    encoded = model.predict(features)
    labels = encoder.inverse_transform(encoded)
    probabilities = model.predict_proba(features)
    probability_frame = pd.DataFrame(
        probabilities,
        columns=encoder.classes_,
        index=raw_observations.index,
    )
    return labels, probability_frame
