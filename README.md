<div align="center">

# Weather Model Observatory

**Responsible multi-class weather classification and model comparison with Streamlit**

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.49-DF6C53?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-F2B134?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Tests](https://img.shields.io/badge/tests-pytest-25827C)](#testing)

[Bahasa Indonesia](README.id.md)

</div>

![Weather conditions across the observatory header](assets/weather-observatory-header.png)

## Overview

Weather Model Observatory is an end-to-end machine learning portfolio project that classifies a daily Seattle observation as **drizzle, fog, rain, snow, or sun**. It compares four algorithms using identical train/test data, stratified cross-validation, hyperparameter tuning, and macro F1 model selection.

The repository includes reproducible training code, two learning notebooks, saved artifacts, automated tests, batch prediction, model diagnostics, and a deployment-ready Streamlit application.

> **Scope:** this is a weather-condition classifier, not an operational forecast. It uses measurements from an observed day and does not retrieve live atmospheric data or predict future conditions.

## Application

The Streamlit interface uses a weather-observatory layout that is intentionally different from a generic form dashboard.

- **Single observation:** enter date, precipitation, temperature, and wind measurements.
- **Batch station:** upload a CSV, review predictions, and download scored results.
- **Model lab:** compare metrics, confusion matrices, hyperparameters, and permutation importance.
- **Data story:** inspect class imbalance, feature relationships, and the processing record.
- **Uncertainty cues:** view all class probabilities and the margin between the top two classes.
- **Responsible context:** distinguish model confidence from real-world forecast probability.

## Dataset

This project bundles the [Seattle Weather dataset from Vega Datasets](https://vega.github.io/vega-datasets/datapackage.html). It contains 1,461 daily observations from 2012 through 2015 in metric units. Vega documents the data as transformed from original NOAA fields and intended for instructional use.

| Column | Meaning | Unit / type |
|---|---|---|
| `date` | Observation date | `YYYY-MM-DD` |
| `precipitation` | Daily precipitation | millimetres |
| `temp_max` | Maximum daily temperature | degrees Celsius |
| `temp_min` | Minimum daily temperature | degrees Celsius |
| `wind` | Wind speed | kilometres per hour |
| `weather` | Synthesized condition label | 5 classes |

Class distribution is imbalanced: rain and sun account for most records, while snow and drizzle are rare. For this reason, the project selects the deployed model using **macro F1**, not accuracy alone.

## Modeling Workflow

1. Validate the CSV schema and target labels.
2. Remove rows with missing targets and exact duplicate rows.
3. Parse the date and engineer temperature range plus cyclical month features.
4. Encode target labels using `LabelEncoder`.
5. Create a stratified 80/20 train/test split.
6. Learn conservative IQR bounds from training data only.
7. Remove extreme training rows for temperature and wind; retain extreme precipitation as valid weather information.
8. Impute missing numeric values with the training median inside each pipeline.
9. Apply `SelectKBest` or `SelectPercentile` feature selection.
10. Tune four classifiers with `GridSearchCV` and 5-fold `StratifiedKFold`.
11. Select the model with the best cross-validated macro F1.
12. Evaluate once on the untouched holdout set and save all artifacts.

## Models Compared

| Model | Preprocessing | Feature selection |
|---|---|---|
| Random Forest | Median imputation | `SelectKBest` |
| Logistic Regression | Median imputation + standardization | `SelectPercentile` |
| Gradient Boosting | Median imputation | `SelectKBest` |
| Support Vector Machine | Median imputation + standardization | `SelectPercentile` |

With the committed split and random seed, Random Forest is selected by cross-validated macro F1. Accuracy is substantially higher than macro F1 because rare conditions are more difficult. The UI exposes both values rather than presenting accuracy as the complete result.

## Project Structure

```text
weather-forecast-classification-model-comparison/
|-- .streamlit/config.toml
|-- app.py
|-- train_model.py
|-- requirements.txt
|-- requirements-dev.txt
|-- runtime.txt
|-- data/
|   |-- seattle_weather.csv
|   `-- template_batch_prediction.csv
|-- artifacts/
|   |-- weather_model.joblib
|   |-- metrics.json
|   |-- model_comparison.csv
|   |-- feature_importance.csv
|   `-- test_predictions.csv
|-- notebooks/
|   |-- 01_random_forest_logistic_regression.ipynb
|   `-- 02_gradient_boosting_svm.ipynb
|-- src/
|   |-- config.py
|   |-- data.py
|   `-- modeling.py
`-- tests/
    |-- test_data.py
    `-- test_modeling.py
```

## Run Locally

Python 3.12 is recommended. From PowerShell:

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open `http://localhost:8501`. The trained model is already committed, so retraining is not required to launch the application.

## Retrain

```powershell
python train_model.py
```

This recreates the model bundle, benchmark table, metrics metadata, permutation importance, test predictions, and batch template. Training is deterministic for the configured random seed.

## Testing

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest
```

Tests cover dataset schema, cleaning, feature engineering, input validation, IQR filtering, model registry, saved artifacts, prediction labels, and normalized probabilities.

## Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repository.
2. Open [Streamlit Community Cloud](https://share.streamlit.io/).
3. Select the repository and the `main` branch.
4. Set the main file path to `app.py`.
5. Open advanced settings and select Python 3.12 if prompted.
6. Deploy. No secrets or API keys are required.

`requirements.txt`, `runtime.txt`, the dataset, and trained artifacts are included so the server does not train a model during startup.

## Limitations and Responsible Use

- The target label was synthesized from historical weather fields, including information closely related to the predictors. Scores therefore do not represent an independent real-world forecasting system.
- The dataset covers one city and a limited period, so geographic and temporal generalization has not been established.
- Rare classes produce unstable class-level performance despite stratification and class weighting.
- The application does not use radar, pressure fields, humidity, satellite imagery, or live forecast feeds.
- Predictions must not be used for emergency warnings, transport safety, agriculture, or operational planning.

The correct portfolio claim is: **a reproducible comparison of multi-class classification pipelines on an instructional weather dataset**.

## Streamlit
- https://weatherclassification1.streamlit.app/


## Repository Metadata

**Suggested repository name**

```text
weather-forecast-classification-model-comparison
```

**Suggested GitHub description**

```text
An end-to-end weather classification project comparing four machine learning models with tuned pipelines, diagnostics, batch prediction, and Streamlit deployment.
```

