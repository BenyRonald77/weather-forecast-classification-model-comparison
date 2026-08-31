from __future__ import annotations

import base64
import io
import json
from datetime import date
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    CLASS_COLORS,
    CLASS_LABELS,
    COMPARISON_PATH,
    DATA_PATH,
    DATASET_CATALOG_URL,
    IMPORTANCE_PATH,
    METRICS_PATH,
    MODEL_PATH,
    RAW_FEATURES,
    TEMPLATE_PATH,
)
from src.data import DataValidationError, clean_training_data, load_weather_data
from src.modeling import load_model_bundle, predict_weather


st.set_page_config(
    page_title="Weather Model Observatory",
    page_icon=":material/cloud:",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def load_bundle():
    return load_model_bundle(MODEL_PATH)


@st.cache_data
def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_dataset() -> pd.DataFrame:
    frame, _ = clean_training_data(load_weather_data(DATA_PATH))
    frame["date"] = pd.to_datetime(frame["date"])
    frame["month"] = frame["date"].dt.month_name().str[:3]
    return frame


@st.cache_data
def load_comparison() -> pd.DataFrame:
    return pd.read_csv(COMPARISON_PATH)


@st.cache_data
def load_importance() -> pd.DataFrame:
    return pd.read_csv(IMPORTANCE_PATH)


def image_as_data_uri(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def inject_styles() -> None:
    header_uri = image_as_data_uri(Path("assets/weather-observatory-header.png"))
    st.markdown(
        f"""
        <style>
        :root {{
            --ink: #20272b;
            --muted: #5e6b70;
            --paper: #f7f8f5;
            --line: #d9dedb;
            --cyan: #168aad;
            --teal: #25827c;
            --sun: #f2b134;
            --coral: #df6c53;
        }}
        .stApp {{ background: var(--paper); color: var(--ink); }}
        [data-testid="stHeader"] {{ background: rgba(247, 248, 245, 0.94); }}
        [data-testid="stSidebar"] {{
            background: #edf1ef;
            border-right: 1px solid var(--line);
        }}
        .block-container {{ max-width: 1240px; padding-top: 1.6rem; padding-bottom: 3rem; }}
        h1, h2, h3, p, label, button, input {{ letter-spacing: 0 !important; }}
        h1, h2, h3 {{ color: var(--ink); }}
        .weather-hero {{
            min-height: 250px;
            background-image: url('{header_uri}');
            background-size: cover;
            background-position: center 48%;
            border: 1px solid #c7d3d8;
            border-radius: 8px;
            padding: 34px 38px;
            display: flex;
            flex-direction: column;
            justify-content: flex-end;
            margin-bottom: 18px;
            overflow: hidden;
        }}
        .weather-hero .eyebrow {{
            color: #ffffff;
            font-size: 0.78rem;
            font-weight: 750;
            text-transform: uppercase;
            text-shadow: 0 1px 4px rgba(0,0,0,.85);
            margin-bottom: 5px;
        }}
        .weather-hero h1 {{
            color: #ffffff;
            font-size: 3.1rem;
            line-height: 1.02;
            margin: 0;
            max-width: 760px;
            text-shadow: 0 2px 8px rgba(0,0,0,.88);
        }}
        .weather-hero p {{
            color: #ffffff;
            font-size: 1rem;
            font-weight: 550;
            margin: 10px 0 0;
            max-width: 720px;
            text-shadow: 0 1px 6px rgba(0,0,0,.92);
        }}
        .section-label {{
            color: var(--teal);
            font-size: 0.75rem;
            font-weight: 800;
            text-transform: uppercase;
            margin: 1rem 0 0.2rem;
        }}
        .result-band {{
            border-left: 6px solid var(--result-color);
            background: #ffffff;
            border-top: 1px solid var(--line);
            border-right: 1px solid var(--line);
            border-bottom: 1px solid var(--line);
            border-radius: 6px;
            padding: 20px 22px;
            margin: 8px 0 14px;
        }}
        .result-band .label {{ font-size: 0.78rem; color: var(--muted); font-weight: 700; }}
        .result-band .condition {{ font-size: 2rem; color: var(--ink); font-weight: 780; line-height: 1.1; }}
        .result-band .confidence {{ color: var(--muted); margin-top: 6px; }}
        .scope-note {{
            border-left: 4px solid var(--sun);
            padding: 10px 14px;
            background: #fffdf4;
            color: #4f5557;
            font-size: 0.9rem;
            margin: 8px 0 16px;
        }}
        [data-testid="stMetric"] {{
            background: #ffffff;
            border: 1px solid var(--line);
            border-radius: 6px;
            padding: 12px 14px;
            min-height: 105px;
        }}
        [data-testid="stMetricLabel"] {{ color: var(--muted); }}
        [data-testid="stMetricValue"] {{ color: var(--ink); font-size: 1.55rem; }}
        .stButton > button, .stDownloadButton > button {{ border-radius: 6px; min-height: 42px; }}
        .stButton > button[kind="primary"] {{ background: var(--ink); border-color: var(--ink); }}
        .stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid var(--line); }}
        .stTabs [data-baseweb="tab"] {{ border-radius: 6px 6px 0 0; padding: 10px 16px; }}
        .stTabs [aria-selected="true"] {{ color: var(--teal); border-bottom-color: var(--teal); }}
        [data-testid="stDataFrame"] {{ border: 1px solid var(--line); border-radius: 6px; }}
        @media (max-width: 700px) {{
            .block-container {{ padding-top: 1rem; padding-left: 1rem; padding-right: 1rem; }}
            .weather-hero {{ min-height: 235px; padding: 24px 20px; background-position: 40% center; }}
            .weather-hero h1 {{ font-size: 2rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def base_chart_layout(height: int = 340) -> dict:
    return {
        "height": height,
        "margin": dict(l=12, r=12, t=35, b=12),
        "paper_bgcolor": "rgba(0,0,0,0)",
        "plot_bgcolor": "rgba(0,0,0,0)",
        "font": dict(color="#354045"),
        "hoverlabel": dict(bgcolor="#ffffff", font_color="#20272b"),
    }


def probability_chart(probabilities: pd.Series) -> go.Figure:
    ordered = probabilities.sort_values()
    colors = [CLASS_COLORS.get(name, "#168aad") for name in ordered.index]
    figure = go.Figure(
        go.Bar(
            x=ordered.values,
            y=[CLASS_LABELS.get(name, name.title()) for name in ordered.index],
            orientation="h",
            marker_color=colors,
            text=[f"{value:.1%}" for value in ordered.values],
            textposition="auto",
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        )
    )
    figure.update_layout(**base_chart_layout(300), xaxis_tickformat=".0%", xaxis_title=None)
    figure.update_yaxes(title=None)
    return figure


def render_sidebar(metrics: dict, bundle: dict) -> None:
    with st.sidebar:
        st.markdown("### Station status")
        st.caption("DEPLOYED MODEL")
        st.markdown(f"**{bundle['best_model_name']}**")
        st.caption("TRAINED")
        trained = pd.to_datetime(metrics["trained_at_utc"]).strftime("%d %b %Y, %H:%M UTC")
        st.markdown(trained)
        st.divider()
        st.markdown("#### What this model does")
        st.write(
            "Classifies an observed day as drizzle, fog, rain, snow, or sun from numerical measurements."
        )
        st.markdown("#### What it does not do")
        st.write(
            "It does not predict future weather from live atmospheric data and is not a public-safety forecast."
        )
        st.divider()
        st.link_button(
            "Dataset documentation",
            DATASET_CATALOG_URL,
            icon=":material/database:",
            width="stretch",
        )


def render_single_prediction(bundle: dict) -> None:
    st.markdown('<div class="section-label">Observation console</div>', unsafe_allow_html=True)
    st.subheader("Classify one daily observation")
    st.write("Enter daily measurements in metric units. The date contributes only its month/season pattern.")

    with st.form("single-observation", border=False):
        row_one = st.columns([1.15, 1, 1])
        observation_date = row_one[0].date_input(
            "Observation date",
            value=date.today(),
            help="The year is not used; the model derives cyclical month features.",
        )
        temp_max = row_one[1].number_input(
            "Maximum temperature (C)", min_value=-20.0, max_value=55.0, value=18.0, step=0.1
        )
        temp_min = row_one[2].number_input(
            "Minimum temperature (C)", min_value=-30.0, max_value=40.0, value=8.0, step=0.1
        )

        row_two = st.columns([1, 1, 1.15])
        precipitation = row_two[0].number_input(
            "Precipitation (mm)", min_value=0.0, max_value=200.0, value=0.0, step=0.1
        )
        wind = row_two[1].number_input(
            "Wind speed (km/h)", min_value=0.0, max_value=80.0, value=3.0, step=0.1
        )
        submitted = row_two[2].form_submit_button(
            "Classify observation",
            type="primary",
            icon=":material/radar:",
            width="stretch",
        )

    if not submitted:
        st.markdown(
            '<div class="scope-note"><strong>Interpret carefully.</strong> A probability is model confidence on this educational dataset, not the probability that a real forecast will occur.</div>',
            unsafe_allow_html=True,
        )
        return

    if temp_min > temp_max:
        st.error("Minimum temperature cannot be higher than maximum temperature.")
        return

    observation = pd.DataFrame(
        [
            {
                "date": observation_date.isoformat(),
                "precipitation": precipitation,
                "temp_max": temp_max,
                "temp_min": temp_min,
                "wind": wind,
            }
        ]
    )
    labels, probability_frame = predict_weather(bundle, observation)
    label = str(labels[0])
    probabilities = probability_frame.iloc[0]
    confidence = float(probabilities.max())
    sorted_probabilities = probabilities.sort_values(ascending=False)
    margin = float(sorted_probabilities.iloc[0] - sorted_probabilities.iloc[1])

    result_column, chart_column = st.columns([0.9, 1.45])
    with result_column:
        st.markdown(
            f"""
            <div class="result-band" style="--result-color: {CLASS_COLORS.get(label, '#168aad')};">
                <div class="label">MODEL CLASSIFICATION</div>
                <div class="condition">{CLASS_LABELS.get(label, label.title())}</div>
                <div class="confidence">Top confidence: <strong>{confidence:.1%}</strong></div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.metric("Decision margin", f"{margin:.1%}", help="Difference between the two highest class probabilities.")
        if confidence < 0.60 or margin < 0.15:
            st.warning("The model sees competing conditions. Treat this result as uncertain.")
        else:
            st.info("The leading class is clearly separated from the runner-up for this input.")
    with chart_column:
        st.plotly_chart(
            probability_chart(probabilities),
            width="stretch",
            config={"displayModeBar": False},
        )


def render_batch_prediction(bundle: dict) -> None:
    st.markdown('<div class="section-label">Batch station</div>', unsafe_allow_html=True)
    st.subheader("Classify a CSV file")
    st.write("Upload multiple observations with the exact five columns shown in the template.")

    template = TEMPLATE_PATH.read_bytes()
    st.download_button(
        "Download CSV template",
        data=template,
        file_name="weather_prediction_template.csv",
        mime="text/csv",
        icon=":material/download:",
    )
    uploaded = st.file_uploader("Weather observations", type=["csv"], label_visibility="visible")
    if uploaded is None:
        st.caption("Required columns: date, precipitation, temp_max, temp_min, wind")
        return

    try:
        uploaded_frame = pd.read_csv(uploaded)
        labels, probabilities = predict_weather(bundle, uploaded_frame)
    except (DataValidationError, ValueError, pd.errors.ParserError) as error:
        st.error(str(error))
        return

    result = uploaded_frame.copy()
    result["predicted_weather"] = labels
    result["confidence"] = probabilities.max(axis=1).to_numpy()
    for class_name in probabilities.columns:
        result[f"probability_{class_name}"] = probabilities[class_name].to_numpy()

    summary = pd.Series(labels).value_counts().rename_axis("weather").reset_index(name="rows")
    figure = px.bar(
        summary,
        x="weather",
        y="rows",
        color="weather",
        color_discrete_map=CLASS_COLORS,
        category_orders={"weather": list(CLASS_LABELS)},
    )
    figure.update_layout(**base_chart_layout(280), showlegend=False, xaxis_title=None)

    display_result = result.copy()
    display_result["confidence"] = display_result["confidence"] * 100
    left, right = st.columns([1.25, 0.75])
    with left:
        st.dataframe(
            display_result,
            width="stretch",
            hide_index=True,
            column_config={"confidence": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)},
        )
    with right:
        st.plotly_chart(figure, width="stretch", config={"displayModeBar": False})

    buffer = io.StringIO()
    result.to_csv(buffer, index=False)
    st.download_button(
        "Download predictions",
        data=buffer.getvalue(),
        file_name="weather_predictions.csv",
        mime="text/csv",
        type="primary",
        icon=":material/download:",
    )


def render_model_lab(metrics: dict) -> None:
    st.markdown('<div class="section-label">Model lab</div>', unsafe_allow_html=True)
    st.subheader("Compare the four candidate models")
    st.write("Macro F1 is the selection metric because every weather class should matter, including rare snow and drizzle days.")

    comparison = load_comparison()
    display = comparison.copy()
    percent_columns = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "f1_weighted", "cv_f1_macro"]
    for column in percent_columns:
        display[column] = display[column] * 100

    st.dataframe(
        display,
        width="stretch",
        hide_index=True,
        column_order=["model", "f1_macro", "accuracy", "precision_macro", "recall_macro", "cv_f1_macro", "fit_seconds"],
        column_config={
            "model": "Model",
            "f1_macro": st.column_config.ProgressColumn("Holdout macro F1", format="%.1f%%", min_value=0, max_value=100),
            "accuracy": st.column_config.NumberColumn("Accuracy", format="%.1f%%"),
            "precision_macro": st.column_config.NumberColumn("Precision", format="%.1f%%"),
            "recall_macro": st.column_config.NumberColumn("Recall", format="%.1f%%"),
            "cv_f1_macro": st.column_config.NumberColumn("CV macro F1", format="%.1f%%"),
            "fit_seconds": st.column_config.NumberColumn("Fit time", format="%.1f s"),
        },
    )

    selected_name = st.selectbox(
        "Inspect confusion matrix",
        options=[item["model"] for item in metrics["models"]],
        index=0,
    )
    selected = next(item for item in metrics["models"] if item["model"] == selected_name)
    classes = metrics["class_names"]
    matrix = selected["confusion_matrix"]
    confusion = go.Figure(
        data=go.Heatmap(
            z=matrix,
            x=[CLASS_LABELS.get(label, label.title()) for label in classes],
            y=[CLASS_LABELS.get(label, label.title()) for label in classes],
            colorscale=[[0, "#f3f5f3"], [1, "#168aad"]],
            text=matrix,
            texttemplate="%{text}",
            hovertemplate="Actual %{y}<br>Predicted %{x}<br>Rows %{z}<extra></extra>",
            showscale=False,
        )
    )
    confusion.update_layout(
        **base_chart_layout(410),
        xaxis_title="Predicted class",
        yaxis_title="Actual class",
        yaxis_autorange="reversed",
    )

    importance = load_importance().sort_values("importance_mean")
    importance_figure = go.Figure(
        go.Bar(
            x=importance["importance_mean"],
            y=importance["feature"].str.replace("_", " ").str.title(),
            orientation="h",
            marker_color="#df6c53",
            error_x=dict(type="data", array=importance["importance_std"], visible=True),
            hovertemplate="%{y}: %{x:.3f}<extra></extra>",
        )
    )
    importance_figure.update_layout(
        **base_chart_layout(410),
        xaxis_title="Decrease in macro F1 after shuffling",
        yaxis_title=None,
    )

    left, right = st.columns(2)
    left.plotly_chart(confusion, width="stretch", config={"displayModeBar": False})
    right.plotly_chart(importance_figure, width="stretch", config={"displayModeBar": False})
    with st.expander("Best hyperparameters"):
        st.json(selected["best_params"])


def render_data_story(metrics: dict) -> None:
    st.markdown('<div class="section-label">Data story</div>', unsafe_allow_html=True)
    st.subheader("Understand the training observations")
    dataset = load_dataset()
    profile = metrics["dataset"]

    quality = st.columns(4)
    quality[0].metric("Daily records", f"{profile['rows_cleaned']:,}")
    quality[1].metric("Weather classes", len(profile["class_distribution"]))
    quality[2].metric("Missing values", profile["missing_values_raw"])
    quality[3].metric("Duplicate rows", profile["duplicate_rows_raw"])

    class_counts = dataset["weather"].value_counts().rename_axis("weather").reset_index(name="days")
    distribution = px.bar(
        class_counts,
        x="weather",
        y="days",
        color="weather",
        color_discrete_map=CLASS_COLORS,
    )
    distribution.update_layout(**base_chart_layout(340), showlegend=False, xaxis_title=None)

    scatter = px.scatter(
        dataset,
        x="temp_max",
        y="precipitation",
        color="weather",
        color_discrete_map=CLASS_COLORS,
        opacity=0.67,
        hover_data=["date", "temp_min", "wind"],
        labels={"temp_max": "Maximum temperature (C)", "precipitation": "Precipitation (mm)"},
    )
    scatter.update_layout(**base_chart_layout(340), legend_title_text="Condition")

    left, right = st.columns([0.75, 1.25])
    left.plotly_chart(distribution, width="stretch", config={"displayModeBar": False})
    right.plotly_chart(scatter, width="stretch", config={"displayModeBar": False})

    st.markdown("#### Data processing record")
    c1, c2, c3 = st.columns(3)
    c1.metric("Training outliers removed", metrics["cleaning"]["training_outliers_removed"])
    c2.metric("Cross-validation", f"{metrics['cv_folds']}-fold")
    c3.metric("Untouched holdout", f"{metrics['split']['test_rows']} rows")
    st.caption(
        "IQR filtering is fitted only on the training split. Precipitation is excluded from removal because extreme rainfall is valid domain information."
    )


def main() -> None:
    inject_styles()
    required = [MODEL_PATH, METRICS_PATH, COMPARISON_PATH, IMPORTANCE_PATH, TEMPLATE_PATH]
    missing = [path.name for path in required if not path.exists()]
    if missing:
        st.error("Model artifacts are missing: " + ", ".join(missing))
        st.code("python train_model.py", language="powershell")
        st.stop()

    metrics = load_metrics()
    bundle = load_bundle()
    render_sidebar(metrics, bundle)

    st.markdown(
        """
        <section class="weather-hero">
            <div class="eyebrow">Machine learning field station</div>
            <h1>Weather Model Observatory</h1>
            <p>Compare four classifiers and inspect how one model reads daily Seattle weather measurements.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    best = next(model for model in metrics["models"] if model["model"] == metrics["best_model"])
    summary = st.columns(4)
    summary[0].metric("Deployed model", metrics["best_model"])
    summary[1].metric("Holdout macro F1", f"{best['f1_macro']:.1%}")
    summary[2].metric("Holdout accuracy", f"{best['accuracy']:.1%}")
    summary[3].metric("Training records", f"{metrics['split']['train_rows_after_iqr']:,}")

    observation_tab, batch_tab, lab_tab, data_tab = st.tabs(
        ["Single observation", "Batch station", "Model lab", "Data story"]
    )
    with observation_tab:
        render_single_prediction(bundle)
    with batch_tab:
        render_batch_prediction(bundle)
    with lab_tab:
        render_model_lab(metrics)
    with data_tab:
        render_data_story(metrics)

    st.divider()
    st.caption(
        "Educational portfolio project. The target labels are synthesized from weather fields and the model is not connected to live forecast data."
    )


if __name__ == "__main__":
    main()
