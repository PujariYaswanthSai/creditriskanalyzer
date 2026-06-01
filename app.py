from __future__ import annotations

import base64
import io
import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import seaborn as sns
import streamlit as st

from src.data.loader import DataLoader
from src.ml.predict import PredictionService
from src.talk_to_data.nl_to_sql import TalkToData


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
NOTEBOOKS_DIR = PROJECT_ROOT / "notebooks"
CHARTS_DIR = NOTEBOOKS_DIR / "generated_charts"

INSIGHTS = [
    "Insight 1: Applicants with lower EXT_SOURCE scores typically show a materially higher default rate than applicants in the top quartile.",
    "Insight 2: Applicants with longer employment histories generally present lower observed credit risk than short-tenure applicants.",
    "Insight 3: Default rates often vary meaningfully across education and family-status groups, so segment-level policy can improve underwriting precision.",
    "Insight 4: Larger credit and annuity amounts should be reviewed alongside affordability metrics, because high-ticket exposures can cluster in higher-risk segments.",
    "Insight 5: Severe missingness, outlier values, and duplicated records can distort model training, so data-quality controls should be enforced before modeling.",
]


st.set_page_config(page_title="Credit Risk Platform", page_icon="💳", layout="wide")


st.markdown(
    """
    <style>
        .insight-box {
            background: linear-gradient(135deg, rgba(16, 185, 129, 0.12), rgba(59, 130, 246, 0.12));
            border: 1px solid rgba(148, 163, 184, 0.35);
            border-radius: 16px;
            padding: 1rem 1.1rem;
            margin-bottom: 0.85rem;
            box-shadow: 0 10px 25px rgba(15, 23, 42, 0.06);
        }
        .insight-title {
            font-weight: 700;
            font-size: 1rem;
            margin-bottom: 0.25rem;
        }
        .insight-body {
            color: #334155;
            line-height: 1.45;
        }
        .risk-badge {
            display: inline-block;
            padding: 0.35rem 0.8rem;
            border-radius: 999px;
            font-weight: 700;
            color: white;
        }
        .badge-low { background: #16a34a; }
        .badge-medium { background: #d97706; }
        .badge-high { background: #dc2626; }
        .section-card {
            background: white;
            border: 1px solid rgba(148, 163, 184, 0.2);
            border-radius: 18px;
            padding: 1rem;
            box-shadow: 0 8px 24px rgba(15, 23, 42, 0.05);
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_application_data() -> pd.DataFrame:
    loader = DataLoader(data_dir=DATA_DIR)
    return loader.load_main()


@st.cache_data(show_spinner=False)
def load_metrics() -> Dict[str, Any]:
    metrics_path = MODELS_DIR / "metrics.json"
    if not metrics_path.exists():
        return {}

    with open(metrics_path, "r", encoding="utf-8") as metrics_file:
        return json.load(metrics_file)


@st.cache_data(show_spinner=False)
def load_feature_importance() -> pd.DataFrame:
    importance_path = MODELS_DIR / "feature_importance.csv"
    if importance_path.exists():
        return pd.read_csv(importance_path)
    return pd.DataFrame(columns=["feature", "importance"])


@st.cache_resource(show_spinner=False)
def get_prediction_service() -> PredictionService:
    return PredictionService()


@st.cache_resource(show_spinner=False)
def get_talk_to_data_service() -> TalkToData:
    return TalkToData()


def ensure_charts_directory() -> Path:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    return CHARTS_DIR


def save_matplotlib_figure(figure: plt.Figure, filename: str) -> Path:
    charts_dir = ensure_charts_directory()
    output_path = charts_dir / filename
    figure.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(figure)
    return output_path


def load_or_build_dashboard_charts(frame: pd.DataFrame) -> Dict[str, Path]:
    charts_dir = ensure_charts_directory()
    chart_paths = {
        "target_distribution": charts_dir / "target_distribution.png",
        "gender_default_rate": charts_dir / "gender_default_rate.png",
        "income_distribution": charts_dir / "income_distribution.png",
        "correlation_heatmap": charts_dir / "correlation_heatmap.png",
    }

    if not chart_paths["target_distribution"].exists():
        target_counts = frame["TARGET"].value_counts().sort_index()
        figure, axis = plt.subplots(figsize=(7.5, 4.5))
        sns.barplot(x=target_counts.index.astype(str), y=target_counts.values, ax=axis, color="#2563EB")
        axis.set_title("TARGET Distribution")
        axis.set_xlabel("TARGET")
        axis.set_ylabel("Count")
        save_matplotlib_figure(figure, "target_distribution.png")

    if not chart_paths["gender_default_rate"].exists():
        gender_rates = frame.groupby("CODE_GENDER", dropna=False)["TARGET"].mean().sort_values(ascending=False)
        figure, axis = plt.subplots(figsize=(7.5, 4.5))
        sns.barplot(x=gender_rates.index.astype(str), y=gender_rates.values, ax=axis, color="#16A34A")
        axis.set_title("Default Rate by Gender")
        axis.set_xlabel("CODE_GENDER")
        axis.set_ylabel("Default rate")
        save_matplotlib_figure(figure, "gender_default_rate.png")

    if not chart_paths["income_distribution"].exists():
        figure, axis = plt.subplots(figsize=(7.5, 4.5))
        sns.histplot(frame["AMT_INCOME_TOTAL"].dropna(), bins=50, kde=True, ax=axis, color="#7C3AED")
        axis.set_title("Income Distribution")
        axis.set_xlabel("AMT_INCOME_TOTAL")
        save_matplotlib_figure(figure, "income_distribution.png")

    if not chart_paths["correlation_heatmap"].exists():
        numeric_columns = frame.select_dtypes(include=[np.number]).columns.tolist()
        corr_with_target = frame[numeric_columns].corr(numeric_only=True)["TARGET"].drop("TARGET").abs().sort_values(ascending=False)
        top_features = corr_with_target.head(20).index.tolist()
        corr_frame = frame[top_features + ["TARGET"]].corr(numeric_only=True)[["TARGET"]].sort_values(by="TARGET", ascending=False)
        figure, axis = plt.subplots(figsize=(8.5, 10))
        sns.heatmap(corr_frame, annot=True, cmap="coolwarm", center=0, linewidths=0.4, ax=axis)
        axis.set_title("Top 20 Numeric Features vs TARGET")
        save_matplotlib_figure(figure, "correlation_heatmap.png")

    return chart_paths


def render_chart(path: Path, caption: str) -> None:
    if path.exists():
        st.image(str(path), caption=caption, use_container_width=True)
    else:
        st.warning(f"Chart not found: {path.name}")


def render_insights() -> None:
    for insight in INSIGHTS:
        parts = insight.split(":", 1)
        title = parts[0] if parts else "Insight"
        body = parts[1].strip() if len(parts) > 1 else insight
        st.markdown(
            f"""
            <div class="insight-box">
                <div class="insight-title">{title}</div>
                <div class="insight-body">{body}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def build_gauge_chart(risk_score: int, risk_band: str):
    color = {"Low": "#16A34A", "Medium": "#D97706", "High": "#DC2626"}.get(risk_band, "#2563EB")
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=risk_score,
            number={"suffix": "/100"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 30], "color": "#dcfce7"},
                    {"range": [30, 60], "color": "#fef3c7"},
                    {"range": [60, 100], "color": "#fee2e2"},
                ],
                "threshold": {"line": {"color": color, "width": 4}, "thickness": 0.75, "value": risk_score},
            },
            title={"text": "Risk Score"},
        )
    )
    figure.update_layout(height=320, margin=dict(l=20, r=20, t=60, b=20))
    return figure


def risk_badge_markup(risk_band: str) -> str:
    band_class = {"Low": "badge-low", "Medium": "badge-medium", "High": "badge-high"}.get(risk_band, "badge-medium")
    return f'<span class="risk-badge {band_class}">{risk_band}</span>'


def create_prediction_input_form(frame: pd.DataFrame) -> Dict[str, Any] | None:
    gender_series = frame["CODE_GENDER"] if "CODE_GENDER" in frame.columns else pd.Series(dtype="object")
    education_series = frame["NAME_EDUCATION_TYPE"] if "NAME_EDUCATION_TYPE" in frame.columns else pd.Series(dtype="object")

    categorical_gender = [value for value in gender_series.dropna().astype(str).unique().tolist() if value]
    gender_options = categorical_gender if categorical_gender else ["F", "M"]
    education_options = [value for value in education_series.dropna().astype(str).unique().tolist() if value]
    if not education_options:
        education_options = ["Secondary / secondary special", "Higher education", "Incomplete higher"]

    with st.form("prediction_form", clear_on_submit=False):
        left_column, middle_column, right_column = st.columns(3)

        with left_column:
            amt_income_total = st.number_input("AMT_INCOME_TOTAL", min_value=0.0, value=180000.0, step=5000.0, format="%.2f")
            amt_credit = st.number_input("AMT_CREDIT", min_value=0.0, value=500000.0, step=5000.0, format="%.2f")
            amt_annuity = st.number_input("AMT_ANNUITY", min_value=0.0, value=25000.0, step=500.0, format="%.2f")
            days_employed = st.number_input("DAYS_EMPLOYED", value=-1500.0, step=30.0, format="%.0f")

        with middle_column:
            code_gender = st.selectbox("CODE_GENDER", gender_options)
            name_education_type = st.selectbox("NAME_EDUCATION_TYPE", education_options)
            ext_source_1 = st.slider("EXT_SOURCE_1", 0.0, 1.0, 0.45, 0.01)
            ext_source_2 = st.slider("EXT_SOURCE_2", 0.0, 1.0, 0.50, 0.01)

        with right_column:
            ext_source_3 = st.slider("EXT_SOURCE_3", 0.0, 1.0, 0.48, 0.01)

        submitted = st.form_submit_button("Predict Risk")

    if not submitted:
        return None

    return {
        "AMT_INCOME_TOTAL": amt_income_total,
        "AMT_CREDIT": amt_credit,
        "AMT_ANNUITY": amt_annuity,
        "DAYS_EMPLOYED": days_employed,
        "CODE_GENDER": code_gender,
        "NAME_EDUCATION_TYPE": name_education_type,
        "EXT_SOURCE_1": ext_source_1,
        "EXT_SOURCE_2": ext_source_2,
        "EXT_SOURCE_3": ext_source_3,
    }


def get_talk_to_data_examples() -> List[str]:
    return [
        "How many applicants defaulted?",
        "What is the average income of high risk applicants?",
        "Show default rate by gender",
        "Top 10 applicants with highest credit amount who defaulted",
        "What percentage of applicants have external source score above 0.7?",
    ]


def set_chat_input_from_example(example_question: str) -> None:
    st.session_state["talk_to_data_input"] = example_question


def render_eda_tab(frame: pd.DataFrame, chart_paths: Dict[str, Path]) -> None:
    st.subheader("EDA Dashboard")
    if frame.empty or "TARGET" not in frame.columns:
        st.warning("EDA charts are unavailable because application_train.csv is missing or empty.")
        st.markdown("### Business Insights")
        render_insights()
        return

    left_column, right_column = st.columns([2, 1])
    with left_column:
        render_chart(chart_paths["target_distribution"], "Target distribution")
        render_chart(chart_paths["income_distribution"], "Income distribution")
    with right_column:
        render_chart(chart_paths["gender_default_rate"], "Default rate by gender")
        render_chart(chart_paths["correlation_heatmap"], "Correlation heatmap")

    st.markdown("### Business Insights")
    render_insights()


def render_prediction_tab(frame: pd.DataFrame) -> None:
    st.subheader("Risk Prediction")
    service_available = True
    try:
        prediction_service = get_prediction_service()
    except Exception as exc:
        service_available = False
        st.error(f"Prediction service is unavailable: {exc}")
        prediction_service = None

    input_dict = create_prediction_input_form(frame)
    if input_dict is None:
        st.info("Submit the form to generate a risk estimate.")
        return

    if not service_available or prediction_service is None:
        return

    prediction_result = prediction_service.predict(input_dict)
    explanation_result = prediction_service.explain(input_dict)
    decision_rules = prediction_service.get_decision_rules(input_dict)

    st.session_state["latest_prediction"] = prediction_result
    st.session_state["latest_explanation"] = explanation_result
    st.session_state["latest_decision_rules"] = decision_rules
    st.session_state["latest_input"] = input_dict

    gauge_column, summary_column = st.columns([1.2, 1])
    with gauge_column:
        st.plotly_chart(build_gauge_chart(prediction_result["risk_score"], prediction_result["risk_band"]), use_container_width=True)
    with summary_column:
        st.markdown("### Prediction Summary")
        st.markdown(risk_badge_markup(prediction_result["risk_band"]), unsafe_allow_html=True)
        st.metric("Default probability", f"{prediction_result['default_probability']:.1%}")
        st.metric("Risk score", prediction_result["risk_score"])
        st.write("Risk band", prediction_result["risk_band"])


def render_explainability_tab() -> None:
    st.subheader("Explainability")
    latest_explanation = st.session_state.get("latest_explanation")
    latest_prediction = st.session_state.get("latest_prediction")

    if not latest_explanation or not latest_prediction:
        st.info("Run a prediction first to generate SHAP explanations.")
        return

    waterfall_base64 = latest_explanation["shap_waterfall_base64"]
    waterfall_bytes = base64.b64decode(waterfall_base64)
    st.image(waterfall_bytes, caption="SHAP Waterfall Plot", use_container_width=True)

    top_features = pd.DataFrame(latest_explanation["top_features"])
    if not top_features.empty:
        top_features = top_features.sort_values("shap_value")
        bar_figure = px.bar(
            top_features,
            x="shap_value",
            y="display_name",
            orientation="h",
            color=top_features["shap_value"].apply(lambda value: "Increase" if value > 0 else "Decrease"),
            color_discrete_map={"Increase": "#DC2626", "Decrease": "#2563EB"},
            title="Top SHAP Drivers",
        )
        bar_figure.update_layout(showlegend=False, height=500, margin=dict(l=20, r=20, t=60, b=20))
        st.plotly_chart(bar_figure, use_container_width=True)

    st.markdown("### Decision Rules")
    for rule in st.session_state.get("latest_decision_rules", []):
        st.markdown(f"- {rule}")


def render_model_metrics_tab() -> None:
    st.subheader("Model Metrics")
    metrics = load_metrics()
    feature_importance = load_feature_importance()

    metric_left, metric_middle, metric_right = st.columns(3)
    metric_left.metric("ROC-AUC", f"{metrics.get('roc_auc', 0.0):.3f}" if metrics else "N/A")
    metric_middle.metric("PR-AUC", f"{metrics.get('pr_auc', 0.0):.3f}" if metrics else "N/A")
    metric_right.metric("F1 Score", f"{metrics.get('f1', 0.0):.3f}" if metrics else "N/A")

    plot_left, plot_right = st.columns(2)
    with plot_left:
        roc_path = MODELS_DIR / "plots" / "roc_curve.png"
        if roc_path.exists():
            st.image(str(roc_path), caption="ROC Curve", use_container_width=True)
        else:
            st.warning("ROC curve image not found in models/plots/")

    with plot_right:
        pr_path = MODELS_DIR / "plots" / "pr_curve.png"
        if pr_path.exists():
            st.image(str(pr_path), caption="Precision-Recall Curve", use_container_width=True)
        else:
            st.warning("Precision-Recall curve image not found in models/plots/")

    if not feature_importance.empty:
        top_features = feature_importance.head(15).sort_values("importance")
        importance_chart = px.bar(
            top_features,
            x="importance",
            y="feature",
            orientation="h",
            title="Top 15 Feature Importances",
            color="importance",
            color_continuous_scale="Blues",
        )
        importance_chart.update_layout(height=520, margin=dict(l=20, r=20, t=60, b=20), coloraxis_showscale=False)
        st.plotly_chart(importance_chart, use_container_width=True)
    else:
        st.warning("Feature importance file not found in models/")


def render_talk_to_data_tab() -> None:
    st.subheader("Talk to Data")
    st.caption("Ask natural-language questions about the loan applicants table.")

    example_questions = get_talk_to_data_examples()
    example_columns = st.columns(len(example_questions))
    for column, question in zip(example_columns, example_questions):
        with column:
            if st.button(question, use_container_width=True):
                set_chat_input_from_example(question)

    if "chat_history" not in st.session_state:
        st.session_state["chat_history"] = []

    for message in st.session_state["chat_history"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    with st.form("talk_to_data_form", clear_on_submit=True):
        question = st.text_input("Ask anything about the loan applicants...", key="talk_to_data_input")
        submitted = st.form_submit_button("Run Query")

    if not submitted or not question.strip():
        return

    try:
        talk_service = get_talk_to_data_service()
        response = talk_service.ask(question.strip())
    except Exception as exc:
        st.error(f"Talk-to-data request failed: {exc}")
        return

    sql_query = response["sql_query"]
    result_df = response["result_df"]
    business_summary = response["business_summary"]

    st.session_state["chat_history"].append({"role": "user", "content": question.strip()})
    st.session_state["chat_history"].append({"role": "assistant", "content": business_summary})

    with st.chat_message("assistant"):
        st.markdown(business_summary)
        with st.expander("SQL query used"):
            st.code(sql_query, language="sql")
        st.dataframe(result_df, use_container_width=True)


def main() -> None:
    st.title("Credit Risk Platform")
    st.caption("EDA, risk prediction, explainability, metrics, and natural-language SQL in one workspace.")

    try:
        frame = load_application_data()
        charts = load_or_build_dashboard_charts(frame)
    except Exception as exc:
        st.warning(f"Application data could not be loaded: {exc}")
        frame = pd.DataFrame()
        charts = {
            "target_distribution": PROJECT_ROOT / "notebooks" / "missing_target_distribution.png",
            "gender_default_rate": PROJECT_ROOT / "notebooks" / "missing_gender_default_rate.png",
            "income_distribution": PROJECT_ROOT / "notebooks" / "missing_income_distribution.png",
            "correlation_heatmap": PROJECT_ROOT / "notebooks" / "missing_correlation_heatmap.png",
        }

    tab_eda, tab_prediction, tab_explainability, tab_metrics, tab_talk_to_data = st.tabs(
        [
            "EDA Dashboard",
            "Risk Prediction",
            "Explainability",
            "Model Metrics",
            "Talk to Data",
        ]
    )

    with tab_eda:
        render_eda_tab(frame, charts)

    with tab_prediction:
        render_prediction_tab(frame)

    with tab_explainability:
        render_explainability_tab()

    with tab_metrics:
        render_model_metrics_tab()

    with tab_talk_to_data:
        render_talk_to_data_tab()


if __name__ == "__main__":
    main()