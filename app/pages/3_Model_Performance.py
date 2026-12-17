
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path


st.set_page_config(
    page_title="Model Performance | CloudGuard AI",
    page_icon="📈",
    layout="wide",
)


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "notebook_08"
    / "holdout_metrics.csv"
)
CV_RESULTS_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "notebook_08"
    / "tuning_summary.csv"
)


st.title("📈 Model Performance")
st.write(
    "Evaluation and comparison of machine learning models "
    "developed in the CloudGuard AI research project."
)

st.divider()


# Load actual holdout results
st.header("Tuned Model Performance — Final Holdout")

if not RESULTS_PATH.exists():
    st.error(f"Holdout results file not found: {RESULTS_PATH}")
    st.stop()

df = pd.read_csv(RESULTS_PATH)

required_columns = [
    "Model",
    "Accuracy",
    "Balanced_Accuracy",
    "Macro_Precision",
    "Macro_Recall",
    "Macro_F1",
    "High_Risk_Recall",
]

missing_columns = [
    column for column in required_columns
    if column not in df.columns
]

if missing_columns:
    st.error(f"Missing columns in results CSV: {missing_columns}")
    st.stop()

st.caption(
    "These results come from the reserved holdout containing "
    "5,000 records from 30 servers excluded from model development. "
    "The holdout was not used for hyperparameter tuning or model selection."
)


# Prepare readable column names
display_df = df.rename(
    columns={
        "Balanced_Accuracy": "Balanced Accuracy",
        "Macro_Precision": "Macro Precision",
        "Macro_Recall": "Macro Recall",
        "Macro_F1": "Macro F1",
        "High_Risk_Recall": "High Risk Recall",
    }
)

best_model = display_df.loc[
    display_df["Macro F1"].idxmax()
]

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Selected Model", best_model["Model"])

with col2:
    st.metric("Holdout Accuracy", f"{best_model['Accuracy']:.2%}")

with col3:
    st.metric("Holdout Macro F1", f"{best_model['Macro F1']:.2%}")


st.divider()


# Model comparison table
st.header("Final Holdout Model Comparison")

st.dataframe(
    display_df.style.format(
        {
            "Accuracy": "{:.4f}",
            "Balanced Accuracy": "{:.4f}",
            "Macro Precision": "{:.4f}",
            "Macro Recall": "{:.4f}",
            "Macro F1": "{:.4f}",
            "High Risk Recall": "{:.2%}",
        }
    ),
    use_container_width=True,
    hide_index=True,
)


st.divider()


# Interactive performance comparison
st.header("Interactive Performance Comparison")

metric_options = {
    "Accuracy": "Accuracy",
    "Balanced Accuracy": "Balanced Accuracy",
    "Macro Precision": "Macro Precision",
    "Macro Recall": "Macro Recall",
    "Macro F1": "Macro F1",
    "High Risk Recall": "High Risk Recall",
}

selected_metric = st.selectbox(
    "Select evaluation metric",
    list(metric_options.keys()),
)

fig = px.bar(
    display_df.sort_values(selected_metric, ascending=False),
    x="Model",
    y=selected_metric,
    color="Model",
    title=f"Final Holdout Comparison — {selected_metric}",
    text_auto=".4f",
)

fig.update_layout(
    xaxis_title="Machine Learning Model",
    yaxis_title=selected_metric,
    showlegend=False,
)

st.plotly_chart(fig, use_container_width=True)


st.divider()


# Cross-validation results
st.header("Hyperparameter Tuning — Cross-Validation")

if CV_RESULTS_PATH.exists():
    cv_df = pd.read_csv(CV_RESULTS_PATH)

    st.write(
        "The following results summarize group-aware cross-validation "
        "on the development data. These are separate from final holdout results."
    )

    st.dataframe(
        cv_df,
        use_container_width=True,
        hide_index=True,
    )
else:
    st.info("Cross-validation summary file is not available.")


st.divider()


# Interpretation
st.header("Performance Interpretation")

st.success(
    f"Logistic Regression was selected based on cross-validation "
    f"and achieved a final holdout Macro F1 of "
    f"{best_model['Macro F1']:.4f}."
)

st.info(
    f"Final holdout High Risk Recall: "
    f"{best_model['High Risk Recall']:.2%}. "
    "This measures the proportion of actual High-risk labelled records "
    "identified by the classifier."
)

st.warning(
    "Research limitation: these metrics measure agreement with supplied "
    "categorical risk labels. They do not establish prediction of verified "
    "future server failures, causation, or prevention."
)


st.caption("CloudGuard AI | Model Evaluation Module")
