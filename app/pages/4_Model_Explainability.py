
import streamlit as st
import pandas as pd
import plotly.express as px


# Page configuration
st.set_page_config(
    page_title="Model Explainability | CloudGuard AI",
    page_icon="🔍",
    layout="wide",
)


# Page heading
st.title("🔍 Model Explainability")
st.write(
    "Explore how the CloudGuard AI classification model uses "
    "monitoring features to classify supplied risk labels."
)

st.divider()


# Permutation importance
st.header("1. Permutation Feature Importance")

st.write(
    "Permutation importance measures the decrease in Macro F1 "
    "when an individual feature is shuffled."
)

permutation_data = {
    "Feature": [
        "CPU Usage",
        "RAM Usage",
        "Temperature",
        "Disk Usage",
        "Network Traffic",
        "Power",
        "Idle",
        "Active Jobs",
    ],
    "Importance": [
        0.3972,
        0.2667,
        0.1278,
        0.0773,
        0.0768,
        -0.0011,
        -0.0015,
        -0.0021,
    ],
}

permutation_df = pd.DataFrame(permutation_data)

fig_permutation = px.bar(
    permutation_df.sort_values("Importance", ascending=True),
    x="Importance",
    y="Feature",
    orientation="h",
    title="Permutation Feature Importance (Macro F1)",
    text_auto=".4f",
)

st.plotly_chart(fig_permutation, use_container_width=True)


st.divider()


# SHAP importance
st.header("2. SHAP Global Feature Importance")

st.write(
    "Mean absolute SHAP values summarize the magnitude of each "
    "feature's contribution to the model output."
)

shap_data = {
    "Feature": [
        "CPU Usage",
        "RAM Usage",
        "Temperature",
        "Network Traffic",
        "Disk Usage",
        "Power",
        "Idle",
        "Active Jobs",
    ],
    "Mean Absolute SHAP": [
        20.3634,
        13.6078,
        7.2948,
        5.0113,
        4.9112,
        0.2215,
        0.1652,
        0.1080,
    ],
}

shap_df = pd.DataFrame(shap_data)

fig_shap = px.bar(
    shap_df.sort_values("Mean Absolute SHAP", ascending=True),
    x="Mean Absolute SHAP",
    y="Feature",
    orientation="h",
    title="Global SHAP Feature Importance",
    text_auto=".4f",
)

st.plotly_chart(fig_shap, use_container_width=True)


st.divider()


# Logistic Regression coefficients
st.header("3. Logistic Regression Feature Coefficients")

st.write(
    "The following coefficients are the recorded feature coefficients "
    "for the High and Low classes from Notebook 09."
)

coefficient_data = {
    "Feature": [
        "CPU Usage",
        "RAM Usage",
        "Temperature",
        "Network Traffic",
        "Disk Usage",
    ],
    "High Risk Coefficient": [
        31.57,
        21.09,
        11.42,
        7.99,
        7.85,
    ],
}

coefficient_df = pd.DataFrame(coefficient_data)

fig_coefficients = px.bar(
    coefficient_df.sort_values(
        "High Risk Coefficient",
        ascending=True
    ),
    x="High Risk Coefficient",
    y="Feature",
    orientation="h",
    title="Recorded High Risk Coefficients",
    text_auto=".2f",
)

st.plotly_chart(fig_coefficients, use_container_width=True)


st.divider()


# Individual explanation
st.header("4. Individual Prediction Explanation")

st.write(
    "Notebook 09 examined an individual sample whose actual and predicted "
    "class were both Low."
)

col1, col2 = st.columns(2)

with col1:
    st.metric("Actual Class", "Low")

with col2:
    st.metric("Predicted Class", "Low")

st.info(
    "SHAP and LIME explanations broadly agreed on the important features "
    "for this sample: RAM, Temperature, and CPU."
)


st.divider()


# Interpretation
st.header("5. Key Findings")

st.markdown(
    """
    - CPU usage had the highest permutation importance.
    - RAM usage was the second most important feature.
    - Temperature was the third most important feature.
    - SHAP and permutation importance produced broadly consistent
      global feature rankings.
    - Power, Idle, and Active Jobs had very small or slightly negative
      permutation importance in this evaluation.
    """
)

st.warning(
    "Important research limitation: feature importance and SHAP values "
    "describe model behavior, not causation. These explanations relate "
    "to the supplied categorical risk labels and do not establish "
    "verified future server failures."
)


st.caption("CloudGuard AI | Explainable AI Module")
