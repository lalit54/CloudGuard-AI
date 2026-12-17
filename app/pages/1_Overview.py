
import streamlit as st

from src.config import CONFIG


st.set_page_config(
    page_title="Overview | CloudGuard AI",
    page_icon="☁️",
    layout="wide",
)

st.title("☁️ CloudGuard AI")
st.subheader("Cloud Infrastructure Risk Intelligence")

st.markdown(
    """
    CloudGuard AI is a cloud-server risk classification research project
    combining machine learning, explainable AI, and simulated
    reinforcement learning.

    The project investigates how server monitoring features relate to
    supplied Low, Medium, and High risk categories, and explores
    resource-management policies in a custom simulation.
    """
)

st.divider()

st.header("Project Summary")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Dataset Records", "25,000")

with col2:
    st.metric("Servers", "150")

with col3:
    st.metric("Risk Categories", "3")

with col4:
    st.metric("Primary Metric", "Macro F1")

st.divider()

st.header("Project Modules")

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Risk Classification")
    st.write(
        "Classifies supplied cloud-server monitoring records into "
        "Low, Medium, and High risk categories."
    )

    st.subheader("2. Machine Learning")
    st.write(
        "Explores traditional machine learning, advanced ensembles, "
        "deep learning, and hyperparameter tuning."
    )

    st.subheader("3. Model Explainability")
    st.write(
        "Uses permutation importance, SHAP, LIME, and model coefficients "
        "to examine classification behavior."
    )

with col2:
    st.subheader("4. Model Evaluation")
    st.write(
        "Evaluates models using group-aware cross-validation and a "
        "reserved holdout containing unseen servers."
    )

    st.subheader("5. Reinforcement Learning")
    st.write(
        "Uses tabular Q-learning in a custom simulated cloud environment "
        "to compare resource-management policies."
    )

    st.subheader("6. Notebook Presentation")
    st.write(
        "Provides a guided presentation of project Notebooks 00–10, "
        "including methodology, results, figures, and key findings."
    )

st.divider()

st.header("Final Classification Model")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Selected Model", "Logistic Regression")

with col2:
    st.metric("Holdout Accuracy", "99.48%")

with col3:
    st.metric("Holdout Macro F1", "99.22%")

st.caption(
    "Final holdout results from Notebook 08. The holdout contains "
    "5,000 records from 30 servers excluded from model development."
)

st.divider()

st.header("Risk Categories")

for risk_class in CONFIG["classification"]["target_classes"]:
    st.write(f"• **{risk_class} Risk**")

st.warning(
    "Research limitation: the target represents supplied categorical "
    "risk labels, not verified future server failures. Classification "
    "performance does not establish failure prediction or prevention. "
    "Reinforcement learning results come from a synthetic simulator "
    "and do not establish production effectiveness."
)

st.caption("CloudGuard AI | Research and Demonstration Dashboard")
