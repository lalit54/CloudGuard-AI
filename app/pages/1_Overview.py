
import streamlit as st

from src.config import CONFIG


# Page configuration
st.set_page_config(
    page_title="Overview | CloudGuard AI",
    page_icon="☁️",
    layout="wide",
)


# Page heading
st.title("☁️ CloudGuard AI")
st.subheader("Cloud Infrastructure Risk Intelligence")

st.markdown(
    """
    CloudGuard AI is a research project that combines machine learning,
    explainable AI, and simulated reinforcement learning to explore
    cloud-server risk classification and resource-management decisions.
    """
)

st.divider()


# Project summary
st.header("Project Summary")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Risk Categories", len(CONFIG["classification"]["target_classes"]))

with col2:
    st.metric("Dataset", "Failure Prediction")

with col3:
    st.metric("Primary Evaluation Metric", "Macro F1")


st.divider()


# Project modules
st.header("Project Modules")

col1, col2 = st.columns(2)

with col1:
    st.subheader("1. Risk Classification")
    st.write(
        "Classifies supplied cloud-server records into Low, Medium, "
        "and High risk categories."
    )

    st.subheader("2. Machine Learning")
    st.write(
        "Explores traditional machine learning, ensemble models, "
        "and deep learning approaches."
    )

    st.subheader("3. Model Explainability")
    st.write(
        "Uses SHAP, LIME, and permutation importance to examine "
        "how model features relate to its classifications."
    )

with col2:
    st.subheader("4. Model Evaluation")
    st.write(
        "Examines model performance using Macro F1, balanced accuracy, "
        "class-level metrics, and confusion matrices."
    )

    st.subheader("5. Reinforcement Learning")
    st.write(
        "Demonstrates a custom simulated environment for exploring "
        "cloud resource-management actions."
    )


st.divider()


# Risk categories
st.header("Risk Categories")

for risk_class in CONFIG["classification"]["target_classes"]:
    st.write(f"• **{risk_class} Risk**")


# Scientific limitations
st.warning(
    "Research limitation: failure_risk is a categorical dataset label, "
    "not a verified future failure event. Reinforcement learning results "
    "come from a custom simulator and are not production validation."
)


st.caption("CloudGuard AI | Research and Demonstration Dashboard")
