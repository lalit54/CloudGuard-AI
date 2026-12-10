
import sys
from pathlib import Path

import streamlit as st


# Add project root to Python's import path
PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# Import project configuration
from src.config import CONFIG


# Page configuration
st.set_page_config(
    page_title=CONFIG["dashboard"]["title"],
    page_icon=CONFIG["dashboard"]["page_icon"],
    layout=CONFIG["dashboard"]["layout"],
)


# Dashboard header
st.title("☁️ CloudGuard AI")
st.subheader("Cloud Server Risk Classification Dashboard")

st.markdown(
    """
    Welcome to **CloudGuard AI**.

    This dashboard brings together:
    - Cloud server risk classification
    - Machine learning model insights
    - Model explainability
    - Simulated reinforcement learning
    """
)

st.divider()

# Project information
st.header("Project Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Project Version", CONFIG["project"]["version"])

with col2:
    st.metric(
        "Risk Categories",
        len(CONFIG["classification"]["target_classes"])
    )

with col3:
    st.metric(
        "Primary Metric",
        CONFIG["classification"]["primary_metric"]
    )

st.divider()

# Risk categories
st.header("Risk Categories")

for risk_class in CONFIG["classification"]["target_classes"]:
    st.write(f"• **{risk_class} Risk**")

st.info(
    "Risk labels represent categorical classifications from the supplied "
    "dataset. They are not verified predictions of future server failures."
)

st.caption("CloudGuard AI | Machine Learning Research Project")

