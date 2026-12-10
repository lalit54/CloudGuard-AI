
import streamlit as st

from src.config import CONFIG


# Page configuration
st.set_page_config(
    page_title="Risk Classification | CloudGuard AI",
    page_icon="📊",
    layout="wide",
)


# Page heading
st.title("📊 Cloud Server Risk Classification")
st.write(
    "Explore the categorical risk classes used in the CloudGuard AI research project."
)

st.divider()


# Risk category overview
st.header("Risk Categories")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Low Risk", "Low")

with col2:
    st.metric("Medium Risk", "Medium")

with col3:
    st.metric("High Risk", "High")


st.divider()


# Classification information
st.header("Classification Details")

st.write("**Target column:**", CONFIG["data"]["target_column"])
st.write("**Server grouping column:**", CONFIG["data"]["group_column"])

st.write("**Available classes:**")

for risk_class in CONFIG["classification"]["target_classes"]:
    st.write(f"- {risk_class}")


st.divider()


# Input preview
st.header("Server Monitoring Input Preview")

st.info(
    "This section is a user-interface preview. It does not yet generate "
    "predictions because the trained model and its preprocessing pipeline "
    "have not yet been integrated into the local application."
)

col1, col2 = st.columns(2)

with col1:
    cpu_usage = st.number_input(
        "CPU Usage (%)",
        min_value=0.0,
        max_value=100.0,
        value=50.0,
    )

    ram_usage = st.number_input(
        "RAM Usage (%)",
        min_value=0.0,
        max_value=100.0,
        value=50.0,
    )

    disk_usage = st.number_input(
        "Disk Usage (%)",
        min_value=0.0,
        max_value=100.0,
        value=50.0,
    )

with col2:
    temperature = st.number_input(
        "Temperature",
        min_value=-50.0,
        max_value=150.0,
        value=40.0,
    )

    network_traffic = st.number_input(
        "Network Traffic",
        min_value=0.0,
        value=50.0,
    )

    active_jobs = st.number_input(
        "Active Jobs",
        min_value=0,
        value=10,
    )


st.write("**Preview of entered monitoring values:**")

st.json(
    {
        "cpu_usage": cpu_usage,
        "ram_usage": ram_usage,
        "disk_usage": disk_usage,
        "temperature": temperature,
        "network_traffic": network_traffic,
        "active_jobs": active_jobs,
    }
)


st.warning(
    "These inputs are currently for demonstration only. No risk classification "
    "is generated until the correct trained model, feature mapping, and "
    "preprocessing pipeline are integrated."
)


st.caption("CloudGuard AI | Risk Classification Module")
