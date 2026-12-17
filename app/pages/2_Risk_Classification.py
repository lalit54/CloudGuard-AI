
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Risk Classification | CloudGuard AI",
    page_icon="📊",
    layout="wide",
)


# --------------------------------------------------
# Project paths and model loading
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "notebook_08"
    / "best_tuned_model.joblib"
)

FEATURES = [
    "cpu_usage_percent",
    "ram_usage_percent",
    "disk_usage_percent",
    "network_usage_percent",
    "active_jobs",
    "idle_time_minutes",
    "power_consumption_watts",
    "temperature_celsius",
]

DISPLAY_NAMES = {
    "cpu_usage_percent": "CPU Usage (%)",
    "ram_usage_percent": "RAM Usage (%)",
    "disk_usage_percent": "Disk Usage (%)",
    "network_usage_percent": "Network Usage (%)",
    "active_jobs": "Active Jobs",
    "idle_time_minutes": "Idle Time (minutes)",
    "power_consumption_watts": "Power Consumption (watts)",
    "temperature_celsius": "Temperature (°C)",
}

OBSERVED_RANGES = {
    "cpu_usage_percent": (1.0, 100.0),
    "ram_usage_percent": (1.0, 100.0),
    "disk_usage_percent": (1.0, 100.0),
    "network_usage_percent": (1.0, 100.0),
    "active_jobs": (0, 19),
    "idle_time_minutes": (0, 600),
    "power_consumption_watts": (60, 550),
    "temperature_celsius": (20.0, 95.0),
}

@st.cache_resource
def load_model(model_path):
    """Load the saved classification pipeline."""
    return joblib.load(model_path)


# --------------------------------------------------
# Page heading
# --------------------------------------------------

st.title("📊 Cloud Server Risk Classification")

st.write(
    """
    Enter cloud-server monitoring measurements to classify the
    record into one of the three supplied risk categories using
    the trained Logistic Regression model from Notebook 08.
    """
)

st.divider()


# --------------------------------------------------
# Risk category overview
# --------------------------------------------------

st.header("1. Risk Categories")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Low Risk", "Low")

with col2:
    st.metric("Medium Risk", "Medium")

with col3:
    st.metric("High Risk", "High")

st.divider()


# --------------------------------------------------
# Load trained model
# --------------------------------------------------

st.header("2. Trained Classification Model")

if not MODEL_PATH.exists():
    st.error(
        "The trained model file could not be found. "
        "Expected location: data/processed/notebook_08/"
        "best_tuned_model.joblib"
    )
    st.stop()

try:
    model = load_model(str(MODEL_PATH))

except Exception as error:
    st.error(f"Could not load the trained model: {error}")
    st.stop()

if not hasattr(model, "predict") or not hasattr(model, "predict_proba"):
    st.error(
        "The saved model does not support the prediction "
        "and probability methods required by this page."
    )
    st.stop()

model_classes = list(model.named_steps["model"].classes_)

if set(model_classes) != {"Low", "Medium", "High"}:
    st.error(
        f"Unexpected model classes: {model_classes}. "
        "Expected Low, Medium, and High."
    )
    st.stop()

if list(model.feature_names_in_) != FEATURES:
    st.error(
        "The saved model feature names or order do not match "
        "the dashboard input configuration. Prediction stopped "
        "to prevent incorrect feature mapping."
    )
    st.stop()

st.success("Trained Logistic Regression pipeline loaded successfully.")

st.caption(
    "The saved pipeline includes median imputation, standard scaling, "
    "and Logistic Regression classification."
)

st.divider()


# --------------------------------------------------
# Monitoring input form
# --------------------------------------------------

st.header("3. Enter Server Monitoring Measurements")

st.write(
    "Enter the eight original features expected by the trained model. "
    "The initial values are set near the dataset medians."
)

with st.form("risk_classification_form"):

    col1, col2 = st.columns(2)

    with col1:
        cpu_usage = st.number_input(
            "CPU Usage (%)",
            min_value=0.0,
            max_value=100.0,
            value=55.3,
            step=0.1,
        )

        ram_usage = st.number_input(
            "RAM Usage (%)",
            min_value=0.0,
            max_value=100.0,
            value=56.6,
            step=0.1,
        )

        disk_usage = st.number_input(
            "Disk Usage (%)",
            min_value=0.0,
            max_value=100.0,
            value=50.5,
            step=0.1,
        )

        network_traffic = st.number_input(
            "Network Usage (%)",
            min_value=0.0,
            max_value=100.0,
            value=43.3,
            step=0.1,
        )

    with col2:
        active_jobs = st.number_input(
            "Active Jobs",
            min_value=0,
            max_value=1000,
            value=6,
            step=1,
        )

        idle_time = st.number_input(
            "Idle Time (minutes)",
            min_value=0,
            max_value=10000,
            value=279,
            step=1,
        )

        power_consumption = st.number_input(
            "Power Consumption (watts)",
            min_value=0,
            max_value=10000,
            value=301,
            step=1,
        )

        temperature = st.number_input(
            "Temperature (°C)",
            min_value=-50.0,
            max_value=150.0,
            value=58.7,
            step=0.1,
        )

    submitted = st.form_submit_button(
        "🔍 Classify Server Risk",
        use_container_width=True,
    )


# --------------------------------------------------
# Prediction
# --------------------------------------------------

if submitted:

    input_values = {
        "cpu_usage_percent": cpu_usage,
        "ram_usage_percent": ram_usage,
        "disk_usage_percent": disk_usage,
        "network_usage_percent": network_traffic,
        "active_jobs": active_jobs,
        "idle_time_minutes": idle_time,
        "power_consumption_watts": power_consumption,
        "temperature_celsius": temperature,
    }

    input_df = pd.DataFrame(
        [input_values],
        columns=FEATURES,
    )

    out_of_range = []

    for feature, value in input_values.items():
        lower, upper = OBSERVED_RANGES[feature]

        if value < lower or value > upper:
            out_of_range.append(
                f"{DISPLAY_NAMES[feature]}: {value} "
                f"(observed dataset range: {lower}–{upper})"
            )

    if out_of_range:
        st.warning(
            "Some inputs are outside the observed dataset ranges. "
            "The model can still generate a classification, but "
            "the result may be less reliable."
        )

        for item in out_of_range:
            st.write(f"- {item}")

    try:
        prediction = model.predict(input_df)[0]
        probabilities = model.predict_proba(input_df)[0]

    except Exception as error:
        st.error(f"Prediction failed: {error}")
        st.stop()

    probability_df = pd.DataFrame(
        {
            "Risk Category": model_classes,
            "Probability": probabilities,
        }
    )

    probability_df["Risk Category"] = pd.Categorical(
        probability_df["Risk Category"],
        categories=["Low", "Medium", "High"],
        ordered=True,
    )

    probability_df = probability_df.sort_values("Risk Category")

    confidence = float(max(probabilities))

    st.divider()

    st.header("4. Classification Result")

    if prediction == "Low":
        st.success("Predicted Category: LOW RISK")

    elif prediction == "Medium":
        st.warning("Predicted Category: MEDIUM RISK")

    else:
        st.error("Predicted Category: HIGH RISK")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Predicted Risk Category",
            prediction,
        )

    with col2:
        st.metric(
            "Model Confidence",
            f"{confidence:.2%}",
        )

    st.divider()

    st.header("5. Class Probability Estimates")

    st.write(
        "These values represent the model's estimated probabilities "
        "for each supplied risk category."
    )

    for _, row in probability_df.iterrows():
        category = str(row["Risk Category"])
        probability = float(row["Probability"])

        st.write(f"**{category} Risk — {probability:.2%}**")
        st.progress(probability)

    st.dataframe(
        probability_df.assign(
            Probability=probability_df["Probability"].map(
                lambda value: f"{value:.2%}"
            )
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()

    st.header("6. Submitted Monitoring Values")

    readable_input = pd.DataFrame(
        [
            {
                DISPLAY_NAMES[feature]: value
                for feature, value in input_values.items()
            }
        ]
    )

    st.dataframe(
        readable_input,
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "Prediction generated using the saved Notebook 08 "
        "Logistic Regression pipeline."
    )


# --------------------------------------------------
# Research limitations
# --------------------------------------------------

st.divider()

st.header("7. Research Scope and Limitations")

st.warning(
    """
    This application classifies supplied Low, Medium, and High risk
    labels using the learned patterns in the dataset.

    The model does not establish verified future server failures,
    causal relationships, or actual failure prevention.

    Probability estimates describe the model's classification output;
    they are not calibrated probabilities of a future failure.
    """
)

st.caption("CloudGuard AI | Risk Classification Module")
