
import streamlit as st
import pandas as pd
import plotly.express as px


# Page configuration
st.set_page_config(
    page_title="Model Performance | CloudGuard AI",
    page_icon="📈",
    layout="wide",
)


# Page heading
st.title("📈 Model Performance")
st.write(
    "Compare machine learning models evaluated in the CloudGuard AI research project."
)

st.divider()


# Final holdout results
st.header("Tuned Model Performance — Final Holdout")

st.caption(
    "Results below are from the 5,002-row holdout containing 30 servers "
    "not present in the development set."
)

performance_data = {
    "Model": [
        "Logistic Regression",
        "CatBoost",
        "LightGBM",
        "XGBoost",
        "Extra Trees",
        "Random Forest",
    ],
    "Accuracy": [
        0.996801, 0.990404, 0.987205,
        0.987005, 0.981008, 0.977809,
    ],
    "Balanced Accuracy": [
        0.997451, 0.988818, 0.984280,
        0.983005, 0.976921, 0.975479,
    ],
    "Macro Precision": [
        0.992353, 0.985820, 0.985435,
        0.985829, 0.978496, 0.975190,
    ],
    "Macro Recall": [
        0.997451, 0.988818, 0.984280,
        0.983005, 0.976921, 0.975479,
    ],
    "Macro F1": [
        0.994867, 0.987306, 0.984856,
        0.984407, 0.977705, 0.975333,
    ],
    "High Risk Recall": [
        1.000000, 0.985626, 0.977413,
        0.973306, 0.967146, 0.971253,
    ],
}

df = pd.DataFrame(performance_data)


# Best model metrics
best_model = df.loc[df["Macro F1"].idxmax()]

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Best Model", best_model["Model"])

with col2:
    st.metric("Best Macro F1", f"{best_model['Macro F1']:.4f}")

with col3:
    st.metric("High Risk Recall", f"{best_model['High Risk Recall']:.2%}")


st.divider()


# Results table
st.header("Model Comparison Table")

st.dataframe(
    df.style.format(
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


# Interactive metric selection
st.header("Interactive Performance Comparison")

selected_metric = st.selectbox(
    "Select evaluation metric",
    [
        "Accuracy",
        "Balanced Accuracy",
        "Macro Precision",
        "Macro Recall",
        "Macro F1",
        "High Risk Recall",
    ],
)

fig = px.bar(
    df.sort_values(selected_metric, ascending=False),
    x="Model",
    y=selected_metric,
    color="Model",
    title=f"Model Comparison — {selected_metric}",
    text_auto=".4f",
)

fig.update_layout(
    xaxis_title="Machine Learning Model",
    yaxis_title=selected_metric,
    showlegend=False,
)

st.plotly_chart(fig, use_container_width=True)


st.divider()


# Interpretation
st.header("Performance Interpretation")

st.success(
    f"{best_model['Model']} achieved the highest Macro F1 "
    f"({best_model['Macro F1']:.4f}) on the final holdout."
)

st.info(
    "A High Risk Recall of 100% means that all actual High-risk records "
    "in this holdout were identified. It does not mean every predicted "
    "High-risk record was correct."
)

st.warning(
    "These metrics evaluate classification against the supplied categorical "
    "risk labels. They do not establish prediction of verified future failures."
)


st.caption("CloudGuard AI | Model Evaluation Module")
