
from pathlib import Path
import json

import pandas as pd
import streamlit as st


# ============================================================
# CLOUDGUARD AI — NOTEBOOK PRESENTATION
# ============================================================

st.set_page_config(
    page_title="Notebook Presentation | CloudGuard AI",
    page_icon="📚",
    layout="wide",
)

ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_DIR = ROOT / "notebooks" / "corrected"
FIGURE_DIR = ROOT / "reports" / "figures"
METRICS_DIR = ROOT / "reports" / "metrics"
PROCESSED_DIR = ROOT / "data" / "processed"


# ============================================================
# NOTEBOOK CONTENT
# ============================================================

NOTEBOOKS = {
    "00": {
        "title": "Master Project Notebook",
        "file": "00_CloudGuard_AI_Master_Notebook.ipynb",
        "purpose": "Present the complete CloudGuard AI workflow in one place.",
        "methodology": [
            "Connect the outputs of notebooks 01–10.",
            "Summarize the classification workflow and model selection.",
            "Present explainability and reinforcement learning results.",
            "Document limitations and reproducibility.",
        ],
        "findings": [
            "The selected classification model is Logistic Regression.",
            "The final holdout Macro F1 score is approximately 0.9922.",
            "The reinforcement learning experiment uses a synthetic environment.",
        ],
        "limitations": [
            "The target represents supplied risk labels, not verified future failures.",
            "The RL results apply only to the simulated environment.",
        ],
        "figures": [],
        "artifacts": [],
    },
    "01": {
        "title": "Exploratory Data Analysis",
        "file": "01_EDA_CloudGuard_AI_CORRECTED.ipynb",
        "purpose": "Understand the dataset, feature distributions, data quality, and target labels.",
        "methodology": [
            "Inspect dataset dimensions and data types.",
            "Check missing values, duplicates, and invalid values.",
            "Study target-class distribution.",
            "Explore numeric features, correlations, and outliers.",
        ],
        "findings": [
            "The dataset contains 25,000 observations and 150 servers.",
            "There are 10 columns, including the supplied failure-risk label.",
            "Target counts: 12,707 Low, 9,865 Medium, and 2,428 High.",
            "No missing values or duplicate rows were identified.",
        ],
        "limitations": [
            "The upstream process used to generate the risk labels is not verified.",
            "Observed associations do not establish causation.",
        ],
        "figures": [
            "01_target_distribution.png",
            "01_numeric_feature_distributions.png",
            "01_feature_correlation_heatmap.png",
            "01_features_by_risk_label.png",
            "01_iqr_boxplots.png",
            "01_observations_per_server.png",
        ],
        "artifacts": [
            ("reports/metrics/01_iqr_outlier_report.csv", "IQR outlier report"),
        ],
    },
    "02": {
        "title": "Data Preprocessing",
        "file": "02_Preprocessing_CloudGuard_AI_CORRECTED.ipynb",
        "purpose": "Prepare the data while preventing server-level information leakage.",
        "methodology": [
            "Split observations by server rather than randomly by row.",
            "Use 120 servers for training and 30 separate servers for holdout.",
            "Fit preprocessing steps using training data only.",
            "Preserve the holdout set for final evaluation.",
        ],
        "findings": [
            "Training partition: 20,000 observations from 120 servers.",
            "Holdout partition: 5,000 observations from 30 servers.",
            "There is no server overlap between the partitions.",
        ],
        "limitations": [
            "Performance on these held-out servers does not guarantee performance on every deployment environment.",
        ],
        "figures": [],
        "artifacts": [
            ("data/processed/notebook_02/split_manifest.csv", "Train/holdout split manifest"),
            ("data/processed/notebook_02/preprocessing_manifest.json", "Preprocessing manifest"),
        ],
    },
    "03": {
        "title": "Feature Engineering",
        "file": "03_Feature_Engineering_CloudGuard_AI_CORRECTED.ipynb",
        "purpose": "Create additional resource-utilization features to support classification.",
        "methodology": [
            "Calculate average, maximum, and minimum resource utilization.",
            "Derive utilization range and compute utilization.",
            "Create workload and idle-time categories.",
            "Explore power and temperature interactions.",
        ],
        "findings": [
            "The engineered dataset contains 25,000 rows and 19 columns.",
            "The model input contains 17 features, including original features.",
            "Nine additional engineered features were created.",
        ],
        "limitations": [
            "Composite features are descriptive transformations, not causal indicators.",
        ],
        "figures": [
            "03_distribution_average_resource_utilization.png",
            "03_distribution_compute_utilization.png",
            "03_distribution_idle_time_level.png",
            "03_distribution_maximum_resource_utilization.png",
            "03_distribution_minimum_resource_utilization.png",
            "03_distribution_power_temperature_interaction.png",
            "03_distribution_resource_utilization_range.png",
            "03_distribution_storage_network_utilization.png",
            "03_distribution_workload_level.png",
            "03_original_engineered_correlation_heatmap.png",
        ],
        "artifacts": [
            ("data/processed/notebook_03/engineered_feature_names.csv", "Engineered feature names"),
            ("data/processed/notebook_03/feature_engineering_manifest.json", "Feature engineering manifest"),
        ],
    },
    "04": {
        "title": "Sampling Techniques",
        "file": "04_Sampling_Techniques_CloudGuard_AI_CORRECTED.ipynb",
        "purpose": "Compare approaches for addressing class imbalance in the training data.",
        "methodology": [
            "Compare Random Oversampling and Random Undersampling.",
            "Evaluate SMOTE and Borderline-SMOTE.",
            "Evaluate the SMOTE-Tomek combination.",
            "Keep the holdout partition untouched.",
        ],
        "findings": [
            "Multiple sampling strategies were evaluated.",
            "Sampling was restricted to training data.",
            "The holdout set was not resampled.",
        ],
        "limitations": [
            "Sampling can change the effective class distribution seen during training.",
            "Results must be evaluated on the original, unresampled distribution.",
        ],
        "figures": [
            "04_original_training_class_distribution.png",
            "04_sampling_method_class_distributions.png",
        ],
        "artifacts": [
            ("data/processed/notebook_04/sampling_class_counts.csv", "Sampling class counts"),
            ("data/processed/notebook_04/sampling_manifest.json", "Sampling manifest"),
        ],
    },
    "05": {
        "title": "Traditional Machine Learning",
        "file": "05_Traditional_ML_CloudGuard_AI_CORRECTED.ipynb",
        "purpose": "Establish traditional machine learning baselines using original and engineered features.",
        "methodology": [
            "Evaluate Logistic Regression, Decision Tree, Random Forest, and Extra Trees.",
            "Compare SVM, KNN, and Gaussian Naive Bayes.",
            "Use five-fold group-aware cross-validation.",
            "Compare original and engineered feature sets.",
        ],
        "findings": [
            "The best engineered-feature model was Logistic Regression.",
            "Its cross-validation Macro F1 was approximately 0.9865.",
            "Engineered features improved Macro F1 for six of seven model families.",
        ],
        "limitations": [
            "Cross-validation scores are not final holdout scores.",
        ],
        "figures": [
            "05_traditional_ml_engineered_macro_f1.png",
            "05_traditional_ml_original_macro_f1.png",
        ],
        "artifacts": [
            ("data/processed/notebook_05/cross_validation_summary.csv", "Cross-validation summary"),
            ("data/processed/notebook_05/feature_set_comparison.csv", "Feature-set comparison"),
        ],
    },
    "06": {
        "title": "Advanced Ensemble Models",
        "file": "06_Advanced_Ensemble_CloudGuard_AI_CORRECTED.ipynb",
        "purpose": "Evaluate boosting, voting, and stacking approaches.",
        "methodology": [
            "Evaluate XGBoost, LightGBM, and CatBoost.",
            "Evaluate HistGradientBoosting.",
            "Compare voting and stacking ensembles.",
            "Use group-aware outer cross-validation and fold-local preprocessing.",
        ],
        "findings": [
            "Voting achieved approximately 0.9909 Macro F1 with engineered features.",
            "Stacking achieved approximately 0.9897 Macro F1.",
            "LightGBM achieved approximately 0.9898 Macro F1.",
        ],
        "limitations": [
            "These are cross-validation results, not independent holdout results.",
        ],
        "figures": [
            "06_advanced_ensemble_engineered_macro_f1.png",
            "06_advanced_ensemble_original_macro_f1.png",
        ],
        "artifacts": [
            ("data/processed/notebook_06/advanced_ensemble_summary.csv", "Advanced ensemble summary"),
            ("data/processed/notebook_06/boosting_summary.csv", "Boosting summary"),
        ],
    },
    "07": {
        "title": "Deep Learning",
        "file": "07_Deep_Learning_CloudGuard_AI_CORRECTED.ipynb",
        "purpose": "Compare neural network architectures for the risk-label classification task.",
        "methodology": [
            "Evaluate Artificial Neural Network configurations.",
            "Evaluate deeper neural network configurations.",
            "Compare original and engineered feature sets.",
            "Use group-aware cross-validation.",
        ],
        "findings": [
            "The original-feature ANN achieved approximately 0.9924 cross-validation Macro F1.",
            "The engineered-feature ANN achieved approximately 0.9897.",
            "The best configuration was selected using cross-validation.",
        ],
        "limitations": [
            "Neural network performance is dependent on the dataset and evaluation setup.",
            "Holdout data was not used for model selection.",
        ],
        "figures": [
            "07_deep_learning_macro_f1_comparison.png",
            "07_ann_original_confusion_matrix.png",
            "07_ann_engineered_confusion_matrix.png",
            "07_dnn_original_confusion_matrix.png",
            "07_dnn_engineered_confusion_matrix.png",
        ],
        "artifacts": [
            ("data/processed/notebook_07/deep_learning_summary.csv", "Deep learning summary"),
            ("data/processed/notebook_07/deep_learning_comparison.csv", "Architecture comparison"),
        ],
    },
    "08": {
        "title": "Hyperparameter Tuning and Model Selection",
        "file": "08_Hyperparameter_Tuning_CloudGuard_AI_CORRECTED.ipynb",
        "purpose": "Select the final classification model and evaluate it on the untouched holdout set.",
        "methodology": [
            "Tune candidate classification models.",
            "Use group-aware cross-validation for model selection.",
            "Select the final model without using holdout results.",
            "Evaluate the selected model on the holdout partition.",
        ],
        "findings": [
            "Selected model: Logistic Regression.",
            "Cross-validation Macro F1: approximately 0.99248.",
            "Holdout accuracy: 0.9948.",
            "Holdout balanced accuracy: approximately 0.99169.",
            "Holdout Macro F1: approximately 0.99219.",
            "High-risk recall: approximately 0.98354.",
        ],
        "limitations": [
            "These metrics measure agreement with supplied risk labels.",
            "They do not establish real-world future failure prediction performance.",
        ],
        "figures": [
            "08_tuning_cv_macro_f1.png",
            "08_tuned_model_holdout_macro_f1.png",
            "08_tuned_model_holdout_confusion_matrices.png",
        ],
        "artifacts": [
            ("data/processed/notebook_08/tuning_summary.csv", "Tuning summary"),
            ("data/processed/notebook_08/holdout_metrics.csv", "Holdout metrics"),
            ("data/processed/notebook_08/holdout_classification_report.csv", "Holdout classification report"),
        ],
    },
    "09": {
        "title": "Model Explainability",
        "file": "09_Model_Explainability_CloudGuard_AI_CORRECTED.ipynb",
        "purpose": "Understand which input features influence the selected model's predictions.",
        "methodology": [
            "Calculate permutation feature importance.",
            "Generate SHAP global and individual explanations.",
            "Generate a LIME individual explanation.",
            "Compare explanations across methods.",
        ],
        "findings": [
            "CPU utilization is the leading feature in the reported global importance analyses.",
            "RAM utilization and temperature are also influential.",
            "The selected model is Logistic Regression.",
        ],
        "limitations": [
            "Feature importance describes model behavior, not causation.",
            "An explanation does not prove that changing a feature will change real-world failure outcomes.",
        ],
        "figures": [
            "09_permutation_feature_importance.png",
            "09_shap_global_importance.png",
            "09_shap_class_low.png",
            "09_shap_class_medium.png",
            "09_shap_class_high.png",
            "09_shap_individual_waterfall.png",
            "09_lime_individual_explanation.png",
            "09_coefficients_low.png",
            "09_coefficients_medium.png",
            "09_coefficients_high.png",
        ],
        "artifacts": [
            ("data/processed/notebook_09/explainability_summary.csv", "Explainability summary"),
            ("data/processed/notebook_09/permutation_feature_importance.csv", "Permutation importance"),
            ("data/processed/notebook_09/shap_global_feature_importance.csv", "SHAP global importance"),
        ],
    },
    "10": {
        "title": "Reinforcement Learning",
        "file": "10_Reinforcement_Learning_AI_CORRECTED.ipynb",
        "purpose": "Explore resource-management decisions using tabular Q-learning in a synthetic environment.",
        "methodology": [
            "Define a discretized resource state space.",
            "Use three actions: No Action, Scale Resources, and Redistribute Workload.",
            "Train a tabular Q-learning agent.",
            "Compare the trained policy with random and no-action baselines.",
        ],
        "findings": [
            "The simulator contains 729 states and three possible actions.",
            "Training used 1,000 episodes.",
            "The trained policy achieved a mean evaluation reward of approximately -10.69.",
            "The random policy achieved approximately -10.76.",
            "The no-action baseline achieved approximately -22.67.",
        ],
        "limitations": [
            "The environment is synthetic, not a live cloud infrastructure.",
            "The experiment does not demonstrate real-world failure prevention.",
            "The simulator does not use verified temporal failure transitions.",
        ],
        "figures": [
            "10_q_learning_training_rewards.png",
            "10_policy_reward_comparison.png",
            "10_epsilon_decay.png",
            "10_policy_action_frequencies.png",
            "10_preferred_actions_by_state.png",
            "10_cpu_trajectories.png",
            "10_ram_trajectories.png",
            "10_temperature_trajectories.png",
        ],
        "artifacts": [
            ("data/processed/notebook_10/policy_evaluation_summary.csv", "Policy evaluation summary"),
            ("data/processed/notebook_10/policy_action_counts.csv", "Policy action counts"),
            ("data/processed/notebook_10/training_history.csv", "Q-learning training history"),
        ],
    },
}


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def project_path(relative_path):
    return ROOT / relative_path


def display_artifact(relative_path, title):
    path = project_path(relative_path)

    if not path.exists():
        st.caption(f"Not available: {relative_path}")
        return

    st.markdown(f"**{title}**")

    try:
        if path.suffix.lower() == ".csv":
            df = pd.read_csv(path)
            st.dataframe(df.head(20), use_container_width=True)
            st.caption(
                f"{len(df):,} rows × {len(df.columns):,} columns"
            )

        elif path.suffix.lower() == ".json":
            with open(path, "r", encoding="utf-8") as file:
                content = json.load(file)
            st.json(content)

    except Exception as error:
        st.warning(f"Could not display this artifact: {error}")


def display_figures(figures):
    available = [
        FIGURE_DIR / name
        for name in figures
        if (FIGURE_DIR / name).exists()
    ]

    if not available:
        st.info("No saved figures are available for this notebook.")
        return

    columns = st.columns(2)

    for index, path in enumerate(available):
        with columns[index % 2]:
            st.image(
                str(path),
                caption=path.stem.replace("_", " ").title(),
                use_container_width=True,
            )


# ============================================================
# PAGE HEADER
# ============================================================

st.title("📚 Notebook Presentation")
st.write(
    "Explore the complete CloudGuard AI research workflow, "
    "from exploratory analysis to explainability and reinforcement learning."
)

st.caption(
    "This page presents existing notebooks and saved results. "
    "It does not execute notebooks or retrain models."
)

st.divider()


# ============================================================
# PROJECT OVERVIEW
# ============================================================

st.subheader("Project workflow")

workflow = [
    "EDA",
    "Preprocessing",
    "Feature Engineering",
    "Sampling",
    "Traditional ML",
    "Ensembles",
    "Deep Learning",
    "Tuning",
    "Explainability",
    "Reinforcement Learning",
]

st.write(" → ".join(workflow))

col1, col2, col3, col4 = st.columns(4)

col1.metric("Dataset observations", "25,000")
col2.metric("Servers", "150")
col3.metric("Training observations", "20,000")
col4.metric("Holdout observations", "5,000")

st.divider()


# ============================================================
# NOTEBOOK SELECTOR
# ============================================================

notebook_keys = list(NOTEBOOKS.keys())

selected_key = st.selectbox(
    "Select a notebook",
    notebook_keys,
    format_func=lambda key: (
        f"{key} — {NOTEBOOKS[key]['title']}"
    ),
)

notebook = NOTEBOOKS[selected_key]

notebook_path = NOTEBOOK_DIR / notebook["file"]

st.header(notebook["title"])

if notebook_path.exists():
    st.success(f"Notebook file found: {notebook['file']}")
else:
    st.warning(f"Notebook file not found: {notebook_path}")

st.markdown("### Purpose")
st.write(notebook["purpose"])

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "Methodology",
        "Key Findings",
        "Figures",
        "Saved Artifacts",
    ]
)

with tab1:
    st.subheader("Methodology")

    for item in notebook["methodology"]:
        st.markdown(f"- {item}")

    st.subheader("Research limitations")

    for item in notebook["limitations"]:
        st.markdown(f"- {item}")


with tab2:
    st.subheader("Key findings")

    for item in notebook["findings"]:
        st.markdown(f"- {item}")

    if selected_key == "08":
        st.divider()
        st.subheader("Final holdout performance")

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Accuracy", "99.48%")
        c2.metric("Balanced Accuracy", "99.17%")
        c3.metric("Macro F1", "99.22%")
        c4.metric("High-risk Recall", "98.35%")

    elif selected_key == "10":
        st.divider()
        st.subheader("Synthetic simulator reward comparison")

        reward_df = pd.DataFrame(
            {
                "Policy": [
                    "No Action",
                    "Random",
                    "Trained Q-learning",
                ],
                "Mean Reward": [
                    -22.6689,
                    -10.7630,
                    -10.6876,
                ],
            }
        )

        st.bar_chart(
            reward_df.set_index("Policy"),
            horizontal=True,
        )

        st.caption(
            "Higher reward is better in this synthetic simulator. "
            "These results do not establish real-world operational improvement."
        )


with tab3:
    st.subheader("Saved notebook figures")
    display_figures(notebook["figures"])


with tab4:
    st.subheader("Saved result artifacts")

    if notebook["artifacts"]:
        for relative_path, title in notebook["artifacts"]:
            display_artifact(relative_path, title)
            st.divider()
    else:
        st.info(
            "This notebook is a consolidated presentation notebook "
            "rather than a separate model-output directory."
        )


# ============================================================
# NOTEBOOK ACCESS AND PROJECT NOTES
# ============================================================

st.divider()

st.subheader("Notebook file")

if notebook_path.exists():
    st.write(f"`{notebook_path.relative_to(ROOT)}`")

    with open(notebook_path, "rb") as file:
        st.download_button(
            label="Download selected notebook",
            data=file.read(),
            file_name=notebook["file"],
            mime="application/x-ipynb+json",
        )
else:
    st.info("The notebook file is not available at the expected path.")


with st.expander("Important project interpretation"):
    st.markdown(
        """
        - The classification model learns to classify the supplied
          Low, Medium, and High risk labels.
        - The labels are not verified future server-failure events.
        - Model metrics measure agreement with those supplied labels.
        - SHAP, LIME, and feature importance explain model behavior;
          they do not establish causation.
        - Reinforcement learning results come from a synthetic simulator,
          not a live cloud environment.
        - Cross-validation results and final holdout results are
          reported separately.
        """
    )

st.caption("CloudGuard AI | Research and Portfolio Project")
