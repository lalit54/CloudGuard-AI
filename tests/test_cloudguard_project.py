
import json
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import CONFIG, PROJECT_ROOT


class TestCloudGuardConfiguration(unittest.TestCase):

    def test_project_configuration(self):
        self.assertEqual(CONFIG["project"]["name"], "CloudGuard AI")
        self.assertEqual(CONFIG["project"]["version"], "1.0.0")
        self.assertEqual(CONFIG["classification"]["target_classes"],
                         ["Low", "Medium", "High"])
        self.assertEqual(CONFIG["classification"]["high_risk_class"], "High")
        self.assertEqual(CONFIG["random_state"], 42)

    def test_dashboard_configuration(self):
        dashboard = CONFIG["dashboard"]
        self.assertEqual(dashboard["title"], "CloudGuard AI Dashboard")
        self.assertEqual(dashboard["layout"], "wide")


class TestCloudGuardModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        model_path = (
            PROJECT_ROOT
            / "data/processed/notebook_08/best_tuned_model.joblib"
        )
        cls.model = joblib.load(model_path)

    def test_model_interface(self):
        self.assertTrue(hasattr(self.model, "predict"))
        self.assertTrue(hasattr(self.model, "predict_proba"))
        self.assertEqual(
            set(self.model.classes_),
            {"Low", "Medium", "High"}
        )

    def test_model_feature_schema(self):
        expected_features = {
            "cpu_usage_percent",
            "ram_usage_percent",
            "disk_usage_percent",
            "network_usage_percent",
            "active_jobs",
            "idle_time_minutes",
            "power_consumption_watts",
            "temperature_celsius",
        }

        self.assertEqual(
            set(self.model.feature_names_in_),
            expected_features
        )

    def test_model_prediction_smoke_test(self):
        features = list(self.model.feature_names_in_)

        sample = pd.DataFrame(
            [[
                75.0,  # CPU usage
                70.0,  # RAM usage
                60.0,  # Disk usage
                55.0,  # Network usage
                40,    # Active jobs
                15,    # Idle time
                180,   # Power consumption
                65.0,  # Temperature
            ]],
            columns=features,
        )

        predictions = self.model.predict(sample)
        probabilities = self.model.predict_proba(sample)

        self.assertEqual(len(predictions), 1)
        self.assertIn(predictions[0], self.model.classes_)
        self.assertEqual(probabilities.shape, (1, 3))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertAlmostEqual(
            float(probabilities[0].sum()),
            1.0,
            places=6
        )


class TestCloudGuardDashboardArtifacts(unittest.TestCase):

    CSV_SCHEMAS = {
        "data/processed/notebook_08/holdout_metrics.csv": {
            "Model", "Accuracy", "Balanced_Accuracy",
            "Macro_Precision", "Macro_Recall", "Macro_F1",
            "High_Risk_Recall",
        },
        "data/processed/notebook_08/tuning_summary.csv": {
            "Model", "Best_CV_Macro_F1", "CV_Macro_F1_Std",
            "Best_Parameters", "Valid_Trials", "Failed_Trials",
            "Elapsed_Minutes",
        },
        "data/processed/notebook_09/explainability_summary.csv": {
            "Selected_Model", "Holdout_Accuracy", "Holdout_Macro_F1",
            "Holdout_High_Risk_Recall", "Top_Permutation_Feature",
            "Top_SHAP_Feature", "Actual_Class_Explained",
            "Predicted_Class_Explained",
        },
        "data/processed/notebook_09/permutation_feature_importance.csv": {
            "Feature", "Importance_Mean", "Importance_Std",
        },
        "data/processed/notebook_09/shap_global_feature_importance.csv": {
            "High", "Low", "Medium", "Overall_Mean",
        },
        "data/processed/notebook_10/training_history.csv": {
            "Episode", "Reward", "Epsilon",
        },
        "data/processed/notebook_10/policy_evaluation_summary.csv": {
            "Policy", "Mean_Reward", "Std_Reward", "Median_Reward",
            "Min_Reward", "Max_Reward",
        },
        "data/processed/notebook_10/policy_action_counts.csv": {
            "Policy", "Action", "Count",
        },
        "data/processed/notebook_10/q_table_action_summary.csv": {
            "Action", "Mean_Q_Value", "Std_Q_Value", "Min_Q_Value",
            "Max_Q_Value", "Preferred_State_Count",
            "Preferred_State_Percent",
        },
        "data/processed/notebook_10/representative_trajectories.csv": {
            "step", "cpu_usage_percent", "ram_usage_percent",
            "disk_usage_percent", "network_usage_percent",
            "temperature_celsius", "active_jobs", "action",
            "reward", "Policy",
        },
    }

    def test_dashboard_model_artifact_exists(self):
        path = (
            PROJECT_ROOT
            / "data/processed/notebook_08/best_tuned_model.joblib"
        )
        self.assertTrue(path.is_file())
        self.assertGreater(path.stat().st_size, 0)

    def test_dashboard_csv_files_and_schemas(self):
        for relative_path, expected_columns in self.CSV_SCHEMAS.items():
            with self.subTest(file=relative_path):
                path = PROJECT_ROOT / relative_path

                self.assertTrue(path.is_file(), f"Missing: {relative_path}")

                df = pd.read_csv(path)

                self.assertGreater(len(df), 0)
                self.assertTrue(
                    expected_columns.issubset(set(df.columns)),
                    f"Unexpected schema in {relative_path}"
                )


class TestCloudGuardFigures(unittest.TestCase):

    FIGURES = [
        "09_permutation_feature_importance.png",
        "09_shap_global_importance.png",
        "09_coefficients_high.png",
        "09_coefficients_medium.png",
        "09_coefficients_low.png",
        "09_shap_individual_waterfall.png",
        "09_lime_individual_explanation.png",
        "09_shap_class_low.png",
        "09_shap_class_medium.png",
        "09_shap_class_high.png",
        "10_q_learning_training_rewards.png",
        "10_epsilon_decay.png",
        "10_policy_action_frequencies.png",
        "10_preferred_actions_by_state.png",
        "10_cpu_trajectories.png",
        "10_ram_trajectories.png",
        "10_temperature_trajectories.png",
    ]

    def test_dashboard_figures_exist(self):
        figures_dir = PROJECT_ROOT / "reports/figures"

        for filename in self.FIGURES:
            with self.subTest(figure=filename):
                path = figures_dir / filename
                self.assertTrue(path.is_file(), f"Missing: {filename}")
                self.assertGreater(path.stat().st_size, 0)


class TestCloudGuardNotebooks(unittest.TestCase):

    def test_notebook_collections(self):
        expected_counts = {
            "original": 10,
            "corrected": 11,
        }

        for folder, expected_count in expected_counts.items():
            with self.subTest(collection=folder):
                directory = PROJECT_ROOT / "notebooks" / folder
                notebooks = sorted(directory.glob("*.ipynb"))

                self.assertEqual(len(notebooks), expected_count)

                for path in notebooks:
                    with self.subTest(notebook=path.name):
                        content = json.loads(
                            path.read_text(encoding="utf-8")
                        )

                        self.assertIn("cells", content)
                        self.assertGreater(len(content["cells"]), 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
