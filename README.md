# ☁️ CloudGuard AI

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Launch%20CloudGuard%20AI-brightgreen?style=for-the-badge&logo=streamlit)](https://cloudguard-ai-psp64zqbyqtarjpbbkadpa.streamlit.app/)

![CloudGuard AI Project Banner](docs/images/cloudguard-ai-banner.png)

### AI-Assisted Cloud Server Risk Classification & Simulated Resource Optimization

CloudGuard AI is a machine learning research and portfolio project that explores cloud server risk classification, model explainability, and reinforcement learning-based resource-management decisions in a simulated environment.

The project combines exploratory data analysis, data preprocessing, feature engineering, sampling techniques, traditional machine learning, ensemble learning, deep learning, hyperparameter tuning, explainable AI, and tabular Q-learning into an integrated Streamlit dashboard.

## 🚀 Live Demo

**Explore the deployed CloudGuard AI dashboard:**

[![Open Streamlit App](https://img.shields.io/badge/Streamlit-Live%20Application-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://cloudguard-ai-psp64zqbyqtarjpbbkadpa.streamlit.app/)

[Launch CloudGuard AI](https://cloudguard-ai-psp64zqbyqtarjpbbkadpa.streamlit.app/)

> **Research scope:** CloudGuard AI classifies supplied Low, Medium, and High risk labels. These labels are not verified future server-failure events. Its reinforcement learning experiment uses a synthetic simulator and does not demonstrate real-world failure prevention.

---

## 📌 Project Overview

Cloud infrastructure generates operational metrics such as CPU utilization, RAM usage, disk utilization, network activity, temperature, and power consumption.

CloudGuard AI explores how these metrics can be used to classify supplied server-risk categories and how machine learning decisions can be interpreted through explainability techniques.

The project also investigates resource-management decisions using a simulated reinforcement learning environment.

### Main Objectives

- Explore and understand cloud server operational data.
- Develop a reliable preprocessing and feature-engineering workflow.
- Compare multiple machine learning and deep learning algorithms.
- Address class imbalance through different sampling strategies.
- Select a classification model using group-aware cross-validation.
- Evaluate the selected model on an independent server-level holdout set.
- Interpret model behavior using SHAP, LIME, and permutation importance.
- Explore resource-management strategies using tabular Q-learning.
- Present the complete workflow through an interactive Streamlit dashboard.

---

## ✨ Key Features

| Component | Description |
|---|---|
| Exploratory Data Analysis | Dataset profiling, distributions, correlations, and outlier analysis |
| Preprocessing | Server-wise splitting and train-only preprocessing |
| Feature Engineering | Resource utilization and workload-related features |
| Sampling | Random oversampling, undersampling, SMOTE, Borderline-SMOTE, and SMOTE-Tomek |
| Traditional ML | Logistic Regression, Decision Tree, Random Forest, Extra Trees, SVM, KNN, and Gaussian Naive Bayes |
| Ensemble Learning | XGBoost, LightGBM, CatBoost, voting, stacking, and gradient boosting |
| Deep Learning | ANN and DNN experiments |
| Model Selection | Hyperparameter tuning and group-aware cross-validation |
| Explainable AI | SHAP, LIME, and permutation feature importance |
| Reinforcement Learning | Tabular Q-learning in a synthetic resource-management environment |
| Interactive Dashboard | Six-page Streamlit application |
| Notebook Presentation | Integrated presentation of notebooks, figures, results, and methodology |

---

## 🏗️ Project Architecture

```text
CloudGuard-AI/
│
├── app/
│   ├── dashboard.py
│   ├── pages/
│   │   ├── 1_Overview.py
│   │   ├── 2_Risk_Classification.py
│   │   ├── 3_Model_Performance.py
│   │   ├── 4_Model_Explainability.py
│   │   ├── 5_Reinforcement_Learning.py
│   │   └── 6_Notebook_Presentation.py
│   └── components/
│
├── configs/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── models/
│   ├── classification/
│   └── reinforcement_learning/
│
├── notebooks/
│   ├── original/
│   └── corrected/
│
├── reports/
│   ├── figures/
│   └── metrics/
│
├── src/
│   ├── preprocessing/
│   ├── feature_engineering/
│   ├── sampling/
│   ├── models/
│   ├── evaluation/
│   ├── explainability/
│   ├── reinforcement_learning/
│   └── prediction/
│
├── tests/
│
├── backups/
│
├── main.py
├── requirements.txt
├── requirements-lock.txt
└── README.md
```

### Application Architecture

The project follows a modular structure:

1. **Data layer:** Raw and processed cloud server observations.
2. **Research layer:** Jupyter notebooks for analysis, experiments, and evaluation.
3. **Machine learning layer:** Classification models and prediction components.
4. **Explainability layer:** Model interpretation and feature importance.
5. **Reinforcement learning layer:** Q-learning and simulated policy evaluation.
6. **Presentation layer:** Streamlit dashboard for interactive exploration.

---

## 📊 Dataset Description

The dataset contains cloud server operational observations with the following characteristics:

| Property | Value |
|---|---:|
| Total observations | 25,000 |
| Number of servers | 150 |
| Total columns | 10 |
| Numeric input features | 8 |
| Target variable | `failure_risk` |
| Group identifier | `node_id` |

### Input Features

| Feature | Description |
|---|---|
| `cpu_usage_percent` | CPU utilization |
| `ram_usage_percent` | RAM utilization |
| `disk_usage_percent` | Disk utilization |
| `network_usage_percent` | Network utilization |
| `active_jobs` | Number of active jobs |
| `idle_time_minutes` | Server idle time |
| `power_consumption_watts` | Power consumption |
| `temperature_celsius` | Server temperature |

### Target Variable

The classification target is `failure_risk`.

It contains three categories:

- **Low**
- **Medium**
- **High**

### Target Distribution

| Risk Category | Observations |
|---|---:|
| Low | 12,707 |
| Medium | 9,865 |
| High | 2,428 |
| **Total** | **25,000** |

The dataset's upstream label-generation process is not independently verified. Therefore, the target is treated as a supplied categorical risk label rather than a confirmed future failure event.

---

## 🔬 Research Methodology

The research workflow is organized into eleven notebooks.

| Notebook | Research Stage |
|---|---|
| 00 | Master Project Notebook |
| 01 | Exploratory Data Analysis |
| 02 | Data Preprocessing |
| 03 | Feature Engineering |
| 04 | Sampling Techniques |
| 05 | Traditional Machine Learning |
| 06 | Advanced Ensemble Learning |
| 07 | Deep Learning |
| 08 | Hyperparameter Tuning and Model Selection |
| 09 | Model Explainability |
| 10 | Reinforcement Learning |

### Server-Aware Data Splitting

To reduce server-level information leakage, the dataset was separated by server identity.

| Partition | Observations | Servers |
|---|---:|---:|
| Training | 20,000 | 120 |
| Holdout | 5,000 | 30 |

There is no server overlap between training and holdout partitions.

Group-aware cross-validation was used during model comparison and selection. Preprocessing was fitted using training data only, and the holdout partition was kept separate from model selection.

### Feature Engineering

Nine additional engineered features were explored:

- Average resource utilization
- Maximum resource utilization
- Minimum resource utilization
- Resource utilization range
- Compute utilization
- Storage-network utilization
- Workload level
- Idle-time level
- Power-temperature interaction

The engineered features are descriptive transformations and are not established causal indicators.

---

## 🤖 Machine Learning Results

Multiple model families were compared using group-aware cross-validation.

### Traditional Machine Learning

The experiments included:

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees
- Support Vector Machine
- K-Nearest Neighbors
- Gaussian Naive Bayes

The best engineered-feature traditional model was Logistic Regression, with a mean cross-validation Macro F1 of approximately **0.9865**.

### Ensemble Learning

The experiments included:

- XGBoost
- LightGBM
- CatBoost
- HistGradientBoosting
- Voting Classifier
- Stacking Classifier

The engineered-feature Voting Classifier achieved a cross-validation Macro F1 of approximately **0.9909**.

### Deep Learning

Artificial Neural Network and Deep Neural Network architectures were evaluated using original and engineered features.

The original-feature ANN achieved a mean cross-validation Macro F1 of approximately **0.9924**.

### Final Model Selection

Logistic Regression was selected through the model-selection workflow.

The final selected model was evaluated on the untouched holdout partition.

### Final Holdout Performance

| Metric | Result |
|---|---:|
| Accuracy | 99.48% |
| Balanced Accuracy | 99.17% |
| Macro F1 | 99.22% |
| High-Risk Recall | 98.35% |

The selected model uses the eight original numeric input features.

**Important:** These results measure classification agreement with the supplied risk labels. They should not be interpreted as verified future server-failure prediction accuracy.

---

## 🔍 Explainable Artificial Intelligence

CloudGuard AI uses multiple explainability techniques to investigate how the selected Logistic Regression model behaves.

### Techniques

**1. SHAP**

Used to examine global and individual feature contributions.

**2. LIME**

Used to generate local explanations for individual predictions.

**3. Permutation Feature Importance**

Used to examine how model performance changes when individual input features are permuted.

### Main Observations

CPU utilization was the leading feature in the reported global importance analyses.

RAM utilization and temperature were also influential features.

These explanations describe the behavior of the trained model. They do not establish causal relationships or prove that changing a particular resource metric will prevent server failures.

---

## 🔄 Reinforcement Learning

The project includes a tabular Q-learning experiment in a synthetic cloud resource-management environment.

### Environment Configuration

| Property | Value |
|---|---:|
| State space | 729 states |
| Available actions | 3 |
| Training episodes | 1,000 |
| Evaluation episodes per policy | 100 |
| Maximum steps per episode | 50 |

### Available Actions

1. No Action
2. Scale Resources
3. Redistribute Workload

### Policy Evaluation

| Policy | Mean Evaluation Reward |
|---|---:|
| No Action | -22.6689 |
| Random | -10.7630 |
| Trained Q-learning | -10.6876 |

The trained Q-learning policy achieved a slightly higher mean reward than the random baseline in this simulator.

However, the experiment is limited to the synthetic environment. It does not demonstrate real-world cloud optimization, operational cost savings, or server-failure prevention.

---

## 🖥️ Streamlit Dashboard

CloudGuard AI includes an interactive six-page dashboard.

| Page | Functionality |
|---|---|
| Overview | Project introduction and system overview |
| Risk Classification | Interactive server-risk classification |
| Model Performance | Classification metrics and performance comparisons |
| Model Explainability | Feature importance and model explanations |
| Reinforcement Learning | Q-learning policy and simulation results |
| Notebook Presentation | Research workflow, notebook summaries, figures, and artifacts |

### Run the Dashboard

After installing the project dependencies and preparing the required local data and model artifacts:

```bash
streamlit run app/dashboard.py
```

The application will display a local URL in the terminal. Open that URL in your browser.

---

## ⚙️ Installation and Setup

### Prerequisites

- Python 3.12
- Git
- pip
- Linux environment recommended
- NVIDIA GPU and compatible CUDA support for GPU-accelerated TensorFlow experiments (optional)

### 1. Clone the Repository

```bash
git clone https://github.com/lalit54/CloudGuard-AI.git
cd CloudGuard-AI
```


### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate it:

```bash
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The project dependencies are version-pinned in `requirements.txt`.

### 4. Prepare the Dataset

Place the dataset at:

```text
data/raw/Failure_Prediction.csv
```

The raw dataset is not included in the Git repository by default because dataset files are excluded through `.gitignore`.

### 5. Prepare Model and Result Artifacts

The repository's `.gitignore` excludes generated datasets, trained models, figures, and metrics.

For a complete working dashboard after cloning, provide the corresponding model and result artifacts in their expected project directories.

The required artifacts include:

- Selected classification model and supporting prediction artifacts.
- Reinforcement learning Q-table and configuration.
- Processed datasets and preprocessing artifacts where required.
- Saved figures and evaluation metrics.

These artifacts must be generated through the corresponding research workflow or transferred separately from the original project environment.

### 6. Launch the Dashboard

```bash
streamlit run app/dashboard.py
```

### 7. Run the Configuration Check

```bash
python main.py
```

This verifies that the project configuration loads successfully and displays the configured dataset and classification settings.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| NumPy | Numerical operations |
| Pandas | Data manipulation |
| SciPy | Scientific computing |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| Plotly | Interactive visualization |
| Scikit-learn | Machine learning and preprocessing |
| Imbalanced-learn | Sampling techniques |
| XGBoost | Gradient boosting |
| LightGBM | Gradient boosting |
| CatBoost | Gradient boosting |
| TensorFlow / Keras | Deep learning |
| SHAP | Model explainability |
| LIME | Local model explanations |
| Streamlit | Interactive dashboard |
| Jupyter Notebook | Research and experimentation |
| Joblib | Model and artifact serialization |

---

## ⚠️ Limitations and Responsible Interpretation

CloudGuard AI is an experimental research and portfolio project.

The following limitations should be considered:

1. The supplied risk labels are not independently verified future failure events.
2. The upstream process used to generate the labels is unknown.
3. Classification performance reflects agreement with the supplied labels.
4. High classification metrics do not establish production reliability.
5. Explainability techniques describe model behavior rather than causation.
6. The reinforcement learning environment is synthetic.
7. Simulated rewards do not establish real-world infrastructure improvements.
8. Performance on held-out servers does not guarantee generalization to every cloud environment.

The system should not be treated as a production-critical infrastructure monitoring or automated remediation system without additional real-world validation.

---

## 🚀 Future Improvements

Potential future research directions include:

- Validation using real-world cloud infrastructure telemetry.
- Incorporating verified, timestamped server-failure events.
- Temporal modeling and time-series forecasting.
- Probability calibration and uncertainty estimation.
- Testing generalization across different cloud environments.
- More advanced reinforcement learning algorithms.
- Evaluation using realistic infrastructure simulators.
- Integration with cloud monitoring platforms.
- Automated model monitoring and drift detection.
- Deployment and performance testing in a controlled environment.

---

## 📁 Reproducibility

The project uses a centralized configuration file:

```text
configs/config.yaml
```

The configuration includes:

- Project name and version.
- Dataset paths.
- Classification target and risk categories.
- Primary and secondary evaluation metrics.
- Random seed.
- Model storage locations.
- Report directories.
- Dashboard settings.

The project uses a configured random state of `42`.

Dependency versions are specified in:

```text
requirements.txt
requirements-lock.txt
```

---

## 👨‍💻 Project Information

- **Project:** CloudGuard AI
- **Version:** 1.0.0
- **Category:** Machine Learning / Explainable AI / Reinforcement Learning
- **Application:** Streamlit Dashboard
- **Status:** Research and Portfolio Project

---

## 📜 License

This project is licensed under the MIT License.

Copyright (c) 2026 Lalit Kasavkar.

See the [LICENSE](LICENSE) file for the complete license terms.

---

### ☁️ CloudGuard AI

*Exploring intelligent cloud server risk classification, explainable machine learning, and simulated resource optimization.*