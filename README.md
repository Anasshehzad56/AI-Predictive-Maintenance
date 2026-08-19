# AI Predictive Maintenance & Machine Failure Intelligence System

## Overview

This project is an AI-powered predictive maintenance system designed to predict whether an industrial machine is likely to fail based on operating conditions.

The system uses an optimized XGBoost classification model trained on the AI4I 2020 Predictive Maintenance dataset and provides an interactive Streamlit application for single-machine and batch CSV prediction.

## Key Features

- Machine failure prediction
- Normal and failure probability
- Optimized XGBoost model
- Model comparison with Logistic Regression and Random Forest
- Hyperparameter optimization using GridSearchCV
- Feature importance analysis
- Single-machine prediction
- Batch CSV prediction
- Machine health score
- Maintenance priority and recommendation
- Anomaly detection
- Interactive Streamlit dashboard
- CSV prediction-result download
- Input validation and error handling

## Dataset

The project uses the AI4I 2020 Predictive Maintenance dataset.

Selected input features:

- Type
- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]

Target:

```text
Machine failure
```

Target encoding:

```text
0 = Normal
1 = Failure
```

The dataset contains 10,000 records.

Original target distribution:

```text
Normal  : 9661
Failure : 339
```

## Machine Learning Pipeline

```text
Raw Dataset
     ↓
Feature Selection
     ↓
One-Hot Encoding
     ↓
Train/Test Split
     ↓
Standard Scaling
     ↓
Model Training
     ↓
Model Comparison
     ↓
XGBoost Optimization
     ↓
Final Evaluation
     ↓
Model Saving
     ↓
Streamlit Inference
```

## Models Evaluated

Three classification algorithms were compared:

1. Logistic Regression
2. Random Forest
3. XGBoost

### Initial Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8250 | 0.1421 | 0.8235 | 0.2424 |
| Random Forest | 0.9795 | 0.7213 | 0.6471 | 0.6822 |
| XGBoost | 0.9860 | 0.9167 | 0.6471 | 0.7586 |

XGBoost was selected because it provided the strongest overall performance in the initial comparison.

## Optimized XGBoost

GridSearchCV with 3-fold cross-validation was used for hyperparameter optimization.

Best parameters:

```text
colsample_bytree = 0.8
learning_rate    = 0.05
max_depth        = 5
n_estimators     = 100
scale_pos_weight = 2
subsample        = 0.8
```

Best cross-validation F1 score:

```text
0.7116
```

## Final Model Performance

The optimized XGBoost model achieved:

```text
Accuracy  : 0.9850
Precision : 0.8276
Recall    : 0.7059
F1 Score  : 0.7619
```

Confusion matrix:

```text
[[1922   10]
 [  20   48]]
```

Test-set prediction summary:

```text
Total test samples : 2000
Predicted normal   : 1942
Predicted failures : 58
```

## Feature Importance

The optimized XGBoost model identified the following feature importance ranking:

| Feature | Importance |
|---|---:|
| Torque_Nm | 0.268672 |
| Rotational_speed_rpm | 0.195459 |
| Tool_wear_min | 0.160872 |
| Air_temperature_K | 0.143171 |
| Process_temperature_K | 0.096196 |
| Type_L | 0.059364 |
| Type_M | 0.047292 |
| Type_H | 0.028973 |

Torque, rotational speed, and tool wear were the strongest features according to the trained model.

## Application

The Streamlit application provides two major prediction modes.

### 1. Single Machine Prediction

The user enters:

- Air Temperature
- Process Temperature
- Rotational Speed
- Torque
- Tool Wear
- Machine Type

The application returns:

- Machine status
- Normal probability
- Failure probability
- Machine information
- Health/risk information
- Maintenance recommendation

### 2. Batch CSV Prediction

The application accepts a CSV containing:

```text
Type
Air temperature [K]
Process temperature [K]
Rotational speed [rpm]
Torque [Nm]
Tool wear [min]
```

The application validates the CSV, prepares the features, applies the saved scaler, generates predictions, and displays the results.

The results include:

```text
Prediction
Normal Probability
Failure Probability
```

A prediction-results CSV can also be downloaded.

## Machine Health Score

The application interprets failure probability as an application-level health score:

```text
Health Score = (1 - Failure Probability) × 100
```

Health categories:

```text
80–100  → HEALTHY
50–79   → WARNING
0–49    → CRITICAL
```

The health score is a decision-support indicator based on model probability and is not a physical engineering measurement.

## Maintenance Recommendation

The system provides guidance based on the health condition:

```text
HEALTHY
Priority: Low
Action: Continue monitoring.

WARNING
Priority: Medium
Action: Schedule an inspection.

CRITICAL
Priority: High
Action: Perform preventive maintenance immediately.
```

These recommendations are intended as decision-support information.

## Anomaly Detection

The application also includes anomaly detection using Isolation Forest.

Anomaly detection is separate from failure classification. An unusual operating condition does not automatically mean that the machine will fail.

The anomaly section provides abnormality information and recommended action.

## Project Structure

```text
project/
│
├── app.py
├── SKILL.md
├── README.md
├── requirements.txt
├── LICENSE
│
├── data/
│   ├── ai4i2020.csv
│   └── processed/
│       ├── X_train.csv
│       ├── X_test.csv
│       ├── y_train.csv
│       └── y_test.csv
│
├── models/
│   ├── final_xgboost_model.pkl
│   ├── scaler.pkl
│   └── xgboost_grid_search_results.csv
│
├── notebooks/
│   └── model development notebooks
│
├── src/
│   └── supporting source code
│
├── assets/
│   └── screenshots and visual assets
│
├── docs/
│   └── TECHNICAL_DOCUMENTATION.md
│
└── tests/
    └── application/model tests
```

## Installation

Create and activate a Python virtual environment, then install the project dependencies.

Example:

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the Application

From the project root:

```bash
streamlit run app.py
```

The Streamlit interface will open in the browser.

## Model Files

The application uses the following trained artifacts:

```text
models/final_xgboost_model.pkl
models/scaler.pkl
```

The scaler is required because the deployed input must be transformed using the same preprocessing approach used during model training.

## Input Validation

The application checks:

- Required CSV columns
- Machine type values
- Numerical input ranges
- Feature order
- Prediction input structure

Valid machine types:

```text
H
L
M
```

Invalid inputs are handled through Streamlit error messages.

## Error Handling

The application handles common runtime problems such as:

- Invalid CSV structure
- Missing columns
- Invalid machine types
- Model loading errors
- Scaling errors
- Prediction errors
- Anomaly-analysis errors

## Deployment

The project is intended to be organized for repository deployment and Streamlit-based hosting.

The deployment workflow is:

```text
Project Repository
       ↓
GitHub
       ↓
Hugging Face Spaces
       ↓
Streamlit Application
```

Before deployment, verify that:

- `app.py` is present
- Model files are available
- `requirements.txt` is complete
- The application starts successfully
- Single prediction works
- CSV upload works
- Result download works

## Limitations

- The model is trained on the available AI4I 2020 dataset.
- Prediction quality depends on input-data quality.
- Anomaly detection does not prove machine failure.
- The health score is an application-level interpretation of model probability.
- Maintenance recommendations are decision-support outputs.
- The current application does not directly connect to live industrial IoT sensors.
- Different machine populations may require model retraining.

## Future Improvements

Potential extensions include:

- Real-time IoT sensor integration
- Live machine monitoring
- Historical health trends
- Fleet-level monitoring
- Automated maintenance scheduling
- Cloud-based monitoring
- Larger and more diverse training datasets
- Automated model retraining
- Advanced explainability
- Additional sensor parameters

## Documentation

Additional project documentation:

```text
SKILL.md
docs/TECHNICAL_DOCUMENTATION.md
```

`SKILL.md` describes the project's capabilities, workflow, inputs, outputs, technologies, operation, and limitations.

`TECHNICAL_DOCUMENTATION.md` provides the detailed technical architecture, data flow, ML pipeline, model selection, evaluation, UI architecture, deployment, configuration, error handling, testing, limitations, and scalability information.

## Technology Stack

- Python
- Pandas
- Scikit-learn
- XGBoost
- Joblib
- Streamlit
- Matplotlib
- Seaborn
- Isolation Forest
- Git/GitHub
- Hugging Face Spaces

## Final Status

The project currently includes:

- Data preprocessing
- Feature engineering
- Train/test split
- Model comparison
- XGBoost optimization
- Final model validation
- Model persistence
- Single-machine prediction
- Batch CSV prediction
- Probability analysis
- Machine health analysis
- Maintenance recommendation
- Feature importance
- Anomaly detection
- Streamlit UI
- Input validation
- Error handling
- Project documentation
- ## Application Screenshots

### Single Machine Prediction

![Single Machine Prediction](assets/screenshots/single_machine_prediction_result.png)

### Machine Health Analysis

![Machine Health Analysis](assets/screenshots/machine_health_analysis.png)

### Risk & Anomaly Detection

![Risk and Anomaly Detection](assets/screenshots/risk_and_anomaly_detection.png)

