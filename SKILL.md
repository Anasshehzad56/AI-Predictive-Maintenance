# SKILL.md
# AI-Powered Predictive Maintenance & Machine Failure Intelligence System

## 1. Project Purpose

This project is an AI-powered Predictive Maintenance and Machine Failure Intelligence System.

Its purpose is to analyze industrial machine operating parameters and predict whether a machine is likely to fail. The application also provides machine health information, anomaly detection, risk interpretation, and maintenance recommendations.

The system is designed to transform machine sensor data into understandable maintenance intelligence for non-technical users.

## 2. AI/ML Capabilities

The application provides the following capabilities:

- Machine failure prediction using an XGBoost classification model.
- Failure probability estimation.
- Machine health score generation.
- Machine health status classification.
- Maintenance priority classification.
- Risk interpretation.
- Feature importance visualization.
- Anomaly detection using Isolation Forest.
- Single-machine prediction.
- Batch prediction from CSV files.
- Prediction-result CSV download.
- Input validation and error handling.

## 3. Input Requirements

For single-machine prediction, the application accepts:

- Air Temperature [K]
- Process Temperature [K]
- Rotational Speed [rpm]
- Torque [Nm]
- Tool Wear [min]
- Machine Type: H, L, or M

For batch CSV prediction, the required columns are:

- Type
- Air temperature [K]
- Process temperature [K]
- Rotational speed [rpm]
- Torque [Nm]
- Tool wear [min]

Machine Type values must be H, L, or M.

## 4. Prediction Workflow

The prediction workflow is:

Input Data
→ Data Validation
→ Feature Preparation
→ Scaling
→ XGBoost Model
→ Failure Prediction
→ Failure Probability
→ Health Score
→ Risk Interpretation
→ Maintenance Recommendation

For batch prediction, the same preprocessing and inference pipeline is applied to every uploaded machine record.

## 5. Data Processing Workflow

The application prepares incoming data before model inference.

The machine Type field is converted into one-hot encoded features:

- Type_H
- Type_L
- Type_M

The numeric features are renamed into the internal model feature names and arranged in the required feature order.

The saved scaler is then applied before the data is passed to the saved XGBoost model.

The application also checks that required CSV columns exist and that machine types are valid.

## 6. Model Behavior

The final inference model is loaded from:

`models/final_xgboost_model.pkl`

The preprocessing scaler is loaded from:

`models/scaler.pkl`

The model performs binary classification:

- 0 = machine normal
- 1 = machine failure predicted

The application also uses `predict_proba()` to calculate:

- Normal Probability
- Failure Probability

## 7. Feature Engineering

The model uses the following internal features:

- Air_temperature_K
- Process_temperature_K
- Rotational_speed_rpm
- Torque_Nm
- Tool_wear_min
- Type_H
- Type_L
- Type_M

Machine Type is represented using one-hot encoding.

The application maintains a fixed feature order so that inference remains consistent with the trained model and scaler.

## 8. Anomaly Detection

The application includes an anomaly-detection component based on Isolation Forest.

The purpose of anomaly detection is to identify unusual combinations of machine operating parameters even when an immediate machine failure has not been predicted.

The anomaly component reports:

- Anomaly Status
- Abnormality Score
- Detector used
- Recommended action
- Anomaly indicators

An anomaly does not automatically mean that the machine has failed. It indicates that the current operating condition is unusual compared with the normal operating behavior used by the detector.

## 9. Health-Score Generation

The application calculates a Machine Health Score from the predicted failure probability.

The health score is represented on a 0–100 scale.

The current logic is:

- Health Score >= 80 → HEALTHY
- Health Score >= 50 and < 80 → WARNING
- Health Score < 50 → CRITICAL

The dashboard displays:

- Machine Health Score
- Failure Risk
- Maintenance Priority
- Current Health Status
- Recommended Action

## 10. Maintenance Recommendation Logic

The application maps health condition to a maintenance recommendation.

### Healthy

Maintenance Priority:
- Low

Recommended action:
- Continue monitoring.

### Warning

Maintenance Priority:
- Medium

Recommended action:
- Schedule an inspection.

### Critical

Maintenance Priority:
- High

Recommended action:
- Perform preventive maintenance immediately.

Risk interpretation is also displayed using the predicted failure probability.

## 11. Technologies Used

Main technologies used in the project:

- Python
- Pandas
- Scikit-learn
- XGBoost
- Joblib
- Streamlit
- Matplotlib / visualization utilities where applicable
- AI4I 2020 Predictive Maintenance dataset

## 12. How to Operate the Application

Run the application with:

`streamlit run app.py`

### Single Machine Prediction

1. Open the Streamlit application.
2. Enter the machine operating parameters.
3. Select the machine type.
4. Click `Predict Machine Failure`.
5. Review the predicted machine status.
6. Review normal and failure probabilities.
7. Review machine health and maintenance information.
8. Review anomaly detection results.

### Batch Prediction

1. Open `Batch Prediction Using CSV`.
2. Upload a CSV containing the required machine columns.
3. The application validates the CSV.
4. The uploaded data is displayed.
5. Predictions are generated for all valid records.
6. The application displays total machines, normal predictions, and predicted failures.
7. Prediction results can be downloaded as a CSV file.

## 13. Expected Outputs

The application can produce:

- Machine Normal / Failure prediction
- Normal Probability
- Failure Probability
- Machine Health Score
- Machine Health Status
- Maintenance Priority
- Recommended Action
- Feature Importance
- Risk Interpretation
- Anomaly Status
- Abnormality Score
- Anomaly Indicators
- Batch prediction results
- Downloadable prediction CSV

## 14. Important Limitations

- The application is based on the available AI4I 2020 machine parameters and does not automatically measure physical machine conditions.
- The model prediction is dependent on the quality and operating range of the input data.
- An anomaly is an indication of unusual behavior and is not, by itself, proof of machine failure.
- The health score is an application-level interpretation of model failure probability; it is not a physical engineering measurement.
- Maintenance recommendations are decision-support outputs and should be reviewed by qualified maintenance personnel.
- The current application does not directly connect to industrial IoT sensors or live factory equipment.

## 15. Project Components

The project includes:

- Machine learning preprocessing
- Model training and evaluation
- XGBoost model
- Saved model and scaler
- Streamlit application
- Single-machine prediction
- Batch CSV prediction
- AI insights and visualization
- Machine health scoring
- Anomaly detection
- Maintenance recommendation logic
- Error handling
- Input validation

## 16. Configuration and Model Files

Expected model files:

`models/final_xgboost_model.pkl`

`models/scaler.pkl`

The application expects these files to be available when `app.py` is executed.

## 17. Error Handling

The application includes validation and exception handling for:

- Missing CSV columns
- Invalid machine types
- CSV processing errors
- Prediction errors
- Health-analysis errors
- Anomaly-detection errors

Errors are displayed in the Streamlit interface so that the user can understand what went wrong.

## 18. Future Scalability

Possible future extensions include:

- Live industrial sensor integration
- IoT data streaming
- Larger machine fleets
- Historical machine-health trends
- More advanced anomaly detection
- Additional sensor parameters
- More advanced explainability
- Automated maintenance scheduling
- Cloud deployment
- Centralized monitoring for multiple machines

---

## Status

Step 12 — SKILL.md Requirements: Completed.

This document describes the project's purpose, AI/ML capabilities, input requirements, prediction workflow, data processing, model behavior, feature engineering, anomaly detection, health scoring, maintenance recommendations, technologies, operation, expected outputs, and limitations.
