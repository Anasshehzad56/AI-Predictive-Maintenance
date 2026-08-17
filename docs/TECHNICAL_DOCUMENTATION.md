# AI Predictive Maintenance & Machine Failure Intelligence System
## Complete Technical Documentation — Step 13

## 1. Project Overview

The AI Predictive Maintenance & Machine Failure Intelligence System is a machine-learning-based application for predicting industrial machine failure from operating parameters.

The system uses the AI4I 2020 Predictive Maintenance dataset and provides:

- Machine failure prediction
- Failure and normal probability
- Machine health score
- Maintenance priority and recommendation
- Feature-importance visualization
- Anomaly detection
- Single-machine prediction
- Batch CSV prediction
- Downloadable prediction results
- Input validation and error handling
- Streamlit-based user interface

The assignment requires a complete development lifecycle including dataset selection, preprocessing, EDA, feature engineering, model development, comparison, evaluation, optimization, model saving/loading, backend inference, UI, data upload, visualization, error handling, and input validation. 

---

# 2. System Architecture

The application follows a layered architecture:

```text
                    USER
                     |
                     v
            +-------------------+
            |   Streamlit UI    |
            +-------------------+
                     |
          +----------+----------+
          |                     |
          v                     v
 Single Machine            CSV Upload
 Prediction                Batch Prediction
          |                     |
          +----------+----------+
                     |
                     v
            Input Validation
                     |
                     v
            Feature Preparation
                     |
                     v
              Data Scaling
                     |
          +----------+----------+
          |                     |
          v                     v
   XGBoost Classifier      Isolation Forest
          |                     |
          v                     v
 Failure Prediction       Anomaly Detection
          |                     |
          +----------+----------+
                     |
                     v
             Result Analysis
                     |
          +----------+----------+
          |          |           |
          v          v           v
       Health      Risk      Maintenance
       Score    Probability  Recommendation
```

The main application is implemented in `app.py`.

The trained model is loaded from:

```text
models/final_xgboost_model.pkl
```

The preprocessing scaler is loaded from:

```text
models/scaler.pkl
```

---

# 3. Data Flow

The system processes data through the following flow:

```text
AI4I 2020 Dataset
        |
        v
Feature Selection
        |
        v
Type One-Hot Encoding
        |
        v
Train/Test Split
        |
        v
Standard Scaling
        |
        v
Model Training
        |
        v
XGBoost Optimization
        |
        v
Final Model Saving
        |
        v
Streamlit Application
        |
        v
User / CSV Input
        |
        v
Same Feature Preparation
        |
        v
Saved Scaler
        |
        v
Saved XGBoost Model
        |
        v
Prediction + Probability
        |
        v
Health / Risk / Maintenance Output
```

For batch prediction, the uploaded CSV is first checked for the required columns and valid machine types.

---

# 4. Dataset

The project uses the AI4I 2020 Predictive Maintenance dataset.

The selected input features are:

1. Type
2. Air temperature [K]
3. Process temperature [K]
4. Rotational speed [rpm]
5. Torque [Nm]
6. Tool wear [min]

Target:

```text
Machine failure
```

The selected dataset contains 10,000 records.

The original target distribution observed during preprocessing was:

```text
Normal   : 9661
Failure  : 339
```

This shows a strong class imbalance.

---

# 5. Data Preprocessing

The preprocessing pipeline consists of:

## 5.1 Feature Selection

Only the required machine operating parameters are selected.

## 5.2 Target Selection

The target is:

```text
Machine failure
```

where:

```text
0 = Normal
1 = Failure
```

## 5.3 One-Hot Encoding

The categorical `Type` feature is converted into:

```text
Type_H
Type_L
Type_M
```

The final model feature list is:

```text
Air_temperature_K
Process_temperature_K
Rotational_speed_rpm
Torque_Nm
Tool_wear_min
Type_H
Type_L
Type_M
```

## 5.4 Train/Test Split

The dataset is split using:

```text
Training data: 80%
Testing data : 20%
```

Observed shapes:

```text
X_train: 8000 × 8
X_test : 2000 × 8
y_train: 8000
y_test : 2000
```

Stratified splitting is used so the class distribution is maintained.

## 5.5 Standard Scaling

`StandardScaler` is fitted on the training data and then used to transform both training and testing data.

The fitted scaler is saved as:

```text
models/scaler.pkl
```

Using the same saved scaler during inference ensures consistency between training and application input.

---

# 6. Machine Learning Pipeline

The ML pipeline is:

```text
Raw Dataset
    ↓
Feature Selection
    ↓
Target Selection
    ↓
One-Hot Encoding
    ↓
Train/Test Split
    ↓
StandardScaler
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
```

The project uses binary classification because the target represents two classes:

- Normal
- Failure

---

# 7. Model Selection

Three classification models were evaluated:

1. Logistic Regression
2. Random Forest
3. XGBoost

Observed test results from model comparison:

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Logistic Regression | 0.8250 | 0.1421 | 0.8235 | 0.2424 |
| Random Forest | 0.9795 | 0.7213 | 0.6471 | 0.6822 |
| XGBoost | 0.9860 | 0.9167 | 0.6471 | 0.7586 |

XGBoost produced the strongest overall F1 score and accuracy in the initial model comparison.

Therefore, XGBoost was selected for optimization and final deployment.

---

# 8. XGBoost Optimization

GridSearchCV was used to optimize the XGBoost hyperparameters.

The selected configuration was:

```text
colsample_bytree = 0.8
learning_rate    = 0.05
max_depth        = 5
n_estimators     = 100
scale_pos_weight = 2
subsample        = 0.8
```

The grid search used 3-fold cross-validation.

Best cross-validation F1 score:

```text
0.7116
```

The optimized model was then evaluated on the held-out test set.

---

# 9. Final Model Evaluation

Final optimized XGBoost performance:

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

Interpretation:

- 1922 normal machines were correctly classified as normal.
- 10 normal machines were incorrectly predicted as failures.
- 20 failure cases were incorrectly predicted as normal.
- 48 failure cases were correctly detected.

The final model predicted:

```text
Total test samples : 2000
Predicted normal   : 1942
Predicted failures : 58
```

The optimized model is saved as:

```text
models/final_xgboost_model.pkl
```

---

# 10. Feature Importance

The optimized XGBoost model produced the following feature importance ranking:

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

The Streamlit application displays feature importance visually.

---

# 11. Inference Pipeline

The deployed inference pipeline loads:

```text
models/final_xgboost_model.pkl
models/scaler.pkl
```

For a single machine:

```text
User Input
    ↓
Machine Type Encoding
    ↓
Feature DataFrame
    ↓
Feature Ordering
    ↓
Scaler Transformation
    ↓
XGBoost Prediction
    ↓
Predict Probability
    ↓
Result Display
```

The same principle is applied to CSV batch prediction.

This ensures the application uses the same feature representation and scaling procedure used during model development.

---

# 12. UI Architecture

The application is implemented using Streamlit.

The UI contains:

## Sidebar

Provides:

- Project name
- System description
- Machine parameter list
- Technology information

## Main Interface

Provides:

- Single Machine Prediction
- Machine parameter inputs
- Prediction button
- Failure/normal result
- Probability metrics
- Machine information
- Batch CSV upload
- Batch prediction summary
- Prediction results table
- Downloadable results
- AI insights
- Feature importance
- Machine health analysis
- Current parameter visualization
- Risk interpretation
- Anomaly detection

The interface is designed so that a non-technical user can operate the system without directly interacting with Python code.

---

# 13. Single Machine Prediction

The user enters:

```text
Air Temperature [K]
Process Temperature [K]
Rotational Speed [rpm]
Torque [Nm]
Tool Wear [min]
Machine Type
```

Machine type accepts:

```text
H
L
M
```

After clicking the prediction button, the system displays:

```text
Machine Status
Normal Probability
Failure Probability
Machine Information
```

The prediction is generated by the optimized XGBoost model.

---

# 14. Machine Health Score

The application converts predicted failure probability into an application-level health score.

The calculation is:

```text
Health Score = (1 - Failure Probability) × 100
```

Health categories are:

```text
80–100  → HEALTHY
50–79   → WARNING
0–49    → CRITICAL
```

The dashboard displays:

- Machine Health Score
- Failure Risk
- Maintenance Priority
- Health Status
- Recommended Action

The health score is an application-level interpretation of model probability and is not a physical engineering measurement.

---

# 15. Maintenance Recommendation

The application uses the health condition to provide maintenance guidance.

### Healthy

```text
Priority: Low
Action: Continue monitoring.
```

### Warning

```text
Priority: Medium
Action: Schedule an inspection.
```

### Critical

```text
Priority: High
Action: Perform preventive maintenance immediately.
```

These outputs are intended as decision-support information.

---

# 16. Anomaly Detection

The application includes an anomaly-detection component using Isolation Forest.

The purpose is to identify unusual combinations of machine operating parameters.

An anomaly is not automatically treated as a machine failure.

The anomaly section provides:

- Anomaly status
- Abnormality score
- Detector information
- Anomaly indicators
- Recommended action

This complements the XGBoost failure classifier by detecting unusual operating behavior separately from failure classification.

---

# 17. Batch CSV Prediction

The application supports batch prediction through CSV upload.

Required columns:

```text
Type
Air temperature [K]
Process temperature [K]
Rotational speed [rpm]
Torque [Nm]
Tool wear [min]
```

The workflow is:

```text
CSV Upload
    ↓
CSV Validation
    ↓
Required Column Check
    ↓
Machine Type Validation
    ↓
One-Hot Encoding
    ↓
Feature Renaming
    ↓
Feature Ordering
    ↓
Scaling
    ↓
XGBoost Prediction
    ↓
Probability Calculation
    ↓
Results Table
    ↓
CSV Download
```

The results include:

```text
Prediction
Normal Probability
Failure Probability
```

The application also displays:

```text
Total Machines
Normal
Failures
```

---

# 18. Input Validation

The application validates:

- Required CSV columns
- Machine Type values
- Numerical input ranges
- Feature names
- Feature order
- Prediction input structure

For CSV input, accepted machine types are:

```text
H
L
M
```

If required columns are missing, the application displays an error instead of attempting prediction.

---

# 19. Error Handling

The application uses exception handling around major processing operations.

Possible errors include:

- Invalid CSV structure
- Missing columns
- Invalid machine type
- Model loading problems
- Scaling problems
- Prediction problems
- Anomaly-analysis problems

Errors are displayed through the Streamlit interface so the user receives understandable feedback.

---

# 20. Configuration

Important project paths are:

```text
models/final_xgboost_model.pkl
models/scaler.pkl
data/processed/X_train.csv
data/processed/X_test.csv
data/processed/y_train.csv
data/processed/y_test.csv
```

The main application file is:

```text
app.py
```

The Streamlit application is started with:

```bash
streamlit run app.py
```

---

# 21. Project Structure

A professional project structure is:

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
│   └── technical documentation
│
└── tests/
    └── application/model tests
```

The assignment specifies an organized professional repository containing application, data, models, notebooks, source, assets, documentation, tests, README, SKILL, requirements, and license components. fileciteturn40file0L31-L47

---

# 22. Deployment

The project requirements specify deployment on:

- GitHub
- Hugging Face Spaces

The GitHub repository should contain the complete source code and supporting project files.

The Hugging Face deployment should be tested to confirm:

- Application starts correctly
- Interface loads
- Predictions work
- Model files load
- Dependencies are available
- Inputs are validated
- No major runtime errors exist

These deployment requirements are explicitly defined in the project specification. fileciteturn40file0L104-L118

---

# 23. Testing Checklist

Before final submission, test:

### Application

- [ ] Streamlit application starts
- [ ] Sidebar loads
- [ ] Single prediction works
- [ ] Normal prediction works
- [ ] Failure prediction works
- [ ] Probability values display
- [ ] Health score displays
- [ ] Maintenance recommendation displays
- [ ] Anomaly detection displays
- [ ] Feature importance displays

### CSV

- [ ] Valid CSV uploads
- [ ] Invalid CSV shows error
- [ ] Missing columns show error
- [ ] Invalid machine type shows error
- [ ] Batch predictions work
- [ ] Result CSV downloads correctly

### Model

- [ ] Model file loads
- [ ] Scaler loads
- [ ] Feature order is correct
- [ ] Predictions are generated without runtime errors

---

# 24. Limitations

The system has several limitations:

1. It is based on the available AI4I 2020 machine parameters.
2. It does not directly measure physical machine conditions.
3. Prediction quality depends on input data quality.
4. An anomaly indicates unusual behavior but does not prove machine failure.
5. The health score is an application-level interpretation of model probability.
6. Maintenance recommendations are decision-support outputs and should be reviewed by qualified maintenance personnel.
7. The current application does not directly connect to live industrial IoT sensors.
8. The current model is trained on the available dataset and may require retraining for substantially different machine populations.

---

# 25. Future Scalability

Possible future extensions include:

- Live industrial sensor integration
- IoT streaming
- Real-time machine monitoring
- Historical machine-health trends
- Larger machine fleets
- Additional sensor parameters
- Advanced anomaly detection
- Automated maintenance scheduling
- Cloud deployment
- Centralized fleet monitoring
- More advanced explainability
- Model retraining pipelines

---

# 26. Final System Workflow

The complete system can be summarized as:

```text
Industrial Machine Data
          ↓
Data Preparation
          ↓
Feature Engineering
          ↓
Scaling
          ↓
Optimized XGBoost
          ↓
Failure Prediction
          ↓
Failure Probability
          ↓
Machine Health Score
          ↓
Risk Interpretation
          ↓
Maintenance Recommendation
          ↓
Isolation Forest
          ↓
Anomaly Detection
          ↓
Streamlit Visualization
          ↓
User / Maintenance Decision
```

---

# 27. Final Project Status

The implemented project currently includes:

- Dataset preprocessing
- Feature engineering
- Train/test split
- Standard scaling
- Logistic Regression comparison
- Random Forest comparison
- XGBoost comparison
- XGBoost hyperparameter optimization
- Final model saving/loading
- Single-machine prediction
- Batch CSV prediction
- Prediction probabilities
- Machine health score
- Maintenance priority
- Feature importance
- AI insights and visualization
- Anomaly detection
- Input validation
- Error handling
- Streamlit application
- SKILL.md documentation

The remaining submission work includes preparing the professional repository, README, complete documentation, deployment, testing evidence, screenshots, and final submission package as required by the project specification. fileciteturn40file0L119-L138

---

## Documentation Status

**Step 13 — Complete Technical Documentation: COMPLETED**
