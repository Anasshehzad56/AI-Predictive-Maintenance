import pandas as pd
import joblib
import os

from xgboost import XGBClassifier

from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns


# ==================================================
# STEP 3.1 - LOAD PREPROCESSED DATA
# ==================================================

X_train = pd.read_csv(
    "data/processed/X_train.csv"
)

X_test = pd.read_csv(
    "data/processed/X_test.csv"
)

y_train = pd.read_csv(
    "data/processed/y_train.csv"
).squeeze()

y_test = pd.read_csv(
    "data/processed/y_test.csv"
).squeeze()


print("=" * 70)
print("PREPROCESSED DATA LOADED")
print("=" * 70)

print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)


# ==================================================
# STEP 3.2 - SET FEATURE NAMES
# ==================================================

feature_names = [
    "Air_temperature_K",
    "Process_temperature_K",
    "Rotational_speed_rpm",
    "Torque_Nm",
    "Tool_wear_min",
    "Type_H",
    "Type_L",
    "Type_M"
]

X_train.columns = feature_names
X_test.columns = feature_names


# ==================================================
# STEP 3.3 - CREATE BASE XGBOOST MODEL
# ==================================================

xgb_model = XGBClassifier(
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42
)


# ==================================================
# STEP 3.4 - DEFINE HYPERPARAMETER GRID
# ==================================================

print("\n" + "=" * 70)
print("XGBOOST HYPERPARAMETER OPTIMIZATION")
print("=" * 70)

param_grid = {

    "n_estimators": [
        100,
        200
    ],

    "max_depth": [
        3,
        5
    ],

    "learning_rate": [
        0.05,
        0.1
    ],

    "subsample": [
        0.8
    ],

    "colsample_bytree": [
        0.8
    ],

    "scale_pos_weight": [
        1,
        2,
        3
    ]
}


# ==================================================
# STEP 3.5 - GRID SEARCH
# ==================================================

grid_search = GridSearchCV(

    estimator=xgb_model,

    param_grid=param_grid,

    scoring="f1",

    cv=3,

    n_jobs=-1,

    verbose=1
)


print("\nStarting Grid Search...")
print("Please wait...")


grid_search.fit(
    X_train,
    y_train
)


# ==================================================
# STEP 3.6 - BEST PARAMETERS
# ==================================================

print("\n" + "=" * 70)
print("BEST XGBOOST PARAMETERS")
print("=" * 70)

print(
    grid_search.best_params_
)


# ==================================================
# STEP 3.7 - BEST CROSS VALIDATION SCORE
# ==================================================

print("\n" + "=" * 70)
print("BEST CROSS-VALIDATION F1 SCORE")
print("=" * 70)

print(
    f"{grid_search.best_score_:.4f}"
)


# ==================================================
# STEP 3.8 - GET OPTIMIZED MODEL
# ==================================================

best_xgb_model = grid_search.best_estimator_


# ==================================================
# STEP 3.9 - MAKE TEST PREDICTIONS
# ==================================================

y_pred_optimized = best_xgb_model.predict(
    X_test
)


# ==================================================
# STEP 3.10 - EVALUATE OPTIMIZED MODEL
# ==================================================

accuracy = accuracy_score(
    y_test,
    y_pred_optimized
)

precision = precision_score(
    y_test,
    y_pred_optimized,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred_optimized,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred_optimized,
    zero_division=0
)


print("\n" + "=" * 70)
print("OPTIMIZED XGBOOST EVALUATION")
print("=" * 70)

print(
    f"Accuracy : {accuracy:.4f}"
)

print(
    f"Precision: {precision:.4f}"
)

print(
    f"Recall   : {recall:.4f}"
)

print(
    f"F1 Score : {f1:.4f}"
)


# ==================================================
# STEP 3.11 - CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    y_test,
    y_pred_optimized
)


print("\n" + "=" * 70)
print("OPTIMIZED XGBOOST CONFUSION MATRIX")
print("=" * 70)

print(cm)


plt.figure(
    figsize=(6, 5)
)

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="viridis",
    xticklabels=[
        "Normal",
        "Failure"
    ],
    yticklabels=[
        "Normal",
        "Failure"
    ]
)

plt.title(
    "Optimized XGBoost - Confusion Matrix"
)

plt.xlabel(
    "Predicted Label"
)

plt.ylabel(
    "True Label"
)

plt.tight_layout()

plt.show()


# ==================================================
# STEP 3.12 - FEATURE IMPORTANCE
# ==================================================

importance = (
    best_xgb_model
    .feature_importances_
)


feature_importance = pd.DataFrame({

    "Feature": feature_names,

    "Importance": importance

})


feature_importance = (
    feature_importance
    .sort_values(
        by="Importance",
        ascending=False
    )
)


print("\n" + "=" * 70)
print("OPTIMIZED XGBOOST FEATURE IMPORTANCE")
print("=" * 70)

print(
    feature_importance
)


# ==================================================
# STEP 3.13 - FEATURE IMPORTANCE CHART
# ==================================================

plt.figure(
    figsize=(10, 6)
)

plt.barh(
    feature_importance["Feature"],
    feature_importance["Importance"]
)

plt.xlabel(
    "Importance"
)

plt.ylabel(
    "Feature"
)

plt.title(
    "Optimized XGBoost Feature Importance"
)

plt.gca().invert_yaxis()

plt.tight_layout()

plt.show()


# ==================================================
# STEP 3.14 - SAVE OPTIMIZED MODEL
# ==================================================

os.makedirs(
    "models",
    exist_ok=True
)


joblib.dump(
    best_xgb_model,
    "models/final_xgboost_model.pkl"
)


print("\n" + "=" * 70)
print("FINAL OPTIMIZED MODEL SAVED")
print("=" * 70)

print(
    "Model: Optimized XGBoost"
)

print(
    "Path: models/final_xgboost_model.pkl"
)


# ==================================================
# STEP 3.15 - SAVE GRID SEARCH RESULTS
# ==================================================

results_df = pd.DataFrame(
    grid_search.cv_results_
)


results_df = results_df.sort_values(
    by="mean_test_score",
    ascending=False
)


results_df.to_csv(
    "models/xgboost_grid_search_results.csv",
    index=False
)


print(
    "\nGrid search results saved:"
)

print(
    "models/xgboost_grid_search_results.csv"
)


# ==================================================
# STEP 3 COMPLETE
# ==================================================

print("\n" + "=" * 70)
print("STEP 3 - XGBOOST OPTIMIZATION COMPLETED")
print("=" * 70)