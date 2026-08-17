import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ==================================================
# STEP 2.1 - LOAD PREPROCESSED DATA
# ==================================================

X_train = pd.read_csv("data/processed/X_train.csv")
X_test = pd.read_csv("data/processed/X_test.csv")

y_train = pd.read_csv(
    "data/processed/y_train.csv"
).squeeze()

y_test = pd.read_csv(
    "data/processed/y_test.csv"
).squeeze()

print("=" * 60)
print("PREPROCESSED DATA LOADED")
print("=" * 60)

print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)


# ==================================================
# STEP 2.2 - SET FEATURE NAMES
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

print("\nFeature names:")
print(X_train.columns.tolist())


# ==================================================
# STEP 2.3 - TRAIN LOGISTIC REGRESSION
# ==================================================

print("\n" + "=" * 60)
print("TRAINING LOGISTIC REGRESSION")
print("=" * 60)

logistic_model = LogisticRegression(
    class_weight="balanced",
    max_iter=1000,
    random_state=42
)

logistic_model.fit(X_train, y_train)

logistic_pred = logistic_model.predict(X_test)


# ==================================================
# STEP 2.4 - TRAIN RANDOM FOREST
# ==================================================

print("\n" + "=" * 60)
print("TRAINING RANDOM FOREST")
print("=" * 60)

random_forest_model = RandomForestClassifier(
    n_estimators=200,
    class_weight="balanced",
    random_state=42,
    n_jobs=-1
)

random_forest_model.fit(X_train, y_train)

random_forest_pred = random_forest_model.predict(X_test)


# ==================================================
# STEP 2.5 - TRAIN XGBOOST
# ==================================================

print("\n" + "=" * 60)
print("TRAINING XGBOOST")
print("=" * 60)

xgb_model = XGBClassifier(
    n_estimators=200,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42
)

xgb_model.fit(X_train, y_train)

xgb_pred = xgb_model.predict(X_test)


# ==================================================
# STEP 2.6 - MODEL EVALUATION FUNCTION
# ==================================================

def evaluate_model(model_name, y_true, y_pred):

    accuracy = accuracy_score(
        y_true,
        y_pred
    )

    precision = precision_score(
        y_true,
        y_pred,
        zero_division=0
    )

    recall = recall_score(
        y_true,
        y_pred,
        zero_division=0
    )

    f1 = f1_score(
        y_true,
        y_pred,
        zero_division=0
    )

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }


# ==================================================
# STEP 2.7 - EVALUATE ALL MODELS
# ==================================================

results = []

results.append(
    evaluate_model(
        "Logistic Regression",
        y_test,
        logistic_pred
    )
)

results.append(
    evaluate_model(
        "Random Forest",
        y_test,
        random_forest_pred
    )
)

results.append(
    evaluate_model(
        "XGBoost",
        y_test,
        xgb_pred
    )
)


# ==================================================
# STEP 2.8 - MODEL COMPARISON
# ==================================================

comparison = pd.DataFrame(results)

print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(
    comparison.to_string(
        index=False
    )
)


# ==================================================
# STEP 2.9 - FIND BEST MODEL
# ==================================================

best_model_row = comparison.loc[
    comparison["F1 Score"].idxmax()
]

print("\n" + "=" * 70)
print("BEST MODEL")
print("=" * 70)

print(
    "Best Model:",
    best_model_row["Model"]
)

print(
    f"Accuracy : {best_model_row['Accuracy']:.4f}"
)

print(
    f"Precision: {best_model_row['Precision']:.4f}"
)

print(
    f"Recall   : {best_model_row['Recall']:.4f}"
)

print(
    f"F1 Score : {best_model_row['F1 Score']:.4f}"
)


# ==================================================
# STEP 2 COMPLETE
# ==================================================

print("\n" + "=" * 70)
print("STEP 2 - MODEL TRAINING AND COMPARISON COMPLETED")
print("=" * 70)