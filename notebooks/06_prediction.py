import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ==================================================
# STEP 4.1 - LOAD FINAL OPTIMIZED MODEL
# ==================================================

MODEL_PATH = "models/final_xgboost_model.pkl"

model = joblib.load(MODEL_PATH)

print("=" * 70)
print("FINAL OPTIMIZED XGBOOST MODEL LOADED")
print("=" * 70)


# ==================================================
# LOAD TEST DATA
# ==================================================

X_test = pd.read_csv(
    "data/processed/X_test.csv"
)

y_test = pd.read_csv(
    "data/processed/y_test.csv"
).squeeze()


print("\nTest data loaded successfully!")

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)


# ==================================================
# SET FEATURE NAMES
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

X_test.columns = feature_names


print("\nFeature names:")
print(X_test.columns.tolist())


# ==================================================
# MAKE PREDICTIONS
# ==================================================

y_pred = model.predict(X_test)


# ==================================================
# EVALUATION
# ==================================================

accuracy = accuracy_score(
    y_test,
    y_pred
)

precision = precision_score(
    y_test,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_test,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_test,
    y_pred,
    zero_division=0
)


# ==================================================
# DISPLAY FINAL MODEL PERFORMANCE
# ==================================================

print("\n" + "=" * 70)
print("FINAL MODEL PERFORMANCE")
print("=" * 70)

print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")


# ==================================================
# CONFUSION MATRIX
# ==================================================

cm = confusion_matrix(
    y_test,
    y_pred
)

print("\n" + "=" * 70)
print("FINAL MODEL CONFUSION MATRIX")
print("=" * 70)

print(cm)


# ==================================================
# PREDICTION SUMMARY
# ==================================================

print("\n" + "=" * 70)
print("PREDICTION SUMMARY")
print("=" * 70)

print(
    "Total Test Samples:",
    len(y_pred)
)

print(
    "Predicted Normal:",
    int((y_pred == 0).sum())
)

print(
    "Predicted Failures:",
    int((y_pred == 1).sum())
)


# ==================================================
# STEP 4 COMPLETE
# ==================================================

print("\n" + "=" * 70)
print("STEP 4 - FINAL MODEL VALIDATION COMPLETED")
print("=" * 70)



# ==================================================
# STEP 5 - SINGLE MACHINE FAILURE PREDICTION
# ==================================================

print("\n" + "=" * 70)
print("SINGLE MACHINE FAILURE PREDICTION")
print("=" * 70)


# ==================================================
# GET MACHINE INPUT
# ==================================================

air_temperature = float(
    input("Enter Air Temperature [K]: ")
)

process_temperature = float(
    input("Enter Process Temperature [K]: ")
)

rotational_speed = float(
    input("Enter Rotational Speed [rpm]: ")
)

torque = float(
    input("Enter Torque [Nm]: ")
)

tool_wear = float(
    input("Enter Tool Wear [min]: ")
)

machine_type = input(
    "Enter Machine Type (H/L/M): "
).upper()


# ==================================================
# ENCODE MACHINE TYPE
# ==================================================

if machine_type == "H":

    type_h = 1
    type_l = 0
    type_m = 0

elif machine_type == "L":

    type_h = 0
    type_l = 1
    type_m = 0

elif machine_type == "M":

    type_h = 0
    type_l = 0
    type_m = 1

else:

    print("\nInvalid Machine Type!")
    print("Please enter H, L, or M.")

    exit()


# ==================================================
# CREATE MACHINE DATA
# ==================================================

machine_data = pd.DataFrame([{

    "Air_temperature_K":
        air_temperature,

    "Process_temperature_K":
        process_temperature,

    "Rotational_speed_rpm":
        rotational_speed,

    "Torque_Nm":
        torque,

    "Tool_wear_min":
        tool_wear,

    "Type_H":
        type_h,

    "Type_L":
        type_l,

    "Type_M":
        type_m

}])


print("\nMachine Data:")
print(machine_data)


# ==================================================
# PREDICTION
# ==================================================

prediction = model.predict(
    machine_data
)[0]


probabilities = model.predict_proba(
    machine_data
)[0]


normal_probability = probabilities[0]

failure_probability = probabilities[1]


# ==================================================
# DISPLAY RESULT
# ==================================================

print("\n" + "=" * 70)
print("PREDICTION RESULT")
print("=" * 70)


if prediction == 1:

    print(
        "⚠️ MACHINE FAILURE PREDICTED"
    )

else:

    print(
        "✅ MACHINE NORMAL"
    )


print(
    f"Normal Probability   : "
    f"{normal_probability:.2%}"
)

print(
    f"Failure Probability  : "
    f"{failure_probability:.2%}"
)


# ==================================================
# STEP 5 COMPLETE
# ==================================================

print("\n" + "=" * 70)
print("STEP 5 - SINGLE MACHINE PREDICTION COMPLETED")
print("=" * 70)


# ==================================================
# STEP 6 - PREDICTION PROBABILITY ANALYSIS
# ==================================================

print("\n" + "=" * 70)
print("PREDICTION PROBABILITY ANALYSIS")
print("=" * 70)

print(
    f"Normal Probability   : {normal_probability:.2%}"
)

print(
    f"Failure Probability  : {failure_probability:.2%}"
)


# ==================================================
# STEP 6.1 - FINAL MACHINE SUMMARY
# ==================================================

print("\n" + "=" * 70)
print("FINAL MACHINE PREDICTION SUMMARY")
print("=" * 70)

print(
    f"Machine Type           : {machine_type}"
)

print(
    f"Air Temperature        : "
    f"{air_temperature:.1f} K"
)

print(
    f"Process Temperature    : "
    f"{process_temperature:.1f} K"
)

print(
    f"Rotational Speed       : "
    f"{rotational_speed:.1f} rpm"
)

print(
    f"Torque                 : "
    f"{torque:.1f} Nm"
)

print(
    f"Tool Wear              : "
    f"{tool_wear:.1f} min"
)


print("\nPrediction:")


if prediction == 1:

    print(
        "STATUS                 : MACHINE FAILURE"
    )

else:

    print(
        "STATUS                 : MACHINE NORMAL"
    )


print(
    f"Normal Probability     : "
    f"{normal_probability:.2%}"
)

print(
    f"Failure Probability    : "
    f"{failure_probability:.2%}"
)


# ==================================================
# STEP 6 COMPLETE
# ==================================================

print("\n" + "=" * 70)
print("STEP 6 - FINAL PREDICTION ANALYSIS COMPLETED")
print("=" * 70)