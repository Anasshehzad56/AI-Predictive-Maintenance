import streamlit as st
import pandas as pd
import joblib
from sklearn.ensemble import IsolationForest


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Predictive Maintenance",
    page_icon="⚙️",
    layout="centered"
)


# ============================================================
# LOAD MODEL AND SCALER
# ============================================================

MODEL_PATH = "models/final_xgboost_model.pkl"
SCALER_PATH = "models/scaler.pkl"

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)


# ============================================================
# MODEL FEATURE NAMES
# ============================================================

FEATURE_NAMES = [
    "Air_temperature_K",
    "Process_temperature_K",
    "Rotational_speed_rpm",
    "Torque_Nm",
    "Tool_wear_min",
    "Type_H",
    "Type_L",
    "Type_M"
]


# ============================================================
# ORIGINAL CSV FEATURE NAMES
# ============================================================

CSV_FEATURE_NAMES = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Type_H",
    "Type_L",
    "Type_M"
]


# ============================================================
# FUNCTION: PREPARE DATA FOR MODEL
# ============================================================

def prepare_data_for_model(data):

    # Create copy
    data = data.copy()

    # --------------------------------------------------------
    # Rename CSV/raw feature names to model feature names
    # --------------------------------------------------------

    data = data.rename(
        columns={
            "Air temperature [K]": "Air_temperature_K",
            "Process temperature [K]": "Process_temperature_K",
            "Rotational speed [rpm]": "Rotational_speed_rpm",
            "Torque [Nm]": "Torque_Nm",
            "Tool wear [min]": "Tool_wear_min"
        }
    )

    # --------------------------------------------------------
    # Make sure all Type columns exist
    # --------------------------------------------------------

    for column in ["Type_H", "Type_L", "Type_M"]:

        if column not in data.columns:
            data[column] = 0

    # --------------------------------------------------------
    # Make sure correct column order
    # --------------------------------------------------------

    data = data[FEATURE_NAMES]

    # --------------------------------------------------------
    # IMPORTANT:
    # The scaler was trained using original CSV feature names.
    # So create dataframe with names expected by scaler.
    # --------------------------------------------------------

    scaler_data = data.rename(
        columns={
            "Air_temperature_K": "Air temperature [K]",
            "Process_temperature_K": "Process temperature [K]",
            "Rotational_speed_rpm": "Rotational speed [rpm]",
            "Torque_Nm": "Torque [Nm]",
            "Tool_wear_min": "Tool wear [min]"
        }
    )

    # --------------------------------------------------------
    # Make sure scaler gets exact feature order
    # --------------------------------------------------------

    if hasattr(scaler, "feature_names_in_"):

        scaler_features = list(
            scaler.feature_names_in_
        )

        scaler_data = scaler_data[scaler_features]

    else:

        scaler_data = scaler_data[CSV_FEATURE_NAMES]

    # --------------------------------------------------------
    # SCALE DATA
    # --------------------------------------------------------

    scaled_array = scaler.transform(
        scaler_data
    )

    # --------------------------------------------------------
    # Convert scaled data back to DataFrame
    # --------------------------------------------------------

    scaled_data = pd.DataFrame(
        scaled_array,
        columns=FEATURE_NAMES,
        index=data.index
    )

    return scaled_data


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.header("⚙️ AI Predictive Maintenance")

    st.write(
        "This system uses an optimized XGBoost "
        "machine learning model to predict "
        "whether a machine is likely to fail."
    )

    st.divider()

    st.subheader("📌 Machine Parameters")

    st.write("• Air Temperature")
    st.write("• Process Temperature")
    st.write("• Rotational Speed")
    st.write("• Torque")
    st.write("• Tool Wear")
    st.write("• Machine Type")

    st.divider()

    st.caption(
        "Powered by Optimized XGBoost + Streamlit"
    )


# ============================================================
# MAIN TITLE
# ============================================================

st.title(
    "⚙️ AI Predictive Maintenance System"
)

st.write(
    "AI-powered machine failure prediction "
    "using an optimized XGBoost model."
)

st.divider()


# ============================================================
# STEP 7 - SINGLE MACHINE PREDICTION
# ============================================================

st.header("🔧 Single Machine Prediction")

st.write(
    "Enter the operating conditions of a "
    "single machine below."
)


# ============================================================
# INPUT PARAMETERS
# ============================================================

air_temperature = st.number_input(
    "Air Temperature [K]",
    min_value=295.0,
    max_value=305.0,
    value=300.0,
    step=0.1
)


process_temperature = st.number_input(
    "Process Temperature [K]",
    min_value=305.0,
    max_value=315.0,
    value=310.0,
    step=0.1
)


rotational_speed = st.number_input(
    "Rotational Speed [rpm]",
    min_value=1000,
    max_value=3000,
    value=1500,
    step=10
)


torque = st.number_input(
    "Torque [Nm]",
    min_value=0.0,
    max_value=100.0,
    value=40.0,
    step=0.5
)


tool_wear = st.number_input(
    "Tool Wear [min]",
    min_value=0,
    max_value=300,
    value=100,
    step=1
)


machine_type = st.selectbox(
    "Machine Type",
    ["H", "L", "M"]
)


# ============================================================
# SINGLE MACHINE PREDICTION BUTTON
# ============================================================

if st.button(
    "🔮 Predict Machine Failure",
    use_container_width=True
):

    try:

        # ----------------------------------------------------
        # ONE-HOT ENCODING
        # ----------------------------------------------------

        type_h = 1 if machine_type == "H" else 0
        type_l = 1 if machine_type == "L" else 0
        type_m = 1 if machine_type == "M" else 0

        # ----------------------------------------------------
        # CREATE INPUT DATA
        # ----------------------------------------------------

        machine_data = pd.DataFrame(
            [{
                "Air_temperature_K": air_temperature,
                "Process_temperature_K": process_temperature,
                "Rotational_speed_rpm": rotational_speed,
                "Torque_Nm": torque,
                "Tool_wear_min": tool_wear,
                "Type_H": type_h,
                "Type_L": type_l,
                "Type_M": type_m
            }]
        )

        # ----------------------------------------------------
        # SCALE DATA
        # ----------------------------------------------------

        machine_data_scaled = prepare_data_for_model(
            machine_data
        )

        # ----------------------------------------------------
        # MODEL PREDICTION
        # ----------------------------------------------------

        prediction = model.predict(
            machine_data_scaled
        )[0]

        probabilities = model.predict_proba(
            machine_data_scaled
        )[0]

        normal_probability = probabilities[0]
        failure_probability = probabilities[1]




        



        # ----------------------------------------------------
        # DISPLAY RESULT
        # ----------------------------------------------------

        st.divider()

        st.header("📊 Prediction Result")

        if prediction == 1:

            st.error(
                "⚠️ MACHINE FAILURE PREDICTED"
            )

        else:

            st.success(
                "✅ MACHINE NORMAL"
            )

        # ----------------------------------------------------
        # PROBABILITIES
        # ----------------------------------------------------

        col1, col2 = st.columns(2)

        with col1:

            st.metric(
                "Normal Probability",
                f"{normal_probability:.2%}"
            )

        with col2:

            st.metric(
                "Failure Probability",
                f"{failure_probability:.2%}"
            )

        # ----------------------------------------------------
        # MACHINE INFORMATION
        # ----------------------------------------------------

        st.subheader(
            "Machine Information"
        )

        st.write(
            f"**Machine Type:** {machine_type}"
        )

        st.write(
            f"**Air Temperature:** "
            f"{air_temperature:.1f} K"
        )

        st.write(
            f"**Process Temperature:** "
            f"{process_temperature:.1f} K"
        )

        st.write(
            f"**Rotational Speed:** "
            f"{rotational_speed} rpm"
        )

        st.write(
            f"**Torque:** "
            f"{torque:.1f} Nm"
        )

        st.write(
            f"**Tool Wear:** "
            f"{tool_wear} min"
        )

    except Exception as e:

        st.error(
            f"Error during prediction: {e}"
        )


# ============================================================
# STEP 8 - BATCH PREDICTION USING CSV
# ============================================================

st.divider()

st.header(
    "📂 Batch Prediction Using CSV"
)

st.write(
    "Upload a CSV file containing machine operating "
    "parameters to predict failures for multiple machines."
)


# ============================================================
# REQUIRED CSV FORMAT
# ============================================================

st.info(
    "Required columns: "
    "Type, Air temperature [K], Process temperature [K], "
    "Rotational speed [rpm], Torque [Nm], Tool wear [min]"
)


# ============================================================
# FILE UPLOADER
# ============================================================

uploaded_file = st.file_uploader(
    "Upload Machine Data CSV",
    type=["csv"]
)


# ============================================================
# PROCESS CSV FILE
# ============================================================

if uploaded_file is not None:

    try:

        # ----------------------------------------------------
        # READ CSV
        # ----------------------------------------------------

        uploaded_data = pd.read_csv(
            uploaded_file
        )

        st.success(
            "CSV file uploaded successfully!"
        )

        # ----------------------------------------------------
        # DISPLAY UPLOADED DATA
        # ----------------------------------------------------

        st.subheader(
            "📄 Uploaded Data"
        )

        st.dataframe(
            uploaded_data,
            use_container_width=True
        )

        # ----------------------------------------------------
        # REQUIRED INPUT COLUMNS
        # ----------------------------------------------------

        required_columns = [
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]

        # ----------------------------------------------------
        # CHECK MISSING COLUMNS
        # ----------------------------------------------------

        missing_columns = [
            column
            for column in required_columns
            if column not in uploaded_data.columns
        ]

        if missing_columns:

            st.error(
                "Missing required columns:"
            )

            st.write(
                missing_columns
            )

        else:

            # ------------------------------------------------
            # COPY REQUIRED DATA
            # ------------------------------------------------

            batch_data = uploaded_data[
                required_columns
            ].copy()

            # ------------------------------------------------
            # CHECK MACHINE TYPES
            # ------------------------------------------------

            valid_types = ["H", "L", "M"]

            invalid_types = batch_data[
                ~batch_data["Type"].isin(valid_types)
            ]

            if len(invalid_types) > 0:

                st.error(
                    "Invalid machine type found. "
                    "Only H, L, or M are allowed."
                )

            else:

                # ------------------------------------------------
                # ONE-HOT ENCODE MACHINE TYPE
                # ------------------------------------------------

                batch_data = pd.get_dummies(
                    batch_data,
                    columns=["Type"],
                    dtype=int
                )

                # ------------------------------------------------
                # ENSURE ALL TYPE COLUMNS EXIST
                # ------------------------------------------------

                for column in [
                    "Type_H",
                    "Type_L",
                    "Type_M"
                ]:

                    if column not in batch_data.columns:

                        batch_data[column] = 0

                # ------------------------------------------------
                # RENAME NUMERIC FEATURES
                # ------------------------------------------------

                batch_data = batch_data.rename(
                    columns={
                        "Air temperature [K]":
                            "Air_temperature_K",

                        "Process temperature [K]":
                            "Process_temperature_K",

                        "Rotational speed [rpm]":
                            "Rotational_speed_rpm",

                        "Torque [Nm]":
                            "Torque_Nm",

                        "Tool wear [min]":
                            "Tool_wear_min"
                    }
                )

                # ------------------------------------------------
                # SELECT FEATURES
                # ------------------------------------------------

                batch_data = batch_data[
                    FEATURE_NAMES
                ]

                # ------------------------------------------------
                # SCALE BATCH DATA
                # ------------------------------------------------

                batch_data_scaled = prepare_data_for_model(
                    batch_data
                )

                # ------------------------------------------------
                # PREDICTIONS
                # ------------------------------------------------

                predictions = model.predict(
                    batch_data_scaled
                )

                probabilities = model.predict_proba(
                    batch_data_scaled
                )

                # ------------------------------------------------
                # CREATE RESULTS
                # ------------------------------------------------

                results = uploaded_data.copy()

                results["Prediction"] = [
                    "FAILURE"
                    if prediction == 1
                    else "NORMAL"
                    for prediction in predictions
                ]

                results["Normal Probability"] = [
                    probability[0]
                    for probability in probabilities
                ]

                results["Failure Probability"] = [
                    probability[1]
                    for probability in probabilities
                ]

                # ------------------------------------------------
                # FORMAT PROBABILITIES
                # ------------------------------------------------

                results["Normal Probability"] = (
                    results["Normal Probability"]
                    .map(
                        lambda x: f"{x:.2%}"
                    )
                )

                results["Failure Probability"] = (
                    results["Failure Probability"]
                    .map(
                        lambda x: f"{x:.2%}"
                    )
                )

                # =================================================
                # BATCH SUMMARY
                # =================================================

                st.divider()

                st.subheader(
                    "📊 Batch Prediction Summary"
                )

                total_machines = len(
                    results
                )

                predicted_failures = int(
                    sum(predictions)
                )

                predicted_normal = (
                    total_machines
                    - predicted_failures
                )

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.metric(
                        "Total Machines",
                        total_machines
                    )

                with col2:

                    st.metric(
                        "Normal",
                        predicted_normal
                    )

                with col3:

                    st.metric(
                        "Failures",
                        predicted_failures
                    )

                # =================================================
                # RESULTS TABLE
                # =================================================

                st.subheader(
                    "📋 Prediction Results"
                )

                st.dataframe(
                    results,
                    use_container_width=True
                )

                # =================================================
                # DOWNLOAD RESULTS
                # =================================================

                csv_results = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="⬇️ Download Prediction Results",
                    data=csv_results,
                    file_name="machine_predictions.csv",
                    mime="text/csv",
                    use_container_width=True
                )

                st.success(
                    "Batch prediction completed successfully!"
                )

    except Exception as e:

        st.error(
            f"Error processing CSV file: {e}"
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "AI Predictive Maintenance | "
    "Optimized XGBoost Model"
)


# ============================================================
# STEP 10 - AI INSIGHTS AND VISUALIZATION
# ============================================================

st.divider()

st.header("📈 AI Insights & Visualization")

st.write(
    "Visual analysis of machine risk, health condition, "
    "operating parameters, and model feature importance."
)

# ============================================================
# MODEL FEATURE IMPORTANCE
# ============================================================

st.subheader("🎯 Feature Importance")

if hasattr(model, "feature_importances_"):

    importance_data = pd.DataFrame({
        "Feature": FEATURE_NAMES,
        "Importance": model.feature_importances_
    }).sort_values(
        "Importance",
        ascending=False
    )

    importance_data["Feature"] = importance_data["Feature"].replace({
        "Air_temperature_K": "Air Temperature",
        "Process_temperature_K": "Process Temperature",
        "Rotational_speed_rpm": "Rotational Speed",
        "Torque_Nm": "Torque",
        "Tool_wear_min": "Tool Wear",
        "Type_H": "Machine Type H",
        "Type_L": "Machine Type L",
        "Type_M": "Machine Type M"
    })

    st.bar_chart(
        importance_data.set_index("Feature")["Importance"],
        use_container_width=True
    )

    st.caption(
        "Higher importance means the feature had a greater influence "
        "on the XGBoost model's overall predictions."
    )

else:

    st.info(
        "Feature importance is not available for this model."
    )


# ============================================================
# CURRENT MACHINE HEALTH ANALYSIS
# ============================================================

st.subheader("🏥 Machine Health Analysis")

health_input = pd.DataFrame([{
    "Air_temperature_K": air_temperature,
    "Process_temperature_K": process_temperature,
    "Rotational_speed_rpm": rotational_speed,
    "Torque_Nm": torque,
    "Tool_wear_min": tool_wear,
    "Type_H": 1 if machine_type == "H" else 0,
    "Type_L": 1 if machine_type == "L" else 0,
    "Type_M": 1 if machine_type == "M" else 0
}])

try:

    health_scaled = prepare_data_for_model(
        health_input
    )

    health_probability = float(
        model.predict_proba(
            health_scaled
        )[0][1]
    )

    health_score = max(
        0.0,
        min(
            100.0,
            (1.0 - health_probability) * 100.0
        )
    )

    if health_score >= 80:

        health_status = "🟢 HEALTHY"
        maintenance_priority = "Low"
        recommended_action = "Continue monitoring."

    elif health_score >= 50:

        health_status = "🟡 WARNING"
        maintenance_priority = "Medium"
        recommended_action = "Schedule an inspection."

    else:

        health_status = "🔴 CRITICAL"
        maintenance_priority = "High"
        recommended_action = (
            "Perform preventive maintenance immediately."
        )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Machine Health Score",
            f"{health_score:.1f}/100"
        )

    with col2:

        st.metric(
            "Failure Risk",
            f"{health_probability:.2%}"
        )

    with col3:

        st.metric(
            "Maintenance Priority",
            maintenance_priority
        )

    st.write(
        f"**Current Health Status:** {health_status}"
    )

    st.write(
        f"**Recommended Action:** {recommended_action}"
    )

    st.progress(
        int(round(health_score))
    )

except Exception as e:

    st.error(
        f"Unable to generate health analysis: {e}"
    )


# ============================================================
# CURRENT MACHINE PARAMETERS
# ============================================================

st.subheader("📊 Current Machine Parameters")

parameter_data = pd.DataFrame({
    "Parameter": [
        "Air Temperature",
        "Process Temperature",
        "Rotational Speed",
        "Torque",
        "Tool Wear"
    ],
    "Value": [
        air_temperature,
        process_temperature,
        rotational_speed,
        torque,
        tool_wear
    ]
})

st.bar_chart(
    parameter_data.set_index("Parameter"),
    use_container_width=True
)


# ============================================================
# RISK INTERPRETATION
# ============================================================

st.subheader("💡 Risk Interpretation")

if health_probability < 0.30:

    st.success(
        "Low failure risk: the machine is currently operating "
        "with a relatively low predicted probability of failure."
    )

elif health_probability < 0.70:

    st.warning(
        "Medium failure risk: the machine should be monitored "
        "and inspected regularly."
    )

else:

    st.error(
        "High failure risk: preventive maintenance or immediate "
        "inspection is recommended."
    )


# ============================================================
# STEP 11 - ANOMALY DETECTION
# ============================================================

st.divider()

st.header("🚨 Anomaly Detection")

st.write(
    "Isolation Forest is used to identify unusual machine behavior "
    "even when an immediate machine failure is not predicted."
)

# ------------------------------------------------------------
# LOAD TRAINING DATA FOR ANOMALY DETECTOR
# ------------------------------------------------------------

DATASET_CANDIDATES = [
    "data/ai4i2020.csv",
    "ai4i2020.csv"
]

training_dataset = None

for dataset_path in DATASET_CANDIDATES:

    try:
        training_dataset = pd.read_csv(dataset_path)
        break
    except FileNotFoundError:
        continue

if training_dataset is None:

    st.warning(
        "The anomaly detector could not find ai4i2020.csv. "
        "Make sure the dataset is available in the data folder."
    )

else:

    try:

        # --------------------------------------------------------
        # PREPARE HEALTHY TRAINING DATA
        # --------------------------------------------------------

        anomaly_required_columns = [
            "Type",
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]

        missing_anomaly_columns = [
            column
            for column in anomaly_required_columns
            if column not in training_dataset.columns
        ]

        if missing_anomaly_columns:

            st.error(
                "Anomaly detection cannot start because the training "
                "dataset is missing required columns."
            )

            st.write(missing_anomaly_columns)

        else:

            # Use only machines recorded as non-failures to learn
            # the normal operating behavior.
            if "Machine failure" in training_dataset.columns:

                healthy_training_data = training_dataset[
                    training_dataset["Machine failure"] == 0
                ].copy()

            else:

                healthy_training_data = training_dataset.copy()

            healthy_training_data = healthy_training_data[
                anomaly_required_columns
            ].copy()

            # ----------------------------------------------------
            # ONE-HOT ENCODE MACHINE TYPE
            # ----------------------------------------------------

            healthy_training_data = pd.get_dummies(
                healthy_training_data,
                columns=["Type"],
                dtype=int
            )

            for column in ["Type_H", "Type_L", "Type_M"]:

                if column not in healthy_training_data.columns:
                    healthy_training_data[column] = 0

            # ----------------------------------------------------
            # PREPARE AND SCALE TRAINING DATA
            # ----------------------------------------------------

            healthy_training_data = healthy_training_data.rename(
                columns={
                    "Air temperature [K]": "Air_temperature_K",
                    "Process temperature [K]": "Process_temperature_K",
                    "Rotational speed [rpm]": "Rotational_speed_rpm",
                    "Torque [Nm]": "Torque_Nm",
                    "Tool wear [min]": "Tool_wear_min"
                }
            )

            healthy_training_data = healthy_training_data[
                FEATURE_NAMES
            ]

            healthy_scaled = prepare_data_for_model(
                healthy_training_data
            )

            # ----------------------------------------------------
            # TRAIN ISOLATION FOREST
            # ----------------------------------------------------

            anomaly_model = IsolationForest(
                n_estimators=200,
                contamination=0.02,
                random_state=42
            )

            anomaly_model.fit(healthy_scaled)

            # ----------------------------------------------------
            # CURRENT MACHINE DATA
            # ----------------------------------------------------

            anomaly_input = pd.DataFrame([{
                "Air_temperature_K": air_temperature,
                "Process_temperature_K": process_temperature,
                "Rotational_speed_rpm": rotational_speed,
                "Torque_Nm": torque,
                "Tool_wear_min": tool_wear,
                "Type_H": 1 if machine_type == "H" else 0,
                "Type_L": 1 if machine_type == "L" else 0,
                "Type_M": 1 if machine_type == "M" else 0
            }])

            anomaly_input_scaled = prepare_data_for_model(
                anomaly_input
            )

            # ----------------------------------------------------
            # DETECT ANOMALY
            # ----------------------------------------------------

            anomaly_prediction = anomaly_model.predict(
                anomaly_input_scaled
            )[0]

            anomaly_decision_score = float(
                anomaly_model.decision_function(
                    anomaly_input_scaled
                )[0]
            )

            # Isolation Forest returns:
            #  1  = normal
            # -1  = anomaly

            is_anomaly = anomaly_prediction == -1

            # Convert the detector score into a simple 0-100
            # abnormality indicator for the UI.
            healthy_scores = anomaly_model.decision_function(
                healthy_scaled
            )

            score_low = float(healthy_scores.min())
            score_high = float(healthy_scores.max())

            if score_high > score_low:

                abnormality_score = (
                    (score_high - anomaly_decision_score)
                    / (score_high - score_low)
                    * 100.0
                )

            else:

                abnormality_score = 0.0

            abnormality_score = max(
                0.0,
                min(100.0, abnormality_score)
            )

            # ----------------------------------------------------
            # DISPLAY ANOMALY RESULT
            # ----------------------------------------------------

            if is_anomaly:

                st.error(
                    "🚨 ANOMALY DETECTED — unusual machine behavior "
                    "has been identified."
                )

                anomaly_status = "ANOMALY"
                anomaly_action = (
                    "Inspect the machine parameters and consider "
                    "scheduling maintenance."
                )

            else:

                st.success(
                    "✅ NORMAL BEHAVIOR — no significant anomaly "
                    "was detected."
                )

                anomaly_status = "NORMAL"
                anomaly_action = (
                    "Continue monitoring the machine."
                )

            col1, col2, col3 = st.columns(3)

            with col1:

                st.metric(
                    "Anomaly Status",
                    anomaly_status
                )

            with col2:

                st.metric(
                    "Abnormality Score",
                    f"{abnormality_score:.1f}/100"
                )

            with col3:

                st.metric(
                    "Detector",
                    "Isolation Forest"
                )

            st.write(
                f"**Recommended Action:** {anomaly_action}"
            )

            st.progress(
                int(round(abnormality_score))
            )

            # ----------------------------------------------------
            # ANOMALY INDICATORS
            # ----------------------------------------------------

            st.subheader("📊 Anomaly Indicators")

            anomaly_indicator_data = pd.DataFrame({
                "Parameter": [
                    "Air Temperature",
                    "Process Temperature",
                    "Rotational Speed",
                    "Torque",
                    "Tool Wear"
                ],
                "Current Value": [
                    air_temperature,
                    process_temperature,
                    rotational_speed,
                    torque,
                    tool_wear
                ]
            })

            st.bar_chart(
                anomaly_indicator_data.set_index("Parameter"),
                use_container_width=True
            )

            st.caption(
                "Isolation Forest learns normal operating behavior from "
                "healthy records in ai4i2020.csv. A detected anomaly "
                "means the current combination of parameters is unusual; "
                "it does not automatically mean that the machine has failed."
            )

    except Exception as e:

        st.error(
            f"Unable to perform anomaly detection: {e}"
        )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "AI Predictive Maintenance | Step 11 - Anomaly Detection"
)

