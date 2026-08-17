import pandas as pd

# Load dataset
df = pd.read_csv("data/ai4i2020.csv")

# Selected features
features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

# Target
target = "Machine failure"

# Create features and target
X = df[features].copy()
y = df[target].copy()

print("Features shape:", X.shape)
print("Target shape:", y.shape)

print("\nFeatures:")
print(X.head())

print("\nTarget:")
print(y.head())

print("\nFeature columns:")
print(X.columns.tolist())

print("\nTarget distribution:")
print(y.value_counts())


# One-Hot Encoding for Type
X = pd.get_dummies(X, columns=["Type"], dtype=int)

print("\nEncoded Features:")
print(X.head())

print("\nEncoded Feature Columns:")
print(X.columns.tolist())

print("\nEncoded Features Shape:")
print(X.shape)


from sklearn.model_selection import train_test_split

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTrain/Test Split:")
print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)

print("\nTraining Target Distribution:")
print(y_train.value_counts())

print("\nTesting Target Distribution:")
print(y_test.value_counts())


from sklearn.preprocessing import StandardScaler

# Initialize scaler
scaler = StandardScaler()

# Scale numerical features
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)




import os
import joblib

# Create required directories
os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

# Save scaler
joblib.dump(
    scaler,
    "models/scaler.pkl"
)

print("\nScaler saved successfully!")
print("Path: models/scaler.pkl")




print("\nScaling Complete!")

print("Scaled X_train shape:", X_train_scaled.shape)
print("Scaled X_test shape :", X_test_scaled.shape)

print("\nFirst 5 scaled training rows:")
print(X_train_scaled[:5])

# Class imbalance analysis

class_counts = y_train.value_counts()

print("\nClass Imbalance Analysis:")
print(class_counts)

failure_ratio = class_counts[1] / len(y_train)
normal_ratio = class_counts[0] / len(y_train)

print(f"\nNormal class ratio: {normal_ratio:.4f}")
print(f"Failure class ratio: {failure_ratio:.4f}")

print("\nClass imbalance detected.")
print("Strategy: Use class_weight='balanced' in suitable ML models.")

import os

# Create processed data directory
os.makedirs("data/processed", exist_ok=True)

# Convert scaled arrays back to DataFrames
X_train_scaled_df = pd.DataFrame(
    X_train_scaled,
    columns=X.columns
)

X_test_scaled_df = pd.DataFrame(
    X_test_scaled,
    columns=X.columns
)

# Save processed datasets
X_train_scaled_df.to_csv(
    "data/processed/X_train.csv",
    index=False
)

X_test_scaled_df.to_csv(
    "data/processed/X_test.csv",
    index=False
)

y_train.to_csv(
    "data/processed/y_train.csv",
    index=False
)

y_test.to_csv(
    "data/processed/y_test.csv",
    index=False
)

print("\nProcessed datasets saved successfully!")

print("Saved files:")
print("- data/processed/X_train.csv")
print("- data/processed/X_test.csv")
print("- data/processed/y_train.csv")
print("- data/processed/y_test.csv")


# Verify saved processed data

X_train_check = pd.read_csv("data/processed/X_train.csv")
X_test_check = pd.read_csv("data/processed/X_test.csv")
y_train_check = pd.read_csv("data/processed/y_train.csv")
y_test_check = pd.read_csv("data/processed/y_test.csv")

print("\n" + "=" * 50)
print("PROCESSED DATA VERIFICATION")
print("=" * 50)

print("\nX_train:", X_train_check.shape)
print("X_test :", X_test_check.shape)
print("y_train:", y_train_check.shape)
print("y_test :", y_test_check.shape)

print("\nVerification successful!")
print("Phase 4 preprocessing completed.")