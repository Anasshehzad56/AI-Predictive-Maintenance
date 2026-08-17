import pandas as pd

# Load dataset
df = pd.read_csv("data/ai4i2020.csv")

# Basic information
print("Dataset loaded successfully!")
print("Shape:", df.shape)

print("\nColumns:")
print(df.columns.tolist())

print("\nFirst 5 rows:")
print(df.head())

print("\nMissing values:")
print(df.isnull().sum())

print("\nDataset Information:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

print("\nMachine Failure Distribution:")
print(df["Machine failure"].value_counts())

print("\nMachine Failure Percentage:")
print(df["Machine failure"].value_counts(normalize=True) * 100)

print("\nUnique values in Type:")
print(df["Type"].unique())

print("\nType distribution:")
print(df["Type"].value_counts())

print("\nUnique values in Machine failure:")
print(df["Machine failure"].unique())

print("\nDuplicate rows:")
print(df.duplicated().sum())

print("\nColumn Data Types:")
for column in df.columns:
    print(f"{column}: {df[column].dtype}")



print("\nAverage values by Machine Failure:")
print(
    df.groupby("Machine failure")[
        [
            "Air temperature [K]",
            "Process temperature [K]",
            "Rotational speed [rpm]",
            "Torque [Nm]",
            "Tool wear [min]"
        ]
    ].mean()
)



print("\nComplete Feature Comparison:")

features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

for feature in features:
    normal_mean = df[df["Machine failure"] == 0][feature].mean()
    failure_mean = df[df["Machine failure"] == 1][feature].mean()

    print(f"\n{feature}")
    print(f"  Normal machines : {normal_mean:.2f}")
    print(f"  Failure machines: {failure_mean:.2f}")


    print("\nFailure Indicator Analysis:")

failure_indicators = ["TWF", "HDF", "PWF", "OSF", "RNF"]

for indicator in failure_indicators:
    count = df[indicator].sum()
    failure_count = df[df["Machine failure"] == 1][indicator].sum()

    print(f"\n{indicator}")
    print(f"  Total positive cases : {count}")
    print(f"  Positive cases during machine failure: {failure_count}")