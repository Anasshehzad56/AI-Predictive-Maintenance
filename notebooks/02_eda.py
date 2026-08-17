import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/ai4i2020.csv")

# Numerical features
features = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

# Create distribution plots
for feature in features:
    plt.figure(figsize=(8, 5))
    sns.histplot(data=df, x=feature, kde=True)
    plt.title(f"Distribution of {feature}")
    plt.xlabel(feature)
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.show()

# Compare features between normal and failed machines

for feature in features:
    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x="Machine failure",
        y=feature
    )

    plt.title(f"{feature} vs Machine Failure")
    plt.xlabel("Machine Failure (0 = No Failure, 1 = Failure)")
    plt.ylabel(feature)
    plt.tight_layout()
    plt.show()

    # Correlation analysis

correlation_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure"
]

correlation_matrix = df[correlation_columns].corr()

plt.figure(figsize=(10, 7))

sns.heatmap(
    correlation_matrix,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()



# Outlier analysis using IQR method

print("\nOutlier Analysis:")

for feature in features:
    Q1 = df[feature].quantile(0.25)
    Q3 = df[feature].quantile(0.75)

    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    outliers = df[
        (df[feature] < lower_bound) |
        (df[feature] > upper_bound)
    ]

    print(f"\n{feature}")
    print(f"  Q1: {Q1:.2f}")
    print(f"  Q3: {Q3:.2f}")
    print(f"  Lower bound: {lower_bound:.2f}")
    print(f"  Upper bound: {upper_bound:.2f}")
    print(f"  Number of outliers: {len(outliers)}")


    # Failure rate by machine type

failure_by_type = pd.crosstab(
    df["Type"],
    df["Machine failure"],
    normalize="index"
) * 100

print("\nFailure Rate by Machine Type (%):")
print(failure_by_type)

# Visualization
plt.figure(figsize=(8, 5))

sns.barplot(
    data=df,
    x="Type",
    y="Machine failure",
    estimator="mean"
)

plt.title("Failure Rate by Machine Type")
plt.xlabel("Machine Type")
plt.ylabel("Failure Rate")
plt.tight_layout()
plt.show()


# Failure indicator analysis

failure_indicators = ["TWF", "HDF", "PWF", "OSF", "RNF"]

indicator_counts = df[failure_indicators].sum().sort_values(ascending=False)

print("\nFailure Indicator Counts:")
print(indicator_counts)

plt.figure(figsize=(9, 5))

sns.barplot(
    x=indicator_counts.index,
    y=indicator_counts.values
)

plt.title("Failure Indicator Frequency")
plt.xlabel("Failure Indicator")
plt.ylabel("Number of Positive Cases")
plt.tight_layout()
plt.show()

# EDA Summary

print("\n" + "=" * 50)
print("EDA SUMMARY")
print("=" * 50)

print("\n1. Dataset:")
print(f"   Total records: {len(df)}")
print(f"   Total columns: {len(df.columns)}")

print("\n2. Missing Values:")
print(f"   Total missing values: {df.isnull().sum().sum()}")

print("\n3. Duplicate Rows:")
print(f"   Total duplicates: {df.duplicated().sum()}")

print("\n4. Machine Failure:")
failure_rate = df["Machine failure"].mean() * 100
print(f"   Failure rate: {failure_rate:.2f}%")
print(f"   Failure cases: {df['Machine failure'].sum()}")
print(f"   Normal cases: {(df['Machine failure'] == 0).sum()}")

print("\n5. Machine Types:")
print(df["Type"].value_counts().to_string())

print("\n6. Selected Features for Primary Model:")
selected_features = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

for feature in selected_features:
    print(f"   - {feature}")

print("\n7. Target:")
print("   - Machine failure")

print("\n8. Excluded from Primary Model:")
excluded_features = [
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]

for feature in excluded_features:
    print(f"   - {feature}")

print("\n" + "=" * 50)
print("EDA COMPLETE")
print("=" * 50)