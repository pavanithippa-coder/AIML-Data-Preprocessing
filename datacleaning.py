
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# 1. Load the dataset
df = pd.read_csv("Credit-Score-Dataset.csv")

print("Original dataset shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())

# 2. Explore the dataset
print("\nDataset information:")
df.info()

print("\nMissing values before cleaning:")
print(df.isnull().sum())

print("\nDuplicate rows:", df.duplicated().sum())

# 3. Remove duplicate rows
df = df.drop_duplicates().copy()

# 4. Handle missing values
# Fill numerical missing values with median
numeric_cols = df.select_dtypes(include=np.number).columns

for col in numeric_cols:
    df[col] = df[col].fillna(df[col].median())

# Fill categorical missing values with mode
categorical_cols = df.select_dtypes(
    include=["object", "category", "str"]
).columns.tolist()

for col in categorical_cols:
    mode_values = df[col].mode()
    if not mode_values.empty:
        df[col] = df[col].fillna(mode_values[0])
    else:
        df[col] = df[col].fillna("Unknown")

print("\nMissing values after imputation:")
print(df.isnull().sum())

# 5. Visualize and remove outliers
# Use Annual_Income for the IQR demonstration
outlier_col = "Annual_Income"

if outlier_col in df.columns:
    plt.figure(figsize=(7, 4))
    sns.boxplot(x=df[outlier_col])
    plt.title("Annual Income Before Outlier Removal")
    plt.tight_layout()
    plt.savefig("outliers_before.png")
    plt.show()

    q1 = df[outlier_col].quantile(0.25)
    q3 = df[outlier_col].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    outlier_count = (
        (df[outlier_col] < lower) |
        (df[outlier_col] > upper)
    ).sum()

    print("\nAnnual income outliers detected:", outlier_count)

    df = df[
        (df[outlier_col] >= lower) &
        (df[outlier_col] <= upper)
    ].copy()

    plt.figure(figsize=(7, 4))
    sns.boxplot(x=df[outlier_col])
    plt.title("Annual Income After Outlier Removal")
    plt.tight_layout()
    plt.savefig("outliers_after.png")
    plt.show()

# 6. Separate target and remove identifiers
target = None

if "Credit_Score" in df.columns:
    target = df["Credit_Score"].copy()
    df = df.drop(columns=["Credit_Score"])

columns_to_drop = [
    "ID",
    "Customer_ID",
    "Name",
    "SSN",
    "Type_of_Loan"
]

df = df.drop(
    columns=[c for c in columns_to_drop if c in df.columns]
)

# 7. Encode categorical variables
categorical_cols = df.select_dtypes(
    include=["object", "category", "str"]
).columns.tolist()

df = pd.get_dummies(
    df,
    columns=categorical_cols,
    drop_first=True,
    dtype="int8"
)

print("\nDataset after encoding:")
print(df.head())
print("\nNumber of encoded columns:", len(df.columns))

# 8. Standardize numerical features
numeric_cols = df.select_dtypes(
    include=np.number
).columns.tolist()

scaler = StandardScaler()
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

print("\nDataset after standardization:")
print(df.head())

# 9. Visualize missing values after preprocessing
plt.figure(figsize=(10, 4))
sns.heatmap(
    df.isnull(),
    cbar=False,
    yticklabels=False
)
plt.title("Missing Values After Preprocessing")
plt.tight_layout()
plt.savefig("missing_values_heatmap.png")
plt.show()

# 10. Save outputs
df.to_csv("cleaned_credit_score.csv", index=False)

if target is not None:
    target.to_csv("credit_score_labels.csv", index=False)

print("\nFinal feature dataset shape:", df.shape)
print("Remaining missing values:", int(df.isnull().sum().sum()))
print("\nTask completed successfully!")
print("Saved cleaned_credit_score.csv")
print("Saved credit_score_labels.csv")
