import pandas as pd

# Load dataset
df = pd.read_csv(
    "datasets/bank-full.csv",
    sep=";"
)

print("Dataset Shape:", df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Rows:", df.duplicated().sum())

# Target class distribution
print("\nSubscription Distribution:")
print(df["y"].value_counts())

print("\nSubscription Percentage:")
print(
    df["y"].value_counts(normalize=True) * 100
)

# Class imbalance ratio
counts = df["y"].value_counts()

ratio = counts.max() / counts.min()

print("\nImbalance Ratio:", round(ratio, 2), ": 1")

# Check unknown categorical values
print("\nUnknown Values:")
print((df == "unknown").sum())

print("\nNumerical Feature Statistics:")
print(df.describe().round(2))

print("\nDataset inspection completed successfully!")
