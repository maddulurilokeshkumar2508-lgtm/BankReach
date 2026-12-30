import pandas as pd

df = pd.read_csv(
    "datasets/bank-full.csv",
    sep=";"
)

print("Original Shape:", df.shape)

# Remove exact duplicates
df = df.drop_duplicates().copy()

# Remove call duration to prevent data leakage
df = df.drop(columns=["duration"])

# Encode target variable
df["y"] = df["y"].map({
    "no": 0,
    "yes": 1
})

# Rename target
df = df.rename(columns={
    "y": "Subscribed"
})

# Validate target
assert df["Subscribed"].notna().all()

print("\nCleaned Shape:", df.shape)

print("\nTarget Distribution:")
print(df["Subscribed"].value_counts())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nUnknown Categories:")
print((df == "unknown").sum())

# Check repeated predictor patterns
features = df.drop(columns=["Subscribed"])

print(
    "\nRepeated Feature Patterns:",
    features.duplicated().sum()
)

# Save cleaned dataset
df.to_csv(
    "datasets/cleaned_bank_data.csv",
    index=False
)

print("\nDataset cleaned successfully!")