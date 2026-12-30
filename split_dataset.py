import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

df = pd.read_csv(
    "datasets/cleaned_bank_data.csv"
)

X = df.drop(columns=["Subscribed"])
y = df["Subscribed"]

# Group identical feature patterns
groups = pd.util.hash_pandas_object(
    X, index=False
)

# Separate 20% testing data
outer_split = StratifiedGroupKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

development_idx, test_idx = next(
    outer_split.split(X, y, groups)
)

development = df.iloc[development_idx].copy()
test = df.iloc[test_idx].copy()

# Split development data into training and validation
X_dev = development.drop(columns=["Subscribed"])
y_dev = development["Subscribed"]

groups_dev = pd.util.hash_pandas_object(
    X_dev, index=False
)

inner_split = StratifiedGroupKFold(
    n_splits=4,
    shuffle=True,
    random_state=42
)

train_idx, val_idx = next(
    inner_split.split(X_dev, y_dev, groups_dev)
)

train = development.iloc[train_idx].copy()
validation = development.iloc[val_idx].copy()


# Check overlapping feature patterns
def get_groups(data):
    return set(
        pd.util.hash_pandas_object(
            data.drop(columns=["Subscribed"]),
            index=False
        )
    )


assert not get_groups(train) & get_groups(test)
assert not get_groups(train) & get_groups(validation)
assert not get_groups(validation) & get_groups(test)

datasets = {
    "train": train,
    "validation": validation,
    "test": test
}

for name, data in datasets.items():

    data.to_csv(
        f"datasets/{name}_bank.csv",
        index=False
    )

    print(f"\n{name.upper()} DATASET")
    print("Records:", len(data))

    print("Class Distribution:")
    print(data["Subscribed"].value_counts())

    print(
        "Minority Class Percentage:",
        round(data["Subscribed"].mean() * 100, 2)
    )

print("\nOverlapping Feature Patterns: 0")
print("Dataset splitting completed successfully!")