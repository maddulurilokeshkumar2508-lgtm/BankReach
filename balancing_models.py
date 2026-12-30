import pandas as pd
import matplotlib.pyplot as plt
import joblib
import time

from sklearn.linear_model import LogisticRegression

from imblearn.over_sampling import RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

from baseline_model import (
    build_pipeline,
    evaluate,
    features
)

train = pd.read_csv(
    "datasets/train_bank.csv"
)

validation = pd.read_csv(
    "datasets/validation_bank.csv"
)

X_train = train[features]
y_train = train["Subscribed"]

X_val = validation[features]
y_val = validation["Subscribed"]


# 1. Class weighting
weighted_model = build_pipeline(
    LogisticRegression(
        class_weight="balanced",
        max_iter=3000,
        random_state=42
    )
)


# 2. Random oversampling
oversampling_model = build_pipeline(
    LogisticRegression(
        max_iter=3000,
        random_state=42
    ),
    RandomOverSampler(
        random_state=42
    )
)


# 3. Random undersampling
undersampling_model = build_pipeline(
    LogisticRegression(
        max_iter=3000,
        random_state=42
    ),
    RandomUnderSampler(
        random_state=42
    )
)


models = {
    "Class Weighting": weighted_model,
    "Oversampling": oversampling_model,
    "Undersampling": undersampling_model
}

results = []

distribution = [{
    "Method": "Original Training Data",
    "Not_Subscribed": int((y_train == 0).sum()),
    "Subscribed": int((y_train == 1).sum())
}]


for name, model in models.items():

    print("\nTraining:", name)

    start = time.perf_counter()

    model.fit(X_train, y_train)

    elapsed = time.perf_counter() - start

    scores = evaluate(
        model,
        X_val,
        y_val,
        name
    )

    scores["Training_Time"] = elapsed

    results.append(scores)

    # Check sample distribution after balancing
    sampler = model.named_steps["sampler"]

    if sampler == "passthrough":
        balanced_y = y_train
    else:
        balanced_y = y_train.iloc[
            sampler.sample_indices_
        ]

    counts = balanced_y.value_counts()

    distribution.append({
        "Method": name,
        "Not_Subscribed": int(counts.get(0, 0)),
        "Subscribed": int(counts.get(1, 0))
    })

    print("Training Class Distribution:")
    print(counts)

    filename = name.lower().replace(" ", "_")

    joblib.dump(
        model,
        f"models/{filename}.pkl"
    )


# Save balancing model comparison
comparison = pd.DataFrame(results)

comparison.to_csv(
    "results/balancing_comparison.csv",
    index=False
)

print("\nBalancing Model Comparison:")
print(
    comparison.round(4).to_string(index=False)
)


# Compare class distributions
distribution = pd.DataFrame(distribution)

print("\nClass Distribution Comparison:")
print(distribution.to_string(index=False))

distribution.to_csv(
    "results/balancing_distribution.csv",
    index=False
)

distribution.set_index("Method").plot(
    kind="bar",
    figsize=(12, 6),
    color=["#2563EB", "#F59E0B"]
)

plt.title("Training Class Distribution After Balancing")
plt.ylabel("Number of Training Records")
plt.xticks(rotation=0)

plt.legend([
    "Not Subscribed",
    "Subscribed"
])

plt.tight_layout()

plt.savefig(
    "results/balancing_distribution.png",
    dpi=200
)

plt.close()


# Compare baseline and balanced models
baseline = pd.read_csv(
    "results/baseline_comparison.csv"
)

all_results = pd.concat(
    [baseline, comparison],
    ignore_index=True
)

all_results.to_csv(
    "results/validation_comparison.csv",
    index=False
)


# Select model based on validation F1
best_name = all_results.loc[
    all_results["F1"].idxmax(),
    "Model"
]

filename = best_name.lower().replace(" ", "_")

best_model = joblib.load(
    f"models/{filename}.pkl"
)

joblib.dump(
    best_model,
    "models/best_bank_model.pkl"
)

print("\nSelected Model:", best_name)

print("\nClass balancing completed successfully!")
print("Selected model saved successfully!")