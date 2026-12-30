import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from baseline_model import (
    features,
    numeric_features,
    categorical_features
)

model = joblib.load(
    "models/best_bank_model.pkl"
)

train = pd.read_csv(
    "datasets/train_bank.csv"
)

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["model"]


# Reference profile from original training data
transformed_train = preprocessor.transform(
    train[features]
)

reference = np.asarray(
    transformed_train.mean(axis=0)
).ravel()

coefficients = classifier.coef_[0]

reference_logit = (
    classifier.intercept_[0]
    + np.dot(reference, coefficients)
)


# Group encoded columns into original features
encoder = preprocessor.named_transformers_[
    "categorical"
]

groups = numeric_features.copy()

for feature, categories in zip(
    categorical_features,
    encoder.categories_
):

    groups.extend(
        [feature] * len(categories)
    )


# Fictional customer examples
customers = pd.DataFrame([
    {
        "age": 42,
        "job": "management",
        "marital": "married",
        "education": "tertiary",
        "default": "no",
        "balance": 3500,
        "housing": "no",
        "loan": "no",
        "contact": "cellular",
        "day": 15,
        "month": "mar",
        "campaign": 1,
        "pdays": 90,
        "previous": 2,
        "poutcome": "success"
    },
    {
        "age": 30,
        "job": "services",
        "marital": "single",
        "education": "secondary",
        "default": "no",
        "balance": 200,
        "housing": "yes",
        "loan": "yes",
        "contact": "telephone",
        "day": 20,
        "month": "jan",
        "campaign": 5,
        "pdays": -1,
        "previous": 0,
        "poutcome": "unknown"
    }
])

customers.insert(
    0,
    "Customer",
    ["Customer A", "Customer B"]
)

customers.to_csv(
    "results/example_customers.csv",
    index=False
)

summary = []
all_explanations = []


for i in range(len(customers)):

    row = customers.iloc[[i]][features]

    name = customers.iloc[i]["Customer"]

    transformed = preprocessor.transform(row)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed = np.asarray(
        transformed
    ).ravel()

    # Exact contribution relative to reference
    contributions = (
        transformed - reference
    ) * coefficients

    explanation = pd.DataFrame({
        "Feature": groups,
        "Contribution": contributions
    })

    explanation = explanation.groupby(
        "Feature",
        as_index=False
    )["Contribution"].sum()

    explanation["Absolute_Influence"] = (
        explanation["Contribution"].abs()
    )

    explanation = explanation.sort_values(
        "Absolute_Influence",
        ascending=False
    )

    score = model.predict_proba(row)[0, 1]

    prediction = model.predict(row)[0]

    reconstructed = (
        reference_logit
        + explanation["Contribution"].sum()
    )

    actual_logit = model.decision_function(row)[0]

    assert np.isclose(
        reconstructed,
        actual_logit
    )

    print("\n" + "=" * 50)
    print(name)

    print(
        "Prediction:",
        "Subscribed" if prediction == 1
        else "Not Subscribed"
    )

    print("Model Score:", round(score * 100, 2), "%")

    print("\nTop Influential Features:")
    print(
        explanation.head(5).round(4).to_string(index=False)
    )

    print("Explanation Reconstruction: Verified")

    summary.append({
        "Customer": name,
        "Model_Score_Percent": score * 100,
        "Prediction": (
            "Subscribed" if prediction == 1
            else "Not Subscribed"
        ),
        "Reference_Logit": reference_logit,
        "Final_Logit": actual_logit
    })

    explanation["Customer"] = name

    all_explanations.append(explanation)

    # Feature contribution chart
    plot_data = explanation.sort_values(
        "Contribution"
    )

    colors = [
        "seagreen" if value > 0 else "tomato"
        for value in plot_data["Contribution"]
    ]

    plt.figure(figsize=(11, 7))

    plt.barh(
        plot_data["Feature"],
        plot_data["Contribution"],
        color=colors
    )

    plt.axvline(0, color="gray")

    plt.title(
        f"Individual Prediction Explanation - {name}"
    )

    plt.xlabel(
        "Contribution to Subscription Log-Odds"
    )

    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        f"results/{filename}_explanation.png",
        dpi=200
    )

    plt.close()


pd.DataFrame(summary).to_csv(
    "results/local_explanation_summary.csv",
    index=False
)

pd.concat(
    all_explanations,
    ignore_index=True
).to_csv(
    "results/local_feature_contributions.csv",
    index=False
)

print("\nLocal explainability completed successfully!")