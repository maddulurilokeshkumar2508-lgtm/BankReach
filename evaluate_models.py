import pandas as pd
import matplotlib.pyplot as plt
import joblib
import json

from sklearn.metrics import (
    classification_report,
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay
)

from baseline_model import evaluate, features


test = pd.read_csv(
    "datasets/test_bank.csv"
)

X_test = test[features]
y_test = test["Subscribed"]

names = [
    "Dummy Classifier",
    "Logistic Regression",
    "Class Weighting",
    "Oversampling",
    "Undersampling"
]

validation = pd.read_csv(
    "results/validation_comparison.csv"
)

best_name = validation.loc[
    validation["F1"].idxmax(),
    "Model"
]

results = []

pr_fig, pr_ax = plt.subplots(figsize=(10, 7))
roc_fig, roc_ax = plt.subplots(figsize=(10, 7))


for name in names:

    filename = name.lower().replace(" ", "_")

    model = joblib.load(
        f"models/{filename}.pkl"
    )

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    results.append(
        evaluate(model, X_test, y_test, name)
    )

    # Precision-recall curve
    PrecisionRecallDisplay.from_predictions(
        y_test,
        probabilities,
        name=name,
        ax=pr_ax
    )

    # ROC curve
    RocCurveDisplay.from_predictions(
        y_test,
        probabilities,
        name=name,
        ax=roc_ax
    )

    # Confusion matrices
    if name in ["Logistic Regression", best_name]:

        display = ConfusionMatrixDisplay.from_predictions(
            y_test,
            predictions,
            labels=[0, 1],
            display_labels=[
                "Not Subscribed",
                "Subscribed"
            ],
            cmap="Blues",
            xticks_rotation="horizontal"
        )

        display.ax_.set_title(name)
        display.figure_.tight_layout()

        display.figure_.savefig(
            f"results/{filename}_confusion.png",
            dpi=200
        )

        plt.close(display.figure_)


# Save precision-recall curve
pr_ax.set_title("Precision-Recall Comparison")
pr_fig.tight_layout()

pr_fig.savefig(
    "results/precision_recall_curve.png",
    dpi=200
)

plt.close(pr_fig)


# Save ROC curve
roc_ax.set_title("ROC Curve Comparison")
roc_fig.tight_layout()

roc_fig.savefig(
    "results/roc_curve.png",
    dpi=200
)

plt.close(roc_fig)


# Final model comparison
comparison = pd.DataFrame(results)

comparison.to_csv(
    "results/final_model_comparison.csv",
    index=False
)

print("\nFinal Test Model Comparison:")
print(
    comparison.round(4).to_string(index=False)
)


# Performance comparison graph
comparison.set_index("Model")[
    [
        "Balanced_Accuracy",
        "Precision",
        "Recall",
        "F1"
    ]
].plot(
    kind="barh",
    figsize=(12, 8),
    color=[
        "#2563EB",
        "#10B981",
        "#F59E0B",
        "#8B5CF6"
    ]
)

plt.title("Final Model Performance Comparison")
plt.xlabel("Score")
plt.tight_layout()

plt.savefig(
    "results/final_model_comparison.png",
    dpi=200
)

plt.close()


# Selected model classification report
best_model = joblib.load(
    "models/best_bank_model.pkl"
)

predictions = best_model.predict(X_test)

print("\nSelected Model:", best_name)

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))

report = classification_report(
    y_test,
    predictions,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).T.to_csv(
    "results/classification_report.csv"
)

with open(
    "results/selected_model.json",
    "w"
) as file:

    json.dump({
        "model": best_name,
        "features": features,
        "decision_threshold": 0.5,
        "selection_metric": "Validation F1"
    }, file, indent=4)

print("\nFinal evaluation completed successfully!")