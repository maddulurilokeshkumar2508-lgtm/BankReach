import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.inspection import permutation_importance

from baseline_model import features


# Load selected model
model = joblib.load(
    "models/best_bank_model.pkl"
)

validation = pd.read_csv(
    "datasets/validation_bank.csv"
)

X = validation[features]
y = validation["Subscribed"]


# 1. Permutation Feature Importance
print("Calculating Permutation Feature Importance...")

importance = permutation_importance(
    model,
    X,
    y,
    scoring="average_precision",
    n_repeats=5,
    random_state=42,
    n_jobs=2
)

importance_df = pd.DataFrame({
    "Feature": features,
    "Importance": importance.importances_mean,
    "Standard_Deviation": importance.importances_std
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

print("\nGlobal Feature Importance:")
print(
    importance_df.round(4).to_string(index=False)
)

importance_df.to_csv(
    "results/feature_importance.csv",
    index=False
)


# 2. Feature importance graph
plot_data = importance_df.sort_values("Importance")

plt.figure(figsize=(11, 7))

plt.barh(
    plot_data["Feature"],
    plot_data["Importance"],
    xerr=plot_data["Standard_Deviation"],
    color="#0D9488"
)

plt.axvline(0, color="gray", linewidth=1)

plt.title("Global Feature Importance")
plt.xlabel("Decrease in Average Precision")
plt.tight_layout()

plt.savefig(
    "results/feature_importance.png",
    dpi=200
)

plt.close()


# 3. Logistic Regression coefficients
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["model"]

feature_names = preprocessor.get_feature_names_out()

coefficients = pd.DataFrame({
    "Feature": feature_names,
    "Coefficient": classifier.coef_[0]
})

coefficients["Absolute_Influence"] = (
    coefficients["Coefficient"].abs()
)

coefficients = coefficients.sort_values(
    "Absolute_Influence",
    ascending=False
)

coefficients.to_csv(
    "results/model_coefficients.csv",
    index=False
)

print("\nTop 10 Model Coefficients:")
print(
    coefficients.head(10).round(4).to_string(index=False)
)


# 4. Positive and negative coefficients
top = coefficients.head(15).sort_values(
    "Coefficient"
)

colors = [
    "seagreen" if value > 0 else "tomato"
    for value in top["Coefficient"]
]

plt.figure(figsize=(12, 8))

plt.barh(
    top["Feature"],
    top["Coefficient"],
    color=colors
)

plt.axvline(0, color="gray", linewidth=1)

plt.title("Positive and Negative Model Coefficients")
plt.xlabel("Effect on Model Log-Odds")
plt.tight_layout()

plt.savefig(
    "results/model_coefficients.png",
    dpi=200
)

plt.close()

print("\nGlobal explainability completed successfully!")
print("2 graphs and 2 CSV files saved.")