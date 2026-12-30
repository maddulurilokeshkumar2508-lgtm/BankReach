import pandas as pd
import joblib
import time

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    roc_auc_score
)

from imblearn.pipeline import Pipeline


# Define input features
numeric_features = [
    "age",
    "balance",
    "day",
    "campaign",
    "pdays",
    "previous"
]

categorical_features = [
    "job",
    "marital",
    "education",
    "default",
    "housing",
    "loan",
    "contact",
    "month",
    "poutcome"
]

features = numeric_features + categorical_features


# Reusable preprocessing and model pipeline
def build_pipeline(model, sampler=None):

    preprocessor = ColumnTransformer([
        (
            "numeric",
            StandardScaler(),
            numeric_features
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        )
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        (
            "sampler",
            sampler if sampler is not None
            else "passthrough"
        ),
        ("model", model)
    ])


# Reusable evaluation function
def evaluate(model, X, y, name):

    predictions = model.predict(X)
    probabilities = model.predict_proba(X)[:, 1]

    return {
        "Model": name,
        "Accuracy": accuracy_score(
            y, predictions
        ),
        "Balanced_Accuracy": balanced_accuracy_score(
            y, predictions
        ),
        "Precision": precision_score(
            y, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y, predictions, zero_division=0
        ),
        "F1": f1_score(
            y, predictions, zero_division=0
        ),
        "Average_Precision": average_precision_score(
            y, probabilities
        ),
        "ROC_AUC": roc_auc_score(
            y, probabilities
        )
    }


if __name__ == "__main__":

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

    models = {
        "Dummy Classifier": DummyClassifier(
            strategy="most_frequent"
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=3000,
            random_state=42
        )
    }

    results = []

    for name, model in models.items():

        pipeline = build_pipeline(model)

        start = time.perf_counter()

        pipeline.fit(X_train, y_train)

        training_time = time.perf_counter() - start

        scores = evaluate(
            pipeline, X_val, y_val, name
        )

        scores["Training_Time"] = training_time

        results.append(scores)

        filename = name.lower().replace(" ", "_")

        joblib.dump(
            pipeline,
            f"models/{filename}.pkl"
        )

    comparison = pd.DataFrame(results)

    print("\nBaseline Validation Results:")
    print(
        comparison.round(4).to_string(index=False)
    )

    comparison.to_csv(
        "results/baseline_comparison.csv",
        index=False
    )

    print("\nBaseline model training completed!")