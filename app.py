import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

st.set_page_config(
    page_title="BankReach",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="collapsed"
)

BASE = Path(__file__).resolve().parent / "results"


def show_image(filename):
    st.image(str(BASE / filename), width="stretch")


def show_table(filename):
    st.dataframe(
        pd.read_csv(BASE / filename),
        hide_index=True
    )


# Header
st.title("🏦 BankReach")

st.header(
    "Customer Response Prediction Using "
    "Imbalanced and Explainable Machine Learning"
)

st.caption(
    "Machine Learning Internship | Task 11 | "
    "Voidmain Technologies"
)

st.divider()


# 1. Overview
st.header("1. Project Overview")

st.write(
    "BankReach explores bank customer subscription "
    "patterns, addresses class imbalance and explains "
    "individual machine learning predictions."
)

a, b, c, d = st.columns(4)

a.metric("Total Records", "45,211")
b.metric("Subscribed", "5,289")
c.metric("Not Subscribed", "39,922")
d.metric("Imbalance Ratio", "7.55 : 1")

st.info(
    "Dataset: UCI Bank Marketing — historical "
    "Portuguese bank campaign records."
)

st.divider()


# 2. Class imbalance
st.header("2. Understanding Class Imbalance")

show_image("class_distribution.png")
show_image("imbalance_percentage.png")

st.warning(
    "A model predicting every customer as not "
    "subscribed can achieve approximately 88% "
    "accuracy without identifying any subscribers."
)

st.divider()


# 3. Exploratory data analysis
st.header("3. Customer Subscription Analysis")

st.subheader("Subscription by Occupation")
show_image("job_subscription_rate.png")

st.subheader("Previous Campaign Outcome")
show_image("previous_campaign_outcome.png")

st.subheader("Contact Method")
show_image("contact_subscription_rate.png")

st.caption(
    "These patterns represent historical associations, "
    "not causal relationships."
)

st.divider()


# 4. Data splitting
st.header("4. Data Preparation and Splitting")

a, b, c = st.columns(3)

a.metric("Training", "27,126")
b.metric("Validation", "9,042")
c.metric("Testing", "9,043")

st.success(
    "Call duration excluded to reduce data leakage. "
    "Resampling applied only to training data."
)

st.divider()


# 5. Baseline models
st.header("5. Baseline Model Performance")

show_table("baseline_comparison.csv")

st.write(
    "The baseline Logistic Regression model has "
    "high accuracy but fails to detect many "
    "minority-class customers."
)

st.divider()


# 6. Class balancing methods
st.header("6. Class Balancing Techniques")

a, b, c = st.columns(3)

with a:
    st.subheader("⚖️ Class Weighting")
    st.write(
        "Increases the importance of minority-class "
        "records without changing their number."
    )

with b:
    st.subheader("➕ Oversampling")
    st.write(
        "Increases the number of minority-class "
        "training records."
    )

with c:
    st.subheader("➖ Undersampling")
    st.write(
        "Reduces the number of majority-class "
        "training records."
    )

show_image("balancing_distribution.png")
show_table("balancing_distribution.csv")

st.subheader("Validation Comparison")
show_table("balancing_comparison.csv")

st.success(
    "Oversampling was selected using "
    "the validation F1 score."
)

st.divider()


# 7. Final evaluation
st.header("7. Final Model Evaluation")

a, b, c, d = st.columns(4)

a.metric("Accuracy", "74.46%")
b.metric("Precision", "25.99%")
c.metric("Recall", "63.50%", "+44.97 pp")
d.metric("F1 Score", "36.89%", "+8.38 pp")

comparison = pd.read_csv(
    BASE / "final_model_comparison.csv"
)

st.dataframe(comparison, hide_index=True)

metric = st.selectbox(
    "Select an evaluation metric",
    [
        "Recall",
        "F1",
        "Precision",
        "Accuracy",
        "Balanced_Accuracy",
        "Average_Precision",
        "ROC_AUC"
    ]
)

fig = px.bar(
    comparison.sort_values(metric),
    x=metric,
    y="Model",
    orientation="h",
    color="Model",
    text_auto=".3f"
)

fig.update_layout(
    height=450,
    showlegend=False,
    xaxis_title=metric.replace("_", " "),
    yaxis_title=""
)

st.plotly_chart(fig)

st.subheader("Baseline Confusion Matrix")
show_image("logistic_regression_confusion.png")

st.subheader("Oversampling Confusion Matrix")
show_image("oversampling_confusion.png")

st.subheader("Precision-Recall Curve")
show_image("precision_recall_curve.png")

st.subheader("ROC Curve")
show_image("roc_curve.png")

st.caption(
    "Balancing improves recall at the expense of "
    "precision and accuracy."
)

st.divider()


# 8. Global explainability
st.header("8. Global Explainable Machine Learning")

st.write(
    "Permutation feature importance identifies "
    "which features contribute most to predictive "
    "performance."
)

show_image("feature_importance.png")

importance = pd.read_csv(
    BASE / "feature_importance.csv"
)

st.dataframe(importance, hide_index=True)

st.subheader("Positive and Negative Model Coefficients")

show_image("model_coefficients.png")

st.info(
    "Previous campaign outcome is the most "
    "influential feature in the selected model."
)

st.divider()


# 9. Local explainability
st.header("9. Individual Customer Prediction Explanation")

st.write(
    "Explore two fictional customer profiles and "
    "understand why the selected model makes "
    "different predictions."
)

summary = pd.read_csv(
    BASE / "local_explanation_summary.csv"
)

customers = pd.read_csv(
    BASE / "example_customers.csv"
)

selected = st.radio(
    "Choose a customer",
    summary["Customer"].tolist(),
    horizontal=True
)

record = summary[
    summary["Customer"] == selected
].iloc[0]

a, b = st.columns(2)

a.metric(
    "Model Score",
    f"{record['Model_Score_Percent']:.2f}%"
)

b.metric(
    "Predicted Response",
    record["Prediction"]
)

st.subheader("Customer Profile")

profile = customers[
    customers["Customer"] == selected
].drop(columns="Customer")

st.dataframe(
    profile.T.rename(columns={
        profile.index[0]: "Value"
    })
)

st.subheader("Why This Prediction?")

filename = selected.lower().replace(" ", "_")

show_image(f"{filename}_explanation.png")

contributions = pd.read_csv(
    BASE / "local_feature_contributions.csv"
)

st.dataframe(
    contributions[
        contributions["Customer"] == selected
    ],
    hide_index=True
)

st.success(
    "Exact feature contribution reconstruction verified."
)

st.caption(
    "Green bars increase the model score. "
    "Red bars decrease it relative to the reference."
)

st.warning(
    "These are fictional examples. Oversampled "
    "model scores are not calibrated real-world "
    "subscription probabilities."
)

st.divider()


# 10. Conclusion
st.header("10. Conclusion")

st.write("""
- Identified significant class imbalance.
- Applied three class balancing techniques.
- Improved minority-class recall and F1 score.
- Explained overall model behaviour.
- Explained individual predictions.
- Saved the selected preprocessing and model pipeline.
""")

st.warning(
    "The selected model has limited precision and "
    "may produce many false positives. The historical "
    "dataset does not represent current Indian "
    "banking customers. This is an educational "
    "prototype, not a banking decision system."
)

st.divider()

st.header("Dataset Source")

st.markdown(
    "[UCI Bank Marketing Dataset]"
    "(https://archive.ics.uci.edu/dataset/222/bank)"
)

st.caption(
    "Moro, Rita and Cortez | CC BY 4.0"
)

st.caption("Developed by Madduluri Lokesh Kumar")