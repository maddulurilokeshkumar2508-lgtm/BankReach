# BankReach

## Customer Response Prediction Using Imbalanced and Explainable Machine Learning

Machine Learning Internship | Task 11 | Voidmain Technologies

## Objective

To predict bank customer subscription responses, handle
class imbalance and explain machine learning predictions.

## Dataset

- Source: UCI Bank Marketing Dataset
- Records: 45,211
- Subscribed: 5,289
- Not subscribed: 39,922
- Imbalance ratio: 7.55:1
- License: CC BY 4.0

Source:
https://archive.ics.uci.edu/dataset/222/bank

## Machine Learning Techniques

- Logistic Regression baseline
- Class weighting
- Random oversampling
- Random undersampling
- Data preprocessing pipelines
- Data leakage prevention
- Precision-recall evaluation
- ROC curve analysis

## Final Test Results

| Model | Accuracy | Recall | F1 Score |
|---|---:|---:|---:|
| Dummy Classifier | 88.25% | 0.00% | 0.00% |
| Logistic Regression | 89.07% | 18.53% | 28.51% |
| Class Weighting | 74.74% | 63.59% | 37.18% |
| Oversampling | 74.46% | 63.50% | 36.89% |
| Undersampling | 74.38% | 65.29% | 37.46% |

Oversampling was selected based on validation F1 score.

## Explainable Machine Learning

- Permutation Feature Importance
- Logistic Regression coefficient analysis
- Exact individual feature contribution explanations
- Prediction explanation reconstruction verification

## Project Execution

Install dependencies:

```bash
pip install -r requirements.txt
```

Download and extract bank-full.csv from the UCI
Bank Marketing dataset into the datasets folder.

Create datasets, results and models folders if needed.

Run the programs in order:

```bash
python inspect_dataset.py
python clean_dataset.py
python imbalance_analysis.py
python split_dataset.py
python baseline_model.py
python balancing_models.py
python evaluate_models.py
python feature_importance.py
python explain_predictions.py
```

Launch the dashboard:

```bash
python -m streamlit run app.py
```

## Limitations

- The dataset contains historical Portuguese banking data.
- Call duration was excluded to prevent data leakage.
- Balancing improves recall but reduces precision.
- Undersampling achieved slightly higher test F1, but
  Oversampling was selected using validation results.
- Model scores are not calibrated subscription probabilities.
- Feature importance does not establish causation.
- The dataset split does not establish future campaign performance.
- This is an educational prototype, not a production banking system.

## Developed By

Madduluri Lokesh Kumar