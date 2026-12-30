
# Employee Attrition Prediction using Stacking Classifier

> **Data Science Masterclass — Project 10**

Multi-level classification ensemble predicting employee attrition via **`StackingClassifier`**: 5-fold out-of-fold probabilities from `RandomForest`, `GradientBoosting`, `XGBoost`, and `MLPClassifier` are combined by a `LogisticRegression` meta-learner.

## Dataset Overview
- **File:** `data/employee_attrition_stacking.csv` (2,500 employees, 15 features)
- **Attrition Rate:** 24.00%

## Verified Model Comparison

| Model | Accuracy | Precision | Recall | F1 Score | Test ROC-AUC | PR-AUC | 5-Fold CV ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| **StackingClassifier (`LogReg` meta)** | **0.8260** | **0.6854** | **0.5083** | **0.5837** | **0.8397** | **0.6702** | **0.8587** |
| XGBoost | 0.8200 | 0.6667 | 0.5000 | 0.5714 | 0.8405 | 0.6668 | 0.8575 |
| MLP | 0.8320 | 0.7045 | 0.5167 | 0.5962 | 0.8377 | 0.6561 | 0.8512 |
| GradientBoosting | 0.8140 | 0.6627 | 0.4583 | 0.5419 | 0.8339 | 0.6584 | 0.8525 |
| RandomForest | 0.8040 | 0.6486 | 0.4000 | 0.4948 | 0.8102 | 0.6360 | 0.8354 |

- **Learned Meta-Learner Coefficients:** `XGBoost = 2.2977`, `RandomForest = 1.5609`, `MLP = 1.4160`, `GradientBoosting = 0.9908`
- **Optimal F1 Decision Threshold:** `0.431`

## Visualizations

![Stacking ROC and Meta Weights](outputs/stacking_roc_and_weights.png)
![Stacking Confusion Matrix and AUC](outputs/stacking_confusion_and_auc.png)

## Project Structure

```text
├── data/employee_attrition_stacking.csv
├── notebooks/employee_attrition_stacking_classifier.ipynb
├── outputs/
│   ├── metrics.json
│   ├── model_comparison.csv
│   ├── meta_learner_weights.csv
│   └── *.png
├── src/
│   ├── generate_data.py
│   └── train.py
├── tests/test_pipeline.py
└── requirements.txt
```

## Quickstart

```bash
pip install -r requirements.txt
python -m src.train
python -m pytest -v
```
