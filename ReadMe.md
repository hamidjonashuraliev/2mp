# AI Workforce Transformation Classification Project

## Overview

This project focuses on predicting AI transformation success using machine learning classification algorithms.

The main objective is to build a complete machine learning pipeline including data preprocessing, model training, optimization, feature analysis, and ensemble learning.

---

# Dataset

## AI Workforce Transformation Dataset

Dataset information:

- Samples: 199,998
- Features: 40
- Target: `ai_transformation_success`

The target variable represents the success status of AI transformation.

---

# Project Structure


2mp/

├── Data/
│ ├── Raw_Data/
│ ├── Clean_Data/
│ └── Preprocessed_Data/
│
├── Analysis/
│ ├── EDA/
│ ├── Feature Analysis/
│ └── Hyperparameter Analysis/
│
├── models/
│ ├── Baseline Models
│ ├── Ensemble Models
│ └── final_model.pkl
│
├── scripts/
│ ├── save_baseline_models.py
│ ├── voting_ensemble.py
│ ├── stacking_ensemble.py
│ ├── bagging_ensemble.py
│ ├── ensemble_comparison.py
│ └── final_model.py
│
├── Visuals/
│ ├── EDA/
│ ├── Feature_Analysis/
│ ├── Model_Performance/
│ └── Ensemble/
│
├── Reports/
│ ├── project_overview.md
│ ├── methodology.md
│ ├── model_results.md
│ └── final_report.md
│
└── README.md


---

# Machine Learning Pipeline

## 1. Data Processing

Steps:

- Data cleaning
- Missing value handling
- Encoding
- Feature scaling
- Train/Test splitting


## 2. Exploratory Data Analysis

Performed analysis:

- Target distribution
- Feature relationship analysis
- Correlation analysis


## 3. Classification Models

The following models were trained:

- Logistic Regression
- Random Forest
- XGBoost
- Gradient Boosting
- Support Vector Classifier


## 4. Hyperparameter Optimization

Important parameters:

- C
- penalty
- solver
- max_iter
- class_weight


## 5. Model Evaluation

Evaluation metrics:

- F1 Score
- Cross Validation
- Confusion Matrix


---

# Feature Analysis

Feature importance was analyzed using:

- Feature Importance
- SHAP Explainability


These methods were used to understand the contribution of each feature to predictions.

---

# Ensemble Learning

Three ensemble approaches were implemented.

## Voting Ensemble

Methods:

- Hard Voting
- Soft Voting


Results:

| Model | F1 Score |
|---|---:|
| Hard Voting | 0.972428 |
| Soft Voting | 0.985998 |


---

## Stacking Ensemble

Stacking combines multiple base models with a meta learner.

Result:

| Model | F1 Score |
|---|---:|
| Stacking | 0.997950 |


---

## Bagging Ensemble

Bagging uses bootstrap sampling and multiple estimators.

Result:

| Model | F1 Score |
|---|---:|
| Bagging | 0.961241 |


---

# Final Model

The best performing model:

## Stacking Ensemble

Final F1 Score:


0.997950


Saved model:


models/final_model.pkl


---

# Results Comparison

| Model | F1 Score |
|---|---:|
| Random Forest | 0.922211 |
| XGBoost | 0.971962 |
| Gradient Boosting | 0.962406 |
| Hard Voting | 0.972428 |
| Soft Voting | 0.985998 |
| Stacking | 0.997950 |
| Bagging | 0.961241 |

---

# Technologies Used

Programming Language:

- Python 3.11


Libraries:

- pandas
- numpy
- scikit-learn
- xgboost
- matplotlib
- shap
- plotly
- joblib


---

# How to Run

## Create environment

```bash
python -m venv my2env

Activate:

Windows:

my2env\Scripts\activate

Install packages:

pip install -r requirements.txt

Run baseline models:

python scripts/save_baseline_models.py

Run ensemble models:

python scripts/voting_ensemble.py

python scripts/stacking_ensemble.py

python scripts/bagging_ensemble.py

Create final model:

python scripts/final_model.py
Conclusion

This project demonstrates a complete machine learning workflow for AI transformation prediction.

The Stacking Ensemble model achieved the highest performance and was selected as the final model.

The final pipeline provides:

Data processing
Model comparison
Explainable AI analysis
Ensemble optimization
Final model deployment readiness