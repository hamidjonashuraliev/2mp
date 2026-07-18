# Methodology

## 1. Data Preprocessing

The dataset was cleaned and prepared before model training.

Steps:

- Missing value handling
- Feature transformation
- Encoding categorical variables
- Feature scaling
- Data splitting


## 2. Train Test Split

The dataset was divided:

- Training data: 80%
- Testing data: 20%

Stratified splitting was used to maintain class distribution.


## 3. Baseline Models

Initial models were trained:

### Random Forest

Purpose:

To capture nonlinear relationships using multiple decision trees.


### XGBoost

Purpose:

Gradient boosting algorithm optimized for classification tasks.


### Gradient Boosting

Purpose:

Sequential learning of weak learners to improve prediction.


### Logistic Regression

Purpose:

Linear baseline classification model.


## 4. Hyperparameter Optimization

Important parameters analyzed:

- C
- penalty
- solver
- max_iter
- class_weight


## 5. Overfitting Analysis

Training and testing F1 scores were compared.

Cross-validation was also performed to verify model stability.


## 6. Feature Analysis

Feature contribution was analyzed using:

- Feature Importance
- SHAP Analysis


## 7. Ensemble Learning

Different ensemble strategies were compared:

### Voting

Combines predictions from multiple models.

### Stacking

Uses multiple base models with a meta learner.

### Bagging

Uses bootstrap sampling and multiple estimators.