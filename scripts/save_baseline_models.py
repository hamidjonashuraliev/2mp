import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import f1_score
from xgboost import XGBClassifier


# ==========================================
# Paths
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

DATA_PATH = os.path.join(
    BASE_DIR,
    "Data",
    "Preprocessed_Data",
    "clean_data.csv"
)

MODELS_DIR = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(MODELS_DIR, exist_ok=True)


# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv(DATA_PATH)

print("Dataset Shape:", df.shape)


# ==========================================
# Features and Target
# ==========================================

X = df.drop(
    "ai_transformation_success",
    axis=1
)

y = df["ai_transformation_success"]


# ==========================================
# Train Test Split
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# Random Forest
# ==========================================

print("\nTraining Random Forest...")

rf_model = RandomForestClassifier(
     n_estimators=100,
    max_depth=10,
    n_jobs=-1,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)

rf_f1 = f1_score(
    y_test,
    rf_pred,
    average="weighted"
)

joblib.dump(
    rf_model,
    os.path.join(
        MODELS_DIR,
        "random_forest_baseline.pkl"
    )
)

print("Random Forest Saved")
print("Random Forest F1:", rf_f1)


# ==========================================
# XGBoost
# ==========================================

print("\nTraining XGBoost...")

xgb_model = XGBClassifier(
    n_estimators=100,
    max_depth=5,
    learning_rate=0.1,
    n_jobs=-1,
    random_state=42,
    eval_metric="mlogloss"
)

xgb_model.fit(X_train, y_train)

xgb_pred = xgb_model.predict(X_test)

xgb_f1 = f1_score(
    y_test,
    xgb_pred,
    average="weighted"
)

joblib.dump(
    xgb_model,
    os.path.join(
        MODELS_DIR,
        "xgboost_baseline.pkl"
    )
)

print("XGBoost Saved")
print("XGBoost F1:", xgb_f1)


# ==========================================
# Gradient Boosting
# ==========================================

print("\nTraining Gradient Boosting...")

gb_model = GradientBoostingClassifier(
    n_estimators=100,
    max_depth=3,
    random_state=42
)

gb_model.fit(X_train, y_train)

gb_pred = gb_model.predict(X_test)

gb_f1 = f1_score(
    y_test,
    gb_pred,
    average="weighted"
)

joblib.dump(
    gb_model,
    os.path.join(
        MODELS_DIR,
        "gradient_boosting_baseline.pkl"
    )
)

print("Gradient Boosting Saved")
print("Gradient Boosting F1:", gb_f1)


# ==========================================
# Summary
# ==========================================

print("\n========== Baseline Models ==========")
print(f"Random Forest F1      : {rf_f1:.6f}")
print(f"XGBoost F1            : {xgb_f1:.6f}")
print(f"Gradient Boosting F1  : {gb_f1:.6f}")

print("\nAll baseline models have been trained and saved successfully.")