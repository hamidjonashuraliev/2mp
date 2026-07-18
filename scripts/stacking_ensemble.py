import os
import joblib
import pandas as pd


from sklearn.ensemble import StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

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

df = pd.read_csv(DATA_PATH)

print("Dataset Shape:", df.shape)

X = df.drop(
    "ai_transformation_success",
    axis=1
)


y = df[
    "ai_transformation_success"
]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


lr_model = joblib.load(
    os.path.join(
        MODELS_DIR,
        "logistic_regression_best.pkl"
    )
)


rf_model = joblib.load(
    os.path.join(
        MODELS_DIR,
        "random_forest_baseline.pkl"
    )
)


xgb_model = joblib.load(
    os.path.join(
        MODELS_DIR,
        "xgboost_baseline.pkl"
    )
)


gb_model = joblib.load(
    os.path.join(
        MODELS_DIR,
        "gradient_boosting_baseline.pkl"
    )
)

# ==========================================
# Stacking Ensemble
# ==========================================

print("\nTraining Stacking Ensemble...")


stacking_model = StackingClassifier(
    estimators=[
        ("lr", lr_model),
        ("rf", rf_model),
        ("xgb", xgb_model),
        ("gb", gb_model)
    ],
    final_estimator=LogisticRegression(
        max_iter=1000
    ),
    cv=5,
    n_jobs=-1
)


stacking_model.fit(
    X_train,
    y_train
)

# ==========================================
# Evaluation
# ==========================================

stacking_pred = stacking_model.predict(
    X_test
)


stacking_f1 = f1_score(
    y_test,
    stacking_pred,
    average="weighted"
)


print(
    "Stacking F1:",
    stacking_f1
)

# ==========================================
# Save Model
# ==========================================

joblib.dump(
    stacking_model,
    os.path.join(
        MODELS_DIR,
        "stacking_best.pkl"
    )
)


print("Stacking Model Saved Successfully")