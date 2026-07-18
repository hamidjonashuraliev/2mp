import os
import joblib
import pandas as pd

from sklearn.ensemble import VotingClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split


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


# ==========================================
# Load Dataset
# ==========================================

df = pd.read_csv(DATA_PATH)

print("Dataset Shape:", df.shape)


# ==========================================
# Features / Target
# ==========================================

X = df.drop(
    "ai_transformation_success",
    axis=1
)


y = df[
    "ai_transformation_success"
]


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
# Load Saved Models
# ==========================================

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
# Hard Voting
# ==========================================

print("\nTraining Hard Voting...")


hard_voting_model = VotingClassifier(
    estimators=[
        ("lr", lr_model),
        ("rf", rf_model),
        ("xgb", xgb_model),
        ("gb", gb_model)
    ],
    voting="hard"
)


hard_voting_model.fit(
    X_train,
    y_train
)


hard_pred = hard_voting_model.predict(
    X_test
)


hard_f1 = f1_score(
    y_test,
    hard_pred,
    average="weighted"
)


print("Hard Voting F1:", hard_f1)



# ==========================================
# Soft Voting
# ==========================================

print("\nTraining Soft Voting...")


soft_voting_model = VotingClassifier(
    estimators=[
        ("lr", lr_model),
        ("rf", rf_model),
        ("xgb", xgb_model),
        ("gb", gb_model)
    ],
    voting="soft"
)


soft_voting_model.fit(
    X_train,
    y_train
)


soft_pred = soft_voting_model.predict(
    X_test
)


soft_f1 = f1_score(
    y_test,
    soft_pred,
    average="weighted"
)


print("Soft Voting F1:", soft_f1)



# ==========================================
# Select Best Voting Model
# ==========================================

if soft_f1 >= hard_f1:

    best_voting_model = soft_voting_model
    best_type = "Soft Voting"
    best_score = soft_f1

else:

    best_voting_model = hard_voting_model
    best_type = "Hard Voting"
    best_score = hard_f1



# ==========================================
# Save Best Voting Model
# ==========================================

joblib.dump(
    best_voting_model,
    os.path.join(
        MODELS_DIR,
        "voting_best.pkl"
    )
)



# ==========================================
# Final Result
# ==========================================

print("\n========== Voting Result ==========")
print("Best Voting Type:", best_type)
print("Best F1 Score:", best_score)

print("Voting Model Saved Successfully")



import matplotlib.pyplot as plt


RESULT_DIR = os.path.join(
    BASE_DIR,
    "results",
    "ensemble"
)

os.makedirs(
    RESULT_DIR,
    exist_ok=True
)


plt.figure(figsize=(6,4))

plt.bar(
    ["Hard Voting", "Soft Voting"],
    [
        hard_f1,
        soft_f1
    ]
)

plt.ylabel("F1 Score")
plt.title("Voting Ensemble Performance")

plt.ylim(0,1)

plt.savefig(
    os.path.join(
        RESULT_DIR,
        "voting_result.png"
    ),
    dpi=300,
    bbox_inches="tight"
)

plt.close()


print("Voting Result Image Saved")