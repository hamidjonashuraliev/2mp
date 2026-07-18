import os
import joblib
import pandas as pd


from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier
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

print("\nTraining Bagging Ensemble...")


bagging_model = BaggingClassifier(
    estimator=DecisionTreeClassifier(),
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)


bagging_model.fit(
    X_train,
    y_train
)

bagging_pred = bagging_model.predict(
    X_test
)


bagging_f1 = f1_score(
    y_test,
    bagging_pred,
    average="weighted"
)


print(
    "Bagging F1:",
    bagging_f1
)

joblib.dump(
    bagging_model,
    os.path.join(
        MODELS_DIR,
        "bagging_best.pkl"
    )
)


print("Bagging Model Saved Successfully")




import matplotlib.pyplot as plt


# ==========================================
# Save Bagging Result Image
# ==========================================

plt.figure(figsize=(6,4))

plt.bar(
    ["Bagging"],
    [bagging_f1]
)

plt.ylabel("F1 Score")
plt.title("Bagging Ensemble Performance")

plt.ylim(0,1)


RESULT_DIR = os.path.join(
    BASE_DIR,
    "results",
    "ensemble"
)


os.makedirs(
    RESULT_DIR,
    exist_ok=True
)


plt.savefig(
    os.path.join(
        RESULT_DIR,
        "bagging_result.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.close()


print("Bagging Result Image Saved")