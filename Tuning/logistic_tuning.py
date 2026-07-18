import os
import pandas as pd

from sklearn.model_selection import train_test_split, RandomizedSearchCV

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)


# =========================
# PATH
# =========================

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


RESULT_DIR = os.path.join(
    BASE_DIR,
    "results",
    "tuning"
)


os.makedirs(
    RESULT_DIR,
    exist_ok=True
)


# =========================
# LOAD DATA
# =========================

df = pd.read_csv(DATA_PATH)


TARGET = "ai_transformation_success"


X = df.drop(
    TARGET,
    axis=1
)


y = df[TARGET]



# =========================
# SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42,

    stratify=y

)



# =========================
# MODEL
# =========================

model = LogisticRegression(
    multi_class="multinomial"
)



# =========================
# PARAMETERS
# =========================

params = {


    "C": [
        0.01,
        0.1,
        1,
        10,
        100
    ],


    "solver": [

        "lbfgs",
        "newton-cg"

    ],


    "max_iter": [

        500,
        1000,
        2000

    ]

}



# =========================
# SEARCH
# =========================


search = RandomizedSearchCV(

    model,

    params,

    n_iter=10,

    scoring="f1_macro",

    cv=3,

    n_jobs=-1,

    random_state=42

)



print("Tuning started...")


search.fit(

    X_train,

    y_train

)



# =========================
# RESULT
# =========================


print("\nBest Parameters:")

print(
    search.best_params_
)


best_model = search.best_estimator_



prediction = best_model.predict(

    X_test

)



print("\nAccuracy:")

print(
    accuracy_score(
        y_test,
        prediction
    )
)


print("\nF1 Macro:")

print(
    f1_score(
        y_test,
        prediction,
        average="macro"
    )
)


print(
    classification_report(
        y_test,
        prediction
    )
)



pd.DataFrame(
    search.cv_results_
).to_csv(

    os.path.join(
        RESULT_DIR,
        "logistic_tuning_results.csv"
    ),

    index=False

)


print("\nFinished")


import joblib


MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "logistic_regression_best.pkl"
)


joblib.dump(
    best_model,
    MODEL_PATH
)


print("Model saved:")
print(MODEL_PATH)