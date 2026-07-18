import os
import time
import pandas as pd


# =========================
# SKLEARN
# =========================

from sklearn.model_selection import train_test_split


from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)


# =========================
# ALGORITHMS
# =========================

from sklearn.linear_model import (
    LogisticRegression,
    RidgeClassifier
)

from sklearn.tree import (
    DecisionTreeClassifier
)

from sklearn.ensemble import (
    RandomForestClassifier
)

from sklearn.svm import (
    SVC,
    LinearSVC
)

from sklearn.neighbors import (
    KNeighborsClassifier
)

from sklearn.naive_bayes import (
    GaussianNB
)

from xgboost import XGBClassifier

from tabulate import tabulate





# ==================================
# PROJECT PATH
# ==================================


BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)



# ==================================
# DATA PATH
# ==================================


DATA_PATH = os.path.join(
    BASE_DIR,
    "Data",
    "Preprocessed_Data",
    "clean_data.csv"
)




# ==================================
# RESULT PATH
# ==================================


RESULT_DIR = os.path.join(
    BASE_DIR,
    "results",
    "base_train_model"
)


os.makedirs(
    RESULT_DIR,
    exist_ok=True
)





# ==================================
# LOAD DATA
# ==================================


print("\nLoading dataset...")


df = pd.read_csv(
    DATA_PATH
)


print("\nDataset shape:")
print(df.shape)





# ==================================
# FEATURE TARGET
# ==================================


TARGET = "ai_transformation_success"



X = df.drop(
    TARGET,
    axis=1
)


y = df[TARGET]






# ==================================
# TRAIN TEST SPLIT
# ==================================


print("\nTrain test split...")


X_train, X_test, y_train, y_test = train_test_split(

    X,

    y,

    test_size=0.2,

    random_state=42,

    stratify=y

)



print(
    "Train:",
    X_train.shape
)


print(
    "Test:",
    X_test.shape
)







# ==================================
# MODELS
# ==================================


models = {


    "Logistic Regression":

        LogisticRegression(
            max_iter=1000
        ),



    "Ridge Classifier":

        RidgeClassifier(),



    "Decision Tree":

        DecisionTreeClassifier(
            random_state=42
        ),



    "Random Forest":

        RandomForestClassifier(

            n_estimators=100,

            random_state=42,

            n_jobs=-1

        ),



    "XGBoost":

        XGBClassifier(

            random_state=42,

            eval_metric="logloss"

        ),



    "SVC":

        SVC(),



    "Linear SVC":

        LinearSVC(

            max_iter=5000

        ),



    "KNN":

        KNeighborsClassifier(

            n_neighbors=5

        ),



    "Gaussian NB":

        GaussianNB()

}








# ==================================
# TRAINING
# ==================================


results = []



print("\n================================")
print("BASE MODEL TRAINING START")
print("================================")




for name, model in models.items():


    print(
        f"\nTraining: {name}"
    )



    start = time.time()



    model.fit(

        X_train,

        y_train

    )



    prediction = model.predict(

        X_test

    )



    end = time.time()



    train_time = round(

        end-start,

        2

    )



    accuracy = accuracy_score(

        y_test,

        prediction

    )



    precision = precision_score(

        y_test,

        prediction,

        average="weighted"

    )



    recall = recall_score(

        y_test,

        prediction,

        average="weighted"

    )



    f1 = f1_score(

        y_test,

        prediction,

        average="weighted"

    )





    print(
        "Accuracy :",
        round(accuracy,4)
    )


    print(
        "Precision:",
        round(precision,4)
    )


    print(
        "Recall   :",
        round(recall,4)
    )


    print(
        "F1 Score :",
        round(f1,4)
    )


    print(
        "Time     :",
        train_time,
        "sec"
    )





    results.append({

        "Model": name,

        "Accuracy": accuracy,

        "Precision": precision,

        "Recall": recall,

        "F1 Score": f1,

        "Time(sec)": train_time

    })





    # =========================
    # REPORT SAVE
    # =========================


    report = classification_report(

        y_test,

        prediction

    )



    with open(

        os.path.join(

            RESULT_DIR,

            f"{name}.txt"

        ),

        "w"

    ) as file:

        file.write(report)







# ==================================
# MODEL COMPARISON
# ==================================


result_df = pd.DataFrame(

    results

)



# F1 bo'yicha tartiblash

result_df = result_df.sort_values(

    by="F1 Score",

    ascending=False

)




# Rank

result_df.insert(

    0,

    "Rank",

    range(
        1,
        len(result_df)+1
    )

)




# Difference

best_f1 = result_df["F1 Score"].max()



result_df["Difference"] = (

    result_df["F1 Score"]

    -

    best_f1

)




# yaxlitlash

result_df = result_df.round(4)






# ==================================
# SHOW TABLE
# ==================================


print("\n\n================================")
print("BASE MODEL COMPARISON")
print("================================\n")



print(

    tabulate(

        result_df,

        headers="keys",

        tablefmt="grid",

        showindex=False

    )

)






# ==================================
# SAVE RESULTS
# ==================================


result_df.to_csv(

    os.path.join(

        RESULT_DIR,

        "model_comparison.csv"

    ),

    index=False

)



result_df.to_excel(

    os.path.join(

        RESULT_DIR,

        "model_comparison.xlsx"

    ),

    index=False

)




print("\n================================")
print("BASE MODEL FINISHED")
print("RESULT LOCATION:")
print(RESULT_DIR)
print("================================")