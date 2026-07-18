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
    classification_report,
    confusion_matrix
)


# =========================
# MODELS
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



DATA_PATH = os.path.join(
    BASE_DIR,
    "Data",
    "Preprocessed_Data",
    "clean_data.csv"
)



RESULT_DIR = os.path.join(
    BASE_DIR,
    "results",
    "multi_class"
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



print(
    "Dataset shape:",
    df.shape
)





# ==================================
# TARGET
# ==================================


TARGET = "ai_transformation_success"



print("\nTarget classes:")

print(
    df[TARGET].value_counts()
)



print("\nNumber of classes:")

print(
    df[TARGET].nunique()
)






# ==================================
# X AND Y
# ==================================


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

            max_iter=1000,

            multi_class="multinomial"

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

            objective="multi:softmax",

            num_class=3,

            eval_metric="mlogloss",

            random_state=42

        ),



    "SVC":

        SVC(
              kernel="linear",
    probability=False
            ),



    "Linear SVC":

        LinearSVC(

            max_iter=500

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
print("MULTI CLASS TRAINING START")
print("================================")





for name, model in models.items():


    print(
        "\nTraining:",
        name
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

        end - start,

        2

    )





    accuracy = accuracy_score(

        y_test,

        prediction

    )



    precision = precision_score(

        y_test,

        prediction,

        average="macro"

    )



    recall = recall_score(

        y_test,

        prediction,

        average="macro"

    )



    f1 = f1_score(

        y_test,

        prediction,

        average="macro"

    )





    print(
        "Accuracy:",
        round(accuracy,4)
    )


    print(
        "F1 Macro:",
        round(f1,4)
    )


    print(
        "Time:",
        train_time,
        "sec"
    )






    results.append({

        "Model": name,

        "Accuracy": accuracy,

        "Precision Macro": precision,

        "Recall Macro": recall,

        "F1 Macro": f1,

        "Time(sec)": train_time

    })







    # =========================
    # CLASSIFICATION REPORT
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






    # =========================
    # CONFUSION MATRIX
    # =========================


    cm = confusion_matrix(

        y_test,

        prediction

    )



    pd.DataFrame(cm).to_csv(

        os.path.join(

            RESULT_DIR,

            f"{name}_confusion_matrix.csv"

        ),

        index=False

    )









# ==================================
# MODEL COMPARISON
# ==================================


result_df = pd.DataFrame(

    results

)



result_df = result_df.sort_values(

    by="F1 Macro",

    ascending=False

)





result_df.insert(

    0,

    "Rank",

    range(

        1,

        len(result_df)+1

    )

)





best_f1 = result_df["F1 Macro"].max()



result_df["Difference"] = (

    result_df["F1 Macro"]

    -

    best_f1

)





result_df = result_df.round(4)







# ==================================
# SHOW TABLE
# ==================================


print("\n================================")
print("MULTI CLASS MODEL COMPARISON")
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
print("MULTI CLASS FINISHED")
print("RESULT PATH:")
print(RESULT_DIR)
print("================================")