import os
import joblib
import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


MODELS_DIR = os.path.join(
    BASE_DIR,
    "models"
)


RESULT_DIR = os.path.join(
    BASE_DIR,
    "results",
    "final"
)


os.makedirs(
    RESULT_DIR,
    exist_ok=True
)


# ==========================
# Load Best Model
# ==========================

best_model = joblib.load(
    os.path.join(
        MODELS_DIR,
        "stacking_best.pkl"
    )
)


# ==========================
# Save Final Model
# ==========================

joblib.dump(
    best_model,
    os.path.join(
        MODELS_DIR,
        "final_model.pkl"
    )
)


print("Final Model Saved Successfully")


# ==========================
# Final Model Result Image
# ==========================

model_name = "Stacking Ensemble"

f1_score_value = 0.997950


plt.figure(
    figsize=(6,4)
)


plt.bar(
    [model_name],
    [f1_score_value]
)


plt.ylabel(
    "F1 Score"
)


plt.title(
    "Final Model Performance"
)


plt.ylim(
    0,
    1
)


plt.xticks(
    rotation=30
)


plt.savefig(
    os.path.join(
        RESULT_DIR,
        "final_model_performance.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.close()


print("Final Model Image Saved")