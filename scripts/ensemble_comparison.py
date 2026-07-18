import os
import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


RESULT_DIR = os.path.join(
    BASE_DIR,
    "results",
    "ensemble"
)


os.makedirs(
    RESULT_DIR,
    exist_ok=True
)


# ==================================
# Ensemble Results
# ==================================

results = {
    "Model": [
        "Hard Voting",
        "Soft Voting",
        "Stacking",
        "Bagging"
    ],

    "F1 Score": [
        0.972428,
        0.985998,
        0.997950,
        0.961241
    ]
}


df = pd.DataFrame(results)


print("\n========== Ensemble Results ==========")
print(df)


# ==================================
# Save CSV
# ==================================

df.to_csv(
    os.path.join(
        RESULT_DIR,
        "ensemble_results.csv"
    ),
    index=False
)


print("\nEnsemble CSV Saved")


# ==================================
# Save Chart
# ==================================

plt.figure(
    figsize=(8,5)
)


plt.bar(
    df["Model"],
    df["F1 Score"]
)


plt.ylabel(
    "F1 Score"
)


plt.title(
    "Ensemble Model Comparison"
)


plt.ylim(
    0,
    1
)


plt.xticks(
    rotation=45
)


plt.savefig(
    os.path.join(
        RESULT_DIR,
        "ensemble_comparison.png"
    ),
    dpi=300,
    bbox_inches="tight"
)


plt.close()


print("Ensemble Comparison Image Saved")