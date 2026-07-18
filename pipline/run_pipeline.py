import os


print("==============================")
print(" AI Workforce Transformation ")
print(" ML Pipeline Started")
print("==============================")


# 1. Baseline Models

print("\n[1/5] Training Baseline Models...")

os.system(
    "python scripts/save_baseline_models.py"
)


# 2. Voting Ensemble

print("\n[2/5] Training Voting Ensemble...")

os.system(
    "python scripts/voting_ensemble.py"
)


# 3. Stacking Ensemble

print("\n[3/5] Training Stacking Ensemble...")


os.system(
    "python scripts/stacking_ensemble.py"
)


# 4. Bagging Ensemble

print("\n[4/5] Training Bagging Ensemble...")

os.system(
    "python scripts/bagging_ensemble.py"
)


# 5. Final Model

print("\n[5/5] Creating Final Model...")

os.system(
    "python scripts/final_model.py"
)


print("\n==============================")
print(" ML Pipeline Finished")
print("==============================")