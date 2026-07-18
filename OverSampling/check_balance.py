import pandas as pd
import os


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


TARGET = "ai_transformation_success"


df = pd.read_csv(DATA_PATH)


print(df[TARGET].value_counts())


print("\nPercentage:")
print(
    df[TARGET].value_counts(normalize=True) * 100
)