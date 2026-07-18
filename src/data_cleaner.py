import pandas as pd
import os

class DataCleaner:

    def __init__(self, df):
        self.df = df.copy()


    def clean_column_names(self):
        self.df.columns = (
            self.df.columns
            .str.strip()
            .str.lower()
            .str.replace(" ", "_")
        )


    def remove_duplicates(self):
        self.df = self.df.drop_duplicates()


    def clean_text_columns(self):
        object_columns = self.df.select_dtypes(
            include="object"
        ).columns

        for column in object_columns:
            self.df[column] = (
                self.df[column]
                .astype(str)
                .str.strip()
            )


    def clean(self):

        self.clean_column_names()
        self.remove_duplicates()
        self.clean_text_columns()

        return self.df


# ==========================
# RUN DATA CLEANER
# ==========================

if __name__ == "__main__":

    df = pd.read_csv(
        "../Data/Raw_Data/ai_workforce_transformation_dataset.csv"
    )


    cleaner = DataCleaner(df)

    cleaned_df = cleaner.clean()


    print("Data cleaning finished!")
    print(cleaned_df.shape)
    print(cleaned_df.head())


    os.makedirs("../Data/Clean_Data", exist_ok=True)

cleaned_df.to_csv(
    "../Data/Clean_Data/clean_dataset.csv",
    index=False
)