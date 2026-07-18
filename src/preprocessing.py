# importlar faqat 1 marta

import os
import logging
import pandas as pd
from sklearn.preprocessing import LabelEncoder, MinMaxScaler


# LOGGING

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)


log_dir = os.path.join(BASE_DIR, "log")
os.makedirs(log_dir, exist_ok=True)


logging.basicConfig(
    filename=os.path.join(log_dir, "preprocesser.log"),
    filemode="a",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    encoding="utf-8"
)


logger = logging.getLogger(__name__)


class DataPreprocessing:

    def __init__(self, file_path):
        self.file_path = file_path


    def load_data(self):

        df = pd.read_csv(self.file_path)

        logger.info("Dataset yuklandi")

        return df



    def tozala(self, df):

        logger.info("Tozalash boshlandi")

        for col in df.columns:

            if df[col].isnull().any():

                if df[col].dtype == "object":

                    df[col] = df[col].fillna(
                        df[col].mode()[0]
                    )

                else:

                    df[col] = df[col].fillna(
                        df[col].mean()
                    )


        logger.info("Tozalash tugadi")

        return df



    def encodla(self, df):

        logger.info("Encoding boshlandi")

        for col in df.columns:

            if df[col].dtype == "object":

                encoder = LabelEncoder()

                df[col] = encoder.fit_transform(
                    df[col]
                )


        logger.info("Encoding tugadi")

        return df



    def scale(self, df):

        logger.info("Scaling boshlandi")

        scaler = MinMaxScaler()


        num_col = df.select_dtypes(
            include=["int64", "float64"]
        ).columns


        if "ai_transformation_success" in num_col:

            num_col = num_col.drop(
                "ai_transformation_success"
            )


        df[num_col] = scaler.fit_transform(
            df[num_col]
        )


        logger.info("Scaling tugadi")

        return df



def preprocess():

    logger.info(
        "Preprocessing boshlandi"
    )


    file_path = os.path.join(
        BASE_DIR,
        "Data",
        "Raw_Data",
        "ai_workforce_transformation_dataset.csv"
    )


    preprocesser = DataPreprocessing(
        file_path
    )


    df = preprocesser.load_data()

    df = preprocesser.tozala(df)

    df = preprocesser.encodla(df)

    df = preprocesser.scale(df)



    save_dir = os.path.join(
        BASE_DIR,
        "Data",
        "Preprocessed_Data"
    )


    os.makedirs(
        save_dir,
        exist_ok=True
    )


    save_path = os.path.join(
        save_dir,
        "clean_data.csv"
    )


    df.to_csv(
        save_path,
        index=False
    )


    print("Preprocessing done!")



if __name__ == "__main__":

    preprocess()