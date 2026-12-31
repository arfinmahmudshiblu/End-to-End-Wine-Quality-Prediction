# Prediction pipeline: loads the trained model and predicts wine quality
import os
import sys

import pandas as pd

from wine_quality_prediction.constants import BEST_MODEL_DIR_NAME, MODEL_FILE_NAME
from wine_quality_prediction.exception import WineQualityPredictionException
from wine_quality_prediction.logger import logging
from wine_quality_prediction.utils.main_utils import load_object

# schema.yaml er 11 ta feature, thik ei order-e
FEATURE_COLUMNS = [
    "fixed acidity",
    "volatile acidity",
    "citric acid",
    "residual sugar",
    "chlorides",
    "free sulfur dioxide",
    "total sulfur dioxide",
    "density",
    "pH",
    "sulphates",
    "alcohol",
]

MODEL_PATH = os.path.join(BEST_MODEL_DIR_NAME, MODEL_FILE_NAME)


class WineQualityData:
    """Form theke asha 11 ta value dhore rakhe, DataFrame banay."""

    def __init__(
        self,
        fixed_acidity: float,
        volatile_acidity: float,
        citric_acid: float,
        residual_sugar: float,
        chlorides: float,
        free_sulfur_dioxide: float,
        total_sulfur_dioxide: float,
        density: float,
        pH: float,
        sulphates: float,
        alcohol: float,
    ):
        self.fixed_acidity = fixed_acidity
        self.volatile_acidity = volatile_acidity
        self.citric_acid = citric_acid
        self.residual_sugar = residual_sugar
        self.chlorides = chlorides
        self.free_sulfur_dioxide = free_sulfur_dioxide
        self.total_sulfur_dioxide = total_sulfur_dioxide
        self.density = density
        self.pH = pH
        self.sulphates = sulphates
        self.alcohol = alcohol

    def get_data_as_dataframe(self) -> pd.DataFrame:
        try:
            data = {
                "fixed acidity": [self.fixed_acidity],
                "volatile acidity": [self.volatile_acidity],
                "citric acid": [self.citric_acid],
                "residual sugar": [self.residual_sugar],
                "chlorides": [self.chlorides],
                "free sulfur dioxide": [self.free_sulfur_dioxide],
                "total sulfur dioxide": [self.total_sulfur_dioxide],
                "density": [self.density],
                "pH": [self.pH],
                "sulphates": [self.sulphates],
                "alcohol": [self.alcohol],
            }
            return pd.DataFrame(data, columns=FEATURE_COLUMNS)
        except Exception as e:
            raise WineQualityPredictionException(e, sys) from e


class PredictionPipeline:
    """best_model/model.pkl load kore prediction dey.

    model.pkl er vitore preprocessor + model ekshathe ache
    (WineQualityModel), tai alada preprocessor lagbe na.
    """

    def __init__(self, model_path: str = MODEL_PATH):
        self.model_path = model_path
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(
                f"Trained model not found at '{self.model_path}'. "
                "Run the training pipeline (demo.py) first."
            )
        self.model = load_object(file_path=self.model_path)
        logging.info(f"Loaded model from {self.model_path}")

    def predict(self, dataframe: pd.DataFrame):
        try:
            logging.info("Prediction started")
            prediction = self.model.predict(dataframe)
            logging.info(f"Prediction done: {prediction}")
            return prediction
        except Exception as e:
            raise WineQualityPredictionException(e, sys) from e
