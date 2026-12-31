import sys

from pandas import DataFrame
from sklearn.pipeline import Pipeline

from wine_quality_prediction.exception import WineQualityPredictionException
from wine_quality_prediction.logger import logging


class WineQualityModel:
    def __init__(self, preprocessing_object: Pipeline, trained_model_object: object):
        """
        Wraps the fitted preprocessing pipeline and trained estimator together
        for consistent inference.
        """
        self.preprocessing_object = preprocessing_object
        self.trained_model_object = trained_model_object

    def predict(self, dataframe: DataFrame):
        logging.info("Entered predict method of WineQualityModel class")
        try:
            logging.info("Using the trained model to get predictions")
            transformed_feature = self.preprocessing_object.transform(dataframe)
            logging.info("Used the trained model to get predictions")
            return self.trained_model_object.predict(transformed_feature)
        except Exception as e:
            raise WineQualityPredictionException(e, sys) from e

    def __repr__(self):
        return f"{type(self.trained_model_object).__name__}()"

    def __str__(self):
        return f"{type(self.trained_model_object).__name__}()"
