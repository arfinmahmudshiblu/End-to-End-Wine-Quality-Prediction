import os
import sys

import pandas as pd
from pandas import DataFrame
from scipy.stats import ks_2samp

from wine_quality_prediction.constants import SCHEMA_FILE_PATH
from wine_quality_prediction.entity.artifact_entity import (
    DataIngestionArtifact,
    DataValidationArtifact,
)
from wine_quality_prediction.entity.config_entity import DataValidationConfig
from wine_quality_prediction.exception import WineQualityPredictionException
from wine_quality_prediction.logger import logging
from wine_quality_prediction.utils.main_utils import read_yaml_file, write_yaml_file


class DataValidation:
    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_validation_config: DataValidationConfig,
    ):
        try:
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_validation_config = data_validation_config
            self._schema_config = read_yaml_file(file_path=SCHEMA_FILE_PATH)
        except Exception as e:
            raise WineQualityPredictionException(e, sys)

    def validate_number_of_columns(self, dataframe: DataFrame) -> bool:
        try:
            status = len(dataframe.columns) == len(self._schema_config["columns"])
            logging.info(f"Is required column count present: [{status}]")
            return status
        except Exception as e:
            raise WineQualityPredictionException(e, sys)

    def is_column_exist(self, df: DataFrame) -> bool:
        try:
            dataframe_columns = df.columns
            missing_numerical_columns = [
                col
                for col in self._schema_config.get("numerical_columns", [])
                if col not in dataframe_columns
            ]
            if len(missing_numerical_columns) > 0:
                logging.info(f"Missing numerical columns: {missing_numerical_columns}")

            missing_categorical_columns = [
                col
                for col in self._schema_config.get("categorical_columns", [])
                if col not in dataframe_columns
            ]
            if len(missing_categorical_columns) > 0:
                logging.info(f"Missing categorical columns: {missing_categorical_columns}")

            return not (
                len(missing_numerical_columns) > 0 or len(missing_categorical_columns) > 0
            )
        except Exception as e:
            raise WineQualityPredictionException(e, sys) from e

    @staticmethod
    def read_data(file_path: str) -> DataFrame:
        try:
            return pd.read_csv(file_path)
        except Exception as e:
            raise WineQualityPredictionException(e, sys)

    def detect_dataset_drift(
        self, reference_df: DataFrame, current_df: DataFrame, threshold: float = 0.05
    ) -> bool:
        """
        Compares train (reference) and test (current) numerical distributions
        using the two-sample Kolmogorov-Smirnov test and writes report.yaml.
        """
        try:
            status = False
            report = {}

            for column in self._schema_config.get("numerical_columns", []):
                if column not in reference_df.columns or column not in current_df.columns:
                    continue

                d1 = reference_df[column].dropna()
                d2 = current_df[column].dropna()

                ks_stat = ks_2samp(d1, d2)
                is_drift = ks_stat.pvalue < threshold

                if is_drift:
                    status = True

                report[column] = {
                    "p_value": float(ks_stat.pvalue),
                    "ks_statistic": float(ks_stat.statistic),
                    "drift_status": bool(is_drift),
                }

            report_file_path = self.data_validation_config.drift_report_file_path
            write_yaml_file(file_path=report_file_path, content=report, replace=True)
            logging.info(f"Drift report saved at: {report_file_path}")

            return status
        except Exception as e:
            raise WineQualityPredictionException(e, sys) from e

    def initiate_data_validation(self) -> DataValidationArtifact:
        try:
            validation_error_msg = ""
            logging.info("Starting data validation")

            train_df = DataValidation.read_data(
                file_path=self.data_ingestion_artifact.trained_file_path
            )
            test_df = DataValidation.read_data(
                file_path=self.data_ingestion_artifact.test_file_path
            )

            status = self.validate_number_of_columns(dataframe=train_df)
            if not status:
                validation_error_msg += "Columns are missing in training dataframe. "

            status = self.validate_number_of_columns(dataframe=test_df)
            if not status:
                validation_error_msg += "Columns are missing in test dataframe. "

            status = self.is_column_exist(df=train_df)
            if not status:
                validation_error_msg += "Columns are missing in training dataframe. "

            status = self.is_column_exist(df=test_df)
            if not status:
                validation_error_msg += "Columns are missing in test dataframe. "

            validation_status = len(validation_error_msg) == 0

            if validation_status:
                drift_status = self.detect_dataset_drift(
                    reference_df=train_df, current_df=test_df
                )
                if drift_status:
                    logging.info("Drift detected.")
                    validation_error_msg = "Drift detected"
                else:
                    validation_error_msg = "Drift not detected"
            else:
                logging.info(f"Validation_error: {validation_error_msg}")

            data_validation_artifact = DataValidationArtifact(
                validation_status=validation_status,
                message=validation_error_msg,
                drift_report_file_path=self.data_validation_config.drift_report_file_path,
            )

            logging.info(f"Data validation artifact: {data_validation_artifact}")
            return data_validation_artifact
        except Exception as e:
            raise WineQualityPredictionException(e, sys) from e
