import sys

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from wine_quality_prediction.constants import SCHEMA_FILE_PATH, TARGET_COLUMN
from wine_quality_prediction.entity.artifact_entity import (
    DataIngestionArtifact,
    DataTransformationArtifact,
    DataValidationArtifact,
)
from wine_quality_prediction.entity.config_entity import DataTransformationConfig
from wine_quality_prediction.exception import WineQualityPredictionException
from wine_quality_prediction.logger import logging
from wine_quality_prediction.utils.main_utils import (
    read_yaml_file,
    save_numpy_array_data,
    save_object,
)


class DataTransformation:
    def __init__(
        self,
        data_ingestion_artifact: DataIngestionArtifact,
        data_transformation_config: DataTransformationConfig,
        data_validation_artifact: DataValidationArtifact,
    ):
        try:
            self.data_ingestion_artifact = data_ingestion_artifact
            self.data_transformation_config = data_transformation_config
            self.data_validation_artifact = data_validation_artifact
            self._schema_config = read_yaml_file(file_path=SCHEMA_FILE_PATH)
        except Exception as e:
            raise WineQualityPredictionException(e, sys)

    @staticmethod
    def read_data(file_path: str) -> pd.DataFrame:
        try:
            return pd.read_csv(file_path)
        except Exception as e:
            raise WineQualityPredictionException(e, sys)

    def get_data_transformer_object(self) -> Pipeline:
        """
        Creates and returns a preprocessing Pipeline using median imputation
        and standard scaling for all numerical feature columns.
        """
        logging.info("Entered get_data_transformer_object method of DataTransformation class")
        try:
            numerical_columns = [
                col
                for col in self._schema_config.get("numerical_columns", [])
                if col != TARGET_COLUMN
            ]

            num_pipeline = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]
            )

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num_pipeline", num_pipeline, numerical_columns),
                ]
            )

            logging.info(f"Created preprocessor for numerical columns: {numerical_columns}")
            logging.info("Exited get_data_transformer_object method of DataTransformation class")
            return preprocessor
        except Exception as e:
            raise WineQualityPredictionException(e, sys) from e

    def initiate_data_transformation(self) -> DataTransformationArtifact:
        try:
            if not self.data_validation_artifact.validation_status:
                raise Exception(self.data_validation_artifact.message)

            logging.info("Starting data transformation")
            preprocessor = self.get_data_transformer_object()

            train_df = DataTransformation.read_data(
                file_path=self.data_ingestion_artifact.trained_file_path
            )
            test_df = DataTransformation.read_data(
                file_path=self.data_ingestion_artifact.test_file_path
            )

            input_feature_train_df = train_df.drop(columns=[TARGET_COLUMN])
            target_feature_train_df = train_df[TARGET_COLUMN]

            input_feature_test_df = test_df.drop(columns=[TARGET_COLUMN])
            target_feature_test_df = test_df[TARGET_COLUMN]

            logging.info("Applying preprocessing object on training and testing dataframes")
            input_feature_train_arr = preprocessor.fit_transform(input_feature_train_df)
            input_feature_test_arr = preprocessor.transform(input_feature_test_df)

            train_arr = np.c_[
                input_feature_train_arr, np.array(target_feature_train_df)
            ]
            test_arr = np.c_[
                input_feature_test_arr, np.array(target_feature_test_df)
            ]

            save_object(
                self.data_transformation_config.transformed_object_file_path,
                preprocessor,
            )
            save_numpy_array_data(
                self.data_transformation_config.transformed_train_file_path,
                array=train_arr,
            )
            save_numpy_array_data(
                self.data_transformation_config.transformed_test_file_path,
                array=test_arr,
            )

            logging.info("Saved preprocessing object and transformed numpy arrays")

            data_transformation_artifact = DataTransformationArtifact(
                transformed_object_file_path=self.data_transformation_config.transformed_object_file_path,
                transformed_train_file_path=self.data_transformation_config.transformed_train_file_path,
                transformed_test_file_path=self.data_transformation_config.transformed_test_file_path,
            )
            logging.info(f"Data transformation artifact: {data_transformation_artifact}")
            return data_transformation_artifact
        except Exception as e:
            raise WineQualityPredictionException(e, sys) from e
