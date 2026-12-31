import os
import sys
from dataclasses import dataclass
from typing import Optional

import pandas as pd
from sklearn.metrics import f1_score

from wine_quality_prediction.constants import TARGET_COLUMN
from wine_quality_prediction.entity.artifact_entity import (
    DataIngestionArtifact,
    ModelEvaluationArtifact,
    ModelTrainerArtifact,
)
from wine_quality_prediction.entity.config_entity import ModelEvaluationConfig
from wine_quality_prediction.entity.estimator import WineQualityModel
from wine_quality_prediction.exception import WineQualityPredictionException
from wine_quality_prediction.logger import logging
from wine_quality_prediction.utils.main_utils import load_object


@dataclass
class EvaluateModelResponse:
    trained_model_f1_score: float
    best_model_f1_score: Optional[float]
    is_model_accepted: bool
    difference: float


class ModelEvaluation:
    def __init__(
        self,
        model_eval_config: ModelEvaluationConfig,
        data_ingestion_artifact: DataIngestionArtifact,
        model_trainer_artifact: ModelTrainerArtifact,
    ):
        try:
            self.model_eval_config = model_eval_config
            self.data_ingestion_artifact = data_ingestion_artifact
            self.model_trainer_artifact = model_trainer_artifact
        except Exception as e:
            raise WineQualityPredictionException(e, sys) from e

    def get_best_model(self) -> Optional[WineQualityModel]:
        """
        Loads the currently saved local best model if it exists; otherwise returns None.
        """
        try:
            best_model_path = self.model_eval_config.best_model_path
            if os.path.exists(best_model_path):
                logging.info(f"Found existing best model at: {best_model_path}")
                return load_object(file_path=best_model_path)
            logging.info("No existing best model found locally.")
            return None
        except Exception as e:
            raise WineQualityPredictionException(e, sys) from e

    def evaluate_model(self) -> EvaluateModelResponse:
        """
        Evaluates the newly trained model against the existing best model on the test set
        using weighted F1 score.
        """
        try:
            test_df = pd.read_csv(self.data_ingestion_artifact.test_file_path)
            x, y = test_df.drop(columns=[TARGET_COLUMN]), test_df[TARGET_COLUMN]

            trained_model_f1_score = self.model_trainer_artifact.metric_artifact.f1_score

            best_model_f1_score = None
            best_model = self.get_best_model()
            if best_model is not None:
                y_hat_best_model = best_model.predict(x)
                best_model_f1_score = float(
                    f1_score(y, y_hat_best_model, average="weighted")
                )

            tmp_best_model_score = (
                0.0 if best_model_f1_score is None else best_model_f1_score
            )
            difference = trained_model_f1_score - tmp_best_model_score

            if best_model is None:
                is_model_accepted = True
            else:
                is_model_accepted = (
                    difference > self.model_eval_config.changed_threshold_score
                )

            result = EvaluateModelResponse(
                trained_model_f1_score=float(trained_model_f1_score),
                best_model_f1_score=best_model_f1_score,
                is_model_accepted=is_model_accepted,
                difference=float(difference),
            )
            logging.info(f"Evaluation result: {result}")
            return result
        except Exception as e:
            raise WineQualityPredictionException(e, sys) from e

    def initiate_model_evaluation(self) -> ModelEvaluationArtifact:
        """
        Initiates model evaluation and returns ModelEvaluationArtifact.
        """
        try:
            logging.info("Entered initiate_model_evaluation method of ModelEvaluation class")
            evaluate_model_response = self.evaluate_model()

            model_evaluation_artifact = ModelEvaluationArtifact(
                is_model_accepted=evaluate_model_response.is_model_accepted,
                changed_accuracy=evaluate_model_response.difference,
                best_model_path=self.model_eval_config.best_model_path,
                trained_model_path=self.model_trainer_artifact.trained_model_file_path,
            )
            logging.info(f"Model evaluation artifact: {model_evaluation_artifact}")
            return model_evaluation_artifact
        except Exception as e:
            raise WineQualityPredictionException(e, sys) from e
