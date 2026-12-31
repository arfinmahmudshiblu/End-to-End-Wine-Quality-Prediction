import os
import shutil
import sys

from wine_quality_prediction.entity.artifact_entity import (
    ModelEvaluationArtifact,
    ModelPusherArtifact,
)
from wine_quality_prediction.entity.config_entity import ModelPusherConfig
from wine_quality_prediction.exception import WineQualityPredictionException
from wine_quality_prediction.logger import logging


class ModelPusher:
    def __init__(
        self,
        model_evaluation_artifact: ModelEvaluationArtifact,
        model_pusher_config: ModelPusherConfig,
    ):
        self.model_evaluation_artifact = model_evaluation_artifact
        self.model_pusher_config = model_pusher_config

    def initiate_model_pusher(self) -> ModelPusherArtifact:
        """
        Copies the accepted trained model to the local best_model directory
        for serving / future model evaluation comparisons.
        """
        logging.info("Entered initiate_model_pusher method of ModelPusher class")
        try:
            trained_model_path = self.model_evaluation_artifact.trained_model_path
            best_model_path = self.model_pusher_config.best_model_path

            os.makedirs(os.path.dirname(best_model_path), exist_ok=True)
            shutil.copy2(trained_model_path, best_model_path)

            logging.info(f"Pushed trained model from {trained_model_path} to {best_model_path}")

            model_pusher_artifact = ModelPusherArtifact(
                best_model_path=best_model_path,
                trained_model_path=trained_model_path,
            )
            logging.info(f"Model pusher artifact: {model_pusher_artifact}")
            logging.info("Exited initiate_model_pusher method of ModelPusher class")
            return model_pusher_artifact
        except Exception as e:
            raise WineQualityPredictionException(e, sys) from e
