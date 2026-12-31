import importlib
import sys
from typing import Tuple

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV

from wine_quality_prediction.entity.artifact_entity import (
    ClassificationMetricArtifact,
    DataTransformationArtifact,
    ModelTrainerArtifact,
)
from wine_quality_prediction.entity.config_entity import ModelTrainerConfig
from wine_quality_prediction.entity.estimator import WineQualityModel
from wine_quality_prediction.exception import WineQualityPredictionException
from wine_quality_prediction.logger import logging
from wine_quality_prediction.utils.main_utils import (
    load_numpy_array_data,
    load_object,
    read_yaml_file,
    save_object,
)


class ModelTrainer:
    def __init__(
        self,
        data_transformation_artifact: DataTransformationArtifact,
        model_trainer_config: ModelTrainerConfig,
    ):
        self.data_transformation_artifact = data_transformation_artifact
        self.model_trainer_config = model_trainer_config

    @staticmethod
    def _class_for_name(module_name: str, class_name: str):
        module = importlib.import_module(module_name)
        return getattr(module, class_name)

    def get_model_object_and_report(
        self, train: np.array, test: np.array
    ) -> Tuple[object, ClassificationMetricArtifact, float]:
        """
        Loads model definitions from config/model.yaml, tunes them with
        GridSearchCV, and returns the best estimator with test metrics.
        """
        try:
            logging.info("Reading model config from model.yaml")
            model_config = read_yaml_file(
                file_path=self.model_trainer_config.model_config_file_path
            )

            x_train, y_train, x_test, y_test = (
                train[:, :-1],
                train[:, -1],
                test[:, :-1],
                test[:, -1],
            )

            grid_search_params = model_config.get("grid_search", {}).get("params", {})
            model_selection_config = model_config["model_selection"]

            best_model = None
            best_score = -1.0
            best_model_name = None

            for key, model_info in model_selection_config.items():
                model_cls = self._class_for_name(
                    module_name=model_info["module"],
                    class_name=model_info["class"],
                )
                base_params = model_info.get("params", {})
                param_grid = model_info.get("search_param_grid", {})

                model = model_cls(**base_params)
                grid_search = GridSearchCV(
                    estimator=model,
                    param_grid=param_grid,
                    scoring="f1_weighted",
                    **grid_search_params,
                )
                logging.info(f"Running GridSearchCV for {model_info['class']} ({key})")
                grid_search.fit(x_train, y_train)

                candidate_model = grid_search.best_estimator_
                y_pred_candidate = candidate_model.predict(x_test)
                candidate_acc = accuracy_score(y_test, y_pred_candidate)

                logging.info(
                    f"{model_info['class']} best params: {grid_search.best_params_}, "
                    f"cv f1_weighted: {grid_search.best_score_:.4f}, "
                    f"test accuracy: {candidate_acc:.4f}"
                )

                if candidate_acc > best_score:
                    best_score = candidate_acc
                    best_model = candidate_model
                    best_model_name = model_info["class"]

            if best_model is None:
                raise Exception("No model could be trained from model.yaml")

            y_pred = best_model.predict(x_test)
            accuracy = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, average="weighted")
            precision = precision_score(
                y_test, y_pred, average="weighted", zero_division=0
            )
            recall = recall_score(
                y_test, y_pred, average="weighted", zero_division=0
            )

            metric_artifact = ClassificationMetricArtifact(
                f1_score=float(f1),
                precision_score=float(precision),
                recall_score=float(recall),
            )
            logging.info(
                f"Best model: {best_model_name} | test accuracy: {accuracy:.4f} | "
                f"metrics: {metric_artifact}"
            )
            return best_model, metric_artifact, float(accuracy)
        except Exception as e:
            raise WineQualityPredictionException(e, sys) from e

    def initiate_model_trainer(self) -> ModelTrainerArtifact:
        logging.info("Entered initiate_model_trainer method of ModelTrainer class")
        try:
            train_arr = load_numpy_array_data(
                file_path=self.data_transformation_artifact.transformed_train_file_path
            )
            test_arr = load_numpy_array_data(
                file_path=self.data_transformation_artifact.transformed_test_file_path
            )

            best_model, metric_artifact, best_accuracy = (
                self.get_model_object_and_report(train=train_arr, test=test_arr)
            )

            if best_accuracy < self.model_trainer_config.expected_accuracy:
                logging.info("No best model found with score more than base score")
                raise Exception(
                    f"No best model found with accuracy >= {self.model_trainer_config.expected_accuracy}. "
                    f"Got {best_accuracy:.4f}"
                )

            preprocessing_obj = load_object(
                file_path=self.data_transformation_artifact.transformed_object_file_path
            )

            wine_quality_model = WineQualityModel(
                preprocessing_object=preprocessing_obj,
                trained_model_object=best_model,
            )
            logging.info("Created WineQualityModel object with preprocessor and estimator")

            save_object(
                self.model_trainer_config.trained_model_file_path,
                wine_quality_model,
            )
            logging.info(
                f"Saved trained model at: {self.model_trainer_config.trained_model_file_path}"
            )

            model_trainer_artifact = ModelTrainerArtifact(
                trained_model_file_path=self.model_trainer_config.trained_model_file_path,
                metric_artifact=metric_artifact,
            )
            logging.info(f"Model trainer artifact: {model_trainer_artifact}")
            return model_trainer_artifact
        except Exception as e:
            raise WineQualityPredictionException(e, sys) from e
