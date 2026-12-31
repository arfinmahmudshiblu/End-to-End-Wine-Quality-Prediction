import glob
import os

from wine_quality_prediction.components.data_transformation import DataTransformation
from wine_quality_prediction.components.data_validation import DataValidation
from wine_quality_prediction.components.model_evaluation import ModelEvaluation
from wine_quality_prediction.components.model_pusher import ModelPusher
from wine_quality_prediction.components.model_trainer import ModelTrainer
from wine_quality_prediction.entity.artifact_entity import DataIngestionArtifact
from wine_quality_prediction.entity.config_entity import (
    DataTransformationConfig,
    DataValidationConfig,
    ModelEvaluationConfig,
    ModelPusherConfig,
    ModelTrainerConfig,
)

ingested_dirs = sorted(
    glob.glob(os.path.join("artifact", "*", "data_ingestion", "ingested")),
    key=os.path.getmtime,
    reverse=True,
)

if not ingested_dirs:
    raise FileNotFoundError(
        "artifact/*/data_ingestion/ingested/ folder pawa jayni. "
        "Age valid MONGODB_URL set kore data ingestion run koro."
    )

latest_ingested_dir = ingested_dirs[0]
train_file_path = os.path.join(latest_ingested_dir, "train.csv")
test_file_path = os.path.join(latest_ingested_dir, "test.csv")

print(f"Using train file: {train_file_path}")
print(f"Using test file:  {test_file_path}")

data_ingestion_artifact = DataIngestionArtifact(
    trained_file_path=train_file_path,
    test_file_path=test_file_path,
)

data_validation = DataValidation(
    data_ingestion_artifact=data_ingestion_artifact,
    data_validation_config=DataValidationConfig(),
)
data_validation_artifact = data_validation.initiate_data_validation()
print("Data Validation Artifact:", data_validation_artifact)

data_transformation = DataTransformation(
    data_ingestion_artifact=data_ingestion_artifact,
    data_transformation_config=DataTransformationConfig(),
    data_validation_artifact=data_validation_artifact,
)
data_transformation_artifact = data_transformation.initiate_data_transformation()
print("Data Transformation Artifact:", data_transformation_artifact)

model_trainer = ModelTrainer(
    data_transformation_artifact=data_transformation_artifact,
    model_trainer_config=ModelTrainerConfig(),
)
model_trainer_artifact = model_trainer.initiate_model_trainer()
print("Model Trainer Artifact:", model_trainer_artifact)

model_evaluation = ModelEvaluation(
    model_eval_config=ModelEvaluationConfig(),
    data_ingestion_artifact=data_ingestion_artifact,
    model_trainer_artifact=model_trainer_artifact,
)
model_evaluation_artifact = model_evaluation.initiate_model_evaluation()
print("Model Evaluation Artifact:", model_evaluation_artifact)

if model_evaluation_artifact.is_model_accepted:
    model_pusher = ModelPusher(
        model_evaluation_artifact=model_evaluation_artifact,
        model_pusher_config=ModelPusherConfig(),
    )
    model_pusher_artifact = model_pusher.initiate_model_pusher()
    print("Model Pusher Artifact:", model_pusher_artifact)
else:
    print("Model not accepted. Skipping model pusher.")
