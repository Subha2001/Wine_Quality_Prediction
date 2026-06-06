import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
   sys.path.insert(0, str(SRC_DIR))

from mlProject import logger
from mlProject.pipeline.stage_01_data_ingestion import DataIngestionTrainingPipeline
from mlProject.pipeline.stage_02_data_validation import DataValidationTrainingPipeline
from mlProject.pipeline.stage_03_data_transformation import DataTransformationTrainingPipeline
from mlProject.pipeline.stage_04_model_trainer import ModelTrainerTrainingPipeline
from mlProject.pipeline.stage_05_model_evaluation import ModelEvaluationTrainingPipeline


STAGES = [
   ("Data Ingestion stage", DataIngestionTrainingPipeline),
   ("Data Validation stage", DataValidationTrainingPipeline),
   ("Data Transformation stage", DataTransformationTrainingPipeline),
   ("Model Trainer stage", ModelTrainerTrainingPipeline),
   ("Model evaluation stage", ModelEvaluationTrainingPipeline),
]

def run_stage(stage_name, pipeline_cls):
   logger.info(f">>>>>> stage {stage_name} started <<<<<<")
   pipeline = pipeline_cls()
   pipeline.main()
   logger.info(f">>>>>> stage {stage_name} completed <<<<<<\n\nx==========x")


def main():
   for stage_name, pipeline_cls in STAGES:
      try:
         run_stage(stage_name, pipeline_cls)
      except Exception:
         logger.exception(f"Stage failed: {stage_name}")
         raise


if __name__ == "__main__":
   main()

