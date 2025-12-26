from mlProject.config.configuration import ConfigurationManager
from mlProject.components.model_evaluation import ModelEvaluation
from mlProject import logger

STAGE_NAME = "Model evaluation stage"

class ModelEvaluationTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        config = ConfigurationManager() # Initialize configuration manager from configuration module (configuration.py)
        model_evaluation_config = config.get_model_evaluation_config() # Get model evaluation configuration
        model_evaluation_config = ModelEvaluation(config=model_evaluation_config) # Initialize model evaluation component from model_evaluation module (model_evaluation.py)
        model_evaluation_config.save_results() # Start model evaluation
