from mlProject.config.configuration import ConfigurationManager
from mlProject.components.model_trainer import ModelTrainer
from mlProject import logger



STAGE_NAME = "Model Trainer stage"

class ModelTrainerTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        config = ConfigurationManager() # Initialize configuration manager from configuration module (configuration.py)
        model_trainer_config = config.get_model_trainer_config() # Get model trainer configuration
        model_trainer_config = ModelTrainer(config=model_trainer_config) # Initialize model trainer component from model_trainer module (model_trainer.py)
        model_trainer_config.train() # Start model training