from mlProject.config.configuration import ConfigurationManager
from mlProject.components.data_validation import DataValiadtion
from mlProject import logger


STAGE_NAME = "Data Validation stage"

class DataValidationTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        config = ConfigurationManager() # Initialize configuration manager from configuration module (configuration.py)
        data_validation_config = config.get_data_validation_config() # Get data validation configuration
        data_validation = DataValiadtion(config=data_validation_config) # Initialize data validation component from data_validation module (data_validation.py)
        data_validation.validate_all_columns() # Validate all columns in the dataset
