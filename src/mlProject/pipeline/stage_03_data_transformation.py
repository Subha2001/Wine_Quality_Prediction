from mlProject.config.configuration import ConfigurationManager
from mlProject.components.data_transformation import DataTransformation
from mlProject import logger
from pathlib import Path




STAGE_NAME = "Data Transformation stage"

class DataTransformationTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        try:
            # Reading the status of data validation
            with open(Path("artifacts/data_validation/status.txt"), "r") as f:
                status = f.read().split(" ")[-1]
            
            # If the status is True, we can go for data transformation
            if status == "True":
                config = ConfigurationManager() # Initialize configuration manager from configuration module (configuration.py)
                data_transformation_config = config.get_data_transformation_config() # Get data transformation configuration
                data_transformation = DataTransformation(config=data_transformation_config) # Initialize data transformation component from data_transformation module (data_transformation.py)
                data_transformation.train_test_spliting() # Perform train-test splitting

            else:
                raise Exception("You data schema is not valid")

        except Exception as e:
            print(e)