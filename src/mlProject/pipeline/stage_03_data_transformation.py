from mlProject.config.configuration import ConfigurationManager
from mlProject.components.data_validation import DataValidation
from mlProject.components.data_transformation import DataTransformation




STAGE_NAME = "Data Transformation stage"

class DataTransformationTrainingPipeline:
    def __init__(self):
        pass

    def main(self):
        configuration_manager = ConfigurationManager()

        # Re-run validation and use its structured bool return instead of parsing the raw text status file.
        data_validation_config = configuration_manager.get_data_validation_config()
        data_validation = DataValidation(config=data_validation_config)
        validation_passed = data_validation.validate_all_columns()
        if not validation_passed:
            raise ValueError(
                "Data schema validation did not pass. Fix validation errors before running transformation."
            )

        # Proceed to transformation only if validation succeeded.
        data_transformation_config = configuration_manager.get_data_transformation_config()
        data_transformation = DataTransformation(config=data_transformation_config)
        data_transformation.train_test_splitting()