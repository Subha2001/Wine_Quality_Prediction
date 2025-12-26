import os
from mlProject import logger
from mlProject.entity.config_entity import DataValidationConfig
import pandas as pd


class DataValiadtion:
    def __init__(self, config: DataValidationConfig):
        self.config = config

    # Function to validate all columns in the dataset
    def validate_all_columns(self)-> bool:
        try:
            validation_status = None

            # Read the dataset
            data = pd.read_csv(self.config.unzip_data_dir)
            all_cols = list(data.columns)
            # Get all schema columns
            all_schema = self.config.all_schema.keys()

            # Validate each column
            for col in all_cols:
                # Check if column exists in schema
                if col not in all_schema:
                    validation_status = False
                    with open(self.config.STATUS_FILE, 'w') as f:
                        f.write(f"Validation status: {validation_status}")
                else:
                    validation_status = True
                    with open(self.config.STATUS_FILE, 'w') as f:
                        f.write(f"Validation status: {validation_status}")

            return validation_status
        
        except Exception as e:
            raise e

