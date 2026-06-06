from mlProject import logger
from mlProject.entity.config_entity import DataValidationConfig
import pandas as pd
from typing import List

class DataValidation:
    def __init__(self, config: DataValidationConfig):
        self.config = config

    # Persist a single final validation result instead of overwriting the status on every column check.
    def _write_validation_status(self, is_valid: bool, details: List[str]) -> None:
        with open(self.config.STATUS_FILE, 'w') as status_file:
            status_file.write(f"Validation status: {is_valid}\n")
            if details:
                status_file.write("\n".join(details))

    # Function to validate all columns in the dataset
    def validate_all_columns(self)-> bool:
        data = pd.read_csv(self.config.unzip_data_dir)

        # Convert the schema to plain Python structures so we can compare the full expected and actual column sets at once
        expected_schema = dict(self.config.all_schema)
        expected_columns = set(expected_schema.keys())
        actual_columns = set(data.columns)

        # Check_1: Detectmissing columns
        missing_columns = sorted(expected_columns - actual_columns)
        # Check_2: Detect unexpected columns
        unexpected_columns = sorted(actual_columns - expected_columns)

        # Check_3: Compare pandas dtypes against the schema only for columns that exist on both sides
        actual_dtypes = data.dtypes.astype(str).to_dict()
        dtype_mismatches = [
            f"Column '{column}' expected dtype '{expected_schema[column]}' but found '{actual_dtypes[column]}'"
            for column in sorted(expected_columns & actual_columns)
            if actual_dtypes[column] != expected_schema[column]
        ]

        # Build one final list of schema problems so validation succeeds or fails exactly once.
        validation_errors = []
        if missing_columns:
            validation_errors.append(f"Missing columns: {missing_columns}")
        if unexpected_columns:
            validation_errors.append(f"Unexpected columns: {unexpected_columns}")
        validation_errors.extend(dtype_mismatches)

        # If any validation errors were found, write the failure status and details
        if validation_errors:
            # Record the failed status, log the full reason, and stop the pipeline immediately.
            self._write_validation_status(False, validation_errors)
            error_message = "Schema validation failed. " + " | ".join(validation_errors)
            logger.error(error_message)
            raise ValueError(error_message)

        # Only write success after all column and dtype checks have passed.
        success_message = "Schema validation passed: columns and dtypes match the schema."
        self._write_validation_status(True, [success_message])
        logger.info(success_message)
        return True