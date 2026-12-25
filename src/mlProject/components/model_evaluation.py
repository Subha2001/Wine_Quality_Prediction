import os
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from urllib.parse import urlparse
import numpy as np
import joblib
from mlProject.entity.config_entity import ModelEvaluationConfig
from pathlib import Path
from mlProject.utils.common import save_json


class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig):
        self.config = config

    # Keep evaluation targets as a 1D Series so metric inputs match sklearn's expected shape.
    def _extract_target_series(self, data: pd.DataFrame) -> pd.Series:
        target = data[self.config.target_column]

        # Duplicate target column names make pandas return a DataFrame here instead of a Series.
        if isinstance(target, pd.DataFrame):
            raise ValueError(
                f"Expected one target column named '{self.config.target_column}', but found duplicates."
            )

        if target.ndim != 1:
            raise ValueError(
                f"Expected a 1D target series for '{self.config.target_column}', got ndim={target.ndim}."
            )

        return target

    # Evaluate metrics for regression models
    def eval_metrics(self,actual, pred):
        # Convert inputs to arrays first so shape checks behave consistently for Series and numpy outputs.
        actual_array = np.asarray(actual)
        pred_array = np.asarray(pred)

        if actual_array.ndim != 1:
            raise ValueError(f"Expected a 1D actual target array, got ndim={actual_array.ndim}.")

        if pred_array.ndim != 1:
            raise ValueError(f"Expected a 1D prediction array, got ndim={pred_array.ndim}.")

        if actual_array.shape[0] != pred_array.shape[0]:
            raise ValueError("Actual targets and predictions must have the same number of rows.")

        rmse = np.sqrt(mean_squared_error(actual, pred))
        mae = mean_absolute_error(actual, pred)
        r2 = r2_score(actual, pred)
        return rmse, mae, r2
    
    # Save evaluation results
    def save_results(self):

        # Load test data and model
        test_data = pd.read_csv(self.config.test_data_path)
        model = joblib.load(self.config.model_path)

        # Split features and target
        test_x = test_data.drop([self.config.target_column], axis=1)
        test_y = self._extract_target_series(test_data)

        # Stop before scoring if the feature matrix and expected targets do not align row-for-row.
        if test_x.shape[0] != test_y.shape[0]:
            raise ValueError("Evaluation features and target must have the same number of rows.")
        
        # Make predictions
        predicted_qualities = model.predict(test_x)
        
        # Calculate evaluation metrics
        (rmse, mae, r2) = self.eval_metrics(test_y, predicted_qualities)
        
        # Saving metrics as local
        scores = {"rmse": rmse, "mae": mae, "r2": r2}
        save_json(path=Path(self.config.metric_file_name), data=scores)



