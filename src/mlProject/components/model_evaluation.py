import os
import mlflow
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import numpy as np
import joblib
from mlProject import logger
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

    # Compare current test-set metrics against the configured thresholds.
    # Logs a warning per violated threshold but does not stop the pipeline — the run still completes so metrics are saved and visible in MLflow.
    def _check_model_drift(self, rmse: float, mae: float, r2: float) -> None:
        violations = []
        if r2 < self.config.min_r2:
            violations.append(
                f"r2={r2:.4f} is below min_r2={self.config.min_r2} "
                "(model explains too little variance — concept drift likely)"
            )
        if rmse > self.config.max_rmse:
            violations.append(
                f"rmse={rmse:.4f} exceeds max_rmse={self.config.max_rmse} "
                "(average prediction error too large)"
            )
        if mae > self.config.max_mae:
            violations.append(
                f"mae={mae:.4f} exceeds max_mae={self.config.max_mae} "
                "(median prediction error too large)"
            )

        if violations:
            for msg in violations:
                logger.warning(f"Model drift alert: {msg}")
            logger.warning(
                "Consider retraining with fresh labelled data or revisiting feature engineering."
            )
        else:
            logger.info(
                f"Model drift check PASSED — r2={r2:.4f}, rmse={rmse:.4f}, mae={mae:.4f} "
                "all within configured thresholds."
            )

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

        # Log test metrics and metrics file to MLflow
        mlflow.set_tracking_uri(self.config.mlflow_tracking_uri)
        mlflow.set_experiment(self.config.experiment_name)
        with mlflow.start_run(run_name="evaluate"):
            mlflow.log_metrics({"rmse": rmse, "mae": mae, "r2": r2})
            mlflow.log_artifact(str(self.config.metric_file_name))
            logger.info(f"MLflow metrics logged to experiment '{self.config.experiment_name}'")

        # Check metrics against configured thresholds to detect model / concept drift.
        self._check_model_drift(rmse=rmse, mae=mae, r2=r2)



