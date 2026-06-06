import pandas as pd
import numpy as np
import os
import mlflow
import mlflow.sklearn
from mlProject import logger
from sklearn.linear_model import ElasticNet
from sklearn.model_selection import GridSearchCV
import joblib
from mlProject.entity.config_entity import ModelTrainerConfig

class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig):
        self.config = config

    # Keep the supervised target as an explicit 1D Series for sklearn fit/predict consistency.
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

    
    def train(self):
        # Load training data
        train_data = pd.read_csv(self.config.train_data_path)

        # Split features and target variable
        train_x = train_data.drop([self.config.target_column], axis=1)
        train_y = self._extract_target_series(train_data)

        # Fail early if feature rows and target rows drift out of sync before model fitting.
        if train_x.shape[0] != train_y.shape[0]:
            raise ValueError("Training features and target must have the same number of rows.")

        # Hyperparameter tuning with GridSearchCV on training data only.
        base_model = ElasticNet(random_state=42)
        search = GridSearchCV(base_model, self.config.param_grid, cv=self.config.cv, scoring="r2", n_jobs=-1)
        search.fit(train_x, train_y)

        # ── Log every parameter combination with per-fold scores ─────────────
        cv_results = search.cv_results_
        n_splits    = search.n_splits_
        n_candidates = len(cv_results["params"])

        logger.info("=" * 60)
        logger.info("GridSearchCV Results — All Parameter Combinations:")
        logger.info("=" * 60)
        for i in range(n_candidates):
            params = cv_results["params"][i]
            fold_scores = [cv_results[f"split{j}_test_score"][i] for j in range(n_splits)]
            mean_score  = cv_results["mean_test_score"][i]
            logger.info(f"Params: {params}")
            for j, score in enumerate(fold_scores):
                logger.info(f"  Fold {j+1:2d}: R2 = {score:.4f}")
            logger.info(f"  Mean R2 across {n_splits} folds: {mean_score:.4f}")
            logger.info("-" * 40)

        # ── Log best combination and best individual fold ─────────────────────
        best_idx         = search.best_index_
        best_fold_scores = [cv_results[f"split{j}_test_score"][best_idx] for j in range(n_splits)]
        best_fold_num    = int(np.argmax(best_fold_scores)) + 1
        best_fold_r2     = float(np.max(best_fold_scores))

        logger.info("=" * 60)
        logger.info(f"Best Parameters   : {search.best_params_}")
        logger.info(f"Best Mean CV R2   : {search.best_score_:.4f}")
        logger.info(f"Best Single Fold  : Fold {best_fold_num} with R2 = {best_fold_r2:.4f}")
        logger.info("=" * 60)

        # Log best hyperparameters, CV scores, and trained model to MLflow
        mlflow.set_tracking_uri(self.config.mlflow_tracking_uri)
        mlflow.set_experiment(self.config.experiment_name)
        with mlflow.start_run(run_name="train"):
            mlflow.log_params(search.best_params_)
            mlflow.log_metric("best_cv_r2", search.best_score_)
            mlflow.log_metric("best_fold_r2", best_fold_r2)
            mlflow.sklearn.log_model(search.best_estimator_, artifact_path="model")
            logger.info(f"MLflow run logged to experiment '{self.config.experiment_name}'")

        # Save the best estimator found by GridSearchCV
        joblib.dump(search.best_estimator_, os.path.join(self.config.root_dir, self.config.model_name))

