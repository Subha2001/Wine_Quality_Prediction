################################
# Prediction Pipeline Module — used by app.py (Streamlit UI)
################################

import joblib
import numpy as np
import pandas as pd
from mlProject import logger
from mlProject.constants import DEFAULT_ARTIFACT_PATHS, ArtifactPaths, SCHEMA_FILE_PATH
from mlProject.utils.common import read_yaml



class PredictionPipeline:
    # Original 11 input features from the Streamlit UI
    RAW_FEATURE_COLS = [
        "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
        "chlorides", "free sulfur dioxide", "total sulfur dioxide",
        "density", "pH", "sulphates", "alcohol"
    ]

    # Load model artifacts from one shared path object so inference works even if the process starts from a different cwd.
    def __init__(self, artifact_paths: ArtifactPaths = DEFAULT_ARTIFACT_PATHS):
        # Allow custom artifact paths for testing or alternate approved model bundles.
        self.artifact_paths = artifact_paths
        # Read skewed columns from schema.yaml so inference always matches the training pipeline.
        self.SKEWED_COLS = list(read_yaml(SCHEMA_FILE_PATH).SKEWED_COLUMNS)
        self.model       = self._load_artifact(self.artifact_paths.model_path, "Model")
        self.scaler      = self._load_artifact(self.artifact_paths.scaler_path, "Scaler")
        self.clip_bounds = self._load_artifact(self.artifact_paths.clip_bounds_path, "Clip bounds")

    def _load_artifact(self, path, name: str):
        """Load a joblib artifact, surfacing a clear message if the file is missing."""
        try:
            return joblib.load(path)
        except FileNotFoundError:
            raise FileNotFoundError(
                f"{name} artifact not found at '{path}'. "
                "Run `python main.py` to train the model and generate all artifacts before serving."
            ) from None

    def _validate_input(self, data: np.ndarray) -> None:
        """Validate shape, dtype, null values, and non-negativity before any transformation."""
        if data.ndim != 2 or data.shape[1] != len(self.RAW_FEATURE_COLS):
            raise ValueError(
                f"Expected input shape (n, {len(self.RAW_FEATURE_COLS)}), got {data.shape}. "
                f"Required columns: {self.RAW_FEATURE_COLS}"
            )
        if not np.issubdtype(data.dtype, np.number):
            raise ValueError(f"Input dtype must be numeric, got {data.dtype}.")
        if np.any(np.isnan(data)):
            raise ValueError(
                f"Input contains NaN values — all {len(self.RAW_FEATURE_COLS)} features must be provided."
            )
        if np.any(data < 0):
            raise ValueError(
                "Input contains negative values — all wine physicochemical features must be non-negative."
            )

    # To ensure the prediction pipeline applies the same transformations as the training pipeline, we need to replicate the pre-split transformations (log1p + feature engineering) and post-split transformation (IQR clipping) in the same order before scaling and prediction.
    def _apply_pretransforms(self, df: pd.DataFrame) -> pd.DataFrame:
        """Mirror the pre-split transformations from DataTransformation."""
        for col in self.SKEWED_COLS:
            df[col] = np.log1p(df[col])
        df["free_to_total_so2_ratio"] = df["free sulfur dioxide"] / (df["total sulfur dioxide"] + 1e-6)
        df["acidity_ratio"] = df["volatile acidity"] / (df["fixed acidity"] + 1e-6)
        return df

    # Apply IQR clipping using bounds fitted on the training set to ensure consistency with the model's training conditions while preventing data leakage
    def _apply_clip_bounds(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply IQR clip bounds that were fitted on the training set."""
        for col, (lower, upper) in self.clip_bounds.items():
            if col in df.columns:
                df[col] = df[col].clip(lower, upper)
        return df

    def predict(self, data):
        if not isinstance(data, np.ndarray):
            data = np.array(data)
        self._validate_input(data)

        df = pd.DataFrame(data, columns=self.RAW_FEATURE_COLS)

        df = self._apply_pretransforms(df)   # pre-split: log1p + feature engineering
        df = self._apply_clip_bounds(df)     # post-split: IQR clipping

        # Ensure the same feature order as the scaler and model were trained on to prevent misalignment issues during transformation and prediction
        if hasattr(self.scaler, "feature_names_in_"):
            # Reorders (and possibly subsets) the DataFrame columns to match the scaler’s expected order
            df = df[list(self.scaler.feature_names_in_)]
        # Scales the features using the saved scaler, returning a new DataFrame with the same column names
        df_scaled = pd.DataFrame(self.scaler.transform(df), columns=df.columns)

        # Checks if the trained model (e.g., ElasticNet) has a feature_names_in_ attribute
        if hasattr(self.model, "feature_names_in_"):
            # Reorders (and possibly subsets) the scaled DataFrame columns to match the model’s expected order, ensuring that the features are in the correct sequence for prediction
            df_scaled = df_scaled[list(self.model.feature_names_in_)]

        result = self.model.predict(df_scaled)
        logger.info(
            "Prediction | model=%s | inputs=%s | output=%s",
            self.artifact_paths.model_path.name,
            data.tolist(),
            result.tolist(),
        )
        return result