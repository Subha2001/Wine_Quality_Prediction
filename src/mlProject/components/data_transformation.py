import os
import time
import numpy as np # for log1p transformation
from mlProject import logger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler # for feature scaling
import pandas as pd
import joblib # for saving scaler and clip bounds for inference
from mlProject.entity.config_entity import DataTransformationConfig


class DataTransformation:
    def __init__(self, config: DataTransformationConfig):
        self.config = config

    # ── PRE-SPLIT: applied to the full dataset ───────────────────────────────

    # 1. Remove exact duplicates (visible in raw data, not just index duplicates)
    def remove_duplicates(self, data: pd.DataFrame) -> pd.DataFrame:
        """Remove exact duplicate rows visible in the raw wine dataset."""
        before = len(data)
        data = data.drop_duplicates().reset_index(drop=True)
        logger.info(f"Removed {before - len(data)} duplicate rows. Remaining: {len(data)}")
        return data

    # 2. Log-transform skewed features to reduce the impact of extreme values on model training
    def log_transform_skewed_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """log1p on right-skewed columns to reduce the effect of extreme values."""

        # Skewed distributions compress extreme values
        # Applied pre-split so train and test use the same transformed scale — no leakage risk here because we're not fitting any statistics
        for col in self.config.skewed_cols:
            data[col] = np.log1p(data[col])
        logger.info(f"Applied log1p transform to: {self.config.skewed_cols}")
        return data

    # 3. Add engineered features based on domain knowledge to enhance model's ability to capture relevant patterns
    def add_engineered_features(self, data: pd.DataFrame) -> pd.DataFrame:
        """Add domain-relevant features before split so both sets share the same feature space."""
        
        # Proportion of free SO2 in total SO2 (preservation quality indicator)
        data["free_to_total_so2_ratio"] = data["free sulfur dioxide"] / (data["total sulfur dioxide"] + 1e-6)
        # Volatile to fixed acidity balance (high = sourness / spoilage risk)
        
        data["acidity_ratio"] = data["volatile acidity"] / (data["fixed acidity"] + 1e-6)
        logger.info("Added engineered features: free_to_total_so2_ratio, acidity_ratio")
        return data



    # ── POST-SPLIT: fit on train only, then apply to both ────────────────────

    # 4. Clip outliers using IQR bounds fitted on the training set to prevent extreme values from skewing model training while avoiding data leakage
    def clip_outliers_iqr(self, train: pd.DataFrame, test: pd.DataFrame) -> tuple:
        """Clip outliers with IQR bounds fitted on train only. Bounds saved for inference."""
        feature_cols = [c for c in train.columns if c != self.config.target_col]
        bounds = {}
        
        # Fit IQR bounds on train and apply to both train and test to prevent data leakage while ensuring consistent handling of outliers for the model
        for col in feature_cols:
            q1, q3 = train[col].quantile(0.25), train[col].quantile(0.75)
            iqr = q3 - q1
            lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
            bounds[col] = (lower, upper)
            
            # Manually apply clipping to train and test using the same bounds to ensure the model sees the same feature distributions during training and inference
            train[col] = train[col].clip(lower, upper)
            test[col]  = test[col].clip(lower, upper)
        
        joblib.dump(bounds, os.path.join(self.config.root_dir, "clip_bounds.joblib"))
        logger.info("IQR clip bounds fitted on train and saved")
        return train, test

    # 5. Standard scale features using statistics from the training set to ensure all features contribute equally to model training while preventing data leakage by fitting only on train
    def scale_features(self, train: pd.DataFrame, test: pd.DataFrame) -> tuple:
        """Fit StandardScaler on train features only, transform both. Scaler saved for inference."""
        feature_cols = [c for c in train.columns if c != self.config.target_col]
        
        scaler = StandardScaler()
        # Fit on train and transform both train and test to prevent data leakage while ensuring consistent scaling for the model
        train[feature_cols] = scaler.fit_transform(train[feature_cols])
        test[feature_cols]  = scaler.transform(test[feature_cols])
        
        joblib.dump(scaler, os.path.join(self.config.root_dir, "scaler.joblib"))
        logger.info("StandardScaler fitted on train and saved")
        return train, test


    # ── Main entry point ─────────────────────────────────────────────────────
    def train_test_splitting(self):        run_start = time.time()  # record start time to verify artifacts are freshly written        data = pd.read_csv(self.config.data_path)
        logger.info(f"Loaded dataset: {data.shape}")

        # PRE-SPLIT
        data = self.remove_duplicates(data)              # 1. drop exact duplicate rows
        data = self.log_transform_skewed_features(data)  # 2. fix right-skewed distributions
        data = self.add_engineered_features(data)        # 3. add domain-derived features

        # SPLIT
        train, test = train_test_split(data, test_size=self.config.test_size, random_state=42)
        logger.info(f"Train shape: {train.shape} | Test shape: {test.shape}")

        # POST-SPLIT
        train, test = self.clip_outliers_iqr(train, test)  # 4. clip outliers (IQR bounds)
        clip_path = os.path.join(self.config.root_dir, "clip_bounds.joblib")
        assert os.path.getmtime(clip_path) >= run_start, (
            "clip_bounds.joblib mtime predates this run — artifact was not written by clip_outliers_iqr"
        )
        train, test = self.scale_features(train, test)     # 5. standardise feature scale
        scaler_path = os.path.join(self.config.root_dir, "scaler.joblib")
        assert os.path.getmtime(scaler_path) >= run_start, (
            "scaler.joblib mtime predates this run — artifact was not written by scale_features"
        )

        train.to_csv(os.path.join(self.config.root_dir, "train.csv"), index=False)
        test.to_csv(os.path.join(self.config.root_dir, "test.csv"), index=False)
        logger.info("Split data into training and test sets")
        logger.info(train.shape)
        logger.info(test.shape)
