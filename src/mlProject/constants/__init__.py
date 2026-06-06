from dataclasses import dataclass
from pathlib import Path


# Resolve the repository root from this package file so internal paths do not depend on the current working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_DIR = PROJECT_ROOT / "src"
ARTIFACTS_ROOT = PROJECT_ROOT / "artifacts"

# Define absolute file paths for configuration, parameters, and schema.
CONFIG_FILE_PATH = PROJECT_ROOT / "config" / "config.yaml"
PARAMS_FILE_PATH = PROJECT_ROOT / "params.yaml"
SCHEMA_FILE_PATH = PROJECT_ROOT / "schema.yaml"


# Keep all inference artifact locations together so the rest of the code imports one shared source of truth.
@dataclass(frozen=True)
class ArtifactPaths:
	model_path: Path
	scaler_path: Path
	clip_bounds_path: Path


# Default artifact paths used by the prediction pipeline during normal app inference.
DEFAULT_ARTIFACT_PATHS = ArtifactPaths(
	model_path=ARTIFACTS_ROOT / "model_trainer" / "model.joblib",
	scaler_path=ARTIFACTS_ROOT / "data_transformation" / "scaler.joblib",
	clip_bounds_path=ARTIFACTS_ROOT / "data_transformation" / "clip_bounds.joblib",
)