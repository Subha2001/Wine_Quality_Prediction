"""Wine Quality Prediction — FastAPI serving layer.

Start the API server (from the repo root):
    uvicorn api:app --host 0.0.0.0 --port 8000 --reload

Then start the Streamlit dashboard in a separate terminal:
    streamlit run app.py
"""

import sys
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import numpy as np

# Ensure src/ is importable when api.py is run from the repo root.
_ROOT = Path(__file__).resolve().parent
_SRC = _ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from mlProject.pipeline.prediction import PredictionPipeline


# ---------------------------------------------------------------------------
# Lifespan: load the model once at startup, release at shutdown
# ---------------------------------------------------------------------------
_pipeline: Optional[PredictionPipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load PredictionPipeline at startup so every request reuses the same instance."""
    global _pipeline
    # Raises FileNotFoundError with a clear message if artifacts are missing.
    _pipeline = PredictionPipeline()
    yield
    _pipeline = None


app = FastAPI(
    title="Wine Quality Prediction API",
    version="1.0.0",
    description="ElasticNet regression model — predicts red-wine quality scores (0–10).",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# Request / Response schemas
# ---------------------------------------------------------------------------
class WineFeatures(BaseModel):
    fixed_acidity: float       = Field(..., ge=0, description="Fixed acidity (g/dm³)")
    volatile_acidity: float    = Field(..., ge=0, description="Volatile acidity (g/dm³)")
    citric_acid: float         = Field(..., ge=0, description="Citric acid (g/dm³)")
    residual_sugar: float      = Field(..., ge=0, description="Residual sugar (g/dm³)")
    chlorides: float           = Field(..., ge=0, description="Chlorides (g/dm³)")
    free_sulfur_dioxide: float = Field(..., ge=0, description="Free SO₂ (mg/dm³)")
    total_sulfur_dioxide: float = Field(..., ge=0, description="Total SO₂ (mg/dm³)")
    density: float             = Field(..., ge=0, description="Density (g/cm³)")
    pH: float                  = Field(..., ge=0, le=14, description="pH level")
    sulphates: float           = Field(..., ge=0, description="Sulphates (g/dm³)")
    alcohol: float             = Field(..., ge=0, le=100, description="Alcohol content (%)")


class PredictionResponse(BaseModel):
    prediction: float
    timestamp: str


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    """Check whether the API is up and the model is loaded."""
    return {"status": "ok", "model_loaded": _pipeline is not None}


@app.post("/predict", response_model=PredictionResponse)
def predict(features: WineFeatures):
    """Accept wine physicochemical properties and return a predicted quality score."""
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="Model is not loaded.")

    data = np.array([[
        features.fixed_acidity, features.volatile_acidity, features.citric_acid,
        features.residual_sugar, features.chlorides, features.free_sulfur_dioxide,
        features.total_sulfur_dioxide, features.density, features.pH,
        features.sulphates, features.alcohol,
    ]])

    result = _pipeline.predict(data)
    return PredictionResponse(
        prediction=float(result[0]),
        timestamp=datetime.now(timezone.utc).isoformat(),
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
