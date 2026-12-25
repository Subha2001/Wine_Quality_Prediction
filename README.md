# End-to-End-Machine-Learning-Pipeline


## Workflows

1. Update config.yaml
2. Update schema.yaml
3. Update params.yaml
4. Update the entity
5. Update the configuration manager in src config
6. Update the components
7. Update the pipeline
8. Update the main.py
9. Update the api.py (FastAPI prediction server)
10. Update the app.py (Streamlit UI)



# How to run?
### STEPS:

Clone the repository

```bash
https://github.com/entbappy/End-to-End-Machine-Learning-Pipeline
```

### STEP 01 — Create a conda environment and install dependencies

```bash
conda create -n mlproj python=3.10 -y
conda activate mlproj
```

Install the project package (makes `src/mlProject` importable) and all dependencies:

```bash
pip install -e .
pip install -r requirements.txt
```

---

### STEP 02 — Start MLflow tracking server (before training)

Open a dedicated terminal and run:

```bash
mlflow ui --host 0.0.0.0 --port 5000
```

> Keep this terminal open throughout. Open http://localhost:5000 in a browser.  
> All training and evaluation metrics are logged here automatically when `main.py` runs.

---

### STEP 03 — Train the model

```bash
python main.py
```

This runs all 5 pipeline stages in sequence:

| Stage | What it does |
|---|---|
| Data Ingestion | Downloads and extracts `winequality-red.csv` |
| Data Validation | Checks column names and dtypes against `schema.yaml` |
| Data Transformation | Cleans, engineers features, splits, scales. Locks drift baseline on first run |
| Model Trainer | GridSearchCV over ElasticNet; logs best params + CV scores to MLflow |
| Model Evaluation | Scores on test set; logs RMSE/MAE/R² to MLflow; checks model drift thresholds |

After training, open http://localhost:5000, select the `wine-quality` experiment, and compare `train` and `evaluate` runs.

**To retrain** (e.g. after updating `params.yaml` or adding new data), simply re-run:

```bash
python main.py
```

On every run after the first, data drift is automatically checked against the locked baseline — results are written to `artifacts/data_transformation/drift_status.txt`.

**To tune hyperparameters without changing code**, edit `params.yaml`:

```yaml
ElasticNet:
  param_grid:
    alpha: [0.001, 0.01, 0.1, 1.0]
    l1_ratio: [0.1, 0.5, 0.9]

ModelDriftThresholds:
  min_r2: 0.50
  max_rmse: 0.65
  max_mae: 0.50
```

Then rerun `python main.py` — new runs appear as separate entries in MLflow.

---

### STEP 04 — Start the prediction API server

In a new terminal:

```bash
python api.py
```

> The API loads the trained model once at startup.  
> Endpoints: `GET /health` (liveness check) · `POST /predict` (returns quality score + timestamp).  
> Set the `WINE_API_URL` environment variable to point the UI at a remote API host.

---

### STEP 05 — Start the Streamlit UI

In another new terminal:

```bash
streamlit run app.py
```

> Opens at http://localhost:8501  
> The UI checks `/health` on load — the input form only appears when the API is reachable.  
> Enter the 11 wine physicochemical properties and click **Predict Wine Quality**.


# Data Flow of this Code:

### Training pipeline
```
config.yaml → configuration.py → config_entity.py → component → pipeline
```

- **config.yaml** — main YAML file defining all project settings (paths, schema, parameters, etc.).
- **schema.yaml** — declares expected column names, types, skewed columns, and the target column.
- **params.yaml** — holds the ElasticNet `param_grid` used by GridSearchCV.
- **configuration.py** — reads all three YAML files, parses them via `ConfigBox`, and builds frozen dataclasses for each pipeline stage.
- **config_entity.py** — defines the config dataclasses (`DataIngestionConfig`, `DataTransformationConfig`, etc.). Type-safe containers passed to every component.

### Serving architecture
```
main.py (train) → artifacts/ → api.py (FastAPI) ← app.py (Streamlit)
```

- **api.py** — FastAPI server that loads the trained model once at startup (via `lifespan`) and exposes:
  - `GET  /health` — liveness check; returns `model_loaded` status.
  - `POST /predict` — accepts 11 wine-feature fields (Pydantic-validated, all `>= 0`), returns `prediction` and `timestamp`.
- **app.py** — Streamlit UI; calls the API over HTTP (`requests`). Does not import `mlProject` directly. Set `WINE_API_URL` to override the default `http://localhost:8000`.


# AWS-CICD-Deployment-with-Github-Actions

## 1. Login to AWS console.

## 2. Create IAM user for deployment

	#with specific access

	1. EC2 access : It is virtual machine

	2. ECR: Elastic Container registry to save your docker image in aws


	#Description: About the deployment

	1. Build docker image of the source code

	2. Push your docker image to ECR

	3. Launch Your EC2 

	4. Pull Your image from ECR in EC2

	5. Lauch your docker image in EC2

	#Policy:

	1. AmazonEC2ContainerRegistryFullAccess

	2. AmazonEC2FullAccess

	
## 3. Create ECR repo to store/save docker image
    - Save the URI: 315865595366.dkr.ecr.us-east-1.amazonaws.com/winerepo

	
## 4. Create EC2 machine (Ubuntu) 

## 5. Open EC2 and Install docker in EC2 Machine:
	
	
	#optinal

	sudo apt-get update -y

	sudo apt-get upgrade
	
	#required

	curl -fsSL https://get.docker.com -o get-docker.sh

	sudo sh get-docker.sh

	sudo usermod -aG docker ubuntu

	newgrp docker
	
# 6. Configure EC2 as self-hosted runner:
    setting>actions>runner>new self hosted runner> choose os> then run command one by one


# 7. Setup github secrets:

    AWS_ACCESS_KEY_ID=

    AWS_SECRET_ACCESS_KEY=

    AWS_REGION = us-east-1

    AWS_ECR_LOGIN_URI = demo>>  566373416292.dkr.ecr.ap-south-1.amazonaws.com

    ECR_REPOSITORY_NAME = simple-app
