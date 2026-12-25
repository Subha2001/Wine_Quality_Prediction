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
### STEP 01- Create a conda environment after opening the repository

```bash
conda create -n mlproj python=3.8 -y
```

```bash
conda activate mlproj
```


### STEP 02- install the requirements
```bash
pip install -r requirements.txt
```

### STEP 03- run the training pipeline
```bash
python main.py
```

### STEP 04- start the prediction API server
```bash
uvicorn api:app --host 0.0.0.0 --port 8000 --reload
```

> The API exposes `POST /predict` and `GET /health` on port 8000.  
> Set the `WINE_API_URL` environment variable to point the UI at a remote API host.

### STEP 05- start the Streamlit app (in a separate terminal)
```bash
streamlit run app.py
```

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
