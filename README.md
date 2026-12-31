# End-to-End Wine Quality Prediction

🍷 Predicting wine quality from physicochemical properties, built as a
modular machine-learning pipeline: data ingestion from MongoDB, validation,
transformation, model training, evaluation and model pushing, served
through a **FastAPI** web app and deployed live on **Render** with Docker.

**Live demo:** https://end-to-end-wine-quality-prediction-sk9f.onrender.com
(free tier — the first load may take about a minute while the service
wakes up).

**Tech stack:** Python · scikit-learn · MongoDB · FastAPI · Docker · Render

## Objective

- Predict wine quality from measurable chemical properties of the wine.
- Practise an end-to-end, modular ML workflow: data ingestion, validation,
  transformation, model training, evaluation and prediction as separate
  components.
- Serve predictions through a FastAPI web app, packaged with Docker and
  deployed on Render.

## Dataset

- Wine Quality dataset: physicochemical measurements such as fixed acidity,
  volatile acidity, citric acid, residual sugar, chlorides, sulphur dioxide,
  density, pH, sulphates and alcohol, with a quality score as the target.
- Data is loaded from MongoDB during the ingestion stage; the connection
  string is read from an environment variable, never hard-coded.

## Pipeline

1. **Data ingestion** — load data from MongoDB, split train/test.
2. **Data validation** — check columns against `config/schema.yaml`.
3. **Data transformation** — preprocessing for the 11 numeric features.
4. **Model training** — GridSearchCV over RandomForest and ExtraTrees
   classifiers (`config/model.yaml`).
5. **Model evaluation** — compare against the previously accepted model.
6. **Model pusher** — copy the accepted model to `best_model/model.pkl`,
   which the prediction pipeline loads.

## Web App (FastAPI)

- `/` — prediction form (11 chemical properties)
- `/predict` — form result page with the predicted quality score
- `/api/predict` — JSON API
- `/docs` — interactive API documentation (built into FastAPI)
- `/health` — health check

Run locally after installing requirements:

```
uvicorn app:app --reload
```

Then open `http://127.0.0.1:8000`.

## Deployment

The app is packaged with the included `Dockerfile` (Python 3.11 slim,
dependencies from `requirements.txt`, model copied in with the code) and
deployed as a free Docker Web Service on Render.

## Tools and Technologies

- Python, Pandas, NumPy, scikit-learn
- MongoDB for data storage and ingestion
- FastAPI + Uvicorn for the web app, Docker for packaging, Render for hosting

## References

- Cortez, P. et al. (2009). Modeling wine preferences by data mining from
  physicochemical properties. *Decision Support Systems*, 47(4), 547–553.
- Wine Quality dataset, UCI Machine Learning Repository:
  https://archive.ics.uci.edu/dataset/186/wine+quality
- scikit-learn documentation: https://scikit-learn.org/stable/
- FastAPI documentation: https://fastapi.tiangolo.com/

# Workflow

1. constant

2. config_entity

3. artifact_entity

4. component

5. pipeline

6. app.py / demo.py

# How to run?

```
git clone https://github.com/arfinmahmudshiblu/End-to-End-Wine-Quality-Prediction.git

```

```
conda create -n cvdev python=3.11 -y

```

```
conda activate cvdev

```

```
pip install -r requirements.txt

```

# Export the environment variable

```
export MONGODB_URL="your-mongodb-connection-string"

```

# First Work Flow(Data Ingestion)

1. constant

2. config_entity.py

3. artifact_entity.py

4. mongodb_connection.py

5. winequality_data.py

6. component_data_ingestion.py

7. training_pipeline.py

8. demo.py
