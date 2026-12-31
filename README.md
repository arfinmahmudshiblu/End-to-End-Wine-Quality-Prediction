# End-to-End Wine Quality Prediction

Predicting wine quality from physicochemical properties, built as a modular
machine-learning pipeline with data ingestion from MongoDB, model training
and a Flask web app. This project follows a production-style structure:
configuration, entities, components and pipelines are kept in separate files
so each stage can be developed and tested on its own.

**Status:** work in progress. The pipeline structure and data ingestion stage
are in place; training results and deployment will be added after the full
local run is verified.

**Tech stack:** Python · scikit-learn · MongoDB · Flask · Docker

## Objective

- Predict wine quality from measurable chemical properties of the wine.
- Practise an end-to-end, modular ML workflow: data ingestion, validation,
  transformation, model training and prediction as separate components.
- Serve predictions through a Flask app (deployment planned).

## Dataset

- Wine Quality dataset: physicochemical measurements such as fixed acidity,
  volatile acidity, citric acid, residual sugar, chlorides, sulphur dioxide,
  density, pH, sulphates and alcohol, with a quality score as the target.
- Data is loaded from MongoDB during the ingestion stage; the connection
  string is read from an environment variable, never hard-coded.

## Tools and Technologies

- Python, Pandas, NumPy, scikit-learn
- MongoDB for data storage and ingestion
- Flask for the web app, Docker for packaging

## References

- Cortez, P. et al. (2009). Modeling wine preferences by data mining from
  physicochemical properties. *Decision Support Systems*, 47(4), 547–553.
- Wine Quality dataset, UCI Machine Learning Repository:
  https://archive.ics.uci.edu/dataset/186/wine+quality
- scikit-learn documentation: https://scikit-learn.org/stable/
- Flask documentation: https://flask.palletsprojects.com/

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
