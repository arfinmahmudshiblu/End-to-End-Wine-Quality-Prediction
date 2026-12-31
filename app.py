import os

from fastapi import FastAPI, Form, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from wine_quality_prediction.pipline.prediction_pipeline import (
    PredictionPipeline,
    WineQualityData,
)

app = FastAPI(title="Wine Quality Prediction")

# Model ekbar load hobe, app start er somoy
pipeline = None


def get_pipeline() -> PredictionPipeline:
    global pipeline
    if pipeline is None:
        try:
            pipeline = PredictionPipeline()
        except FileNotFoundError as e:
            raise HTTPException(status_code=503, detail=str(e))
    return pipeline


class WineInput(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    pH: float
    sulphates: float
    alcohol: float


def run_prediction(data: WineInput) -> int:
    try:
        model_pipeline = get_pipeline()
        wine_data = WineQualityData(**data.model_dump())
        dataframe = wine_data.get_data_as_dataframe()
        prediction = model_pipeline.predict(dataframe)
        return int(prediction[0])
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def home():
    return """
    <html>
      <head><title>Wine Quality Prediction</title></head>
      <body>
        <h2>Wine Quality Prediction</h2>
        <form action="/predict" method="post">
          <label>Fixed acidity</label><br>
          <input type="number" step="any" name="fixed_acidity" required><br><br>
          <label>Volatile acidity</label><br>
          <input type="number" step="any" name="volatile_acidity" required><br><br>
          <label>Citric acid</label><br>
          <input type="number" step="any" name="citric_acid" required><br><br>
          <label>Residual sugar</label><br>
          <input type="number" step="any" name="residual_sugar" required><br><br>
          <label>Chlorides</label><br>
          <input type="number" step="any" name="chlorides" required><br><br>
          <label>Free sulfur dioxide</label><br>
          <input type="number" step="any" name="free_sulfur_dioxide" required><br><br>
          <label>Total sulfur dioxide</label><br>
          <input type="number" step="any" name="total_sulfur_dioxide" required><br><br>
          <label>Density</label><br>
          <input type="number" step="any" name="density" required><br><br>
          <label>pH</label><br>
          <input type="number" step="any" name="pH" required><br><br>
          <label>Sulphates</label><br>
          <input type="number" step="any" name="sulphates" required><br><br>
          <label>Alcohol</label><br>
          <input type="number" step="any" name="alcohol" required><br><br>
          <input type="submit" value="Predict Quality">
        </form>
      </body>
    </html>
    """


@app.post("/predict", response_class=HTMLResponse)
def predict_form(
    fixed_acidity: float = Form(...),
    volatile_acidity: float = Form(...),
    citric_acid: float = Form(...),
    residual_sugar: float = Form(...),
    chlorides: float = Form(...),
    free_sulfur_dioxide: float = Form(...),
    total_sulfur_dioxide: float = Form(...),
    density: float = Form(...),
    pH: float = Form(...),
    sulphates: float = Form(...),
    alcohol: float = Form(...),
):
    data = WineInput(
        fixed_acidity=fixed_acidity,
        volatile_acidity=volatile_acidity,
        citric_acid=citric_acid,
        residual_sugar=residual_sugar,
        chlorides=chlorides,
        free_sulfur_dioxide=free_sulfur_dioxide,
        total_sulfur_dioxide=total_sulfur_dioxide,
        density=density,
        pH=pH,
        sulphates=sulphates,
        alcohol=alcohol,
    )
    quality = run_prediction(data)
    return f"""
    <html>
      <body>
        <h2>Predicted Wine Quality: {quality}</h2>
        <a href="/">Predict again</a>
      </body>
    </html>
    """


@app.post("/api/predict")
def predict_api(data: WineInput):
    quality = run_prediction(data)
    return {"predicted_quality": quality}


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)
