# FastAPI web app for wine quality prediction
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


STYLE = """
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    font-family: 'Segoe UI', Arial, sans-serif;
    background: linear-gradient(135deg, #2b0a1e 0%, #5c1031 55%, #7b1e3f 100%);
    min-height: 100vh; padding: 40px 16px; color: #2b0a1e;
  }
  .card {
    max-width: 760px; margin: 0 auto; background: #fffaf5;
    border-radius: 20px; padding: 36px 40px;
    box-shadow: 0 24px 60px rgba(0,0,0,.45);
  }
  h1 { font-size: 30px; text-align: center; color: #5c1031; }
  .sub { text-align: center; color: #8a6d7b; margin: 8px 0 28px; font-size: 15px; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px 22px; }
  label { display: block; font-size: 13px; font-weight: 600;
          color: #5c1031; margin-bottom: 6px; letter-spacing: .3px; }
  input[type=number] {
    width: 100%; padding: 11px 13px; font-size: 15px;
    border: 1.5px solid #e3cdd6; border-radius: 10px; background: #fff;
    outline: none; transition: border-color .2s, box-shadow .2s;
  }
  input[type=number]:focus {
    border-color: #a4133c; box-shadow: 0 0 0 3px rgba(164,19,60,.15);
  }
  button {
    display: block; width: 100%; margin-top: 28px; padding: 15px;
    font-size: 17px; font-weight: 700; color: #fff; border: none;
    border-radius: 12px; cursor: pointer;
    background: linear-gradient(90deg, #a4133c, #5c1031);
    transition: transform .15s, box-shadow .15s;
  }
  button:hover { transform: translateY(-2px);
                 box-shadow: 0 10px 24px rgba(92,16,49,.4); }
  .result { text-align: center; padding: 20px 0 8px; }
  .score {
    display: inline-block; font-size: 72px; font-weight: 800;
    color: #a4133c; line-height: 1.1;
  }
  .again {
    display: inline-block; margin-top: 24px; padding: 12px 30px;
    background: #5c1031; color: #fff; text-decoration: none;
    border-radius: 10px; font-weight: 600;
  }
  .foot { text-align: center; color: #b08a9a; font-size: 13px; margin-top: 26px; }
  @media (max-width: 620px) { .grid { grid-template-columns: 1fr; }
                              .card { padding: 28px 22px; } }
</style>
"""

FIELDS = [
    ("fixed_acidity", "Fixed Acidity", "7.4"),
    ("volatile_acidity", "Volatile Acidity", "0.70"),
    ("citric_acid", "Citric Acid", "0.00"),
    ("residual_sugar", "Residual Sugar", "1.9"),
    ("chlorides", "Chlorides", "0.076"),
    ("free_sulfur_dioxide", "Free Sulfur Dioxide", "11"),
    ("total_sulfur_dioxide", "Total Sulfur Dioxide", "34"),
    ("density", "Density", "0.9978"),
    ("pH", "pH", "3.51"),
    ("sulphates", "Sulphates", "0.56"),
    ("alcohol", "Alcohol (%)", "9.4"),
]


@app.get("/", response_class=HTMLResponse)
def home():
    inputs = "".join(
        f'<div><label>{label}</label>'
        f'<input type="number" step="any" name="{name}" '
        f'placeholder="e.g. {example}" required></div>'
        for name, label, example in FIELDS
    )
    return f"""
    <html>
      <head><title>Wine Quality Prediction</title>{STYLE}</head>
      <body>
        <div class="card">
          <h1>🍷 Wine Quality Prediction</h1>
          <p class="sub">Enter the wine's chemical properties and the
          model will predict its quality score.</p>
          <form action="/predict" method="post">
            <div class="grid">{inputs}</div>
            <button type="submit">Predict Quality</button>
          </form>
          <p class="foot">FastAPI · Machine Learning · End-to-End Pipeline</p>
        </div>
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
      <head><title>Prediction Result</title>{STYLE}</head>
      <body>
        <div class="card">
          <h1>🍷 Predicted Wine Quality</h1>
          <div class="result">
            <div class="score">{quality}</div>
            <p class="sub">out of 10</p>
            <a class="again" href="/">Predict Again</a>
          </div>
          <p class="foot">FastAPI · Machine Learning · End-to-End Pipeline</p>
        </div>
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
