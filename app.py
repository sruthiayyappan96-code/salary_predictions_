import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="Salary Prediction MLOps API")
model = joblib.load("model.joblib")


class ExperienceInput(BaseModel):
    years_experience: float


@app.get("/")
def home():
    return {"status": "ok", "message": "Salary Prediction MLOps API is running"}


@app.post("/predict")
def predict_salary(payload: ExperienceInput):
    input_df = pd.DataFrame({"YearsExperience": [payload.years_experience]})
    prediction = model.predict(input_df)[0]
    return {
        "years_experience": payload.years_experience,
        "predicted_salary": round(float(prediction), 2),
    }