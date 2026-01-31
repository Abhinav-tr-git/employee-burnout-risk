import pandas as pd
import joblib
from fastapi import FastAPI
from app.schemas import EmployeeData
from src.preprocessing import preprocess_dataframe, load_scaler

app = FastAPI(title="Employee Burnout Risk API")

model = joblib.load("models/burnout_xgboost_tuned.pkl")
scaler = load_scaler("models/scaler.pkl")

@app.post("/predict")
def predict_risk(employee: EmployeeData):
    input_df, _, _ = preprocess_dataframe(
        pd.DataFrame([employee.dict()]),
        scaler=scaler,
        training=False
    )

    probability = model.predict_proba(input_df)[0][1]
    prediction = int(probability >= 0.35)

    return {
        "burnout_risk": prediction,
        "risk_probability": round(float(probability), 3)
    }
