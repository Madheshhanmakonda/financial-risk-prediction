import pandas as pd
import numpy as np
import joblib
import os
import time
import subprocess
import traceback
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()

data = joblib.load("lc_loans_lgb_model.pkl")
model = data["model"]
threshold = data["threshold"]
feature_names = data["features"]

stats = joblib.load("lc_loans_training_stats.pkl")

class LoanInput(BaseModel):
    revenue: float
    dti_n: float
    loan_amnt: float
    fico_n: float
    experience_c: float

@app.post("/predict")
def predict(data: LoanInput):
    try:
        input_df = pd.DataFrame([data.dict()])

        if not os.path.exists("new_data.csv"):
            input_df.to_csv("new_data.csv", index=False)
        else:
            input_df.to_csv("new_data.csv", mode="a", header=False, index=False)

        df = input_df.copy()

        df['loan_to_revenue'] = df['loan_amnt'] / (df['revenue'] + 1e-5)
        df['dti_to_revenue'] = df['dti_n'] / (df['revenue'] + 1e-5)
        df['loan_to_experience'] = df['loan_amnt'] / (df['experience_c'] + 1e-5)

        df['dti_fico'] = df['dti_n'] * df['fico_n']
        df['loan_fico'] = df['loan_amnt'] * df['fico_n']
        df['experience_fico'] = df['experience_c'] * df['fico_n']

        for col in feature_names:
            if col not in df.columns:
                df[col] = 0

        df = df[feature_names]

        prob = model.predict_proba(df)[:,1]
        pred = (prob >= threshold).astype(int)

        drift = False

        for col in ['revenue','dti_n','loan_amnt','fico_n','experience_c']:
            mean = stats["numeric"][col]["mean"]
            std = stats["numeric"][col]["std"]
            val = input_df[col].iloc[0]

            if not (mean - 3*std <= val <= mean + 3*std):
                drift = True

        retrained = False

        if drift:
            try:
                if os.path.exists("new_data.csv"):
                    time.sleep(0.2)
                    df_new = pd.read_csv("new_data.csv")

                    if len(df_new) >= 20:
                        subprocess.Popen(["python", "retrain.py"])
                        retrained = True
            except:
                retrained = False

        return {
            "probability": float(prob[0]),
            "prediction": int(pred[0]),
            "drift_detected": drift,
            "retraining_triggered": retrained
        }

    except Exception as e:
        print(traceback.format_exc())
        return {"error": str(e)}