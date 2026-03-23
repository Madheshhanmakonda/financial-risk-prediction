import pandas as pd
import os
import joblib
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split
import datetime

old_df = pd.read_csv("LC_loans_granting_model_dataset.csv", low_memory=False)

if not os.path.exists("new_data.csv"):
    print("No new data found")
    exit()

new_df = pd.read_csv("new_data.csv")

if new_df.empty:
    exit()

new_df["Default"] = 0

df = pd.concat([old_df, new_df], ignore_index=True)

X = df[['revenue','dti_n','loan_amnt','fico_n','experience_c']].copy()
y = df["Default"]

for col in X.columns:
    X[col].fillna(X[col].mean(), inplace=True)

X['loan_to_revenue'] = X['loan_amnt'] / (X['revenue'] + 1e-5)
X['dti_to_revenue'] = X['dti_n'] / (X['revenue'] + 1e-5)
X['loan_to_experience'] = X['loan_amnt'] / (X['experience_c'] + 1e-5)

X['dti_fico'] = X['dti_n'] * X['fico_n']
X['loan_fico'] = X['loan_amnt'] * X['fico_n']
X['experience_fico'] = X['experience_c'] * X['fico_n']

data = joblib.load("lc_loans_lgb_model.pkl")
feature_names = data["features"]
threshold = data["threshold"]

for col in feature_names:
    if col not in X.columns:
        X[col] = 0

X = X[feature_names]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = LGBMClassifier(class_weight="balanced")
model.fit(X_train, y_train)

joblib.dump({
    "model": model,
    "threshold": threshold,
    "features": feature_names
}, "lc_loans_lgb_model.pkl")

with open("retrain_log.txt", "a") as f:
    f.write(f"{datetime.datetime.now()} - Retrained successfully\n")

if os.path.exists("new_data.csv"):
    os.remove("new_data.csv")