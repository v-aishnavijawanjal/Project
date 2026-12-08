"""
train_yield_model.py
---------------------
Trains a real Machine Learning model (Random Forest Regressor) to predict
crop yield, using the historical agricultural dataset (data/crop_yield.csv).

Features used   : Crop, Season, State, Area, Annual_Rainfall, Fertilizer, Pesticide
Target          : Yield (tonnes/hectare - as defined by the source dataset)

Run:
    python ml/train_yield_model.py

Produces:
    ml/yield_model.pkl        -> trained RandomForestRegressor pipeline
    ml/yield_meta.json        -> dropdown options + feature ranges (used by the UI)
    ml/yield_model_report.txt -> evaluation metrics
"""

import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "crop_yield.csv")
MODEL_PATH = os.path.join(BASE_DIR, "ml", "yield_model.pkl")
META_PATH = os.path.join(BASE_DIR, "ml", "yield_meta.json")
REPORT_PATH = os.path.join(BASE_DIR, "ml", "yield_model_report.txt")

CATEGORICAL_FEATURES = ["Crop", "Season", "State"]
NUMERIC_FEATURES = ["Area", "Annual_Rainfall", "Fertilizer", "Pesticide"]
TARGET = "Yield"


def load_data():
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]
    for c in CATEGORICAL_FEATURES:
        df[c] = df[c].astype(str).str.strip()

    # Basic cleaning: drop impossible / missing rows, clip extreme outliers
    df = df.dropna(subset=CATEGORICAL_FEATURES + NUMERIC_FEATURES + [TARGET])
    df = df[(df["Area"] > 0) & (df["Annual_Rainfall"] >= 0) & (df[TARGET] >= 0)]

    # The raw dataset has a handful of extreme-outlier yields (data entry issues).
    # Clip to the 99.5th percentile so they don't dominate the model.
    cap = df[TARGET].quantile(0.995)
    df = df[df[TARGET] <= cap]
    return df


def build_pipeline():
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
            ("num", "passthrough", NUMERIC_FEATURES),
        ]
    )
    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=18,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42,
    )
    pipeline = Pipeline(steps=[("preprocess", preprocessor), ("model", model)])
    return pipeline


def main():
    df = load_data()
    X = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    preds = pipeline.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    r2 = r2_score(y_test, preds)

    # Log-scale R2 is more meaningful here since yield is heavily right-skewed
    log_r2 = r2_score(np.log1p(y_test), np.log1p(np.clip(preds, 0, None)))

    report = (
        f"Rows used for training : {len(df)}\n"
        f"Test MAE                : {mae:.3f}\n"
        f"Test R2 (raw)           : {r2:.3f}\n"
        f"Test R2 (log1p scale)   : {log_r2:.3f}\n"
    )
    print(report)
    with open(REPORT_PATH, "w") as f:
        f.write(report)

    joblib.dump(pipeline, MODEL_PATH)

    meta = {
        "crops": sorted(df["Crop"].unique().tolist()),
        "seasons": sorted(df["Season"].unique().tolist()),
        "states": sorted(df["State"].unique().tolist()),
        "ranges": {
            "Area": [float(df["Area"].min()), float(df["Area"].max())],
            "Annual_Rainfall": [
                float(df["Annual_Rainfall"].min()),
                float(df["Annual_Rainfall"].max()),
            ],
            "Fertilizer": [float(df["Fertilizer"].min()), float(df["Fertilizer"].max())],
            "Pesticide": [float(df["Pesticide"].min()), float(df["Pesticide"].max())],
        },
    }
    with open(META_PATH, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"Saved model to  {MODEL_PATH}")
    print(f"Saved metadata to {META_PATH}")


if __name__ == "__main__":
    main()
