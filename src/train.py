
"""
train.py

This script is responsible for:
- Loading processed data
- Applying preprocessing
- Training the final XGBoost model
- Saving the trained model and scaler

This file should be run ONLY when training or retraining the model.
"""

import pandas as pd
import joblib
import os

from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from src.preprocessing import (
    preprocess_dataframe,
    save_scaler
)

# =========================
# PATH CONFIG
# =========================

DATA_PATH = "data/processed/emp_feature_engineered.csv"
MODEL_PATH = "models/burnout_xgboost_final.pkl"
SCALER_PATH = "models/scaler.pkl"

RANDOM_STATE = 42


# =========================
# LOAD DATA
# =========================

def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pd.read_csv(path)


# =========================
# TRAINING PIPELINE
# =========================

def train_model():
    print("🔹 Loading dataset...")
    df = load_data(DATA_PATH)

    print("🔹 Applying preprocessing & feature engineering...")
    X, y, scaler = preprocess_dataframe(df, training=True)

    print("🔹 Saving scaler...")
    save_scaler(scaler, SCALER_PATH)

    print("🔹 Splitting data (train / test)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Calculate class imbalance ratio for scale_pos_weight
    negative = (y_train == 0).sum()
    positive = (y_train == 1).sum()
    scale_pos_weight = negative / positive
    eval_metric="aucpr"


    print(f"🔹 scale_pos_weight set to {scale_pos_weight:.2f}")

    print("🔹 Training XGBoost model...")

    model = XGBClassifier(
        objective="binary:logistic",
        n_estimators=300,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=(len(y_train) - sum(y_train)) / sum(y_train),
        random_state=RANDOM_STATE,
        eval_metric="logloss",
        use_label_encoder=False
    )

    model.fit(
        X_train,
        y_train,
       
    )

    print("🔹 Evaluating model on test data...")
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))

    print("🔹 Saving trained model...")
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    print("✅ Training completed successfully.")
    print(f"📦 Model saved at: {MODEL_PATH}")
    print(f"📦 Scaler saved at: {SCALER_PATH}")


# =========================
# ENTRY POINT
# =========================

if __name__ == "__main__":
    train_model()
