"""
evaluate.py

This script performs FINAL model evaluation using:
- Locked preprocessing pipeline
- Saved scaler
- Saved trained model

Purpose:
- Business-focused evaluation
- Final validation before deployment
"""

import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score
)

from src.preprocessing import (
    preprocess_dataframe,
    load_scaler
)

# =========================
# PATH CONFIG
# =========================

DATA_PATH = "data/processed/emp_feature_engineered.csv"

MODEL_PATH = "models/burnout_xgboost_final.pkl"
SCALER_PATH = "models/scaler.pkl"




# =========================
# LOADERS
# =========================

def load_data(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pd.read_csv(path)


def load_model(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found at {path}")
    return joblib.load(path)


# =========================
# EVALUATION PIPELINE
# =========================

def evaluate_model():
    print("🔹 Loading dataset...")
    df = load_data(DATA_PATH)

    print("🔹 Loading scaler...")
    scaler = load_scaler(SCALER_PATH)



   # Split FIRST
    X = df.drop("risk_flag", axis=1)
    y = df["risk_flag"]

    X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
    )

# Apply SAVED preprocessing (NO fitting)
    X_test, _, _ = preprocess_dataframe(
    X_test,
    scaler=scaler,
    training=False
    )



    print("🔹 Loading trained model...")
    model = load_model(MODEL_PATH)

    print("🔹 Generating prediction probabilities...")
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\n🔍 Threshold analysis:")
    for threshold in [0.10, 0.15, 0.20, 0.25]:
        y_pred = (y_prob >= threshold).astype(int)
        print(f"\nThreshold = {threshold}")
        print(classification_report(y_test, y_pred, zero_division=0))


    print("\n📊 CLASSIFICATION REPORT")
    print(classification_report(y_test, y_pred))

    print("\n📊 CONFUSION MATRIX")
    print(confusion_matrix(y_test, y_pred))

    print("\n📊 ROC-AUC SCORE")
    auc = roc_auc_score(y_test, y_prob)

    print("ROC-AUC:", roc_auc_score(y_test, y_prob))


    print("\n✅ Evaluation completed successfully.")


# =========================
# ENTRY POINT
# =========================

if __name__ == "__main__":
    evaluate_model()

