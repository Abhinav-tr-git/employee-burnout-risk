"""
preprocessing.py

This module contains all data cleaning and feature engineering logic
used consistently during training and deployment.

IMPORTANT:
- DO NOT change this file after final model validation
- This file must be reused by both training scripts and API
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib
import os


# =========================
# CONSTANTS
# =========================

NUMERICAL_FEATURES = [
    "monthly_income",
    "job_level",
    "tenure_years",
    "promotion_gap",
    "wlb_stress",
    "engagement_risk",
    
]

TARGET_COLUMN = "risk_flag"


# =========================
# FEATURE ENGINEERING
# =========================

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create domain-driven features related to burnout and attrition risk.
    """

    df = df.copy()

    # Promotion gap (career stagnation)
    df["promotion_gap"] = (
        df["tenure_years"] - df["YearsSinceLastPromotion"]
    )

    # Work-life balance stress (invert scale)
    df["wlb_stress"] = 5 - df["WorkLifeBalance"]

    # Engagement risk (invert satisfaction scale)
    df["engagement_risk"] = 5 - df["job_satisfaction_score"]

    # Burnout index (composite risk indicator)
    

    return df


# =========================
# MISSING VALUE HANDLING
# =========================

def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values using robust strategies.
    """

    df = df.copy()

    # Numerical columns → median
    for col in df.select_dtypes(include=["int64", "float64"]).columns:
        df[col] = df[col].fillna(df[col].median())


    # Categorical columns → mode
    for col in df.select_dtypes(include=["object"]).columns:
        df[col].fillna(df[col].mode()[0], inplace=True)

    return df


# =========================
# OUTLIER HANDLING
# =========================

def cap_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cap extreme values using quantiles to reduce noise.
    """

    df = df.copy()

    for col in ["monthly_income"]:
        lower = df[col].quantile(0.01)
        upper = df[col].quantile(0.99)
        df[col] = df[col].clip(lower, upper)

    return df


# =========================
# FULL PREPROCESSING PIPELINE
# =========================

def preprocess_dataframe(
    df: pd.DataFrame,
    scaler: StandardScaler = None,
    training: bool = True
):
    """
    Complete preprocessing pipeline.

    Parameters:
    - df: input dataframe
    - scaler: fitted scaler (used during inference)
    - training: True during training, False during inference

    Returns:
    - X_processed: model-ready features
    - y (only during training)
    - scaler
    """

    df = df.copy()

    # Step 1: Handle missing values
    df = handle_missing_values(df)

    # Step 2: Feature engineering
    df = engineer_features(df)

    # Step 3: Outlier handling
    df = cap_outliers(df)

    # Step 4: Drop unused columns
    drop_cols = [
        "years_since_last_promotion",
        "job_satisfaction_score",
        "work_life_balance"
    ]
    df.drop(columns=drop_cols, inplace=True, errors="ignore")

    # Step 5: Separate target (training only)
    if training:
        y = df[TARGET_COLUMN]
        X = df.drop(TARGET_COLUMN, axis=1)
    else:
        y = None
        X = df

    # Step 6: Scaling
    if training:
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
    else:
        X_scaled = scaler.transform(X)

    X_processed = pd.DataFrame(X_scaled, columns=X.columns)

    return X_processed, y, scaler


# =========================
# SAVE & LOAD SCALER
# =========================

def save_scaler(scaler: StandardScaler, path: str = "models/scaler.pkl"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(scaler, path)


def load_scaler(path: str = "models/scaler.pkl") -> StandardScaler:
    return joblib.load(path)
