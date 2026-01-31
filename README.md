# Employee Burnout & Attrition Risk Prediction System

## Overview
Employee burnout and unexpected attrition significantly impact productivity, morale, and hiring costs.
This project delivers a production-ready, end-to-end machine learning system that predicts employee burnout or attrition risk using behavioral, engagement, and career progression signals.

The system is designed for early HR intervention and decision support, not automated decision-making.

## Business Objective
- Identify employees at high risk of burnout or attrition
- Enable proactive HR interventions
- Reduce replacement and onboarding costs
- Support data-driven workforce planning

## Problem Formulation
- Type: Supervised Machine Learning
- Task: Binary Classification
- Target Variable:
  - 0 → Low Risk
  - 1 → High Risk

## Machine Learning Approach
### Key Techniques
- Domain-driven feature engineering
- Class imbalance handling
- XGBoost with hyperparameter tuning
- Business-driven threshold optimization
- Robust validation and stability checks

### Why XGBoost
- Captures non-linear relationships
- Performs well on structured/tabular data
- Handles imbalanced datasets effectively
- Production-friendly and scalable

## Project Structure
employee-burnout-risk/
├── app/
├── src/
├── data/
├── models/
├── notebooks/
├── requirements.txt
├── run_api.py
└── README.md

## Feature Engineering Highlights
- Promotion Gap – career stagnation indicator
- Work-Life Balance Stress Score
- Engagement Risk Score
- Burnout Index – composite behavioral metric

## Model Performance
- Model: Tuned XGBoost Classifier
- Primary Metric: Recall (High-Risk Employees)
- Decision Threshold: 0.35

## Deployment
python run_api.py

Endpoint: POST /predict

## Training and Evaluation
python src/train.py
python src/evaluate.py

## Limitations
- Decision-support only
- Not for punitive use
- Retraining recommended due to concept drift

## Skills Demonstrated
Machine Learning, Feature Engineering, XGBoost, FastAPI, Model Deployment
