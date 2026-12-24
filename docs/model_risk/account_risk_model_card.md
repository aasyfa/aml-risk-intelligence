# Account Risk Model Card

## Purpose

The account model estimates review priority from account-level activity aggregates while excluding laundering count, laundering rate, and target-label fields from model features.

## Training Data

- Prepared account rows: 515,088
- Training rows: 360,561
- Validation rows: 77,263
- Test rows: 77,264
- Split: stratified random 70% train / 15% validation / 15% test

## Model

- Preprocessing: median imputation and numeric standardization
- Estimator: class-balanced logistic regression
- Stored artifact: `models/account_risk_model.joblib`
- Decision threshold: 0.715396

## Current Held-Out Test Evidence

- Accuracy: 0.9270
- ROC-AUC: 0.7719
- PR-AUC: 0.0456
- Precision: 0.0444
- Recall: 0.2390
- F1: 0.0748

## Explainability

The runtime engine provides exact standardized linear-model contributions for the selected account.

## Limitations

The model is a portfolio baseline on synthetic prepared data. It does not include customer due diligence, beneficial ownership, sanctions, geography, case outcomes, or institution-specific controls.
