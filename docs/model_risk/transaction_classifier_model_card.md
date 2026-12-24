# Transaction Risk Classifier Model Card

## Purpose

The transaction classifier ranks prepared transactions by similarity to labelled money-laundering activity. It supports analyst prioritization and is not an automated regulatory determination.

## Training Data

- Prepared transaction rows: 5,078,345
- Development sample rows: 208,349
- Split: chronological 70% train / 15% validation / 15% test
- Negative sampling: retain every positive transaction and a deterministic 4% sample of negative transactions
- Features exclude transaction and account identifiers.

## Model

- Preprocessing: median imputation, numeric standardization, and categorical one-hot encoding
- Estimator: logistic regression
- Stored artifact: `models/transaction_classifier.joblib`
- Decision threshold: 0.056936

## Current Held-Out Test Evidence

- Accuracy: 0.9958
- ROC-AUC: 0.9551
- PR-AUC: 0.0524
- Precision: 0.0855
- Recall: 0.1039
- F1: 0.0938

The source positive-label rate is approximately 0.10%, so precision and PR-AUC must be interpreted against a highly imbalanced baseline.

## Explainability

The runtime engine returns exact linear-model feature contributions for the selected transaction. Positive contributions raise the fitted score; negative contributions lower it.

## Limitations

This is a portfolio baseline trained on synthetic IBM AML data. It has not been validated on a financial institution's production population and does not replace transaction-monitoring rules or investigator judgment.
