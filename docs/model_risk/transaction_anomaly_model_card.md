# Transaction Anomaly Detector Model Card

## Purpose

The anomaly detector identifies transactions that differ from normal prepared transaction behaviour. An anomaly is not proof of money laundering.

## Training Data and Model

- Normal training rows: 120,000
- Estimator: Isolation Forest
- Review threshold: 0.9950
- Stored artifact: `models/transaction_anomaly_detector.joblib`

## Current Held-Out Label-Alignment Evidence

The laundering label is used only as an external comparison for this unsupervised model.

- Accuracy: 0.9928
- ROC-AUC: 0.5467
- PR-AUC: 0.0023
- Precision: 0.000785
- Recall: 0.001935
- F1: 0.001117

Weak alignment with the laundering label is possible because unusual behaviour and known laundering labels are different concepts.

## Explainability

Runtime explanations rank robust deviations from normal training medians using the interquartile range. These are behavioural deviation indicators rather than SHAP values.

## Limitations

The model requires behavioural and operational review before being treated as a useful alert source. It complements, rather than replaces, the supervised classifier and human investigation.
