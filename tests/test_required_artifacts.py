from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_required_model_artifacts_exist() -> None:
    required = (
        "models/transaction_classifier.joblib",
        "models/transaction_anomaly_detector.joblib",
        "models/account_risk_model.joblib",
        "models/model_registry.json",
        "outputs/evaluation/aml_model_metrics.csv",
        "outputs/explanations/aml_feature_importance.csv",
        "outputs/data_quality/aml_local_data_validation_report.json",
    )

    missing = [path for path in required if not (PROJECT_ROOT / path).exists()]

    assert not missing, missing
