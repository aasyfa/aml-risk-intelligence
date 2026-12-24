from __future__ import annotations

from src.aml_risk.runtime.engine import get_runtime_engine


TRANSACTION = {
    "timestamp": "2022-09-01T09:15:00",
    "from_bank": 10,
    "from_account": "10_A100",
    "to_bank": 12,
    "to_account": "12_B200",
    "amount_paid": 25000.0,
    "amount_received": 24750.0,
    "payment_currency": "US Dollar",
    "receiving_currency": "Euro",
    "payment_format": "Wire",
}

ACCOUNT = {
    "total_transactions": 75,
    "outgoing_events": 43,
    "incoming_events": 32,
    "total_outgoing_amount": 425000.0,
    "total_incoming_amount": 390000.0,
    "average_outgoing_amount": 9883.72,
    "average_incoming_amount": 12187.50,
    "maximum_transaction_amount": 82500.0,
    "unique_counterparties": 28,
    "cross_currency_transaction_count": 18,
    "cross_bank_transaction_count": 49,
    "activity_duration_days": 31.0,
}


def test_runtime_health() -> None:
    health = get_runtime_engine().health()

    assert health["status"] == "healthy"
    assert all(health["artifacts"].values())


def test_transaction_scoring_contract() -> None:
    result = get_runtime_engine().predict_transaction(TRANSACTION)

    assert 0.0 <= result["score"] <= 1.0
    assert result["risk_band"] in {"Low", "Medium", "High"}
    assert result["predicted_label"]


def test_anomaly_scoring_contract() -> None:
    result = get_runtime_engine().predict_anomaly(TRANSACTION)

    assert 0.0 <= result["score"] <= 1.0
    assert result["predicted_label"] in {"Anomalous", "Within Range"}


def test_account_scoring_contract() -> None:
    result = get_runtime_engine().predict_account(ACCOUNT)

    assert 0.0 <= result["score"] <= 1.0
    assert result["risk_band"] in {"Low", "Medium", "High"}


def test_model_explanations_are_available() -> None:
    engine = get_runtime_engine()

    assert engine.explain_transaction(TRANSACTION)["drivers"]
    assert engine.explain_account(ACCOUNT)["drivers"]
