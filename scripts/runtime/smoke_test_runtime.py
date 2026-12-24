from __future__ import annotations

import json
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.aml_risk.runtime.engine import get_runtime_engine


TRANSACTION_RECORD = {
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

ACCOUNT_RECORD = {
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


def main() -> None:
    engine = get_runtime_engine()
    output = {
        "health": engine.health(),
        "transaction_classification": engine.predict_transaction(
            TRANSACTION_RECORD
        ),
        "transaction_anomaly": engine.predict_anomaly(TRANSACTION_RECORD),
        "account_risk": engine.predict_account(ACCOUNT_RECORD),
        "transaction_explanation": engine.explain_transaction(
            TRANSACTION_RECORD,
            limit=5,
        ),
        "account_explanation": engine.explain_account(
            ACCOUNT_RECORD,
            limit=5,
        ),
    }

    print(json.dumps(output, indent=2, default=str))


if __name__ == "__main__":
    main()
