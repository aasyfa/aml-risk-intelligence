from __future__ import annotations

import pandas as pd
import streamlit as st


DISPLAY_NAME_OVERRIDES = {
    "transaction_id": "Transaction ID",
    "timestamp": "Timestamp",
    "from_bank": "Source Bank",
    "from_account": "Source Account",
    "to_bank": "Destination Bank",
    "to_account": "Destination Account",
    "amount": "Transaction Amount",
    "payment_currency": "Payment Currency",
    "receiving_currency": "Receiving Currency",
    "payment_format": "Payment Format",
    "is_laundering": "Laundering Label",
    "classification_probability": "Classification Probability",
    "predicted_label": "Predicted Label",
    "anomaly_score": "Anomaly Score",
    "risk_score": "Risk Score",
    "effective_risk_score": "Effective Risk Score",
    "account_id": "Account ID",
    "bank_id": "Bank ID",
    "transaction_count": "Transactions",
    "total_inflow": "Total Inflow",
    "total_outflow": "Total Outflow",
    "total_value": "Total Value",
    "unique_counterparties": "Unique Counterparties",
    "laundering_rate": "Laundering Rate",
    "account_risk_score": "Account Risk Score",
    "risk_band": "Risk Band",
}


def friendly_frame(frame: pd.DataFrame) -> pd.DataFrame:
    renamed = {
        column: DISPLAY_NAME_OVERRIDES.get(
            column,
            column.replace("_", " ").title(),
        )
        for column in frame.columns
    }

    return frame.rename(columns=renamed)


def render_dataframe(
    frame: pd.DataFrame,
    height: int = 430,
    empty_message: str = "No records match the current selection.",
) -> None:
    if frame.empty:
        st.info(empty_message)
        return

    st.dataframe(
        friendly_frame(frame),
        width="stretch",
        height=height,
        hide_index=True,
    )


def render_record(record: dict[str, object]) -> None:
    frame = pd.DataFrame(
        {
            "Field": [
                DISPLAY_NAME_OVERRIDES.get(
                    key,
                    key.replace("_", " ").title(),
                )
                for key in record
            ],
            "Value": list(record.values()),
        }
    )

    st.dataframe(
        frame,
        width="stretch",
        height=360,
        hide_index=True,
    )
