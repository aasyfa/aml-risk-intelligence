from __future__ import annotations

import pandas as pd
import streamlit as st

from apps.streamlit_app.components.layout import (
    format_integer,
    format_percent,
    render_metrics,
)
from apps.streamlit_app.components.tables import render_dataframe
from apps.streamlit_app.pages.page_presentation import (compact_page_header, render_page_guide)
from apps.streamlit_app.services.data_service import get_repository


def _target_rate(distribution: dict[str, int]) -> float:
    total = sum(int(value) for value in distribution.values())
    positives = int(distribution.get("1", 0))

    return positives / total if total else 0.0


def _null_frame(section: dict) -> pd.DataFrame:
    null_counts = section.get("null_counts") or {}
    row_count = int(section.get("row_count", 0) or 0)
    columns = ["Column", "Null Count", "Null Rate"]
    rows = []

    if not isinstance(null_counts, dict):
        return pd.DataFrame(columns=columns)

    for column, null_count in null_counts.items():
        numeric_count = int(null_count or 0)
        rows.append(
            {
                "Column": str(column),
                "Null Count": numeric_count,
                "Null Rate": numeric_count / row_count if row_count else 0.0,
            }
        )

    frame = pd.DataFrame(rows, columns=columns)

    if frame.empty:
        return frame

    return frame.sort_values(
        ["Null Count", "Column"],
        ascending=[False, True],
    ).reset_index(drop=True)


def _render_null_evidence(section: dict) -> None:
    frame = _null_frame(section)

    if frame.empty:
        st.info(
            "Column-level null-count evidence is not available in the selected "
            "quality report. Run `python scripts/validation/"
            "validate_prepared_aml_data.py`, then restart the Streamlit app."
        )
        return

    render_dataframe(frame, height=520)


def render() -> None:
    repository = get_repository()

    compact_page_header('Data Analysis', 'Prepared Data Validation and Quality')

    report = repository.quality_report()

    if not report:
        st.warning(
            "No local validation report was found. Run "
            "`python scripts/validation/validate_prepared_aml_data.py`."
        )
        return

    transactions = report.get("transactions", {})
    accounts = report.get("accounts", {})
    checks = report.get("checks", {})
    status = str(report.get("validation_status", "Unknown")).replace("_", " ").title()

    render_metrics(
        (
            ("Validation Status", status, None),
            (
                "Transaction Rows",
                format_integer(transactions.get("row_count")),
                None,
            ),
            (
                "Account Rows",
                format_integer(accounts.get("row_count")),
                None,
            ),
            (
                "Transaction Label Rate",
                format_percent(
                    _target_rate(transactions.get("target_distribution", {}))
                ),
                None,
            ),
            (
                "Account Label Rate",
                format_percent(
                    _target_rate(accounts.get("target_distribution", {}))
                ),
                None,
            ),
        )
    )

    render_page_guide(
        '✅ See Why This Data Is Ready for Analysis',
        'Review the evidence used to confirm that the prepared transaction and account datasets are structurally sound before analytics and model use.',
        (
            'Schema, row-count, target-distribution, and identifier checks.',
            'Column-level null evidence for both prepared datasets.',
            'The complete local validation report for audit and troubleshooting.',
        ),
        metric_definitions={
            "Validation Status": (
                "Overall result of the prepared-data validation checks."
            ),
            "Transaction Rows": (
                "Number of records in the prepared transaction dataset."
            ),
            "Account Rows": (
                "Number of records in the prepared account-risk feature dataset."
            ),
            "Transaction Label Rate": (
                "Percentage of transaction records carrying the target label."
            ),
            "Account Label Rate": (
                "Percentage of account records carrying the target label."
            ),
        },
    )


    st.subheader("Validation Checks")
    check_rows = [
        {
            "Check": name.replace("_", " ").title(),
            "Status": "Passed" if passed else "Review Required",
        }
        for name, passed in checks.items()
    ]
    render_dataframe(pd.DataFrame(check_rows), height=320)

    st.divider()
    view = st.radio(
        "Validation evidence view",
        ("Transaction Data", "Account Data", "Complete Report"),
        horizontal=True,
        label_visibility="collapsed",
    )

    if view == "Transaction Data":
        st.caption(
            f"Columns detected: {len(transactions.get('columns', []))}. "
            f"Duplicate identifier hash matches: "
            f"{transactions.get('duplicate_identifier_count', transactions.get('duplicate_id_hash_count', 0))}."
        )
        _render_null_evidence(transactions)

    elif view == "Account Data":
        st.caption(
            f"Columns detected: {len(accounts.get('columns', []))}. "
            f"Duplicate identifier hash matches: "
            f"{accounts.get('duplicate_identifier_count', accounts.get('duplicate_id_hash_count', 0))}."
        )
        _render_null_evidence(accounts)

    else:
        st.json(report, expanded=False, width="stretch")
