from __future__ import annotations

import pandas as pd
import streamlit as st

from apps.streamlit_app.components.filters import render_transaction_filter_form
from apps.streamlit_app.components.layout import (
    format_percent,
    render_missing_data,
)
from apps.streamlit_app.pages.page_presentation import (
    compact_page_header,
    render_page_guide,
)
from apps.streamlit_app.services.data_service import get_repository
from apps.streamlit_app.services.prediction_service import (
    get_prediction_service,
)


RESULT_STATE_KEY = "transaction_risk_anomaly_results"
SELECTOR_KEY = "transaction_risk_anomaly_selected_id"
RESULT_TABLE_HEIGHT = 294


def _safe_result_message(
    result: dict[str, object],
    task_name: str,
) -> str:
    """Replace implementation-level API wording with analyst-facing guidance."""
    message = str(result.get("message") or "").strip()

    if (
        "No API URL is configured" in message
        or "prediction service could not be reached" in message.lower()
    ):
        return (
            f"{task_name} could not be generated because neither a configured "
            "prediction service nor a compatible prepared score was available "
            "for this transaction."
        )

    return message or f"{task_name} is not available for this transaction."


def _format_threshold_margin(
    score: object,
    threshold: object,
) -> str:
    """Format the score distance from the fitted decision threshold."""
    try:
        score_value = float(score)
        threshold_value = float(threshold)
    except (TypeError, ValueError):
        return "—"

    margin = (score_value - threshold_value) * 100.0

    if margin >= 0:
        return f"{margin:.2f} percentage points above threshold"

    return f"{abs(margin):.2f} percentage points below threshold"


def _render_result_table(
    *,
    title: str,
    result: dict[str, object] | None,
    label_name: str,
    score_name: str,
    empty_message: str,
    unavailable_task_name: str,
    anomaly_note: bool = False,
) -> None:
    """Render classification or anomaly output in the same decision table."""
    st.subheader(title)

    if not result:
        st.info(empty_message)
        return

    if not bool(result.get("available")):
        st.warning(
            _safe_result_message(
                result,
                unavailable_task_name,
            )
        )
        return

    raw_response = result.get("raw_response") or {}

    if not isinstance(raw_response, dict):
        raw_response = {}

    decision_threshold = raw_response.get("decision_threshold")
    model_name = raw_response.get("model_name")
    model_version = raw_response.get("model_version")

    table = pd.DataFrame(
        {
            "Field": (
                label_name,
                "Risk Band",
                score_name,
                "Decision Threshold",
                "Threshold Margin",
                "Model Name",
                "Model Version",
                "Result Source",
            ),
            "Value": (
                str(result.get("predicted_label") or "—"),
                str(result.get("risk_band") or "—"),
                format_percent(result.get("score")),
                (
                    format_percent(decision_threshold)
                    if decision_threshold is not None
                    else "—"
                ),
                _format_threshold_margin(
                    result.get("score"),
                    decision_threshold,
                ),
                str(model_name or "—"),
                str(model_version or "—"),
                str(result.get("source") or "—"),
            ),
        }
    )

    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=RESULT_TABLE_HEIGHT,
        row_height=32,
    )

    if result.get("message"):
        st.caption(str(result["message"]))

    if anomaly_note:
        pass


def _normalized_band(result: dict[str, object] | None) -> str:
    """Return a normalized risk band for next-step routing."""
    if not result or not bool(result.get("available")):
        return "Unavailable"

    value = str(result.get("risk_band") or "").strip().lower()

    if value == "high":
        return "High"

    if value == "medium":
        return "Medium"

    if value == "low":
        return "Low"

    return "Unknown"


def _render_suggested_next_steps(
    classification_result: dict[str, object] | None,
    anomaly_result: dict[str, object] | None,
) -> None:
    """Render result-sensitive AML investigation guidance in two columns."""
    if not classification_result and not anomaly_result:
        return

    classification_band = _normalized_band(classification_result)
    anomaly_band = _normalized_band(anomaly_result)

    if classification_band == "High" or anomaly_band == "High":
        heading = "High-Risk Review"
        if classification_band == "High" and anomaly_band == "High":
            bullets = (
                "Perform an immediate transaction-level review and inspect source "
                "and destination account activity.",
                "Review recent transactions, counterparties, payment formats, "
                "currencies, timing, and transaction values for related patterns.",
                "Compare the activity with available customer/account context and "
                "document whether a reasonable business explanation is supported.",
                "Review related alerts or prior investigations where available.",
                "Consider enhanced investigation if the activity remains unexplained.",
            )
        elif classification_band == "High":
            bullets = (
                "Review the transaction-risk classification signals and surrounding "
                "account activity.",
                "Look for related transactions and counterparties showing similar "
                "known AML-risk patterns.",
                "Compare the transaction with expected activity and document any "
                "supported business explanation.",
                "Review prior alerts/investigations tied to the connected accounts.",
                "Consider escalation if the supervised risk signal remains material.",
            )
        else:
            bullets = (
                "Compare the transaction with recent and historical account activity.",
                "Review unusual value, timing, currency, payment format, routing, "
                "and counterparty characteristics.",
                "Inspect nearby transactions to determine whether the anomaly forms "
                "a broader pattern.",
                "Review the connected accounts for additional unusual activity.",
                "Consider escalation when the activity cannot be reasonably explained.",
            )

    elif classification_band == "Medium" or anomaly_band == "Medium":
        heading = "Medium-Risk Review"
        bullets = (
            "Perform a proportionate review of the transaction and surrounding "
            "account activity.",
            "Compare recent behaviour, counterparties, values, payment formats, "
            "and currencies.",
            "Check whether either model signal is supported by related transactions "
            "or other investigation evidence.",
            "Document the available explanation and retain for closer review when "
            "additional indicators are present.",
        )

    elif classification_band == "Low" and anomaly_band == "Low":
        heading = "Low-Risk Review"
        bullets = (
            "Perform proportionate validation when other contextual concerns are present.",
            "Check recent account activity for conflicting evidence not represented "
            "by the model outputs.",
            "Document the lower-priority result when the activity is consistent "
            "with expected behaviour.",
            "Do not escalate from these model outputs alone without additional evidence.",
        )

    elif (
        classification_band in {"Unavailable", "Unknown"}
        and anomaly_band in {"Unavailable", "Unknown"}
    ):
        heading = "Results Unavailable"
        bullets = (
            "Confirm that the fitted local runtime or configured prediction service "
            "is available.",
            "Review transaction information and surrounding account activity using "
            "the evidence that is available.",
            "Do not assign a model-based conclusion until valid results are available.",
        )

    else:
        heading = "Mixed or Incomplete Results"
        bullets = (
            "Review the available model result together with the transaction details.",
            "Confirm model availability before relying on a missing signal.",
            "Continue investigation when other risk indicators or related evidence "
            "are present.",
        )

    with st.expander("Suggested Next Steps", expanded=False):
        left_column, right_column = st.columns(
            2,
            gap="large",
        )

        with left_column:
            st.markdown("**How to Interpret the Two Signals**")
            st.markdown(
                "The **transaction classifier** looks for similarity to learned "
                "AML-risk patterns. The **anomaly detector** looks for behaviour that "
                "differs from what it learned as normal. Neither result confirms "
                "money laundering by itself."
            )
            st.markdown(
                "Review both signals together with transaction details, account "
                "behaviour, counterparties, and any other available investigation evidence."
            )

        with right_column:
            st.markdown(
                f"**{heading}**"
            )
            st.markdown(
                "\n".join(
                    f"- {item}"
                    for item in bullets
                )
            )



def render() -> None:
    repository = get_repository()
    predictor = get_prediction_service()

    compact_page_header(
        "Predictive Modeling",
        "Transaction Risk Classification and Anomaly Detection",
    )

    if not repository.health().transactions_found:
        render_missing_data(
            "Prepared transactions are not available.",
            "data/processed/aml_transactions.parquet",
        )
        return

    filters = render_transaction_filter_form(
        repository,
        "transaction_risk_anomaly",
    )

    candidates = repository.investigation_records(
        filters=filters,
        limit=250,
    )
    candidate_count = len(candidates.index)

    render_page_guide(
        "Compare Transaction Risk and Anomaly Signals",
        (
            "Evaluate the same transaction with supervised AML risk "
            "classification and unsupervised anomaly detection so the two "
            "signals can be reviewed together."
        ),
        
        (
            (
                f"**Select a Transaction:** The selector contains "
                f"{candidate_count:,} transactions from the active 'Analysis "
                "Filters', with a maximum of 250 candidates. The candidate query "
                "uses the default 'Investigation Priority' strategy, which ranks "
                "available prepared risk/model signals together with transaction "
                "value, source label, cross-bank/cross-currency activity, and "
                "recency. This ranking chooses which records enter the selector; "
                "the transaction classifier and anomaly detector are still run "
                "only after a transaction is selected."
            ),
            (
                "**Transaction Information:** The expander beneath the selector "
                "displays the prepared attributes of the currently selected "
                "transaction before model scoring is requested."
            ),
            (
                "**Classify Transaction:** One explicit action runs both the "
                "supervised transaction-risk classifier and the unsupervised "
                "anomaly detector for the same selected transaction."
            ),
            (
                "**Side-by-Side Results:** Classification identifies similarity "
                "to learned AML-risk patterns, while anomaly detection identifies "
                "unusual behaviour relative to the model's learned normal "
                "transaction behaviour."
            ),
        ),
        metric_definitions={
            "Classification Label": (
                "Classification assigned by the transaction-risk model."
            ),
            "Risk Band": (
                "Low, Medium, or High interpretation of the model score."
            ),
            "Classification Score": (
                "Normalized supervised transaction-risk score returned by the "
                "active prediction runtime."
            ),
            "Anomaly Label": (
                "Interpretation of whether the transaction appears unusual."
            ),
            "Anomaly Score": (
                "Normalized measure of how strongly the transaction differs "
                "from expected behaviour."
            ),
            "Result Source": (
                "Runtime that produced the result, such as the fitted local "
                "runtime, configured API service, or prepared data."
            ),
        },
        keep_sections_together=True,
    )

    if candidates.empty:
        st.info("Candidate transactions are not available.")
        return

    id_column = "transaction_id"

    if id_column not in candidates or candidates[id_column].isna().all():
        candidates = candidates.reset_index().rename(
            columns={"index": id_column}
        )

    transaction_ids = candidates[id_column].astype(str).tolist()

    if st.session_state.get(SELECTOR_KEY) not in transaction_ids:
        st.session_state.pop(SELECTOR_KEY, None)

    selector_column, button_column = st.columns(
        [5.2, 1.25],
        gap="medium",
        vertical_alignment="bottom",
    )

    with selector_column:
        selected_id = st.selectbox(
            "Select a Transaction",
            transaction_ids,
            key=SELECTOR_KEY,
        )

    record = candidates[
        candidates[id_column].astype(str) == str(selected_id)
    ].iloc[0].to_dict()

    with button_column:
        submitted = st.button(
            "Classify Transaction",
            width="stretch",
            type="primary",
        )

    with st.expander("Transaction Information", expanded=False):
        routing_priority = (
            "transaction_id",
            "timestamp",
            "from_bank",
            "from_account",
            "from_account_id",
            "to_bank",
            "to_account",
            "to_account_id",
            "payment_currency",
            "receiving_currency",
            "payment_format",
        )

        routing_items = [
            (key, record[key])
            for key in routing_priority
            if key in record
        ]
        remaining_items = [
            (key, value)
            for key, value in record.items()
            if key not in routing_priority
        ]

        all_items = routing_items + remaining_items
        target_rows = max(
            (len(all_items) + 1) // 2,
            1,
        )

        left_items = routing_items[:target_rows]
        overflow_routing_items = routing_items[target_rows:]
        right_items = overflow_routing_items + remaining_items

        if len(left_items) < target_rows:
            needed = target_rows - len(left_items)
            left_items.extend(right_items[:needed])
            right_items = right_items[needed:]

        if len(right_items) > target_rows:
            left_capacity = target_rows - len(left_items)

            if left_capacity > 0:
                left_items.extend(right_items[:left_capacity])
                right_items = right_items[left_capacity:]

        while len(left_items) < target_rows:
            left_items.append(("", ""))

        while len(right_items) < target_rows:
            right_items.append(("", ""))

        def build_information_table(
            items: list[tuple[str, object]],
            field_heading: str,
        ) -> pd.DataFrame:
            return pd.DataFrame(
                {
                    field_heading: [
                        (
                            key.replace("_", " ").title()
                            if key
                            else ""
                        )
                        for key, _ in items
                    ],
                    "Value": [
                        (
                            "—"
                            if key and pd.isna(value)
                            else str(value)
                            if key
                            else ""
                        )
                        for key, value in items
                    ],
                }
            )

        routing_frame = build_information_table(
            left_items,
            "Transaction and Routing Field",
        )
        details_frame = build_information_table(
            right_items,
            "Value, Risk, and Context Field",
        )

        transaction_information_height = (
            38 + (target_rows * 32)
        )

        routing_column, details_column = st.columns(
            2,
            gap="medium",
        )

        with routing_column:
            st.dataframe(
                routing_frame,
                hide_index=True,
                width="stretch",
                height=transaction_information_height,
                row_height=32,
            )

        with details_column:
            st.dataframe(
                details_frame,
                hide_index=True,
                width="stretch",
                height=transaction_information_height,
                row_height=32,
            )

    if submitted:
        with st.spinner(
            "Running transaction risk classification and anomaly detection..."
        ):
            classification_result = predictor.score_transaction(
                record,
                "classification",
            ).to_dict()
            anomaly_result = predictor.score_transaction(
                record,
                "anomaly",
            ).to_dict()

        st.session_state[RESULT_STATE_KEY] = {
            "selected_id": str(selected_id),
            "classification": classification_result,
            "anomaly": anomaly_result,
        }

    stored = st.session_state.get(RESULT_STATE_KEY, {})

    if stored.get("selected_id") == str(selected_id):
        classification_result = stored.get("classification")
        anomaly_result = stored.get("anomaly")
    else:
        classification_result = None
        anomaly_result = None

    classification_column, anomaly_column = st.columns(
        2,
        gap="large",
    )

    with classification_column:
        _render_result_table(
            title="Transaction Risk Classification",
            result=classification_result,
            label_name="Classification Label",
            score_name="Classification Score",
            empty_message=(
                "Run Classify Transaction to generate the supervised "
                "transaction-risk result."
            ),
            unavailable_task_name="Transaction risk classification",
        )

    with anomaly_column:
        _render_result_table(
            title="Transaction Anomaly Detection",
            result=anomaly_result,
            label_name="Anomaly Label",
            score_name="Anomaly Score",
            empty_message=(
                "Run Classify Transaction to generate the unsupervised "
                "transaction-anomaly result."
            ),
            unavailable_task_name="Transaction anomaly detection",
            anomaly_note=True,
        )

    _render_suggested_next_steps(
        classification_result,
        anomaly_result,
    )
