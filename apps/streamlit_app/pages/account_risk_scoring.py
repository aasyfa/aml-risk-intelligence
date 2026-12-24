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
from apps.streamlit_app.services.prediction_service import get_prediction_service


RESULT_STATE_KEY = "account_score_result"
SELECTOR_KEY = "account_risk_selected_id"
RESULT_TABLE_HEIGHT = 294


def _format_threshold_margin(
    score: object,
    threshold: object,
) -> str:
    """Format the account score distance from the fitted threshold."""
    try:
        score_value = float(score)
        threshold_value = float(threshold)
    except (TypeError, ValueError):
        return "—"

    margin = (score_value - threshold_value) * 100.0

    if margin >= 0:
        return f"{margin:.2f} percentage points above threshold"

    return f"{abs(margin):.2f} percentage points below threshold"


def _humanize_feature_name(value: object) -> str:
    """Convert model feature names into readable investigation labels."""
    text = str(value or "").strip()

    if not text:
        return "—"

    return text.replace("_", " ").title()



def _format_account_value(value: object) -> str:
    """Format account information with no more than four decimal places."""
    if value is None or pd.isna(value):
        return "—"

    if isinstance(value, bool):
        return str(value)

    if isinstance(value, (int, float)):
        numeric = float(value)

        if numeric.is_integer():
            return f"{int(numeric):,}"

        return f"{numeric:,.4f}".rstrip("0").rstrip(".")

    return str(value)


def _humanize_account_field(value: object) -> str:
    """Convert prepared account field names into readable labels."""
    return str(value).replace("_", " ").title()


def _render_account_information(record: dict[str, object]) -> None:
    """Render account information in two balanced side-by-side tables."""
    items = list(record.items())

    if not items:
        st.info("Account information is not available.")
        return

    midpoint = (len(items) + 1) // 2
    left_items = items[:midpoint]
    right_items = items[midpoint:]

    left_table = pd.DataFrame(
        {
            "Account Identification Field": [
                _humanize_account_field(field)
                for field, _ in left_items
            ],
            "Value": [
                _format_account_value(value)
                for _, value in left_items
            ],
        }
    )

    right_table = pd.DataFrame(
        {
            "Account Details Field": [
                _humanize_account_field(field)
                for field, _ in right_items
            ],
            "Value": [
                _format_account_value(value)
                for _, value in right_items
            ],
        }
    )

    left_column, right_column = st.columns(
        2,
        gap="medium",
    )

    with left_column:
        st.dataframe(
            left_table,
            hide_index=True,
            width="stretch",
            height=min(550, 38 + 32 * max(len(left_table.index), 1)),
            row_height=32,
        )

    with right_column:
        st.dataframe(
            right_table,
            hide_index=True,
            width="stretch",
            height=min(550, 38 + 32 * max(len(right_table.index), 1)),
            row_height=32,
        )

def _render_account_score_table(
    result: dict[str, object] | None,
) -> None:
    """Render account risk scoring output in the standard result-table format."""
    st.subheader("Account Risk Scoring")

    if not result:
        st.info(
            "Run Score Selected Account to generate the account-risk result."
        )
        return

    if not bool(result.get("available")):
        st.warning(str(result.get("message") or "Account scoring is unavailable."))
        return

    raw_response = result.get("raw_response") or {}

    if not isinstance(raw_response, dict):
        raw_response = {}

    decision_threshold = raw_response.get("decision_threshold")

    table = pd.DataFrame(
        {
            "Field": (
                "Review Label",
                "Risk Band",
                "Account Score",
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
                str(raw_response.get("model_name") or "—"),
                str(raw_response.get("model_version") or "—"),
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
    st.caption(
        "Account scoring estimates model-based review priority."
    )


def _render_account_risk_drivers(
    explanation: dict[str, object] | None,
) -> None:
    """Render the strongest fitted-model account risk drivers."""
    st.subheader("Account Risk Drivers")

    if not explanation:
        st.info(
            "Run Score Selected Account to generate the account-risk drivers."
        )
        return

    if not bool(explanation.get("available")):
        st.warning(
            str(
                explanation.get("message")
                or "Account risk-driver analysis is unavailable."
            )
        )
        return

    drivers = explanation.get("drivers") or []

    if not isinstance(drivers, list) or not drivers:
        st.info(
            "Model-specific account risk drivers are not available for "
            "the selected account."
        )
        return

    rows = []

    for driver in drivers[:8]:
        if not isinstance(driver, dict):
            continue

        contribution = driver.get("contribution")

        try:
            contribution_text = f"{float(contribution):+.4f}".rstrip("0").rstrip(".")
        except (TypeError, ValueError):
            contribution_text = "—"

        rows.append(
            {
                "Risk Driver": _humanize_feature_name(
                    driver.get("feature")
                ),
                "Direction": str(driver.get("direction") or "—"),
                "Model Contribution": contribution_text,
            }
        )

    if not rows:
        st.info(
            "Model-specific account risk drivers are not available for "
            "the selected account."
        )
        return

    table = pd.DataFrame(rows)

    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        height=RESULT_TABLE_HEIGHT,
        row_height=32,
    )
    st.caption(
        "Risk drivers explain how fitted features influence review priority."
    )


def render() -> None:
    repository = get_repository()
    predictor = get_prediction_service()

    compact_page_header(
        "Predictive Modeling",
        "Account Risk Scoring",
    )

    render_page_guide(
        "Understand How Behaviour Becomes Review Priority",
        (
            "Assess account-level review priority with the fitted account-risk "
            "model or the configured prediction service, then review the "
            "strongest model drivers behind the result."
        ),
        (
            (
                f"**Select an Account:** The selector contains up to "
                f"{repository.settings.maximum_table_rows:,} accounts. With active "
                "'Analysis Filters', account features are rebuilt from the filtered "
                "transactions and ranked by labelled activity, maximum transaction "
                "value, and transaction count. Without restrictive filters, the "
                "prepared account table is ranked by account-risk score and related "
                "activity measures."
            ),
            (
                "**Account Information:** Review the prepared account-level "
                "features before the scoring request is submitted."
            ),
            (
                "**Score Selected Account:** Generate the review label, risk "
                "band, account score, decision threshold, and model metadata."
            ),
            (
                "**Account Risk Drivers:** Review the strongest fitted-model "
                "feature contributions associated with the selected account. "
                "Positive contributions raise modeled review priority, while "
                "negative contributions lower it."
            ),
        ),
        metric_definitions={
            "Review Label": (
                "Model output indicating the review priority assigned to the "
                "selected account."
            ),
            "Risk Band": (
                "Low, Medium, or High interpretation of the account score."
            ),
            "Account Score": (
                "Normalized account-level risk score returned by the active "
                "prediction runtime."
            ),
            "Decision Threshold": (
                "Fitted cutoff used by the account-risk model to distinguish "
                "priority review from standard review."
            ),
            "Threshold Margin": (
                "Distance between the account score and the fitted decision "
                "threshold."
            ),
            "Model Contribution": (
                "Signed fitted-model contribution associated with an account "
                "risk driver. Positive values raise modeled risk and negative "
                "values lower it."
            ),
            "Result Source": (
                "Runtime that produced the result, such as the fitted local "
                "runtime or configured API service."
            ),
        },
    )

    health = repository.health()

    if not health.accounts_found and not health.transactions_found:
        render_missing_data(
            "Prepared account or transaction data is not available.",
            "data/processed/aml_account_risk_features.parquet",
        )
        return

    filters = render_transaction_filter_form(
        repository,
        "account_risk_scoring",
    )

    accounts = repository.account_summary(
        filters=filters,
    )

    if accounts.empty or "account_id" not in accounts:
        st.info("Account features are not available for scoring.")
        return

    account_ids = accounts["account_id"].dropna().astype(str).tolist()

    if st.session_state.get(SELECTOR_KEY) not in account_ids:
        st.session_state.pop(SELECTOR_KEY, None)

    selector_column, button_column = st.columns(
        [5.2, 1.25],
        gap="medium",
        vertical_alignment="bottom",
    )

    with selector_column:
        selected_id = st.selectbox(
            "Select an Account",
            account_ids,
            key=SELECTOR_KEY,
        )

    record = accounts[
        accounts["account_id"].astype(str) == str(selected_id)
    ].iloc[0].to_dict()

    with button_column:
        submitted = st.button(
            "Score Selected Account",
            width="stretch",
            type="primary",
        )

    with st.expander("Account Information", expanded=False):
        _render_account_information(record)

    if submitted:
        with st.spinner(
            "Scoring the selected account and generating risk drivers..."
        ):
            result = predictor.score_account(record).to_dict()

            try:
                explanation = predictor.explain_record(
                    record,
                    "account",
                )
            except Exception as error:
                explanation = {
                    "available": False,
                    "message": (
                        "Account risk-driver analysis could not be generated "
                        f"from the active prediction runtime: {error}"
                    ),
                    "drivers": [],
                }

        st.session_state[RESULT_STATE_KEY] = {
            "selected_id": str(selected_id),
            "filters": filters,
            "result": result,
            "explanation": explanation,
        }

    stored = st.session_state.get(RESULT_STATE_KEY, {})

    if (
        stored.get("selected_id") == str(selected_id)
        and stored.get("filters") == filters
    ):
        result = stored.get("result")
        explanation = stored.get("explanation")
    else:
        result = None
        explanation = None

    score_column, drivers_column = st.columns(
        2,
        gap="large",
    )

    with score_column:
        _render_account_score_table(result)

    with drivers_column:
        _render_account_risk_drivers(explanation)



if __name__ == "__main__":
    render()
