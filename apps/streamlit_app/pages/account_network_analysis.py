from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st

from apps.streamlit_app.components.filters import render_transaction_filter_form
from apps.streamlit_app.components.layout import (
    format_currency,
    format_integer,
    format_percent,
    render_metrics,
    render_missing_data,
)
from apps.streamlit_app.components.tables import render_dataframe
from apps.streamlit_app.pages.page_presentation import (
    compact_page_header,
    render_chart_evidence,
    render_selection_strategy,
)
from apps.streamlit_app.services.data_service import get_repository


COUNTERPARTY_BAR_COLOR = "#6F9FB3"

# Adjustable flexible bar-width controls.
COUNTERPARTY_BAR_MAX_WIDTH = 0.50
COUNTERPARTY_BAR_MIN_WIDTH = 0.18
COUNTERPARTY_BAR_WIDTH_SCALE = 4.0

COUNTERPARTY_CHART_HEIGHT = 350
PROFILE_TABLE_HEIGHT = 358
COUNTERPARTY_TABLE_HEIGHT = 353
TRANSACTION_TABLE_HEIGHT = 420

PLOTLY_CONFIG = {
    "displaylogo": False,
    "responsive": True,
}


def _escape_path(path: Path) -> str:
    """Escape a local path for a DuckDB relation."""
    return str(path.resolve()).replace("'", "''")


def _quote_identifier(identifier: str) -> str:
    """Quote a DuckDB column identifier safely."""
    return '"' + identifier.replace('"', '""') + '"'


def _normalize_account_id(value: object) -> str:
    """Return a clean account identifier for display and matching."""
    if value is None or pd.isna(value):
        return ""

    return str(value).strip()


def _as_float(value: object) -> float:
    """Convert an optional value into a safe float."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0

    return 0.0 if pd.isna(numeric) else numeric


def _format_optional_value(value: object) -> str:
    """Format an optional table value."""
    if value is None or pd.isna(value):
        return "—"

    text = str(value).strip()

    return text or "—"


def _format_score(value: object) -> str:
    """Format an optional account score."""
    if value is None or pd.isna(value):
        return "—"

    score = _as_float(value)

    if 0.0 <= score <= 1.0:
        return f"{score:.2%}"

    return f"{score:,.2f}"


def _numeric_expression(
    columns: set[str],
    name: str,
    default: str = "0.0",
) -> str:
    """Return a safe numeric DuckDB expression."""
    if name not in columns:
        return default

    return (
        f"COALESCE(TRY_CAST({_quote_identifier(name)} AS DOUBLE), "
        f"{default})"
    )


def _text_expression(
    columns: set[str],
    name: str,
    default: str = "NULL",
) -> str:
    """Return a safe text DuckDB expression."""
    if name not in columns:
        return default

    return f"CAST({_quote_identifier(name)} AS VARCHAR)"


def _boolean_expression(
    columns: set[str],
    name: str,
    fallback: str = "0",
) -> str:
    """Return a safe binary expression for boolean-like columns."""
    if name not in columns:
        return fallback

    quoted = _quote_identifier(name)

    return (
        "CASE WHEN LOWER(CAST("
        + quoted
        + " AS VARCHAR)) IN ('1', 'true', 'yes', 'y') "
        "THEN 1 ELSE 0 END"
    )


@st.cache_data(
    ttl=900,
    max_entries=32,
    show_spinner=False,
)
def _load_account_evidence(
    path_string: str,
    modified_time: float,
    account_id: str,
    filter_clause: str,
    filter_parameters: tuple[object, ...],
) -> tuple[
    dict[str, object],
    pd.DataFrame,
    pd.DataFrame,
    str | None,
]:
    """Load one account consistently from the prepared transaction file."""
    del modified_time

    path = Path(path_string)
    relation = f"read_parquet('{_escape_path(path)}')"

    try:
        with duckdb.connect(database=":memory:") as connection:
            description = connection.execute(
                f"DESCRIBE SELECT * FROM {relation}"
            ).fetch_df()
            columns = set(
                description["column_name"].astype(str).tolist()
            )

            if {
                "from_account_id",
                "to_account_id",
            }.issubset(columns):
                from_account_id = _text_expression(
                    columns,
                    "from_account_id",
                )
                to_account_id = _text_expression(
                    columns,
                    "to_account_id",
                )

            elif {
                "from_bank",
                "from_account",
                "to_bank",
                "to_account",
            }.issubset(columns):
                from_account_id = (
                    f"{_text_expression(columns, 'from_bank')} "
                    "|| ':' || "
                    f"{_text_expression(columns, 'from_account')}"
                )
                to_account_id = (
                    f"{_text_expression(columns, 'to_bank')} "
                    "|| ':' || "
                    f"{_text_expression(columns, 'to_account')}"
                )

            else:
                message = (
                    "The prepared transaction file does not contain the "
                    "composite account fields or the separate bank and "
                    "account fields needed to link account activity."
                )
                return {}, pd.DataFrame(), pd.DataFrame(), message

            transaction_id = (
                _text_expression(columns, "transaction_id")
                if "transaction_id" in columns
                else "NULL"
            )
            timestamp = (
                f"TRY_CAST({_quote_identifier('timestamp')} AS TIMESTAMP)"
                if "timestamp" in columns
                else "NULL"
            )
            amount_paid = _numeric_expression(
                columns,
                "amount_paid",
            )
            amount_received = _numeric_expression(
                columns,
                "amount_received",
            )
            laundering = _boolean_expression(
                columns,
                "is_laundering",
            )

            if "same_bank" in columns:
                cross_bank = (
                    "1 - "
                    + _boolean_expression(columns, "same_bank")
                )
            elif {
                "from_bank",
                "to_bank",
            }.issubset(columns):
                cross_bank = (
                    "CASE WHEN "
                    f"{_text_expression(columns, 'from_bank')} <> "
                    f"{_text_expression(columns, 'to_bank')} "
                    "THEN 1 ELSE 0 END"
                )
            else:
                cross_bank = "0"

            cross_currency = _boolean_expression(
                columns,
                "cross_currency",
            )

            matched_cte = f"""
                WITH matched AS (
                    SELECT
                        *,
                        CASE
                            WHEN {from_account_id} = ?
                            THEN 'outgoing'
                            ELSE 'incoming'
                        END AS account_direction,
                        CASE
                            WHEN {from_account_id} = ?
                            THEN {to_account_id}
                            ELSE {from_account_id}
                        END AS counterparty_account_id,
                        CASE
                            WHEN {from_account_id} = ?
                            THEN {amount_paid}
                            ELSE {amount_received}
                        END AS account_transaction_value,
                        {laundering} AS laundering_flag,
                        {cross_bank} AS cross_bank_flag,
                        {cross_currency} AS cross_currency_flag
                    FROM {relation}
                    WHERE (
                        {from_account_id} = ?
                        OR {to_account_id} = ?
                    )
                    {
                        ("AND (" + filter_clause + ")")
                        if filter_clause
                        else ""
                    }
                )
            """
            parameters = (
                account_id,
                account_id,
                account_id,
                account_id,
                account_id,
                *filter_parameters,
            )

            summary_sql = matched_cte + f"""
                SELECT
                    COUNT(DISTINCT {transaction_id}) AS transaction_count,
                    SUM(
                        CASE
                            WHEN account_direction = 'incoming'
                            THEN 1
                            ELSE 0
                        END
                    ) AS incoming_transaction_count,
                    SUM(
                        CASE
                            WHEN account_direction = 'outgoing'
                            THEN 1
                            ELSE 0
                        END
                    ) AS outgoing_transaction_count,
                    SUM(
                        CASE
                            WHEN account_direction = 'incoming'
                            THEN account_transaction_value
                            ELSE 0.0
                        END
                    ) AS total_inflow,
                    SUM(
                        CASE
                            WHEN account_direction = 'outgoing'
                            THEN account_transaction_value
                            ELSE 0.0
                        END
                    ) AS total_outflow,
                    SUM(account_transaction_value) AS total_value,
                    COUNT(
                        DISTINCT counterparty_account_id
                    ) AS unique_counterparties,
                    SUM(laundering_flag) AS laundering_count,
                    AVG(laundering_flag) AS laundering_rate,
                    SUM(cross_bank_flag) AS cross_bank_count,
                    AVG(cross_bank_flag) AS cross_bank_rate,
                    SUM(cross_currency_flag) AS cross_currency_count,
                    AVG(cross_currency_flag) AS cross_currency_rate,
                    MIN({timestamp}) AS first_activity,
                    MAX({timestamp}) AS last_activity
                FROM matched
            """
            summary_frame = connection.execute(
                summary_sql,
                parameters,
            ).fetch_df()

            if summary_frame.empty:
                message = (
                    "The selected account was not found in the prepared "
                    "transaction file."
                )
                return {}, pd.DataFrame(), pd.DataFrame(), message

            summary = summary_frame.iloc[0].to_dict()
            transaction_count = int(
                summary.get("transaction_count") or 0
            )

            if transaction_count == 0:
                message = (
                    "The selected account exists in the account feature file "
                    "but has no matching composite account ID in the prepared "
                    "transaction file."
                )
                return summary, pd.DataFrame(), pd.DataFrame(), message

            counterparties_sql = matched_cte + """
                SELECT
                    counterparty_account_id AS counterparty,
                    COUNT(*) AS transaction_count,
                    SUM(account_transaction_value) AS total_value,
                    SUM(laundering_flag) AS laundering_count
                FROM matched
                WHERE counterparty_account_id IS NOT NULL
                GROUP BY counterparty_account_id
                ORDER BY total_value DESC
                LIMIT 30
            """
            counterparties = connection.execute(
                counterparties_sql,
                parameters,
            ).fetch_df()

            requested_columns = [
                "transaction_id",
                "timestamp",
                "from_bank",
                "from_account_id",
                "to_bank",
                "to_account_id",
                "amount_paid",
                "payment_currency",
                "amount_received",
                "receiving_currency",
                "payment_format",
                "is_laundering",
                "risk_score",
                "risk_band",
            ]
            history_expressions = [
                _quote_identifier(column)
                for column in requested_columns
                if column in columns
            ]

            if not history_expressions:
                history_expressions = ["*"]

            history_sql = f"""
                SELECT {', '.join(history_expressions)}
                FROM {relation}
                WHERE (
                    {from_account_id} = ?
                    OR {to_account_id} = ?
                )
                {
                    ("AND (" + filter_clause + ")")
                    if filter_clause
                    else ""
                }
                ORDER BY {timestamp} DESC NULLS LAST
                LIMIT 250
            """
            history = connection.execute(
                history_sql,
                (
                    account_id,
                    account_id,
                    *filter_parameters,
                ),
            ).fetch_df()

            return summary, counterparties, history, None

    except duckdb.Error as error:
        message = (
            "The account query could not be completed against the prepared "
            f"transaction file. DuckDB reported: {error}"
        )
        return {}, pd.DataFrame(), pd.DataFrame(), message


def _render_compact_record(
    values: dict[str, str],
    height: int = PROFILE_TABLE_HEIGHT,
) -> None:
    """Render a compact two-column record without excess page height."""
    frame = pd.DataFrame(
        {
            "Field": list(values.keys()),
            "Value": list(values.values()),
        }
    )
    st.dataframe(
        frame,
        hide_index=True,
        width="stretch",
        height=height,
        row_height=32,
    )


def _render_counterparty_chart(frame: pd.DataFrame) -> None:
    """Render an adjustable counterparty concentration chart."""
    required_columns = {"counterparty", "total_value"}

    if frame.empty or not required_columns.issubset(frame.columns):
        st.info(
            "No counterparty activity was found for the selected account."
        )
        return

    import plotly.express as px

    chart_frame = (
        frame.loc[:, ["counterparty", "total_value"]]
        .dropna(subset=["counterparty", "total_value"])
        .sort_values("total_value", ascending=False)
        .head(15)
    )

    figure = px.bar(
        chart_frame,
        x="total_value",
        y="counterparty",
        orientation="h",
        title="Top Counterparties by Transaction Value",
        labels={
            "counterparty": "Counterparty Account ID",
            "total_value": "Total Transaction Value",
        },
    )
    bar_count = max(len(chart_frame), 1)
    flexible_bar_width = min(
        COUNTERPARTY_BAR_MAX_WIDTH,
        max(
            COUNTERPARTY_BAR_MIN_WIDTH,
            COUNTERPARTY_BAR_WIDTH_SCALE / bar_count,
        ),
    )

    figure.update_traces(
        marker_color=COUNTERPARTY_BAR_COLOR,
        width=flexible_bar_width,
        hovertemplate=(
            "<b>Counterparty Account ID: %{y}</b><br>"
            "Total Transaction Value: $%{x:,.2f}"
            "<extra></extra>"
        ),
    )
    figure.update_layout(
        height=COUNTERPARTY_CHART_HEIGHT,
        margin={
            "l": 10,
            "r": 10,
            "t": 42,
            "b": 10,
        },
        title={
            "x": 0.01,
            "xanchor": "left",
        },
    )
    figure.update_xaxes(
        title_text="Total Transaction Value",
        rangemode="tozero",
    )
    figure.update_yaxes(
        title_text="Counterparty Account ID",
        type="category",
        categoryorder="total descending",
    )

    st.plotly_chart(
        figure,
        width="stretch",
        config=PLOTLY_CONFIG,
    )
    render_chart_evidence(
        chart_frame,
        caption=(
            "Each bar represents one counterparty account connected to the "
            "selected account, and bar length shows the total transaction value "
            "exchanged with that counterparty. In this data, a counterparty is "
            "the account on the opposite side of a transaction involving the "
            "selected account: when the selected account sends money, the "
            "counterparty is the receiving account; when the selected account "
            "receives money, the counterparty is the sending account. Use the "
            "longest bars to identify relationship concentration and prioritize "
            "counterparties for deeper AML review."
        ),
        file_name="account_top_counterparties_by_value",
        table_height=220,
        expander_label="Chart Guide and Source Records",
        show_download_button=False,
        single_column=True,
        selection_strategy=(
            "Start with all counterparties connected to the selected account "
            "under the active 'Analysis Filters'. Counterparties are aggregated "
            "by total transaction value, sorted from highest to lowest, and the "
            "15 highest-value counterparties are plotted."
        ),
    )


def _render_account_profile(
    account_id: str,
    account_record: dict[str, object],
    summary: dict[str, object],
) -> None:
    """Render compact profile and investigation tables side by side."""
    total_value = _as_float(summary.get("total_value"))
    total_inflow = _as_float(summary.get("total_inflow"))
    total_outflow = _as_float(summary.get("total_outflow"))
    transaction_count = _as_float(
        summary.get("transaction_count")
    )
    bank_id = (
        account_id.split(":", 1)[0]
        if ":" in account_id
        else _format_optional_value(account_record.get("bank_id"))
    )

    average_value = (
        total_value / transaction_count
        if transaction_count
        else 0.0
    )
    inflow_share = (
        total_inflow / total_value
        if total_value
        else 0.0
    )
    outflow_share = (
        total_outflow / total_value
        if total_value
        else 0.0
    )

    profile_record = {
        "Account ID": account_id,
        "Bank ID": bank_id,
        "First Activity": _format_optional_value(
            summary.get("first_activity")
        ),
        "Last Activity": _format_optional_value(
            summary.get("last_activity")
        ),
        "Account Risk Score": _format_score(
            account_record.get("account_risk_score")
        ),
        "Risk Band": _format_optional_value(
            account_record.get("risk_band")
        ),
        "Total Transactions": format_integer(
            summary.get("transaction_count")
        ),
        "Incoming Transactions": format_integer(
            summary.get("incoming_transaction_count")
        ),
        "Outgoing Transactions": format_integer(
            summary.get("outgoing_transaction_count")
        ),
        "Counterparties": format_integer(
            summary.get("unique_counterparties")
        ),
    }
    indicator_record = {
        "Net Flow": format_currency(
            total_inflow - total_outflow
        ),
        "Average Transaction Value": format_currency(
            average_value
        ),
        "Inflow Share": format_percent(inflow_share),
        "Outflow Share": format_percent(outflow_share),
        "Cross-Bank Rate": format_percent(
            summary.get("cross_bank_rate")
        ),
        "Cross-Currency Rate": format_percent(
            summary.get("cross_currency_rate")
        ),
        "Cross-Bank Transactions": format_integer(
            summary.get("cross_bank_count")
        ),
        "Cross-Currency Transactions": format_integer(
            summary.get("cross_currency_count")
        ),
        "Labelled Transactions": format_integer(
            summary.get("laundering_count")
        ),
        "Laundering Rate": format_percent(
            summary.get("laundering_rate")
        ),
    }

    left, right = st.columns(2)

    with left:
        st.subheader("Account Profile")
        _render_compact_record(profile_record)

    with right:
        st.subheader("Investigation Indicators")
        _render_compact_record(indicator_record)


def _render_account_page_guide() -> None:
    """Render the page guide and metric definitions in one expander."""
    with st.expander(
        "Trace the Connections Shaping Account Risk",
        expanded=False,
    ):
        left_column, right_column = st.columns(
            2,
            gap="large",
        )

        with left_column:
            st.markdown("**What This Page Uses**")
            st.markdown(
                "The selected account is reviewed against the **current filtered "
                "transaction population**. Account activity, counterparties, and "
                "transaction history therefore stay aligned with the shared filters."
            )
            st.write("") #spacer
            st.markdown("**What You Can Review**")
            st.markdown(
                "- Account-level volume, value, inflow, outflow, and risk metrics.\n"
                "- Counterparty concentration for the selected account.\n"
                "- Recent transaction history for the selected account."
            )

        with right_column:
            st.markdown("**How the Account List Is Selected**")
            st.markdown(
                "The selector always starts with the **current transaction "
                "population**. If no Analysis Filters are applied, that means the "
                "full prepared transaction population. If filters are applied, it "
                "means only the transactions that remain after those filters. The "
                "selection rule itself does not change."
            )
            st.markdown(
                "Accounts are then summarized and ranked using the same three "
                "measures in both cases: **labelled transaction count first, "
                "maximum transaction value second, and transaction count third**. "
                "The selector displays up to the app's configured maximum number "
                "of accounts. For efficiency, the no-filter view can read these "
                "same full-population summaries from the prepared account feature "
                "table; prepared risk fields may enrich the account profile, but "
                "they do not change this selector ranking."
            )

        st.markdown("<hr style='margin:6px 0 12px 0; opacity:0.80;'/>", unsafe_allow_html=True)  # Adjustable space divider

        metric_left, metric_right = st.columns(
            2,
            gap="large",
        )

        with metric_left:
            st.markdown("**Metric Guide — Activity**")
            st.markdown(
                "**Accounts:** Number of accounts currently available in the "
                "Select an Account list after ranking and the configured account "
                "limit are applied.  \n"
                "**Total Transactions:** Unique filtered transactions involving "
                "the selected account.  \n"
                "**Total Value:** Incoming plus outgoing transaction value.  \n"
                "**Total Inflow:** Value received by the selected account.  \n"
                "**Total Outflow:** Value sent by the selected account."
            )

        with metric_right:
            st.markdown("**Metric Guide — Relationships and Labels**")
            st.markdown(
                "**Counterparties:** Distinct accounts connected to the selected "
                "account. This is different from Accounts: Accounts describes the "
                "selector list, while Counterparties describes the selected account's "
                "direct transaction relationships.  \n"
                "**Labelled Transactions:** Linked transactions carrying the source "
                "laundering label.  \n"
                "**Laundering Rate:** Labelled transactions as a percentage of the "
                "account's filtered transaction history."
            )


def _render_linkage_message(
    heading: str,
    message: str,
) -> None:
    """Show a precise one-line heading inside a diagnostic message."""
    st.warning(
        f"**{heading} —** {message} "
        "**Next Step —** In full mode run `python scripts/data/prepare_aml_data.py`; in cloud mode rebuild locally with `python scripts/data/prepare_cloud_sample.py` so "
        "`aml_transactions.parquet` and "
        "`aml_account_risk_features.parquet` are regenerated together, "
        "then restart Streamlit."
    )


def render() -> None:
    repository = get_repository()

    compact_page_header(
        "Data Analysis",
        "Account and Network Analysis",
    )

    if not repository.health().transactions_found:
        render_missing_data(
            "Prepared transactions are not available.",
            "data/processed/aml_transactions.parquet",
        )

    filters = render_transaction_filter_form(
        repository,
        "account_network_analysis",
    )

    accounts = repository.account_summary(
        filters=filters,
    )

    if accounts.empty or "account_id" not in accounts:
        st.info(
            "No account-level data could be resolved from the prepared files."
        )
        return

    accounts = accounts.copy()
    accounts["_account_key"] = (
        accounts["account_id"]
        .map(_normalize_account_id)
    )
    accounts = accounts[
        accounts["_account_key"].astype(bool)
    ].drop_duplicates(
        subset=["_account_key"],
        keep="first",
    )

    account_ids = accounts["_account_key"].tolist()

    if not account_ids:
        st.info("No usable account identifiers are available.")
        return

    selection_key = "account_network_selected_account"

    if st.session_state.get(selection_key) not in account_ids:
        st.session_state[selection_key] = account_ids[0]

    selected_account = str(st.session_state[selection_key])
    selected_rows = accounts[
        accounts["_account_key"] == selected_account
    ]

    if selected_rows.empty:
        st.info("The selected account could not be loaded.")
        return

    account_record = selected_rows.iloc[0].drop(
        labels=["_account_key"],
        errors="ignore",
    ).to_dict()

    transaction_path = repository.require_transactions()
    transaction_mapping = repository._mapping(
        "transactions",
        transaction_path,
    )
    filter_where, filter_parameters = repository._transaction_where(
        filters,
        transaction_mapping,
    )
    filter_clause = filter_where.removeprefix("WHERE ")

    summary, counterparties, transactions, linkage_error = (
        _load_account_evidence(
            str(transaction_path),
            transaction_path.stat().st_mtime,
            selected_account,
            filter_clause,
            tuple(filter_parameters),
        )
    )

    metric_columns = st.columns(
        [0.62, 1.08, 1.0, 1.0, 1.0, 1.0, 0.92, 0.92],
        gap="small",
    )
    metric_items = (
        (
            "Accounts",
            format_integer(len(account_ids)),
        ),
        (
            "Total Transactions",
            format_integer(summary.get("transaction_count")),
        ),
        (
            "Total Value",
            format_currency(summary.get("total_value")),
        ),
        (
            "Total Inflow",
            format_currency(summary.get("total_inflow")),
        ),
        (
            "Total Outflow",
            format_currency(summary.get("total_outflow")),
        ),
        (
            "Counterparties",
            format_integer(summary.get("unique_counterparties")),
        ),
        (
            "Labelled Transactions",
            format_integer(summary.get("laundering_count")),
        ),
        (
            "Laundering Rate",
            format_percent(summary.get("laundering_rate")),
        ),
    )

    for metric_column, (metric_label, metric_value) in zip(
        metric_columns,
        metric_items,
        strict=True,
    ):
        metric_column.metric(
            label=metric_label,
            value=metric_value,
        )

    _render_account_page_guide()

    account_column, spacer_column, view_column = st.columns(
        [3.5, 0.2, 3.20],
        gap="medium",
        vertical_alignment="center",
    )

    with account_column:
        label_column, selector_column = st.columns(
            [0.7, 1.75],
            gap="small",
            vertical_alignment="center",
        )

        with label_column:
            st.markdown("Select an Account")

        with selector_column:
            st.selectbox(
                "Select an Account",
                account_ids,
                key=selection_key,
                label_visibility="collapsed",
            )

    with spacer_column:
        st.empty()

    with view_column:
        with st.container(
            horizontal=True,
            horizontal_alignment="right",
            vertical_alignment="center",
        ):
            view = st.radio(
                "Account analysis view",
                (
                    "Account Profile",
                    "Counterparty Activity",
                    "Transaction History",
                ),
                horizontal=True,
                label_visibility="collapsed",
                width="content",
            )

    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True) # custom spacer

    if linkage_error:
        _render_linkage_message(
            "Account Linkage Check",
            linkage_error,
        )
        return

    if view == "Account Profile":
        _render_account_profile(
            selected_account,
            account_record,
            summary,
        )

    elif view == "Counterparty Activity":
        if counterparties.empty:
            _render_linkage_message(
                "Counterparty Data Check",
                (
                    "The account has transaction records, but no distinct "
                    "counterparty records were produced."
                ),
            )
            return

        left, right = st.columns([1.07, 1.0], gap="large")

        with left:
            st.subheader("Counterparty Evidence")
            render_dataframe(
                counterparties,
                height=COUNTERPARTY_TABLE_HEIGHT,
            )
            st.caption(
                "Selection strategy: counterparties are ranked by total "
                "transaction value and limited to the 30 highest-value rows."
            )

        with right:
            st.markdown(
                "<div style='height:24px;'></div>",
                unsafe_allow_html=True,
            )
            _render_counterparty_chart(counterparties)

        render_selection_strategy(
            population=(
                f"{int(summary.get('unique_counterparties') or 0):,} distinct "
                "counterparties are connected to the selected account under the "
                "active 'Analysis Filters'."
            ),
            strategy=(
                "The counterparty table ranks counterparties by total transaction "
                "value and returns up to 30. The chart then uses the 15 highest-value "
                "counterparties from that table."
            ),
            result=(
                f"{len(counterparties.index):,} counterparty rows are available in "
                "the table; the chart displays up to 15."
            ),
        )

    else:
        if transactions.empty:
            _render_linkage_message(
                "Transaction History Check",
                (
                    "The account summary was resolved, but no transaction "
                    "rows were returned for the same composite account ID."
                ),
            )
            return

        render_dataframe(
            transactions,
            height=TRANSACTION_TABLE_HEIGHT,
        )
        st.caption(
            "Selection strategy: the table shows the most recent matching "
            "transactions for the selected account after 'Analysis Filters' "
            "are applied."
        )
        render_selection_strategy(
            population=(
                f"{int(summary.get('transaction_count') or 0):,} transactions "
                "involve the selected account under the active 'Analysis Filters'."
            ),
            strategy=(
                "'Most Recent' is used for 'Transaction History'. Matching rows are "
                "ordered by 'Timestamp' from newest to oldest and limited to 250 rows."
            ),
            result=(
                f"{len(transactions.index):,} transaction rows are displayed."
            ),
        )
