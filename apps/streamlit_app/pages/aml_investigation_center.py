from __future__ import annotations

from dataclasses import replace
from decimal import Decimal, InvalidOperation
from html import escape
import json
import re
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

try:
    from google import genai
except ImportError:  # pragma: no cover
    genai = None

from apps.streamlit_app.components.filters import render_transaction_filter_form
from apps.streamlit_app.components.layout import render_missing_data
from apps.streamlit_app.components.tables import render_dataframe
from apps.streamlit_app.pages.page_presentation import (
    compact_page_header,
    render_chart_evidence,
    render_page_guide,
    render_selection_strategy,
)
from apps.streamlit_app.services.data_service import (
    _quote_identifier,
    _relation_sql,
    _run_query,
    get_repository,
)


RISK_LANDSCAPE_MAX_POINTS = 3_000
RISK_LANDSCAPE_HEIGHT = 480
RISK_BAND_DOMAIN = ["Low", "Medium", "High"]
RISK_BAND_COLOURS = ["#78A58E", "#C7A45A", "#B76565"]

INVESTIGATION_ROW_OPTIONS = (100, 250, 500, 1_000, 2_500, 5_000)
INVESTIGATION_MAX_ROWS = 5_000
INVESTIGATION_LOAD_STRATEGIES = (
    "Investigation Priority",
    "Balanced Risk View",
    "Highest Value",
    "Most Recent",
)
ROW_LIMIT_KEY = "aml_investigation_row_limit"
TRANSACTION_CONTAINS_KEY = "aml_investigation_transaction_contains"
SENDING_BANK_KEY = "aml_investigation_sending_bank"
RECEIVING_BANK_KEY = "aml_investigation_receiving_bank"
LOAD_STRATEGY_KEY = "aml_investigation_load_strategy"
CLEAR_SEARCH_TRIGGER_KEY = "aml_investigation_clear_search_trigger"
RECORDS_STATE_KEY = "aml_investigation_records"
TOTAL_MATCH_COUNT_KEY = "aml_investigation_total_match_count"
POPULATION_SUMMARY_KEY = "aml_investigation_population_summary"
RECORDS_FILTER_SNAPSHOT_KEY = "aml_investigation_filter_snapshot"
RECORDS_SEARCH_SNAPSHOT_KEY = "aml_investigation_search_snapshot"
RECORDS_ROW_LIMIT_SNAPSHOT_KEY = "aml_investigation_row_limit_snapshot"
LANDSCAPE_VERSION_KEY = "aml_risk_landscape_version"
RISK_BAND_FILTER_KEY = "aml_risk_landscape_band_filter"
SELECTED_EVIDENCE_TABLE_HEIGHT = 278
VIEW_MODE_KEY = "aml_investigation_view_mode"
GUIDANCE_RESPONSE_KEY = "aml_investigation_gemini_guidance"
GUIDANCE_QA_HISTORY_KEY = "aml_investigation_gemini_qa_history"
GUIDANCE_EVIDENCE_VERSION_KEY = "aml_investigation_gemini_evidence_version"
GUIDANCE_EVIDENCE_VERSION = 2
DEFAULT_GEMINI_MODEL_ID = "gemini-3.1-flash-lite"
SAMPLE_GUIDANCE_QUESTIONS = (
    "Select a sample question",
    "Which transactions should be reviewed first and why?",
    "What are the strongest AML risk signals in this investigation?",
    "Are there concentration patterns across accounts or banks?",
    "How much of the loaded investigation data carries the source laundering label?",
    "What additional evidence should be collected next?",
    "Summarize this investigation for a case reviewer.",
)


def _search_value_candidates(value: str) -> tuple[str, ...]:
    """Return safe exact-match variants for account or bank identifiers."""
    text = str(value).strip()

    if not text:
        return ()

    candidates = [text]

    if text.endswith(".0") and text[:-2].lstrip("-").isdigit():
        normalized = text[:-2]

        if normalized not in candidates:
            candidates.append(normalized)

    try:
        numeric = Decimal(text)
    except (InvalidOperation, ValueError):
        return tuple(candidates)

    if numeric == numeric.to_integral_value():
        integral = format(numeric.quantize(Decimal("1")), "f")
        decimal_variant = f"{integral}.0"

        for candidate in (integral, decimal_variant):
            if candidate not in candidates:
                candidates.append(candidate)

    return tuple(candidates)


def _combine_investigation_frames(
    frames: list[pd.DataFrame],
    limit: int,
) -> pd.DataFrame:
    """Combine source-bank and destination-bank results without duplicates."""
    non_empty = [
        frame
        for frame in frames
        if frame is not None and not frame.empty
    ]

    if not non_empty:
        return pd.DataFrame()

    combined = pd.concat(non_empty, ignore_index=True)

    if "transaction_id" in combined:
        combined = combined.drop_duplicates(
            subset=["transaction_id"],
            keep="first",
        )
    else:
        combined = combined.drop_duplicates(keep="first")

    sort_columns = [
        column
        for column in ("effective_risk_score", "amount")
        if column in combined
    ]

    if sort_columns:
        combined = combined.sort_values(
            sort_columns,
            ascending=[False] * len(sort_columns),
            na_position="last",
        )

    return combined.head(int(limit)).reset_index(drop=True)


def _load_investigation_records(
    repository: object,
    *,
    filters: object,
    limit: int,
    transaction_id: str | None,
    account_or_bank: str | None,
) -> tuple[pd.DataFrame, str | None]:
    """Search accounts first, then fall back to source or destination banks."""
    if not account_or_bank:
        return (
            repository.investigation_records(
                filters=filters,
                limit=limit,
                transaction_id=transaction_id,
            ),
            None,
        )

    candidates = _search_value_candidates(account_or_bank)

    for candidate in candidates:
        account_frame = repository.investigation_records(
            filters=filters,
            limit=limit,
            transaction_id=transaction_id,
            account_id=candidate,
        )

        if account_frame is not None and not account_frame.empty:
            return account_frame, "account"

    bank_frames: list[pd.DataFrame] = []

    for candidate in candidates:
        existing_source_banks = tuple(
            getattr(filters, "from_banks", ()) or ()
        )
        existing_destination_banks = tuple(
            getattr(filters, "to_banks", ()) or ()
        )

        if (
            not existing_source_banks
            or candidate in existing_source_banks
        ):
            source_filters = replace(
                filters,
                from_banks=(candidate,),
            )
            bank_frames.append(
                repository.investigation_records(
                    filters=source_filters,
                    limit=limit,
                    transaction_id=transaction_id,
                )
            )

        if (
            not existing_destination_banks
            or candidate in existing_destination_banks
        ):
            destination_filters = replace(
                filters,
                to_banks=(candidate,),
            )
            bank_frames.append(
                repository.investigation_records(
                    filters=destination_filters,
                    limit=limit,
                    transaction_id=transaction_id,
                )
            )

    bank_frame = _combine_investigation_frames(bank_frames, limit)

    if not bank_frame.empty:
        return bank_frame, "bank"

    return pd.DataFrame(), None



def _matching_transaction_count(
    repository: object,
    *,
    filters: object,
    transaction_id: str | None,
    account_or_bank: str | None = None,
    match_type: str | None = None,
) -> int:
    """Count all records matching the active investigation criteria."""
    path = repository.require_transactions()
    mapping = repository._mapping("transactions", path)
    relation = _relation_sql(path)
    where, parameters = repository._transaction_where(filters, mapping)

    clauses = [where.removeprefix("WHERE ")] if where else []
    parameter_list = list(parameters)

    if transaction_id and mapping.get("transaction_id"):
        actual_transaction_id = _quote_identifier(
            mapping["transaction_id"] or ""
        )
        clauses.append(
            f"CAST({actual_transaction_id} AS VARCHAR) = ?"
        )
        parameter_list.append(transaction_id)

    if account_or_bank:
        if match_type not in {"account", "bank"}:
            return 0

        candidates = _search_value_candidates(account_or_bank)
        canonical_columns = (
            ("from_bank", "to_bank")
            if match_type == "bank"
            else ("from_account", "to_account")
        )
        match_clauses: list[str] = []

        for canonical in canonical_columns:
            actual = mapping.get(canonical)

            if not actual:
                continue

            placeholders = ", ".join("?" for _ in candidates)
            match_clauses.append(
                f"CAST({_quote_identifier(actual)} AS VARCHAR) "
                f"IN ({placeholders})"
            )
            parameter_list.extend(candidates)

        if not match_clauses:
            return 0

        clauses.append("(" + " OR ".join(match_clauses) + ")")

    final_where = (
        "WHERE " + " AND ".join(clauses)
        if clauses
        else ""
    )

    sql = f"""
        SELECT COUNT(*) AS transaction_count
        FROM {relation}
        {final_where}
    """
    result = _run_query(sql, tuple(parameter_list))

    if result.empty:
        return 0

    return int(result.iloc[0]["transaction_count"] or 0)

def _first_numeric_series(
    frame: pd.DataFrame,
    candidates: tuple[str, ...],
) -> pd.Series:
    """Return the first available numeric value across candidate columns."""
    result = pd.Series(float("nan"), index=frame.index, dtype="float64")

    for column in candidates:
        if column not in frame:
            continue

        values = pd.to_numeric(frame[column], errors="coerce")
        result = result.fillna(values)

    return result


def _prepare_risk_landscape(frame: pd.DataFrame) -> pd.DataFrame:
    """Prepare a readable transaction-level risk view for Altair."""
    if frame.empty or "transaction_id" not in frame:
        return pd.DataFrame()

    display = frame[frame["transaction_id"].notna()].copy()
    display["transaction_id"] = display["transaction_id"].astype(str)

    value_candidates = []
    for column in (
        "transaction_value",
        "amount",
        "amount_paid",
        "amount_received",
    ):
        if column in display:
            value_candidates.append(
                pd.to_numeric(display[column], errors="coerce").abs()
            )

    if not value_candidates:
        return pd.DataFrame()

    display["transaction_value"] = pd.concat(
        value_candidates,
        axis=1,
    ).max(axis=1, skipna=True)

    prepared_score = _first_numeric_series(
        display,
        (
            "effective_risk_score",
            "risk_score",
            "classification_probability",
            "anomaly_score",
        ),
    )
    prepared_score = prepared_score.replace(
        [float("inf"), -float("inf")],
        float("nan"),
    )
    over_one = prepared_score > 1
    prepared_score.loc[over_one] = prepared_score.loc[over_one] / 100.0
    prepared_score = prepared_score.clip(lower=0.0, upper=1.0)

    prepared_band = pd.Series(
        pd.NA,
        index=display.index,
        dtype="string",
    )
    for column in (
        "risk_band",
        "predicted_risk_band",
        "anomaly_band",
    ):
        if column not in display:
            continue

        raw_band = display[column].astype("string").str.lower()
        normalized_band = pd.Series(
            pd.NA,
            index=display.index,
            dtype="string",
        )
        normalized_band.loc[
            raw_band.str.contains("low", na=False)
        ] = "Low"
        normalized_band.loc[
            raw_band.str.contains("medium", na=False)
        ] = "Medium"
        normalized_band.loc[
            raw_band.str.contains("high", na=False)
        ] = "High"
        prepared_band = prepared_band.fillna(normalized_band)

    score_is_informative = (
        prepared_score.notna().sum() > 1
        and prepared_score.nunique(dropna=True) > 1
        and (
            prepared_score.max(skipna=True)
            - prepared_score.min(skipna=True)
        )
        > 0.01
    )
    band_is_informative = prepared_band.nunique(dropna=True) > 1

    if score_is_informative:
        display["risk_score_display"] = prepared_score
        derived_band = pd.cut(
            display["risk_score_display"],
            bins=[-float("inf"), 0.45, 0.75, float("inf")],
            labels=RISK_BAND_DOMAIN,
            right=False,
        ).astype("string")
        display["risk_band_display"] = prepared_band.where(
            prepared_band.isin(RISK_BAND_DOMAIN),
            derived_band,
        )
        display["risk_score_basis"] = "Prepared risk score"

    elif band_is_informative:
        band_centres = {
            "Low": 0.20,
            "Medium": 0.58,
            "High": 0.86,
        }
        display["risk_band_display"] = prepared_band
        display["risk_score_display"] = (
            display["risk_band_display"].map(band_centres).astype(float)
        )
        display["risk_score_basis"] = "Prepared risk band position"

    else:
        value_percentile = display["transaction_value"].rank(
            method="average",
            pct=True,
        ).fillna(0.0)

        laundering_flag = pd.Series(
            0.0,
            index=display.index,
            dtype="float64",
        )
        if "is_laundering" in display:
            laundering_text = (
                display["is_laundering"]
                .astype("string")
                .str.lower()
            )
            laundering_numeric = pd.to_numeric(
                display["is_laundering"],
                errors="coerce",
            )
            laundering_flag = laundering_numeric.fillna(
                laundering_text.isin(
                    ("1", "true", "yes", "y")
                ).astype(float)
            ).clip(lower=0.0, upper=1.0)

        if {"from_bank", "to_bank"}.issubset(display.columns):
            cross_bank_flag = (
                display["from_bank"].astype("string")
                != display["to_bank"].astype("string")
            ).astype(float)
        else:
            cross_bank_flag = pd.Series(
                0.0,
                index=display.index,
                dtype="float64",
            )

        if {
            "payment_currency",
            "receiving_currency",
        }.issubset(display.columns):
            cross_currency_flag = (
                display["payment_currency"].astype("string")
                != display["receiving_currency"].astype("string")
            ).astype(float)
        else:
            cross_currency_flag = pd.Series(
                0.0,
                index=display.index,
                dtype="float64",
            )

        review_priority = (
            0.55 * value_percentile
            + 0.25 * laundering_flag
            + 0.12 * cross_bank_flag
            + 0.08 * cross_currency_flag
        )
        relative_position = review_priority.rank(
            method="average",
            pct=True,
        ).fillna(0.0)

        display["risk_score_display"] = (
            0.05 + 0.90 * relative_position
        ).clip(lower=0.0, upper=1.0)
        display["risk_band_display"] = pd.cut(
            display["risk_score_display"],
            bins=[-float("inf"), 0.45, 0.75, float("inf")],
            labels=RISK_BAND_DOMAIN,
            right=False,
        ).astype("string")
        display["risk_score_basis"] = (
            "Display-only relative review priority"
        )

    stable_hash = pd.util.hash_pandas_object(
        display["transaction_id"],
        index=False,
    ).astype("uint64")
    jitter = (
        (stable_hash % 1000).astype("float64") / 999.0
        - 0.5
    )
    display["risk_plot_position"] = (
        display["risk_score_display"] + jitter * 0.035
    ).clip(lower=0.01, upper=0.99)

    display = display[
        display["transaction_value"].gt(0)
    ].dropna(
        subset=[
            "transaction_id",
            "transaction_value",
            "risk_score_display",
            "risk_plot_position",
            "risk_band_display",
        ]
    )

    display["risk_band_order"] = (
        display["risk_band_display"]
        .map({"Low": 1, "Medium": 2, "High": 3})
        .fillna(0)
        .astype(int)
    )

    useful_columns = [
        "transaction_id",
        "timestamp",
        "from_bank",
        "from_account",
        "from_account_id",
        "to_bank",
        "to_account",
        "to_account_id",
        "transaction_value",
        "payment_currency",
        "receiving_currency",
        "payment_format",
        "risk_score_display",
        "risk_plot_position",
        "risk_band_display",
        "risk_score_basis",
        "is_laundering",
        "risk_band_order",
    ]

    return (
        display[
            [column for column in useful_columns if column in display]
        ]
        .sort_values(
            ["risk_band_order", "risk_score_display"],
            ascending=[True, True],
        )
        .reset_index(drop=True)
    )


def _find_transaction_id(value: Any) -> str | None:
    """Find a selected transaction identifier in an Altair event payload."""
    if isinstance(value, dict):
        if "transaction_id" in value:
            selected = value["transaction_id"]

            if isinstance(selected, list):
                selected = selected[0] if selected else None

            if selected is not None:
                return str(selected)

        for nested in value.values():
            selected = _find_transaction_id(nested)

            if selected:
                return selected

    elif isinstance(value, (list, tuple)):
        for nested in value:
            selected = _find_transaction_id(nested)

            if selected:
                return selected

    return None


def _selected_transaction_id(event: Any) -> str | None:
    """Read the named transaction selection returned by Streamlit."""
    if event is None:
        return None

    selection = getattr(event, "selection", None)

    if selection is None and isinstance(event, dict):
        selection = event.get("selection")

    if selection is None:
        return None

    if hasattr(selection, "get"):
        payload = selection.get("transaction_selection")
    else:
        payload = getattr(selection, "transaction_selection", None)

    return _find_transaction_id(payload)


def _format_evidence_value(
    value: object,
    *,
    percentage: bool = False,
    number: bool = False,
) -> str:
    """Format one selected-transaction evidence value."""
    if value is None or pd.isna(value):
        return "—"

    if percentage:
        try:
            return f"{float(value):.2%}"
        except (TypeError, ValueError):
            return str(value)

    if number:
        try:
            return f"{float(value):,.2f}"
        except (TypeError, ValueError):
            return str(value)

    return str(value)


def _render_selected_transaction_evidence(
    selected_row: pd.Series,
) -> None:
    """Show compact selected-transaction evidence in two equal tables."""
    identity_fields = (
        ("Transaction ID", "transaction_id", False, False),
        ("Timestamp", "timestamp", False, False),
        ("Source Bank", "from_bank", False, False),
        ("Source Account", "from_account", False, False),
        ("Source Account ID", "from_account_id", False, False),
        ("Destination Bank", "to_bank", False, False),
        ("Destination Account", "to_account", False, False),
        ("Destination Account ID", "to_account_id", False, False),
    )
    transaction_fields = (
        ("Transaction Value", "transaction_value", False, True),
        ("Payment Currency", "payment_currency", False, False),
        ("Receiving Currency", "receiving_currency", False, False),
        ("Payment Format", "payment_format", False, False),
        ("Risk Score / Position", "risk_score_display", True, False),
        ("Risk Band", "risk_band_display", False, False),
        ("Risk Basis", "risk_score_basis", False, False),
        ("Laundering Label", "is_laundering", False, False),
    )

    def build_table(
        definitions: tuple[tuple[str, str, bool, bool], ...],
    ) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "Field": [
                    definition[0]
                    for definition in definitions
                ],
                "Value": [
                    _format_evidence_value(
                        selected_row.get(column),
                        percentage=percentage,
                        number=number,
                    )
                    for _, column, percentage, number in definitions
                ],
            }
        )

    st.subheader("Selected Transaction Evidence")
    left, right = st.columns(2, gap="medium")

    with left:
        st.markdown("**Identity and Routing**")
        st.dataframe(
            build_table(identity_fields),
            hide_index=True,
            width="stretch",
            height=SELECTED_EVIDENCE_TABLE_HEIGHT,
            row_height=30,
        )

    with right:
        st.markdown("**Transaction and Risk Details**")
        st.dataframe(
            build_table(transaction_fields),
            hide_index=True,
            width="stretch",
            height=SELECTED_EVIDENCE_TABLE_HEIGHT,
            row_height=30,
        )


def _render_risk_landscape(
    frame: pd.DataFrame,
    *,
    chart_version: int,
) -> tuple[str | None, pd.DataFrame]:
    """Render the clickable transaction-level risk landscape."""
    full_chart_frame = _prepare_risk_landscape(frame)

    title_column, filter_column = st.columns(
        [3.4, 1.6],
        gap="medium",
        vertical_alignment="center",
    )

    with title_column:
        st.subheader("Transaction Risk Landscape")

    with filter_column:
        selected_bands = st.multiselect(
            "Risk Band",
            options=RISK_BAND_DOMAIN,
            key=RISK_BAND_FILTER_KEY,
            label_visibility="collapsed",
            placeholder="Filter Risk Bands",
            help=(
                "Select one or more **Risk Band** values. The chart axes "
                "automatically adjust to the transactions in the active selection."
            ),
        )

    if full_chart_frame.empty:
        st.info(
            "The current prepared transaction view does not contain "
            "the transaction ID, positive transaction value, and risk "
            "fields required for the risk landscape."
        )
        return None, full_chart_frame

    if not selected_bands:
        st.info(
            "Select at least one risk band to display transactions "
            "in the risk landscape."
        )
        return None, full_chart_frame.iloc[0:0]

    chart_frame = full_chart_frame[
        full_chart_frame["risk_band_display"].isin(selected_bands)
    ].copy()

    if chart_frame.empty:
        st.info(
            "No transactions match the selected risk-band combination."
        )
        return None, chart_frame

    x_min = float(chart_frame["transaction_value"].min())
    x_max = float(chart_frame["transaction_value"].max())

    if x_min == x_max:
        x_domain = [
            max(x_min / 1.5, 1e-9),
            x_max * 1.5,
        ]
    else:
        x_domain = [
            max(x_min * 0.82, 1e-9),
            x_max * 1.18,
        ]

    y_min = float(chart_frame["risk_plot_position"].min())
    y_max = float(chart_frame["risk_plot_position"].max())
    y_span = y_max - y_min
    y_padding = max(y_span * 0.08, 0.025)

    if y_span < 0.01:
        y_padding = 0.05

    y_domain = [
        max(0.0, y_min - y_padding),
        min(1.0, y_max + y_padding),
    ]

    point_size = int(
        max(
            30,
            min(
                78,
                18_000 / max(len(chart_frame), 1),
            ),
        )
    )
    selected_point_size = max(145, point_size * 2)

    transaction_selection = alt.selection_point(
        name="transaction_selection",
        fields=["transaction_id"],
        on="click",
        clear="dblclick",
        empty=False,
    )

    tooltip_columns = [
        alt.Tooltip(
            "transaction_id:N",
            title="Transaction ID",
        ),
        alt.Tooltip(
            "transaction_value:Q",
            title="Transaction Value",
            format=",.2f",
        ),
        alt.Tooltip(
            "risk_score_display:Q",
            title="Risk Score / Position",
            format=".2%",
        ),
        alt.Tooltip(
            "risk_band_display:N",
            title="Risk Band",
        ),
        alt.Tooltip(
            "risk_score_basis:N",
            title="Risk Basis",
        ),
    ]

    optional_tooltips = {
        "timestamp": alt.Tooltip(
            "timestamp:T",
            title="Timestamp",
        ),
        "from_bank": alt.Tooltip(
            "from_bank:N",
            title="Source Bank",
        ),
        "from_account": alt.Tooltip(
            "from_account:N",
            title="Source Account",
        ),
        "from_account_id": alt.Tooltip(
            "from_account_id:N",
            title="Source Account ID",
        ),
        "to_bank": alt.Tooltip(
            "to_bank:N",
            title="Destination Bank",
        ),
        "to_account": alt.Tooltip(
            "to_account:N",
            title="Destination Account",
        ),
        "to_account_id": alt.Tooltip(
            "to_account_id:N",
            title="Destination Account ID",
        ),
        "payment_format": alt.Tooltip(
            "payment_format:N",
            title="Payment Format",
        ),
        "is_laundering": alt.Tooltip(
            "is_laundering:N",
            title="Laundering Label",
        ),
    }
    tooltip_columns.extend(
        tooltip
        for column, tooltip in optional_tooltips.items()
        if column in chart_frame
    )

    chart = (
        alt.Chart(chart_frame)
        .mark_circle(
            opacity=0.72,
            stroke="white",
            strokeWidth=0.45,
            cursor="pointer",
        )
        .encode(
            x=alt.X(
                "transaction_value:Q",
                title="Transaction Value",
                scale=alt.Scale(
                    type="log",
                    base=10,
                    domain=x_domain,
                    nice=True,
                ),
                axis=alt.Axis(format="~s"),
            ),
            y=alt.Y(
                "risk_plot_position:Q",
                title="Transaction Risk Score / Position",
                scale=alt.Scale(
                    domain=y_domain,
                    nice=True,
                ),
                axis=alt.Axis(format="%"),
            ),
            color=alt.Color(
                "risk_band_display:N",
                title="Risk Band",
                sort=RISK_BAND_DOMAIN,
                scale=alt.Scale(
                    domain=RISK_BAND_DOMAIN,
                    range=RISK_BAND_COLOURS,
                ),
            ),
            size=alt.condition(
                transaction_selection,
                alt.value(selected_point_size),
                alt.value(point_size),
            ),
            opacity=alt.condition(
                transaction_selection,
                alt.value(1.0),
                alt.value(0.72),
            ),
            order=alt.Order(
                "risk_band_order:Q",
                sort="ascending",
            ),
            tooltip=tooltip_columns,
        )
        .add_params(transaction_selection)
        .properties(height=RISK_LANDSCAPE_HEIGHT)
        .configure_axis(
            labelFontSize=12,
            titleFontSize=13,
            titlePadding=10,
        )
        .configure_legend(
            labelFontSize=12,
            titleFontSize=13,
        )
        .configure_view(strokeOpacity=0)
    )

    band_key = "_".join(selected_bands).lower()
    event = st.altair_chart(
        chart,
        width="stretch",
        key=(
            "aml_transaction_risk_landscape_"
            f"{chart_version}_{band_key}"
        ),
        on_select="rerun",
        selection_mode="transaction_selection",
    )

    return _selected_transaction_id(event), chart_frame



def _safe_numeric_series(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame:
        return pd.Series(dtype="float64")

    return pd.to_numeric(frame[column], errors="coerce")


def _source_filter_evidence(filters: object) -> dict[str, object]:
    """Return a compact record of active filters that originate in source fields."""
    return {
        "transaction_period": {
            "start": getattr(filters, "start_date", None),
            "end": getattr(filters, "end_date", None),
        },
        "source_banks": list(getattr(filters, "from_banks", ()) or ()),
        "destination_banks": list(getattr(filters, "to_banks", ()) or ()),
        "payment_formats": list(getattr(filters, "payment_formats", ()) or ()),
        "currencies": list(getattr(filters, "currencies", ()) or ()),
        "source_accounts": list(getattr(filters, "from_accounts", ()) or ()),
        "destination_accounts": list(getattr(filters, "to_accounts", ()) or ()),
        "source_laundering_labels": list(
            getattr(filters, "laundering_labels", ()) or ()
        ),
        "minimum_amount_paid": getattr(filters, "min_amount_paid", None),
        "maximum_amount_paid": getattr(filters, "max_amount_paid", None),
        "minimum_amount_received": getattr(filters, "min_amount_received", None),
        "maximum_amount_received": getattr(filters, "max_amount_received", None),
    }


def _value_counts(frame: pd.DataFrame, column: str, limit: int = 5) -> list[dict[str, object]]:
    if column not in frame or frame.empty:
        return []

    values = (
        frame[column]
        .astype("string")
        .fillna("Unknown")
        .value_counts(dropna=False)
        .head(limit)
    )

    return [
        {"value": str(value), "records": int(count)}
        for value, count in values.items()
    ]


def _build_deterministic_investigation_summary(
    frame: pd.DataFrame,
    *,
    filters: object,
    transaction_id_contains: str,
    sending_bank: str,
    receiving_bank: str,
    load_strategy: str,
) -> dict[str, object]:
    """Build Gemini evidence from the loaded investigation rows only."""
    working = (
        frame.copy()
        if frame is not None
        else pd.DataFrame()
    )
    loaded_count = len(working.index)
    amount = _safe_numeric_series(
        working,
        "amount",
    )
    risk = _safe_numeric_series(
        working,
        "effective_risk_score",
    )
    laundering = _safe_numeric_series(
        working,
        "is_laundering",
    )

    timestamps = (
        pd.to_datetime(
            working["timestamp"],
            errors="coerce",
        )
        if "timestamp" in working
        else pd.Series(dtype="datetime64[ns]")
    )

    if {
        "from_bank",
        "to_bank",
    }.issubset(working.columns):
        from_bank = (
            working["from_bank"]
            .astype("string")
            .fillna("")
        )
        to_bank = (
            working["to_bank"]
            .astype("string")
            .fillna("")
        )
        cross_bank = (
            from_bank != to_bank
        ).astype("float64")
    else:
        cross_bank = pd.Series(
            dtype="float64"
        )

    if {
        "payment_currency",
        "receiving_currency",
    }.issubset(working.columns):
        payment_currency = (
            working["payment_currency"]
            .astype("string")
            .fillna("")
        )
        receiving_currency = (
            working["receiving_currency"]
            .astype("string")
            .fillna("")
        )
        cross_currency = (
            payment_currency
            != receiving_currency
        ).astype("float64")
    else:
        cross_currency = pd.Series(
            dtype="float64"
        )

    top_columns = [
        column
        for column in (
            "transaction_id",
            "timestamp",
            "from_bank",
            "from_account",
            "to_bank",
            "to_account",
            "amount",
            "payment_currency",
            "receiving_currency",
            "payment_format",
            "is_laundering",
            "effective_risk_score",
            "risk_band",
        )
        if column in working
    ]

    if working.empty:
        transaction_examples: list[
            dict[str, object]
        ] = []
    else:
        example_frame = (
            working[
                top_columns
            ]
            .head(20)
            .copy()
        )

        for column in example_frame.columns:
            if pd.api.types.is_datetime64_any_dtype(
                example_frame[column]
            ):
                example_frame[column] = (
                    example_frame[column]
                    .astype("string")
                )

        transaction_examples = (
            example_frame
            .where(
                pd.notna(example_frame),
                None,
            )
            .to_dict(
                orient="records"
            )
        )

    loaded_summary = {
        "transaction_count": loaded_count,
        "total_value": (
            None
            if amount.empty
            else float(
                amount.fillna(0).sum()
            )
        ),
        "average_value": (
            None
            if amount.dropna().empty
            else float(
                amount.mean()
            )
        ),
        "maximum_value": (
            None
            if amount.dropna().empty
            else float(
                amount.max()
            )
        ),
        "minimum_timestamp": (
            None
            if timestamps.dropna().empty
            else timestamps.min()
        ),
        "maximum_timestamp": (
            None
            if timestamps.dropna().empty
            else timestamps.max()
        ),
        "average_risk_score": (
            None
            if risk.dropna().empty
            else float(
                risk.mean()
            )
        ),
        "maximum_risk_score": (
            None
            if risk.dropna().empty
            else float(
                risk.max()
            )
        ),
        "source_laundering_label_count": (
            0
            if laundering.empty
            else int(
                laundering.fillna(0).sum()
            )
        ),
        "source_laundering_label_rate": (
            None
            if laundering.dropna().empty
            else float(
                laundering.fillna(0).mean()
            )
        ),
        "cross_bank_count": (
            0
            if cross_bank.empty
            else int(
                cross_bank.fillna(0).sum()
            )
        ),
        "cross_bank_rate": (
            None
            if cross_bank.empty
            else float(
                cross_bank.fillna(0).mean()
            )
        ),
        "cross_currency_count": (
            0
            if cross_currency.empty
            else int(
                cross_currency.fillna(0).sum()
            )
        ),
        "cross_currency_rate": (
            None
            if cross_currency.empty
            else float(
                cross_currency.fillna(0).mean()
            )
        ),
    }

    summary = {
        "evidence_scope": {
            "loaded_rows_analyzed_by_gemini": loaded_count,
            "load_strategy": load_strategy,
            "transaction_id_contains": (
                transaction_id_contains
                or None
            ),
            "sending_bank": (
                sending_bank
                or None
            ),
            "receiving_bank": (
                receiving_bank
                or None
            ),
            "analysis_filters": _source_filter_evidence(
                filters
            ),
            "exact_scope": (
                "All calculations in this Gemini evidence package are based "
                "only on the rows loaded into the visible investigation table "
                "after 'Analysis Filters', 'Investigation Search', the selected "
                "row limit, and 'Load Strategy' are applied."
            ),
            "row_level_boundary": (
                "The deterministic summaries use every loaded row. To keep the "
                "Gemini request compact, up to 20 of those already-loaded rows "
                "are also included as concrete transaction examples. Rows that "
                "matched the filters but were not loaded are not analyzed by Gemini."
            ),
        },
        "loaded_investigation_summary": loaded_summary,
        "loaded_concentration_summary": {
            "source_banks": _value_counts(
                working,
                "from_bank",
            ),
            "destination_banks": _value_counts(
                working,
                "to_bank",
            ),
            "source_accounts": _value_counts(
                working,
                "from_account",
            ),
            "destination_accounts": _value_counts(
                working,
                "to_account",
            ),
            "payment_formats": _value_counts(
                working,
                "payment_format",
            ),
            "payment_currencies": _value_counts(
                working,
                "payment_currency",
            ),
            "receiving_currencies": _value_counts(
                working,
                "receiving_currency",
            ),
        },
        "loaded_transaction_examples": (
            transaction_examples
        ),
        "unavailable_source_dimensions": [
            "customer location",
            "customer segment",
            "customer demographics",
            "customer risk-rating/KYC profile",
        ],
    }

    return summary



def _summary_metric_value(summary: dict[str, object], section: str, key: str) -> object:
    section_value = summary.get(section, {})

    if not isinstance(section_value, dict):
        return None

    return section_value.get(key)


def _format_summary_number(value: object) -> str:
    """Format large investigation values compactly without clipping."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "—"

    absolute = abs(numeric)

    if absolute >= 1_000_000_000_000:
        return f"{numeric / 1_000_000_000_000:.2f}T"

    if absolute >= 1_000_000_000:
        return f"{numeric / 1_000_000_000:.2f}B"

    if absolute >= 1_000_000:
        return f"{numeric / 1_000_000:.2f}M"

    if absolute >= 1_000:
        return f"{numeric / 1_000:.2f}K"

    return f"{numeric:,.2f}"


def _format_summary_count(value: object) -> str:
    """Format counts compactly when they are large."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "—"

    absolute = abs(numeric)

    if absolute >= 1_000_000_000:
        return f"{numeric / 1_000_000_000:.2f}B"

    if absolute >= 1_000_000:
        return f"{numeric / 1_000_000:.2f}M"

    if absolute >= 1_000:
        return f"{numeric / 1_000:.2f}K"

    return f"{int(round(numeric)):,}"


def _format_summary_percent(value: object) -> str:
    try:
        return f"{float(value):.2%}"
    except (TypeError, ValueError):
        return "—"


def _gemini_runtime_settings() -> tuple[str | None, str]:
    """Read Gemini configuration from Streamlit secrets without exposing keys."""
    api_key = None
    model_id = DEFAULT_GEMINI_MODEL_ID

    try:
        for key_name in ("GEMINI_API_KEY", "GOOGLE_API_KEY"):
            candidate = str(st.secrets.get(key_name, "") or "").strip()

            if candidate:
                api_key = candidate
                break

        configured_model = str(
            st.secrets.get("GEMINI_MODEL_ID", DEFAULT_GEMINI_MODEL_ID) or ""
        ).strip()

        if configured_model:
            model_id = configured_model
    except Exception:
        pass

    return api_key, model_id


@st.cache_resource(show_spinner=False)
def _gemini_client(api_key: str):
    if genai is None or not api_key:
        return None

    return genai.Client(api_key=api_key)


def _call_gemini(
    *,
    summary: dict[str, object],
    question: str | None = None,
) -> str:
    api_key, model_id = _gemini_runtime_settings()

    if genai is None:
        raise RuntimeError(
            "The google-genai package is not installed. Add google-genai to "
            "requirements.txt before deploying the Guidance view."
        )

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured in Streamlit Secrets."
        )

    client = _gemini_client(api_key)

    if client is None:
        raise RuntimeError("Gemini client could not be initialized.")

    evidence_json = json.dumps(
        summary,
        ensure_ascii=False,
        default=str,
        indent=2,
    )

    if question:
        task = (
            "Answer the analyst question directly. Start with a short answer, then "
            "support it with the most relevant deterministic evidence and finish "
            "with practical investigation next steps when applicable."
        )
        user_question = question
    else:
        task = (
            "Create concise AML investigation guidance using ONLY these section "
            "headings: Investigation Summary, Priority Findings, Recommended Next "
            "Steps, Additional Evidence Needed, and Investigation Limitations. "
            "Do not add an overall title such as AML Investigation Guide. Keep "
            "paragraphs compact and rank next steps in priority order."
        )
        user_question = "Generate the investigation guidance."

    prompt = f"""
You are an AML investigation support assistant inside a portfolio analytics app.

Use ONLY the deterministic evidence package below for case-specific facts.
The evidence package is calculated from the rows currently loaded in the
investigation table after 'Analysis Filters', 'Investigation Search', the row
limit, and 'Load Strategy' are applied. Do not generalize findings from those
loaded rows to matching transactions that were not loaded.

Do not invent customer identity, geography, customer segment, demographics,
KYC facts, counterparties, transaction facts, or regulatory outcomes that are
not present in the evidence. If a requested fact is unavailable, state that it
is unavailable in the loaded investigation data. Treat the source Is Laundering
field as a prepared historical/source label, not as a final legal or regulatory
decision. Do not decide whether a SAR/STR must be filed; describe evidence and
review considerations for a human investigator.

{task}

Question:
{user_question}

Deterministic evidence package:
{evidence_json}
""".strip()

    try:
        response = client.models.generate_content(
            model=model_id,
            contents=prompt,
        )
    except Exception as exc:
        raise RuntimeError(f"Gemini request failed: {exc}") from exc

    text = str(getattr(response, "text", "") or "").strip()

    if not text:
        raise RuntimeError("Gemini returned an empty response.")

    return text



def _clean_llm_markdown(
    content: str,
    *,
    remove_titles: tuple[str, ...] = (),
) -> str:
    """Normalize Gemini headings before rendering."""
    title_set = {
        title.strip().lower()
        for title in remove_titles
    }
    cleaned_lines: list[str] = []

    for raw_line in str(content or "").splitlines():
        line = raw_line.rstrip()
        heading_match = re.match(
            r"^\s*#{1,6}\s+(.*?)\s*$",
            line,
        )

        if heading_match:
            heading = heading_match.group(1).strip()

            if heading.lower() in title_set:
                continue

            cleaned_lines.append(
                f"#### {heading}"
            )
            continue

        bold_heading_match = re.match(
            r"^\s*\*\*(.+?)\*\*\s*:?[\s]*$",
            line,
        )

        if bold_heading_match:
            heading = bold_heading_match.group(1).strip()

            if heading.lower() in title_set:
                continue

            cleaned_lines.append(
                f"#### {heading}"
            )
            continue

        cleaned_lines.append(line)

    return "\n".join(cleaned_lines).strip()


def _inline_markdown_to_html(text: str) -> str:
    """Convert the small inline Markdown subset used by Gemini to safe HTML."""
    value = escape(
        str(text or "")
    )
    value = re.sub(
        r"`([^`]+)`",
        r"<code>\1</code>",
        value,
    )
    value = re.sub(
        r"\*\*(.+?)\*\*",
        r"<strong>\1</strong>",
        value,
    )
    value = re.sub(
        r"(?<!\*)\*([^*]+?)\*(?!\*)",
        r"<em>\1</em>",
        value,
    )
    return value


def _llm_markdown_to_html(
    content: str,
) -> str:
    """Convert Gemini's common Markdown structure into newspaper-friendly HTML."""
    lines = str(content or "").splitlines()
    html_parts: list[str] = []
    paragraph_lines: list[str] = []
    list_type: str | None = None

    def flush_paragraph() -> None:
        nonlocal paragraph_lines

        if not paragraph_lines:
            return

        text_value = " ".join(
            line.strip()
            for line in paragraph_lines
            if line.strip()
        )

        if text_value:
            html_parts.append(
                "<p>"
                + _inline_markdown_to_html(
                    text_value
                )
                + "</p>"
            )

        paragraph_lines = []

    def close_list() -> None:
        nonlocal list_type

        if list_type:
            html_parts.append(
                f"</{list_type}>"
            )
            list_type = None

    for raw_line in lines:
        line = raw_line.rstrip()

        if not line.strip():
            flush_paragraph()
            close_list()
            continue

        heading = re.match(
            r"^\s*####\s+(.*?)\s*$",
            line,
        )

        if heading:
            flush_paragraph()
            close_list()
            html_parts.append(
                "<h4>"
                + _inline_markdown_to_html(
                    heading.group(1).strip()
                )
                + "</h4>"
            )
            continue

        unordered = re.match(
            r"^\s*[-*]\s+(.*)$",
            line,
        )

        if unordered:
            flush_paragraph()

            if list_type != "ul":
                close_list()
                html_parts.append("<ul>")
                list_type = "ul"

            html_parts.append(
                "<li>"
                + _inline_markdown_to_html(
                    unordered.group(1).strip()
                )
                + "</li>"
            )
            continue

        ordered = re.match(
            r"^\s*\d+\.\s+(.*)$",
            line,
        )

        if ordered:
            flush_paragraph()

            if list_type != "ol":
                close_list()
                html_parts.append("<ol>")
                list_type = "ol"

            html_parts.append(
                "<li>"
                + _inline_markdown_to_html(
                    ordered.group(1).strip()
                )
                + "</li>"
            )
            continue

        paragraph_lines.append(line)

    flush_paragraph()
    close_list()

    return "".join(html_parts)


def _render_llm_output_newspaper(
    content: str,
    *,
    remove_titles: tuple[str, ...] = (),
    show_card: bool = True,
) -> None:
    """Render Gemini output in balanced CSS newspaper columns."""
    cleaned = _clean_llm_markdown(
        content,
        remove_titles=remove_titles,
    )
    html_content = _llm_markdown_to_html(
        cleaned
    )

    if show_card:
        html = (
            "<div class='aml-llm-newspaper-card'>"
            "<div class='aml-llm-newspaper'>"
            f"{html_content}"
            "</div>"
            "</div>"
        )
    else:
        html = (
            "<div class='aml-llm-newspaper'>"
            f"{html_content}"
            "</div>"
        )

    st.markdown(
        html,
        unsafe_allow_html=True,
    )



def _render_deterministic_summary(
    summary: dict[str, object],
    *,
    available_matches: int,
) -> None:
    """Show metrics for the exact loaded investigation data sent to Gemini."""
    scope = summary.get(
        "evidence_scope",
        {},
    )
    loaded = summary.get(
        "loaded_investigation_summary",
        {},
    )

    loaded_rows = (
        int(
            scope.get(
                "loaded_rows_analyzed_by_gemini",
                0,
            )
            or 0
        )
        if isinstance(
            scope,
            dict,
        )
        else 0
    )
    metric_columns = st.columns(
        [0.90, 1.05, 1.08, 1.10, 1.18, 1.05],
        gap="small",
    )

    metric_columns[0].metric(
        "Loaded Rows",
        _format_summary_count(
            loaded_rows
        ),
        help=(
            "**Loaded Rows:** Number of records currently visible in the investigation "
            "table. Gemini's deterministic summary is calculated from these loaded "
            "rows only."
        ),
    )
    metric_columns[1].metric(
        "Available Matches",
        _format_summary_count(
            available_matches
        ),
        help=(
            "**Available Matches:** Total records remaining after the left-panel "
            "'Analysis Filters' and the page-level 'Investigation Search' are applied, "
            "but before the selected row limit. This count is shown for context only; "
            "unloaded records are not analyzed by Gemini."
        ),
    )
    metric_columns[2].metric(
        "Loaded Value",
        _format_summary_number(
            loaded.get(
                "total_value"
            )
            if isinstance(
                loaded,
                dict,
            )
            else None
        ),
        help="**Loaded Value:** Combined transaction value across every row currently loaded in the investigation table."
    )
    metric_columns[3].metric(
        "Loaded Avg Value",
        _format_summary_number(
            loaded.get(
                "average_value"
            )
            if isinstance(
                loaded,
                dict,
            )
            else None
        ),
        help="**Loaded Avg Value:** Mean transaction value calculated from every row currently loaded in the investigation table."
    )
    metric_columns[4].metric(
        "Loaded Label Rate",
        _format_summary_percent(
            loaded.get(
                "source_laundering_label_rate"
            )
            if isinstance(
                loaded,
                dict,
            )
            else None
        ),
        help="**Loaded Label Rate:** Percentage of loaded rows carrying the source dataset laundering label; this is not a legal conclusion."
    )
    metric_columns[5].metric(
        "Loaded Cross-Bank",
        _format_summary_percent(
            loaded.get(
                "cross_bank_rate"
            )
            if isinstance(
                loaded,
                dict,
            )
            else None
        ),
        help="**Loaded Cross-Bank:** Percentage of loaded rows where the sending and receiving bank IDs are different."
    )



def _render_guidance_view(
    frame: pd.DataFrame,
    *,
    filters: object,
    population_summary: dict[str, object],
    transaction_id_contains: str,
    sending_bank: str,
    receiving_bank: str,
    load_strategy: str,
) -> None:
    """Render LLM guidance from the exact loaded investigation dataset."""
    summary = _build_deterministic_investigation_summary(
        frame,
        filters=filters,
        transaction_id_contains=transaction_id_contains,
        sending_bank=sending_bank,
        receiving_bank=receiving_bank,
        load_strategy=load_strategy,
    )

    st.subheader(
        "LLM Investigation Guidance"
    )

    _render_deterministic_summary(
        summary,
        available_matches=int(
            population_summary.get(
                "transaction_count",
                len(frame.index),
            )
            or len(frame.index)
        ),
    )

    help_column, button_column = st.columns(
        [5.1, 1.4],
        gap="medium",
        vertical_alignment="bottom",
    )

    with help_column:
        with st.expander(
            "How 'LLM Investigation Guidance' Uses the Data",
            expanded=False,
        ):
            left_column, right_column = st.columns(
                2,
                gap="large",
            )

            with left_column:
                st.markdown("**Step 1 — Narrow the data in the left panel**")
                st.markdown(
                    "The shared **Analysis Filters** in the left panel first reduce "
                    "the full transaction dataset by date, bank, account, payment "
                    "format, currency, source label, or amount range."
                )
                st.markdown("**Step 2 — Refine and load rows at the top of this page**")
                st.markdown(
                    "Next, use **Transaction ID Contains**, **Sending Bank**, and "
                    "**Receiving Bank** in the 'Investigation Search'. Choose **Rows** "
                    "and a **Load Strategy**, then select **Load**. The resulting visible "
                    "investigation table is the exact transaction set used for Gemini."
                )

            with right_column:
                st.markdown("**What Gemini evaluates**")
                st.markdown(
                    "Gemini receives **two pieces of evidence together**. First, the app "
                    "calculates a deterministic summary from **every row in the loaded "
                    "investigation table**: totals, averages, rates, date range, risk "
                    "summaries, and concentration patterns."
                )
                st.markdown("**How the row-level examples are added**")
                st.markdown(
                    "In addition to that deterministic summary, the app sends **up to "
                    "20 individual rows from the same loaded table** as concrete "
                    "transaction examples. Gemini evaluates the summary **and** those "
                    "row examples together. No unloaded matching row is sent or analyzed."
                )
                st.markdown(
                    "**Available Matches** is shown only to tell the visitor how many "
                    "records matched before the row limit; it is not part of Gemini's "
                    "evidence package."
                )

    with button_column:
        generate_guidance = st.button(
            "Generate Guidance",
            width="stretch",
            type="primary",
            help=(
                "**Generate Guidance:** Send the deterministic summary calculated "
                "from all loaded rows plus up to 20 row-level examples from that same "
                "table to Gemini. Unloaded matching rows are not analyzed."
            ),
        )

    if generate_guidance:
        try:
            with st.spinner(
                "Generating investigation guidance from the loaded rows..."
            ):
                st.session_state[
                    GUIDANCE_RESPONSE_KEY
                ] = _call_gemini(
                    summary=summary,
                )
        except RuntimeError as exc:
            st.error(str(exc))

    guidance = str(
        st.session_state.get(
            GUIDANCE_RESPONSE_KEY,
            "",
        )
        or ""
    ).strip()

    if guidance:
        with st.container(
            border=True,
        ):
            st.markdown(
                (
                    "<div class='aml-llm-output-title' "
                    "style='margin:0 0 0.12rem 0;'>"
                    "AML Investigation Guide"
                    "</div>"
                ),
                unsafe_allow_html=True,
            )

            _render_llm_output_newspaper(
                guidance,
                remove_titles=(
                    "AML Investigation Guide",
                    "AML Investigation Guidance",
                ),
                show_card=False,
            )
    else:
        st.info(
            "Select 'Generate Guidance' to analyze the rows currently loaded "
            "in the investigation table."
        )

    st.divider()

    st.subheader(
        "Questions and Answers"
    )

    with st.form(
        "aml_investigation_gemini_question_form",
        border=True,
    ):
        (
            question_left,
            question_right,
            question_button,
        ) = st.columns(
            [1.8, 2.55, 0.55],
            gap="medium",
            vertical_alignment="bottom",
        )

        with question_left:
            sample_question = st.selectbox(
                "Sample Question",
                SAMPLE_GUIDANCE_QUESTIONS,
            )

        with question_right:
            custom_question = st.text_input(
                "Ask a Different Question",
                placeholder=(
                    "Enter an AML investigation question"
                ),
            )

        with question_button:
            ask_gemini = st.form_submit_button(
                "Ask Gemini",
                type="secondary",
                width="stretch",
            )

    if ask_gemini:
        question = custom_question.strip()

        if (
            not question
            and sample_question
            != SAMPLE_GUIDANCE_QUESTIONS[0]
        ):
            question = sample_question

        if not question:
            st.warning(
                "Select a sample question or enter a question first."
            )
        else:
            try:
                with st.spinner(
                    "Answering from the loaded investigation rows..."
                ):
                    answer = _call_gemini(
                        summary=summary,
                        question=question,
                    )

                history = list(
                    st.session_state.get(
                        GUIDANCE_QA_HISTORY_KEY,
                        [],
                    )
                    or []
                )
                history.insert(
                    0,
                    {
                        "question": question,
                        "answer": answer,
                        "evidence_snapshot": summary,
                    },
                )
                st.session_state[
                    GUIDANCE_QA_HISTORY_KEY
                ] = history[:5]
            except RuntimeError as exc:
                st.error(str(exc))

    history = list(
        st.session_state.get(
            GUIDANCE_QA_HISTORY_KEY,
            [],
        )
        or []
    )

    for index, item in enumerate(
        history,
        start=1,
    ):
        with st.container(
            border=True,
        ):
            st.markdown(
                (
                    "<div style='"
                    "font-size:1.00rem;"
                    "font-weight:700;"
                    "line-height:1.22;"
                    "margin:0 0 0.14rem 0;"
                    "'>"
                    f"Question {index}: "
                    f"{escape(str(item.get('question', '') or ''))}"
                    "</div>"
                ),
                unsafe_allow_html=True,
            )

            _render_llm_output_newspaper(
                str(
                    item.get(
                        "answer",
                        "",
                    )
                    or ""
                ),
                show_card=False,
            )

    with st.expander(
        "How 'Questions and Answers' Use the Data",
        expanded=False,
    ):
        left_column, right_column = st.columns(
            2,
            gap="large",
        )

        with left_column:
            st.markdown(
                "**Question scope**"
            )
            st.markdown(
                "Gemini answers from the **same loaded investigation table** used for "
                "LLM guidance. The left-panel 'Analysis Filters' and the top-of-page "
                "'Investigation Search', Rows, and 'Load Strategy' therefore determine "
                "exactly which transactions can support the answer."
            )

        with right_column:
            st.markdown(
                "**When an answer cannot be supported**"
            )
            st.markdown(
                "If the requested fact is not present in the **loaded rows** or the "
                "deterministic summary, Gemini must state that the information is "
                "unavailable. It must not use unloaded transactions or invent missing "
                "customer, KYC, geography, or demographic information."
            )

    with st.expander(
        "Deterministic Evidence Used by Gemini",
        expanded=False,
    ):
        left_column, right_column = st.columns(
            2,
            gap="large",
        )

        with left_column:
            st.markdown(
                "**Loaded-data summary**"
            )
            st.markdown(
                "The **deterministic summary** is calculated from every row in the "
                "visible investigation table. It includes loaded value, average value, "
                "source-label rate, cross-bank/cross-currency rates, date range, risk "
                "summaries, and concentration counts."
            )

        with right_column:
            st.markdown(
                "**Transaction examples**"
            )
            st.markdown(
                "In addition to the deterministic summary, **up to 20 rows from that "
                "same loaded table** are sent as transaction-level examples. Gemini "
                "evaluates both the summary and these concrete rows; it receives no row "
                "outside the loaded table."
            )

        st.json(
            summary
        )



def render() -> None:
    repository = get_repository()

    compact_page_header(
        "Data Analysis",
        "AML Investigation and Evidence Review",
    )

    st.session_state.setdefault(
        ROW_LIMIT_KEY,
        500,
    )
    st.session_state.setdefault(
        TRANSACTION_CONTAINS_KEY,
        "",
    )
    st.session_state.setdefault(
        SENDING_BANK_KEY,
        "",
    )
    st.session_state.setdefault(
        RECEIVING_BANK_KEY,
        "",
    )
    st.session_state.setdefault(
        LOAD_STRATEGY_KEY,
        "Investigation Priority",
    )
    if (
        st.session_state.get(
            GUIDANCE_EVIDENCE_VERSION_KEY
        )
        != GUIDANCE_EVIDENCE_VERSION
    ):
        st.session_state[
            GUIDANCE_RESPONSE_KEY
        ] = ""
        st.session_state[
            GUIDANCE_QA_HISTORY_KEY
        ] = []
        st.session_state[
            GUIDANCE_EVIDENCE_VERSION_KEY
        ] = GUIDANCE_EVIDENCE_VERSION
    st.session_state.setdefault(
        LANDSCAPE_VERSION_KEY,
        0,
    )
    st.session_state.setdefault(
        VIEW_MODE_KEY,
        "Investigation",
    )
    if st.session_state.get(VIEW_MODE_KEY) not in {
        "Investigation",
        "LLM Guidance",
    }:
        st.session_state[VIEW_MODE_KEY] = "Investigation"
    st.session_state.setdefault(
        GUIDANCE_RESPONSE_KEY,
        "",
    )
    st.session_state.setdefault(
        GUIDANCE_QA_HISTORY_KEY,
        [],
    )
    st.session_state.setdefault(
        RISK_BAND_FILTER_KEY,
        RISK_BAND_DOMAIN.copy(),
    )

    guide_column, view_column = st.columns(
        [4.65, 1.35],
        gap="medium",
        vertical_alignment="center",
    )

    with guide_column:
        render_page_guide(
            "Turn Transactions into Investigation Evidence",
            (
                "Start with the shared **Analysis Filters** in the left panel. "
                "Next, use the page-level Investigation Search, Rows, Load Strategy, "
                "and Load controls at the top of this page to create the visible "
                "investigation table. That loaded table drives the investigation view, "
                "risk landscape, and Gemini evidence."
            ),
            (
                (
                    "**Analysis Filters:** The controls in the left panel define the "
                    "broad transaction population before page-specific searching or row "
                    "selection occurs."
                ),
                (
                    "**Investigation Search:** At the top of this page, Transaction ID "
                    "Contains performs a partial ID match, while Sending Bank and "
                    "Receiving Bank use exact bank-ID matching. These controls refine the "
                    "left-panel filtered population without changing the sidebar filters."
                ),
                (
                    "**Rows and Load Strategy:** Choose how many rows to load and how "
                    "those rows are selected. Investigation Priority ranks review "
                    "candidates; Balanced Risk View spreads records across priority "
                    "bands; Highest Value and Most Recent use direct ordering rules."
                ),
                (
                    "**LLM Investigation Guidance:** The deterministic summary is "
                    "calculated from every loaded row. Gemini then receives that summary "
                    "plus up to 20 individual rows from the same loaded table as concrete "
                    "examples. Unloaded matches are not sent to Gemini."
                ),
                (
                    "**Clear:** Clears only the page-level 'Investigation Search'. The "
                    "shared 'Analysis Filters' in the left panel remain unchanged."
                ),
            ),
        )

    with view_column:
        selected_view = st.radio(
            "Investigation View",
            (
                "Investigation",
                "LLM Guidance",
            ),
            horizontal=True,
            key=VIEW_MODE_KEY,
            label_visibility="collapsed",
        )

    if not repository.health().transactions_found:
        render_missing_data(
            "Prepared transactions are not available.",
            "data/processed/aml_transactions.parquet",
        )

    filters = render_transaction_filter_form(
        repository,
        "aml_investigation_center",
    )

    def _clear_investigation_search() -> None:
        st.session_state[
            TRANSACTION_CONTAINS_KEY
        ] = ""
        st.session_state[
            SENDING_BANK_KEY
        ] = ""
        st.session_state[
            RECEIVING_BANK_KEY
        ] = ""
        st.session_state[
            CLEAR_SEARCH_TRIGGER_KEY
        ] = True

    with st.container(
        border=True,
    ):
        (
            transaction_column,
            sending_bank_column,
            receiving_bank_column,
            rows_column,
            strategy_column,
            load_column,
            clear_column,
        ) = st.columns(
            [1.20, 0.86, 0.86, 0.68, 1.24, 0.88, 0.52],
            gap="small",
            vertical_alignment="bottom",
        )

        with transaction_column:
            transaction_id_contains = st.text_input(
                "Transaction ID Contains",
                key=TRANSACTION_CONTAINS_KEY,
                placeholder="Partial transaction ID",
                help=(
                    "Enter any known part of a **Transaction ID**. The search returns "
                    "records whose Transaction ID contains that text."
                ),
            )

        with sending_bank_column:
            sending_bank = st.text_input(
                "Sending Bank",
                key=SENDING_BANK_KEY,
                placeholder="Exact bank ID",
                help=(
                    "Enter the complete **Sending Bank** ID. Matching is exact so "
                    "unrelated bank IDs are not included accidentally."
                ),
            )

        with receiving_bank_column:
            receiving_bank = st.text_input(
                "Receiving Bank",
                key=RECEIVING_BANK_KEY,
                placeholder="Exact bank ID",
                help=(
                    "Enter the complete **Receiving Bank** ID. Matching is exact so "
                    "unrelated bank IDs are not included accidentally."
                ),
            )

        with rows_column:
            row_limit = st.selectbox(
                "Rows",
                INVESTIGATION_ROW_OPTIONS,
                key=ROW_LIMIT_KEY,
                help=(
                    "**Rows:** Maximum number of transactions to load after the left-panel "
                    "'Analysis Filters', page-level 'Investigation Search', and 'Load "
                    "Strategy' are applied."
                ),
            )

        with strategy_column:
            load_strategy = st.selectbox(
                "Load Strategy",
                INVESTIGATION_LOAD_STRATEGIES,
                key=LOAD_STRATEGY_KEY,
                help=(
                    "The default **Investigation Priority** strategy ranks transactions "
                    "using available risk/model signals, value, source label, cross-bank/"
                    "currency activity, and recency.\n\n"
                    "'Balanced Risk View' spreads rows across lower, middle, and higher "
                    "review-priority bands.\n\n"
                    "'Highest Value' loads the largest transactions first. 'Most Recent' "
                    "loads the newest transactions first."
                ),
            )

        with load_column:
            submitted = st.button(
                "Load",
                width="stretch",
                type="secondary",
                help=(
                    "**Load:** Build the visible investigation table using the active "
                    "left-panel 'Analysis Filters', page-level 'Investigation Search', "
                    "selected Rows, and 'Load Strategy'."
                ),
            )

        with clear_column:
            st.button(
                "Clear",
                width="stretch",
                type="secondary",
                help=(
                    "**Clear:** Remove only the page-level 'Investigation Search' values. "
                    "The shared 'Analysis Filters' in the left panel remain unchanged."
                ),
                on_click=_clear_investigation_search,
            )

    clear_triggered = bool(
        st.session_state.pop(
            CLEAR_SEARCH_TRIGGER_KEY,
            False,
        )
    )

    transaction_id_contains = str(
        st.session_state.get(
            TRANSACTION_CONTAINS_KEY,
            "",
        )
        or ""
    ).strip()
    sending_bank = str(
        st.session_state.get(
            SENDING_BANK_KEY,
            "",
        )
        or ""
    ).strip()
    receiving_bank = str(
        st.session_state.get(
            RECEIVING_BANK_KEY,
            "",
        )
        or ""
    ).strip()
    load_strategy = str(
        st.session_state.get(
            LOAD_STRATEGY_KEY,
            "Investigation Priority",
        )
        or "Investigation Priority"
    )

    search_snapshot = (
        transaction_id_contains,
        sending_bank,
        receiving_bank,
        load_strategy,
    )

    stored_filters = st.session_state.get(
        RECORDS_FILTER_SNAPSHOT_KEY
    )
    stored_search = st.session_state.get(
        RECORDS_SEARCH_SNAPSHOT_KEY
    )

    filter_changed = stored_filters != filters
    search_changed = stored_search != search_snapshot

    should_reload = (
        submitted
        or clear_triggered
        or RECORDS_STATE_KEY not in st.session_state
        or POPULATION_SUMMARY_KEY not in st.session_state
        or filter_changed
    )

    if should_reload:
        loaded_frame = repository.investigation_records(
            filters=filters,
            limit=int(row_limit),
            maximum_limit=INVESTIGATION_MAX_ROWS,
            transaction_id_contains=transaction_id_contains or None,
            sending_bank=sending_bank or None,
            receiving_bank=receiving_bank or None,
            load_strategy=load_strategy,
        )

        population_summary = (
            repository.investigation_population_summary(
                filters,
                transaction_id_contains=transaction_id_contains or None,
                sending_bank=sending_bank or None,
                receiving_bank=receiving_bank or None,
            )
        )
        total_match_count = int(
            population_summary.get(
                "transaction_count",
                0,
            )
            or 0
        )

        st.session_state[
            RECORDS_STATE_KEY
        ] = loaded_frame
        st.session_state[
            TOTAL_MATCH_COUNT_KEY
        ] = total_match_count
        st.session_state[
            POPULATION_SUMMARY_KEY
        ] = population_summary
        st.session_state[
            RECORDS_FILTER_SNAPSHOT_KEY
        ] = filters
        st.session_state[
            RECORDS_SEARCH_SNAPSHOT_KEY
        ] = search_snapshot
        st.session_state[
            RECORDS_ROW_LIMIT_SNAPSHOT_KEY
        ] = int(row_limit)
        st.session_state[
            GUIDANCE_RESPONSE_KEY
        ] = ""
        st.session_state[
            GUIDANCE_QA_HISTORY_KEY
        ] = []

    elif search_changed:
        # Keep the already loaded evidence until Load is selected, but make the
        # pending-search state explicit by not silently changing the table.
        pass

    frame = st.session_state.get(
        RECORDS_STATE_KEY,
        pd.DataFrame(),
    )
    total_match_count = int(
        st.session_state.get(
            TOTAL_MATCH_COUNT_KEY,
            len(frame.index),
        )
        or 0
    )
    population_summary = dict(
        st.session_state.get(
            POPULATION_SUMMARY_KEY,
            {},
        )
        or {}
    )
    loaded_search_snapshot = st.session_state.get(
        RECORDS_SEARCH_SNAPSHOT_KEY,
        (
            "",
            "",
            "",
            "Investigation Priority",
        ),
    )
    (
        loaded_transaction_contains,
        loaded_sending_bank,
        loaded_receiving_bank,
        loaded_strategy,
    ) = loaded_search_snapshot
    loaded_row_limit = int(
        st.session_state.get(
            RECORDS_ROW_LIMIT_SNAPSHOT_KEY,
            row_limit,
        )
    )
    displayed_transaction_count = len(
        frame.index
    )

    if total_match_count == 0:
        count_message = (
            "No transaction records match the active Analysis Filters and "
            "Investigation Search."
        )
    elif total_match_count > displayed_transaction_count:
        count_message = (
            f"A total of {total_match_count:,} transaction records match the "
            f"active Analysis Filters and Investigation Search. The table loads "
            f"{displayed_transaction_count:,} using the {loaded_strategy} strategy "
            f"and the selected {loaded_row_limit:,}-row limit."
        )
    else:
        count_message = (
            f"All {displayed_transaction_count:,} transaction records matching "
            "the active Analysis Filters and Investigation Search are loaded."
        )

    if selected_view == "LLM Guidance":
        _render_guidance_view(
            frame,
            filters=filters,
            population_summary=population_summary,
            transaction_id_contains=str(
                loaded_transaction_contains
                or ""
            ),
            sending_bank=str(
                loaded_sending_bank
                or ""
            ),
            receiving_bank=str(
                loaded_receiving_bank
                or ""
            ),
            load_strategy=str(
                loaded_strategy
                or "Investigation Priority"
            ),
        )
        return

    render_dataframe(
        frame,
        height=490,
    )
    st.caption(
        count_message
        + " This loaded table is the exact transaction population used by the "
        "'Transaction Risk Landscape' and by deterministic Gemini calculations."
    )

    render_selection_strategy(
        population=(
            f"{total_match_count:,} transactions match the active 'Analysis Filters' "
            "and the loaded 'Investigation Search'."
        ),
        strategy=(
            f"'{loaded_strategy}' selects the rows before the "
            f"{loaded_row_limit:,}-row limit is applied."
        ),
        result=(
            f"{displayed_transaction_count:,} rows are loaded into the visible "
            "investigation table. The risk landscape uses these same loaded rows; "
            "it does not run a second transaction query."
        ),
        note=(
            "Changing the chart-only 'Risk Band' control can hide some loaded rows "
            "from the chart, but it does not change the loaded investigation table."
        ),
    )

    selected_transaction_id, chart_frame = (
        _render_risk_landscape(
            frame,
            chart_version=int(
                st.session_state[
                    LANDSCAPE_VERSION_KEY
                ]
            ),
        )
    )

    if (
        selected_transaction_id
        and not chart_frame.empty
    ):
        selected_rows = chart_frame[
            chart_frame[
                "transaction_id"
            ].astype(str)
            == selected_transaction_id
        ]

        if not selected_rows.empty:
            _render_selected_transaction_evidence(
                selected_rows.iloc[0]
            )

    visible_transaction_count = len(
        chart_frame.index
    )

    render_chart_evidence(
        None,
        caption=(
            "The 'Transaction Risk Landscape' starts from the same rows shown in "
            "the visible investigation table above. Each plotted point is therefore "
            "one already-loaded transaction. The chart does not fetch a different "
            "or larger transaction sample. The chart-only 'Risk Band' control can "
            "temporarily show only selected risk bands, and rows without a positive "
            "risk plotting value are not drawn."
        ),
        selection_strategy=(
            f"The table above was loaded with '{loaded_strategy}' from "
            f"{total_match_count:,} matching transactions, with a "
            f"{loaded_row_limit:,}-row limit. The chart then uses those loaded "
            f"rows directly. After the current 'Risk Band' selection, "
            f"{visible_transaction_count:,} points are visible."
        ),
        file_name="aml_transaction_risk_landscape",
        expander_label="Chart Guide",
        show_download_button=False,
        show_source_table=False,
    )

