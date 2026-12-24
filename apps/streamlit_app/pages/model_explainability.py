from __future__ import annotations

import textwrap

import pandas as pd
import streamlit as st

from apps.streamlit_app.components.filters import render_transaction_filter_form
from apps.streamlit_app.pages.page_presentation import (
    compact_page_header,
    render_page_guide,
)
from apps.streamlit_app.services.data_service import get_repository
from apps.streamlit_app.services.prediction_service import get_prediction_service


PLOTLY_CONFIG = {
    "displaylogo": False,
    "responsive": True,
}

EXPLANATION_STATE_KEY = "explanation_result"


def _table_height_for_rows(
    row_count: int,
    *,
    row_height: int = 32,
    header_height: int = 34,
    bottom_padding: int = 4,
) -> int:
    """Fit the table to complete populated rows with the final border visible."""
    visible_rows = max(int(row_count), 1)
    return max(
        row_height + header_height + bottom_padding,
        header_height
        + (visible_rows * row_height)
        + bottom_padding,
    )


def _humanize_feature(value: object) -> str:
    """Convert prepared feature names into readable labels."""
    text = str(value or "").strip()

    if not text:
        return "—"

    return text.replace("_", " ").title()


def _format_number(value: object) -> str:
    """Format numeric display values with no more than four decimal places."""
    if value is None or pd.isna(value):
        return "—"

    if isinstance(value, bool):
        return str(value)

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)

    if numeric.is_integer():
        return f"{int(numeric):,}"

    return f"{numeric:,.4f}".rstrip("0").rstrip(".")


def _format_signed_number(value: object) -> str:
    """Format signed model contributions with at most four decimals."""
    if value is None or pd.isna(value):
        return "—"

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)

    if numeric == 0:
        return "0"

    return f"{numeric:+.4f}".rstrip("0").rstrip(".")


def _wrap_axis_label(value: object, width: int = 14) -> str:
    """Wrap long category labels while keeping them horizontal."""
    label = _humanize_feature(value)
    return "<br>".join(textwrap.wrap(label, width=width)) or label


def _split_information_items(
    items: list[tuple[object, object]],
) -> tuple[list[tuple[object, object]], list[tuple[object, object]]]:
    """Split information into two tables with near-equal row counts."""
    midpoint = (len(items) + 1) // 2
    return items[:midpoint], items[midpoint:]


def _build_information_table(
    items: list[tuple[object, object]],
    field_header: str,
) -> pd.DataFrame:
    """Build one compact information table."""
    return pd.DataFrame(
        {
            field_header: [
                _humanize_feature(field)
                for field, _ in items
            ],
            "Value": [
                _format_number(value)
                for _, value in items
            ],
        }
    )


def _render_two_information_tables(
    items: list[tuple[object, object]],
    *,
    left_header: str,
    right_header: str,
) -> None:
    """Render a full-width expander body as two balanced tables."""
    left_items, right_items = _split_information_items(items)

    left_table = _build_information_table(
        left_items,
        left_header,
    )
    right_table = _build_information_table(
        right_items,
        right_header,
    )

    left_column, right_column = st.columns(
        2,
        gap="medium",
    )

    left_table_height = _table_height_for_rows(
        len(left_table.index),
        row_height=32,
    )
    right_table_height = _table_height_for_rows(
        len(right_table.index),
        row_height=32,
    )

    with left_column:
        st.dataframe(
            left_table,
            hide_index=True,
            width="stretch",
            height=left_table_height,
            row_height=32,
        )

    with right_column:
        st.dataframe(
            right_table,
            hide_index=True,
            width="stretch",
            height=right_table_height,
            row_height=32,
        )


def _normalize_importance(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize compatible global feature-importance artifacts."""
    if frame.empty:
        return frame

    columns = {
        column.lower(): column
        for column in frame.columns
    }
    feature = (
        columns.get("feature")
        or columns.get("feature_name")
    )
    importance = (
        columns.get("importance")
        or columns.get("importance_value")
        or columns.get("mean_abs_shap")
    )

    if not feature or not importance:
        return pd.DataFrame()

    selected_columns = [feature, importance]
    model_column = (
        columns.get("model_name")
        or columns.get("model")
    )

    if model_column:
        selected_columns.append(model_column)

    normalized = frame[selected_columns].copy()
    normalized.columns = [
        "feature",
        "importance",
        *(
            ["model_name"]
            if model_column
            else []
        ),
    ]
    normalized["importance"] = pd.to_numeric(
        normalized["importance"],
        errors="coerce",
    )

    return (
        normalized.dropna()
        .sort_values(
            "importance",
            ascending=True,
        )
        .reset_index(drop=True)
    )


def _render_model_information(
    selected_model: str,
    full_model_frame: pd.DataFrame,
    displayed_frame: pd.DataFrame,
) -> None:
    """Render model explanation context as two balanced tables."""
    if displayed_frame.empty:
        return

    highest_row = displayed_frame.loc[
        displayed_frame["importance"].idxmax()
    ]
    lowest_row = displayed_frame.loc[
        displayed_frame["importance"].idxmin()
    ]
    median_importance = float(
        displayed_frame["importance"].median()
    )

    items = [
        ("Selected Model", selected_model),
        ("Available Drivers", len(full_model_frame.index)),
        ("Displayed Drivers", len(displayed_frame.index)),
        ("Explanation Scope", "Global Feature Importance"),
        ("Highest-Importance Driver", highest_row["feature"]),
        ("Highest Importance", highest_row["importance"]),
        ("Lowest Displayed Driver", lowest_row["feature"]),
        ("Median Importance", median_importance),
    ]

    _render_two_information_tables(
        items,
        left_header="Model Identification Field",
        right_header="Model Explanation Field",
    )


def _render_importance_chart(
    frame: pd.DataFrame,
    title: str,
) -> None:
    """Render vertical global importance with horizontal category labels."""
    import plotly.express as px

    chart_frame = frame.sort_values(
        "importance",
        ascending=True,
    ).copy()
    chart_frame["feature_display"] = (
        chart_frame["feature"].map(
            _wrap_axis_label
        )
    )

    figure = px.bar(
        chart_frame,
        x="feature_display",
        y="importance",
        title=title,
        labels={
            "feature_display": "Feature",
            "importance": "Importance",
        },
    )
    figure.update_traces(
        marker_color="#6F9FB3",
        width=0.55,
    )
    figure.update_layout(
        height=440,
        margin={
            "l": 20,
            "r": 20,
            "t": 50,
            "b": 115,
        },
        title={
            "x": 0.01,
            "xanchor": "left",
        },
        xaxis={
            "title": "Feature",
            "tickangle": 0,
            "automargin": True,
            "categoryorder": "array",
            "categoryarray": (
                chart_frame[
                    "feature_display"
                ].tolist()
            ),
        },
        yaxis={
            "title": "Importance",
            "automargin": True,
        },
    )

    st.plotly_chart(
        figure,
        width="stretch",
        config=PLOTLY_CONFIG,
    )


def _render_global_driver_evidence(
    frame: pd.DataFrame,
    selected_model: str,
) -> None:
    """Render chart guidance on the left and source records on the right."""
    evidence = frame[
        [
            column
            for column in (
                "feature",
                "importance",
                "model_name",
            )
            if column in frame
        ]
    ].copy()

    if "feature" in evidence:
        evidence["feature"] = (
            evidence["feature"]
            .map(_humanize_feature)
        )

    if "importance" in evidence:
        evidence["importance"] = (
            pd.to_numeric(
                evidence["importance"],
                errors="coerce",
            )
            .round(4)
        )

    with st.expander(
        f"Top Global Drivers — {selected_model}",
        expanded=False,
    ):
        guide_column, table_column = st.columns(
            2,
            gap="large",
        )

        with guide_column:
            st.markdown("**What This Evidence Shows**")
            st.markdown(
                "The chart compares the strongest **global feature-importance drivers** for the selected fitted model. Larger importance values "
                "mean the feature has greater overall influence on that model "
                "across the prepared evaluation data."
            )

            st.markdown("**Selection Strategy**")
            st.markdown(
                "All prepared importance rows for the selected model are sorted "
                "by 'importance'. The **20 strongest drivers** are retained for the "
                "chart and the source table. This is a deterministic Top-20 "
                "ranking, not a random sample."
            )

            st.markdown("**How to Use the Source Table**")
            st.markdown(
                "- Start with the largest importance values to identify the "
                "strongest global model drivers.\n"
                "- Compare closely ranked features to see whether influence is "
                "concentrated or spread across several inputs.\n"
                "- Treat this as global model-behaviour evidence, not as an "
                "explanation of one specific transaction or account."
            )

        with table_column:
            evidence_table_height = _table_height_for_rows(
                len(evidence.index),
                row_height=32,
            )
            st.dataframe(
                evidence,
                hide_index=True,
                width="stretch",
                height=evidence_table_height,
                row_height=32,
            )

def _prepare_driver_table(
    drivers: list[dict[str, object]],
) -> pd.DataFrame:
    """Prepare a compact three-column local-explanation table."""
    rows: list[dict[str, str]] = []

    for driver in drivers:
        if not isinstance(driver, dict):
            continue

        contribution = driver.get("contribution")

        if contribution is None:
            contribution = driver.get(
                "robust_deviation"
            )

        if contribution is None:
            contribution = driver.get("value")

        rows.append(
            {
                "Feature": _humanize_feature(
                    driver.get("feature")
                ),
                "Direction": str(
                    driver.get("direction")
                    or "Descriptive Indicator"
                ),
                "Contribution": (
                    _format_signed_number(
                        contribution
                    )
                ),
            }
        )

    return pd.DataFrame(rows)


def _style_direction_rows(
    frame: pd.DataFrame,
):
    """Apply very light pink shading only to rows that raise risk."""
    def style_row(row: pd.Series) -> list[str]:
        direction = str(
            row.get("Direction", "")
        ).strip().lower()

        if (
            "raise" in direction
            or "increase" in direction
            or "above" in direction
        ):
            style = (
                "background-color: #FCECEE; "
                "color: #1F2937;"
            )
        else:
            style = ""

        return [
            style
            for _ in row.index
        ]

    return frame.style.apply(
        style_row,
        axis=1,
    )

def _render_explanation_guidance(
    entity: str,
) -> None:
    """Explain how the local explanation can be used."""
    st.markdown(
        "<div style='height:14px;'></div>",
        unsafe_allow_html=True,
    )

    if entity == "transaction":
        st.markdown(
            "**How to Use the Transaction Explanation**"
        )
        st.markdown(
            """
- Review the largest positive contributions first to identify features that raise modeled AML risk.
- Review negative contributions to identify features that offset or lower modeled risk.
- Compare the strongest drivers with transaction value, routing, currency, payment format, timing, and surrounding account activity.
- Treat model attribution as investigation evidence rather than proof of suspicious activity.
            """
        )
    else:
        st.markdown(
            "**How to Use the Account Explanation**"
        )
        st.markdown(
            """
- Review the largest positive contributions first to identify account behaviours that raise modeled review priority.
- Review negative contributions to identify account characteristics that reduce modeled risk.
- Compare the strongest drivers with transaction volume, counterparties, cross-bank activity, cross-currency activity, and account history.
- Treat model attribution as prioritization evidence rather than proof of suspicious activity.
            """
        )


def _render_local_explanation_result(
    result: dict[str, object] | None,
    entity: str,
) -> None:
    """Render the local explanation result in the right-hand container."""
    heading = (
        "Transaction Risk Drivers"
        if entity == "transaction"
        else "Account Risk Drivers"
    )
    st.subheader(heading)

    if not result:
        st.info(
            "Select a record and generate an explanation to continue."
        )
        return

    if not result.get("available"):
        st.warning(
            result.get(
                "message",
                "Explanation is unavailable.",
            )
        )
        return

    drivers = result.get("drivers") or []

    if not isinstance(drivers, list):
        drivers = []

    driver_table = _prepare_driver_table(
        drivers
    )

    if driver_table.empty:
        st.info(
            "Explanation drivers are not available for this record."
        )
        return

    driver_table_height = _table_height_for_rows(
        len(driver_table.index),
        row_height=32,
    )

    st.dataframe(
        _style_direction_rows(
            driver_table
        ),
        hide_index=True,
        width="stretch",
        height=driver_table_height,
        row_height=32,
    )

def _render_record_information(
    record: dict[str, object],
    entity: str,
) -> None:
    """Render transaction or account information in two compact tables."""
    items = list(record.items())

    if entity == "transaction":
        left_header = (
            "Transaction Identification Field"
        )
        right_header = (
            "Transaction Details Field"
        )
    else:
        left_header = (
            "Account Identification Field"
        )
        right_header = (
            "Account Details Field"
        )

    _render_two_information_tables(
        items,
        left_header=left_header,
        right_header=right_header,
    )


def render() -> None:
    repository = get_repository()
    predictor = get_prediction_service()

    filters = render_transaction_filter_form(
        repository,
        "model_explainability",
    )

    importance = _normalize_importance(
        repository.feature_importance()
    )
    transaction_records = repository.investigation_records(
        filters=filters,
        limit=250,
    )
    account_records = repository.account_summary(
        filters=filters,
    )

    if (
        not transaction_records.empty
        and (
            "transaction_id"
            not in transaction_records
            or transaction_records[
                "transaction_id"
            ].isna().all()
        )
    ):
        transaction_records = (
            transaction_records
            .reset_index()
            .rename(
                columns={
                    "index": "transaction_id"
                }
            )
        )

    transaction_selection_count = (
        int(
            transaction_records[
                "transaction_id"
            ]
            .dropna()
            .astype(str)
            .nunique()
        )
        if (
            not transaction_records.empty
            and "transaction_id"
            in transaction_records
        )
        else 0
    )

    account_selection_count = (
        int(
            account_records[
                "account_id"
            ]
            .dropna()
            .astype(str)
            .nunique()
        )
        if (
            not account_records.empty
            and "account_id"
            in account_records
        )
        else 0
    )

    compact_page_header(
        "Predictive Modeling",
        "Model Explainability",
    )

    render_page_guide(
        "Open the Model and See What Drives Decisions",
        (
            "Review fitted-model influence at the global level and generate "
            "transaction- or account-level explanations from the active "
            "prediction runtime."
        ),
        (
            (
                "**Selector and Views:** The active model, transaction, or "
                "account selector appears on the left while Global "
                "Explainability, Transaction Explanation, and Account "
                "Explanation remain available from the radio selector on the "
                "same row."
            ),
            (
                f"**Selector Coverage:** 'Transaction Explanation' currently "
                f"offers **{transaction_selection_count:,} transaction "
                f"selection{'s' if transaction_selection_count != 1 else ''}** "
                "from the active 'Analysis Filters'. Up to 250 candidates are "
                "chosen with the default 'Investigation Priority' strategy before "
                "local explanation is requested. "
                f"'Account Explanation' currently offers "
                f"**{account_selection_count:,} account "
                f"selection{'s' if account_selection_count != 1 else ''}**. "
                "When filters are active, the account candidates are rebuilt from "
                "the filtered transaction population and ranked by labelled "
                "activity, maximum transaction value, and transaction count. "
                "These selection rules choose the interactive candidate set; they "
                "do not replace the fitted explanation models."
            ),
            (
                "**Global Explainability:** Review up to the strongest 20 "
                "prepared global feature-importance drivers for the selected "
                "model. Model Information summarizes the active model in two "
                "compact tables, while the chart and its exact source records "
                "are documented beneath the visualization."
            ),
            (
                "**Transaction Explanation:** Select one prepared transaction, "
                "review its information, and generate model-specific local "
                "attribution. Positive contributions raise modeled AML risk; "
                "negative contributions lower it."
            ),
            (
                "**Account Explanation:** Select one prepared account, review "
                "its information, and generate account-level local attribution. "
                "Positive and negative contributions show how fitted account "
                "features influence review priority."
            ),
            (
                "**Explanation Tables:** Local explanation tables contain "
                "Feature, Direction, and Contribution only. Rows that raise "
                "risk use a very light pink background, while other rows "
                "remain unshaded."
            ),
            (
                "**Prepared-Data Fallback:** When model-specific attribution "
                "is unavailable, descriptive prepared-data indicators may be "
                "shown and are identified as descriptive rather than fitted "
                "model attribution."
            ),
        ),
    )

    row_label_column, row_selector_column, row_view_column = (
        st.columns(
            [1.35, 2.01, 5.64],
            gap="medium",
            vertical_alignment="center",
        )
    )

    with row_view_column:
        with st.container(
            horizontal=True,
            horizontal_alignment="right",
            vertical_alignment="center",
            gap="small",
        ):
            view = st.radio(
                "Explainability view",
                (
                    "Global Explainability",
                    "Transaction Explanation",
                    "Account Explanation",
                ),
                horizontal=True,
                label_visibility="collapsed",
                width="content",
                key="model_explainability_view",
            )

    selected_model = None
    selected_record_id = None
    selected_record = None
    submitted = False

    if view == "Global Explainability":
        if importance.empty:
            st.info(
                "No compatible feature-importance file was found. Add a "
                "prepared importance output listed in configs/app_settings.json."
            )
            return

        if "model_name" in importance:
            model_names = sorted(
                importance[
                    "model_name"
                ]
                .dropna()
                .astype(str)
                .unique()
                .tolist()
            )
        else:
            model_names = [
                "All Models"
            ]

        with row_label_column:
            st.markdown(
                "Select a Model"
            )

        with row_selector_column:
            selected_model = st.selectbox(
                "Select a model",
                model_names,
                label_visibility="collapsed",
                key="global_model_selector",
            )

        if "model_name" in importance:
            full_model_frame = importance[
                importance[
                    "model_name"
                ].astype(str)
                == str(selected_model)
            ].copy()
        else:
            full_model_frame = (
                importance.copy()
            )

        displayed_importance = (
            full_model_frame
            .sort_values(
                "importance",
                ascending=True,
            )
            .tail(20)
            .reset_index(drop=True)
        )

        with st.expander(
            "Model Information",
            expanded=False,
        ):
            _render_model_information(
                str(selected_model),
                full_model_frame,
                displayed_importance,
            )

        _render_importance_chart(
            displayed_importance,
            title=(
                "Top Global Drivers — "
                f"{selected_model}"
            ),
        )
        _render_global_driver_evidence(
            displayed_importance,
            str(selected_model),
        )
        return

    if view == "Transaction Explanation":
        if transaction_records.empty:
            st.info(
                "Prepared transaction records are not available."
            )
            return

        transaction_ids = (
            transaction_records[
                "transaction_id"
            ]
            .astype(str)
            .tolist()
        )

        if (
            st.session_state.get(
                "explain_transaction_selector"
            )
            not in transaction_ids
        ):
            st.session_state.pop(
                "explain_transaction_selector",
                None,
            )

        with row_label_column:
            st.markdown(
                "Select a Transaction"
            )

        with row_selector_column:
            selected_record_id = st.selectbox(
                "Select a transaction",
                transaction_ids,
                label_visibility="collapsed",
                key="explain_transaction_selector",
            )

        selected_record = (
            transaction_records[
                transaction_records[
                    "transaction_id"
                ].astype(str)
                == str(selected_record_id)
            ]
            .iloc[0]
            .to_dict()
        )

        with st.expander(
            "Transaction Information",
            expanded=False,
        ):
            _render_record_information(
                selected_record,
                "transaction",
            )

        entity = "transaction"

    else:
        if (
            account_records.empty
            or "account_id"
            not in account_records
        ):
            st.info(
                "Prepared account features are not available."
            )
            return

        account_ids = (
            account_records[
                "account_id"
            ]
            .dropna()
            .astype(str)
            .tolist()
        )

        if (
            st.session_state.get(
                "explain_account_selector"
            )
            not in account_ids
        ):
            st.session_state.pop(
                "explain_account_selector",
                None,
            )

        with row_label_column:
            st.markdown(
                "Select an Account"
            )

        with row_selector_column:
            selected_record_id = st.selectbox(
                "Select an account",
                account_ids,
                label_visibility="collapsed",
                key="explain_account_selector",
            )

        selected_record = (
            account_records[
                account_records[
                    "account_id"
                ].astype(str)
                == str(selected_record_id)
            ]
            .iloc[0]
            .to_dict()
        )

        with st.expander(
            "Account Information",
            expanded=False,
        ):
            _render_record_information(
                selected_record,
                "account",
            )

        entity = "account"

    guidance_column, result_column = st.columns(
        [1.15, 1.85],
        gap="large",
    )

    with guidance_column:
        submitted = st.button(
            "Generate Explanation",
            width="content",
            type="secondary",
            key=(
                "generate_transaction_explanation"
                if entity == "transaction"
                else "generate_account_explanation"
            ),
        )

        _render_explanation_guidance(
            entity
        )

    if submitted:
        with st.spinner(
            "Generating the explanation..."
        ):
            st.session_state[
                EXPLANATION_STATE_KEY
            ] = {
                "entity": entity,
                "selected_id": str(
                    selected_record_id
                ),
                "filters": filters,
                "result": predictor.explain_record(
                    selected_record,
                    entity,
                ),
            }

    stored = st.session_state.get(
        EXPLANATION_STATE_KEY,
        {},
    )
    result = (
        stored.get("result")
        if (
            stored.get("entity")
            == entity
            and stored.get("selected_id")
            == str(selected_record_id)
            and stored.get("filters") == filters
        )
        else None
    )

    with result_column:
        _render_local_explanation_result(
            result,
            entity,
        )

    if result and result.get("available"):
        source_message = str(
            result.get("message") or ""
        ).strip()

        if source_message:
            with guidance_column:
                st.caption(source_message)

        if result.get("source") == "Prepared Data":
            with guidance_column:
                st.warning(
                    "The displayed indicators are descriptive prepared fields, "
                    "not model-specific attribution values."
                )


if __name__ == "__main__":
    render()
