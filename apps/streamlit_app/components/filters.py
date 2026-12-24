from __future__ import annotations

from datetime import date

import streamlit as st

from apps.streamlit_app.services.data_service import (
    DataRepository,
    TransactionFilters,
)
from apps.streamlit_app.services.download_service import (
    render_filtered_dataset_download,
)


GLOBAL_FILTER_STATE_KEY = "aml_global_applied_filters"
GLOBAL_FILTER_VERSION_KEY = "aml_global_filter_version"
WIDGET_PREFIX = "aml_global_filter"


def _default_date_range(
    minimum: date | None,
    maximum: date | None,
) -> tuple[date, date] | None:
    if minimum and maximum:
        return minimum, maximum

    return None


def _date_from_iso(value: str | None) -> date | None:
    if not value:
        return None

    try:
        return date.fromisoformat(value)
    except ValueError:
        return None


def _comma_separated_values(value: str) -> tuple[str, ...]:
    return tuple(
        item.strip()
        for item in str(value or "").split(",")
        if item.strip()
    )


def _label_options(values: tuple[int, ...]) -> list[str]:
    labels = []

    if 0 in values:
        labels.append("0 — Not Labelled")

    if 1 in values:
        labels.append("1 — Labelled")

    return labels


def _labels_from_options(values: list[str]) -> tuple[int, ...]:
    output = []

    for value in values:
        if str(value).startswith("0"):
            output.append(0)
        elif str(value).startswith("1"):
            output.append(1)

    return tuple(output)


def _migrate_filter_state(
    stored: object,
    *,
    minimum_date: date | None,
    maximum_date: date | None,
) -> TransactionFilters:
    """Coerce an older saved filter object into the current filter schema."""
    default_start = minimum_date.isoformat() if minimum_date else None
    default_end = maximum_date.isoformat() if maximum_date else None

    if stored is None:
        return TransactionFilters(
            start_date=default_start,
            end_date=default_end,
        )

    def value(name: str, default: object) -> object:
        return getattr(stored, name, default)

    return TransactionFilters(
        start_date=value("start_date", default_start),
        end_date=value("end_date", default_end),
        from_banks=tuple(value("from_banks", ()) or ()),
        to_banks=tuple(value("to_banks", ()) or ()),
        payment_formats=tuple(value("payment_formats", ()) or ()),
        currencies=tuple(value("currencies", ()) or ()),
        from_accounts=tuple(value("from_accounts", ()) or ()),
        to_accounts=tuple(value("to_accounts", ()) or ()),
        laundering_labels=tuple(value("laundering_labels", ()) or ()),
        min_amount_paid=value("min_amount_paid", None),
        max_amount_paid=value("max_amount_paid", None),
        min_amount_received=value("min_amount_received", None),
        max_amount_received=value("max_amount_received", None),
    )


def _widget_key(name: str) -> str:
    return f"{WIDGET_PREFIX}_{name}"


def _initialize_widget_state(
    applied: TransactionFilters,
    *,
    minimum_date: date | None,
    maximum_date: date | None,
) -> None:
    applied_start = _date_from_iso(applied.start_date)
    applied_end = _date_from_iso(applied.end_date)

    selected_range = (
        (applied_start, applied_end)
        if applied_start and applied_end
        else _default_date_range(minimum_date, maximum_date)
    )

    defaults = {
        _widget_key("transaction_period"): selected_range,
        _widget_key("source_banks"): list(applied.from_banks),
        _widget_key("destination_banks"): list(applied.to_banks),
        _widget_key("payment_formats"): list(applied.payment_formats),
        _widget_key("currencies"): list(applied.currencies),
        _widget_key("laundering_labels"): _label_options(
            applied.laundering_labels
        ),
        _widget_key("source_accounts"): ", ".join(applied.from_accounts),
        _widget_key("destination_accounts"): ", ".join(applied.to_accounts),
        _widget_key("min_amount_paid"): applied.min_amount_paid,
        _widget_key("max_amount_paid"): applied.max_amount_paid,
        _widget_key("min_amount_received"): applied.min_amount_received,
        _widget_key("max_amount_received"): applied.max_amount_received,
    }

    for state_key, value in defaults.items():
        if state_key not in st.session_state:
            st.session_state[state_key] = value


def _filters_from_widget_state() -> TransactionFilters:
    selected_dates = st.session_state.get(
        _widget_key("transaction_period")
    )
    start_date = None
    end_date = None

    if isinstance(selected_dates, tuple) and len(selected_dates) == 2:
        start_date = selected_dates[0].isoformat()
        end_date = selected_dates[1].isoformat()
    elif isinstance(selected_dates, date):
        start_date = selected_dates.isoformat()
        end_date = selected_dates.isoformat()

    def optional_float(name: str) -> float | None:
        value = st.session_state.get(_widget_key(name))

        if value is None:
            return None

        return float(value)

    return TransactionFilters(
        start_date=start_date,
        end_date=end_date,
        from_banks=tuple(
            st.session_state.get(
                _widget_key("source_banks"),
                [],
            )
            or []
        ),
        to_banks=tuple(
            st.session_state.get(
                _widget_key("destination_banks"),
                [],
            )
            or []
        ),
        payment_formats=tuple(
            st.session_state.get(
                _widget_key("payment_formats"),
                [],
            )
            or []
        ),
        currencies=tuple(
            st.session_state.get(
                _widget_key("currencies"),
                [],
            )
            or []
        ),
        from_accounts=_comma_separated_values(
            st.session_state.get(
                _widget_key("source_accounts"),
                "",
            )
        ),
        to_accounts=_comma_separated_values(
            st.session_state.get(
                _widget_key("destination_accounts"),
                "",
            )
        ),
        laundering_labels=_labels_from_options(
            list(
                st.session_state.get(
                    _widget_key("laundering_labels"),
                    [],
                )
                or []
            )
        ),
        min_amount_paid=optional_float("min_amount_paid"),
        max_amount_paid=optional_float("max_amount_paid"),
        min_amount_received=optional_float("min_amount_received"),
        max_amount_received=optional_float("max_amount_received"),
    )


def _apply_filters() -> None:
    st.session_state[GLOBAL_FILTER_STATE_KEY] = (
        _filters_from_widget_state()
    )
    st.session_state[GLOBAL_FILTER_VERSION_KEY] = (
        int(
            st.session_state.get(
                GLOBAL_FILTER_VERSION_KEY,
                0,
            )
        )
        + 1
    )


def _reset_filters(
    minimum_date: date | None,
    maximum_date: date | None,
) -> None:
    default_range = _default_date_range(
        minimum_date,
        maximum_date,
    )

    st.session_state[_widget_key("transaction_period")] = default_range
    st.session_state[_widget_key("source_banks")] = []
    st.session_state[_widget_key("destination_banks")] = []
    st.session_state[_widget_key("payment_formats")] = []
    st.session_state[_widget_key("currencies")] = []
    st.session_state[_widget_key("laundering_labels")] = []
    st.session_state[_widget_key("source_accounts")] = ""
    st.session_state[_widget_key("destination_accounts")] = ""
    st.session_state[_widget_key("min_amount_paid")] = None
    st.session_state[_widget_key("max_amount_paid")] = None
    st.session_state[_widget_key("min_amount_received")] = None
    st.session_state[_widget_key("max_amount_received")] = None

    st.session_state[GLOBAL_FILTER_STATE_KEY] = TransactionFilters(
        start_date=minimum_date.isoformat() if minimum_date else None,
        end_date=maximum_date.isoformat() if maximum_date else None,
    )
    st.session_state[GLOBAL_FILTER_VERSION_KEY] = (
        int(
            st.session_state.get(
                GLOBAL_FILTER_VERSION_KEY,
                0,
            )
        )
        + 1
    )


def render_transaction_filter_form(
    repository: DataRepository,
    key: str,
) -> TransactionFilters:
    """Render one shared filter state across all filter-connected app pages."""
    del key

    options = repository.filter_options()
    minimum_date, maximum_date = repository.date_bounds()

    stored_state = st.session_state.get(
        GLOBAL_FILTER_STATE_KEY
    )
    migrated_state = _migrate_filter_state(
        stored_state,
        minimum_date=minimum_date,
        maximum_date=maximum_date,
    )

    if (
        stored_state is None
        or not hasattr(stored_state, "laundering_labels")
        or not hasattr(stored_state, "from_accounts")
        or not hasattr(stored_state, "to_accounts")
        or not hasattr(stored_state, "min_amount_paid")
        or not hasattr(stored_state, "max_amount_paid")
        or not hasattr(stored_state, "min_amount_received")
        or not hasattr(stored_state, "max_amount_received")
    ):
        st.session_state[
            GLOBAL_FILTER_STATE_KEY
        ] = migrated_state

    applied = st.session_state[
        GLOBAL_FILTER_STATE_KEY
    ]

    _initialize_widget_state(
        applied,
        minimum_date=minimum_date,
        maximum_date=maximum_date,
    )

    with st.sidebar:
        apply_column, reset_column = st.columns(
            2,
            gap="small",
        )

        with apply_column:
            st.button(
                "Apply Filters",
                key="aml_global_apply_filters",
                type="primary",
                width="stretch",
                on_click=_apply_filters,
            )

        with reset_column:
            st.button(
                "Reset",
                key="aml_global_reset_filters",
                type="secondary",
                width="stretch",
                on_click=_reset_filters,
                args=(
                    minimum_date,
                    maximum_date,
                ),
                help=(
                    "**Reset:** Restore the complete transaction period and clear "
                    "all 'Analysis Filters'."
                ),
            )

        with st.expander(
            "Analysis Filters",
            expanded=False,
        ):
            st.markdown(
                "**Filter Connectivity**",
                help=(
                    "**Connected pages:** The shared **Analysis Filters** control the "
                    "transaction population used by 'Overview', 'Executive Risk Analytics', "
                    "'Transaction Pattern Analysis', 'Account and Network Analysis', "
                    "'AML Investigation Center', the risk landscape, Gemini evidence and "
                    "Q&A, 'Transaction Risk and Anomaly', 'Account Risk Scoring', and local "
                    "Transaction/Account Explainability.\n\n"
                    "**Not filtered:** Global model feature importance, prepared "
                    "'Model Performance and Governance' evidence, prepared Data-Quality "
                    "evidence, 'Prepared Data Status', and 'Community Cloud Architecture'. "
                    "These describe the model or project as a whole rather than the current "
                    "transaction selection.\n\n"
                    "**Bounded tables:** If only part of the filtered result is displayed, "
                    "the page explains the row limit and the exact rule used to choose the "
                    "visible records."
                ),
                width="content",
            )

            st.date_input(
                "Transaction Period",
                min_value=minimum_date,
                max_value=maximum_date,
                key=_widget_key(
                    "transaction_period"
                ),
            )

            st.multiselect(
                "Source Banks",
                options["from_bank"],
                key=_widget_key(
                    "source_banks"
                ),
            )

            st.multiselect(
                "Destination Banks",
                options["to_bank"],
                key=_widget_key(
                    "destination_banks"
                ),
            )

            st.multiselect(
                "Payment Formats",
                options["payment_format"],
                key=_widget_key(
                    "payment_formats"
                ),
            )

            st.multiselect(
                "Payment or Receiving Currencies",
                options["currencies"],
                key=_widget_key(
                    "currencies"
                ),
                help=(
                    "A selected **currency** can match either the Payment "
                    "Currency field or Receiving Currency field.\n\n"
                    "Use this when the review concerns a currency regardless "
                    "of which side of the transaction contains it."
                ),
            )

            st.multiselect(
                "Source Laundering Label",
                options=(
                    "0 — Not Labelled",
                    "1 — Labelled",
                ),
                key=_widget_key(
                    "laundering_labels"
                ),
                help=(
                    "The **label** comes from the IBM AML source data.\n\n"
                    "It supports labelled-versus-unlabelled analysis, but it "
                    "is not a legal conclusion or analyst disposition."
                ),
            )

            with st.expander(
                "Additional Source Fields",
                expanded=False,
            ):
                st.markdown(
                    "**How to Use These Fields**",
                    help=(
                        "**Source fields** means fields retained from the "
                        "original transaction dataset; it does not mean only "
                        "the 'Source Bank' field.\n\n"
                        "Use these controls when bank, currency, and date "
                        "filters are too broad and a specific account or amount "
                        "range requires closer review.\n\n"
                        "They can answer which records involve an account, exceed "
                        "an amount threshold, or fall within a defined paid or "
                        "received value range."
                    ),
                    width="content",
                )

                st.text_input(
                    "Source Account",
                    key=_widget_key(
                        "source_accounts"
                    ),
                    placeholder=(
                        "One account or comma-separated accounts"
                    ),
                )

                st.text_input(
                    "Destination Account",
                    key=_widget_key(
                        "destination_accounts"
                    ),
                    placeholder=(
                        "One account or comma-separated accounts"
                    ),
                )

                st.number_input(
                    "Minimum Amount Paid",
                    min_value=0.0,
                    placeholder="No minimum",
                    key=_widget_key(
                        "min_amount_paid"
                    ),
                )

                st.number_input(
                    "Maximum Amount Paid",
                    min_value=0.0,
                    placeholder="No maximum",
                    key=_widget_key(
                        "max_amount_paid"
                    ),
                )

                st.number_input(
                    "Minimum Amount Received",
                    min_value=0.0,
                    placeholder="No minimum",
                    key=_widget_key(
                        "min_amount_received"
                    ),
                )

                st.number_input(
                    "Maximum Amount Received",
                    min_value=0.0,
                    placeholder="No maximum",
                    key=_widget_key(
                        "max_amount_received"
                    ),
                )

        st.markdown("<hr style='margin:4px 0 23px 0; opacity:0.80;'/>", unsafe_allow_html=True)  # Adjustable space divider

        render_filtered_dataset_download(
            repository,
            st.session_state[
                GLOBAL_FILTER_STATE_KEY
            ],
            key="aml_global_download_filtered_dataset",
        )

    return st.session_state[
        GLOBAL_FILTER_STATE_KEY
    ]
