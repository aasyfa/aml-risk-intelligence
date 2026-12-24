from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st

from apps.streamlit_app.components.filters import (
    render_transaction_filter_form,
)
from apps.streamlit_app.components.layout import (
    format_currency,
    format_integer,
    format_percent,
    render_missing_data,
)
from apps.streamlit_app.pages.page_presentation import (
    compact_page_header,
)
from apps.streamlit_app.services.data_service import (
    TransactionFilters,
    get_repository,
)


def _render_overview_metrics(
    metrics: dict[str, object],
) -> None:
    """Render seven metrics with evenly distributed visible spacing."""
    st.markdown(
        """
<style>
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] > div,
[data-testid="stMetricLabel"] {
    white-space: nowrap !important;
}
</style>
        """,
        unsafe_allow_html=True,
    )

    metric_items = (
        (
            "Transactions",
            format_integer(metrics.get("transaction_count")),
            "Transaction records matching the current Analysis Filters.",
        ),
        (
            "Accounts",
            format_integer(metrics.get("account_count")),
            "Distinct source and destination accounts represented in the active view.",
        ),
        (
            "Transaction Value",
            format_currency(metrics.get("total_value")),
            "Combined transaction value represented in the active source-aligned view.",
        ),
        (
            "Average Value",
            format_currency(metrics.get("average_value")),
            "Average transaction value for the active source-aligned view.",
        ),
        (
            "Laundering Label Rate",
            format_percent(metrics.get("laundering_rate")),
            "Share of active transactions carrying the source dataset laundering label.",
        ),
        (
            "Cross-Bank Rate",
            format_percent(metrics.get("cross_bank_rate")),
            "Share of active transactions where source and destination banks differ.",
        ),
        (
            "Banks",
            format_integer(metrics.get("bank_count")),
            "Distinct source and destination banks in the active view.",
        ),
    )

    with st.container(
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="bottom",
        gap="small",
    ):
        for label, value, help_text in metric_items:
            metric_help = (
                help_text
                if "**" in help_text
                else f"**Meaning:** {help_text}"
            )
            st.metric(
                label=label,
                value=value,
                help=metric_help,
                width="content",
            )



def _render_overview_guide() -> None:
    """Render a compact two-column guide for this page and the full app."""
    st.markdown(
        """
<style>
.st-key-overview_journey_guide [data-testid="stExpanderDetails"] {
    padding-top: 0.10rem !important;
}
.st-key-overview_header_metrics .aml-compact-page-header {
    margin-bottom: -0.05rem !important;
}
.st-key-overview_header_metrics .aml-compact-page-header h1 {
    margin-bottom: 0 !important;
}
.st-key-overview_header_metrics [data-testid="stMetric"] {
    margin-top: 0 !important;
}
</style>
        """,
        unsafe_allow_html=True,
    )

    with st.container(
        key="overview_journey_guide",
    ):
        with st.expander(
            "Explore the AML Intelligence Journey",
            expanded=False,
        ):
            st.markdown(
                """
    <style>
    .aml-guide-column h4 {
        margin: 0 0 0.22rem 0;
        font-size: 0.94rem;
        line-height: 1.18;
        color: #2F6F5E;
    }
    .aml-guide-column h5 {
        margin: 0.34rem 0 0.14rem 0;
        font-size: 0.94rem;
        line-height: 1.18;
        color: #2F6F5E;
    }
    .aml-guide-column p,
    .aml-guide-column li {
        font-size: 0.88rem;
        line-height: 1.42;
    }
    .aml-guide-column ul {
        margin: 0.12rem 0 0 1.00rem;
        padding: 0;
    }
    .aml-guide-column li {
        margin: 0.10rem 0;
    }
    .aml-guide-note {
        margin-top: 0.34rem;
        font-size: 0.88rem;
        color: var(--st-text-color);
        opacity: 0.66;
    }
    </style>
                """,
                unsafe_allow_html=True,
            )

            left_column, right_column = st.columns(
                2,
                gap="large",
            )

            with left_column:
                st.markdown(
                    """
    <div class="aml-guide-column">
    <h4>Start Here — Overview Page</h4>
    <p>
    This page gives a <b>quick view of the current AML data</b> and explains exactly
    where the main analysis, investigation, modeling, governance, and architecture
    capabilities are located.
    </p>
    <ul>
    <li><b>Headline Metrics:</b> Seven portfolio indicators respond to the active Analysis Filters.</li>
    <li><b>App Roadmap:</b> A compact process flow connects the major stages of the application.</li>
    <li><b>App Guide:</b> The four main navigation sections are summarized for quick orientation.</li>
    <li><b>Data Snapshot:</b> The complete 25-column prepared transaction view can be inspected here.</li>
    <li><b>Quality Evidence:</b> The prepared data-quality report is available at the bottom of the page.</li>
    </ul>

    <h5>Metric Guide</h5>
    <p>
    Transactions = active transaction records; Accounts = distinct source and
    destination accounts; Transaction Value = combined value; Average Value =
    mean transaction value; Laundering Label Rate = source-label percentage;
    Cross-Bank Rate = transactions crossing banks; Banks = distinct banks.
    </p>
    </div>
                    """,
                    unsafe_allow_html=True,
                )

            with right_column:
                st.markdown(
                    """
    <div class="aml-guide-column">
    <h4>Explore Further — Full AML Intelligence App</h4>
    <p>
    Follow the Streamlit workflow from transaction analytics into investigation,
    fitted model scoring, explainability, governance, and application architecture.
    </p>
    <ul>
    <li><b>Data Analysis:</b> Portfolio risk, transaction patterns, account activity, network behavior, and investigation evidence.</li>
    <li><b>AML Investigation:</b> Evidence review, transaction-risk landscape, deterministic summary, Gemini guidance, and Q&amp;A.</li>
    <li><b>Predictive Modeling:</b> Transaction classification, anomaly detection, account-risk scoring, and explainability.</li>
    <li><b>Governance and Architecture:</b> Model performance, governance evidence, validation, and Community Cloud architecture.</li>
    </ul>

    <h5>Scope Boundaries</h5>
    <p>
    The deployed app reads <b>prepared data, fitted models, and prepared evidence</b>.
    Raw-data preparation and model training occur before deployment. The shared
    'Analysis Filters' can use only fields present in the source/prepared data.
    Gemini receives only the evidence explicitly prepared by the investigation
    workflow and does not replace human AML review.
    </p>
    <div class="aml-guide-note">
    Major workflows are separated into dedicated pages so only the selected workflow executes.
    </div>
    </div>
                    """,
                    unsafe_allow_html=True,
                )


def _render_roadmap() -> None:
    """Render a compact one-row application process workflow."""
    st.markdown(
        """
<style>
.aml-roadmap-heading {
    color: #2F6F5E;
    font-size: 1.30rem;
    font-weight: 700;
    line-height: 1.15;
    margin: 0.48rem 0 0.54rem 0;
}
.aml-overview-roadmap {
    display: flex;
    align-items: stretch;
    width: 100%;
    gap: 0.30rem;
}
.aml-overview-roadmap-card {
    flex: 1 1 0;
    min-width: 0;
    min-height: 94px;
    background: var(--st-secondary-background-color, #F7FAF9);
    border: 1px solid #BFD1CA;
    border-radius: 0.55rem;
    padding: 0.50rem 0.48rem 0.50rem 0.68rem;
    box-sizing: border-box;
}
.aml-overview-roadmap-title {
    font-size: 0.82rem;
    font-weight: 700;
    line-height: 1.20;
    margin: 0 0 0.23rem 0;
}

.aml-overview-roadmap-text {
    font-size: 0.76rem;
    line-height: 1.30;
}
.aml-overview-roadmap-arrow {
    flex: 0 0 0.56rem;
    align-self: center;
    text-align: center;
    color: var(--st-primary-color);
    font-size: 0.80rem;
    font-weight: 700;
}
</style>
<div class="aml-roadmap-heading">App Roadmap</div>
        """,
        unsafe_allow_html=True,
    )

    steps = (
        (
            "1. Source Data",
            "Filter and inspect source and prepared transaction evidence.",
        ),
        (
            "2. Data Analysis",
            "Explore portfolio, transaction, account, and network patterns.",
        ),
        (
            "3. AML Investigation",
            "Turn selected transactions into investigation evidence and guidance.",
        ),
        (
            "4. Predictive Modeling",
            "Run fitted transaction, anomaly, and account-risk models.",
        ),
        (
            "5. Explainability and Governance",
            "Review model drivers, performance, and governance evidence.",
        ),
        (
            "6. Community Cloud Architecture",
            "Review how the Streamlit application is structured and hosted.",
        ),
    )

    pieces = ['<div class="aml-overview-roadmap">']

    for index, (title, description) in enumerate(steps):
        pieces.append(
            (
                '<div class="aml-overview-roadmap-card">'
                f'<div class="aml-overview-roadmap-title">{title}</div>'
                f'<div class="aml-overview-roadmap-text">{description}</div>'
                "</div>"
            )
        )

        if index < len(steps) - 1:
            pieces.append(
                '<div class="aml-overview-roadmap-arrow">→</div>'
            )

    pieces.append("</div>")

    st.markdown(
        "".join(pieces),
        unsafe_allow_html=True,
    )



def _render_app_sections() -> None:
    """Describe the four main navigation sections in compact paired cards."""
    st.markdown(
        """
<style>
.aml-discover-heading {
    color: #2F6F5E;
    font-size: 1.00rem;
    font-weight: 700;
    line-height: 1.14;
    margin: 0.8rem 0 0.40rem 0;
}
.aml-app-section-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.64rem 0.78rem;
}
.aml-app-section-card {
    box-sizing: border-box;
    overflow: hidden;
    background: var(--st-secondary-background-color, #F7FAF9);
    border: 1px solid #BFD1CA;
    border-radius: 0.55rem;
    padding: 0.48rem 0.72rem 0.58rem 0.88rem;
    font-size: 0.90rem;
}
.aml-app-section-card.top-card {
    height: 220px;
}
.aml-app-section-card.bottom-card {
    height: 148px;
}
.aml-app-section-card h3 {
    margin: 0 0 0.14rem 0 !important;
    color: #2F6F5E !important;
    font-size: 1.0rem !important;
    font-weight: 700 !important;
    line-height: 1.12 !important;
}
.aml-app-section-card h4 {
    margin: 0.16rem 0 0 0;
    color: var(--st-text-color);
    font-size: 0.82rem;
    line-height: 1.12;
}
.aml-app-section-card ul {
    margin: 0.02rem 0 0 0.96rem;
    padding: 0;
}
.aml-app-section-card h4 + ul {
    margin-top: 0;
}
.aml-app-section-card li {
    margin: 0.07rem 0;
    line-height: 1.23;
}
</style>
<div class="aml-discover-heading">Discover What’s Inside the App</div>
        """,
        unsafe_allow_html=True,
    )

    cards = (
        (
            "1. Overview",
            "top-card",
            """
<ul>
<li>Seven filter-responsive headline metrics</li>
<li>App Roadmap and application scope</li>
<li>Main-section navigation guide</li>
<li>Complete 25-column transaction snapshot</li>
<li>Source and derived-field lineage</li>
<li>Field definitions and calculation rules</li>
<li>Prepared Data-Quality Report</li>
</ul>
            """,
        ),
        (
            "2. Data Analysis",
            "top-card",
            """
<ul>
<li>Executive Risk Analytics</li>
<li>Transaction Pattern Analysis</li>
<li>Account and Network Analysis</li>
</ul>
<h4>AML Investigation Center</h4>
<ul>
<li>Search transaction/account/bank evidence and review the clickable risk landscape.</li>
<li>Use deterministic summaries, Gemini priority guidance, and Questions and Answers.</li>
</ul>
            """,
        ),
        (
            "3. Predictive Modeling",
            "bottom-card",
            """
<ul>
<li>Transaction Risk and Anomaly</li>
<li>Account Risk Scoring</li>
<li>Model Explainability</li>
<li>Fitted local AML model runtime</li>
</ul>
            """,
        ),
        (
            "4. Governance and Architecture",
            "bottom-card",
            """
<ul>
<li>Model Performance and Governance</li>
<li>Prepared model and validation evidence</li>
<li>Streamlit Community Cloud Architecture</li>
<li>Application structure and deployment boundary</li>
</ul>
            """,
        ),
    )

    html = ['<div class="aml-app-section-grid">']

    for title, class_name, body in cards:
        html.append(
            (
                f'<div class="aml-app-section-card {class_name}">'
                f"<h3>{title}</h3>"
                f"{body}"
                "</div>"
            )
        )

    html.append("</div>")

    st.markdown(
        "".join(html),
        unsafe_allow_html=True,
    )



def _filters_are_restrictive(
    filters: TransactionFilters,
    *,
    minimum_date: date | None,
    maximum_date: date | None,
) -> bool:
    """Return True when the active controls narrow the full source-aligned data."""
    full_start = (
        minimum_date.isoformat()
        if minimum_date
        else None
    )
    full_end = (
        maximum_date.isoformat()
        if maximum_date
        else None
    )

    if filters.start_date != full_start:
        return True

    if filters.end_date != full_end:
        return True

    if any(
        (
            filters.from_banks,
            filters.to_banks,
            filters.payment_formats,
            filters.currencies,
            filters.from_accounts,
            filters.to_accounts,
            filters.laundering_labels,
        )
    ):
        return True

    if any(
        value is not None
        for value in (
            filters.min_amount_paid,
            filters.max_amount_paid,
            filters.min_amount_received,
            filters.max_amount_received,
        )
    ):
        return True

    return False


def _transaction_field_guide() -> list[dict[str, str]]:
    """Return the complete prepared transaction data dictionary."""
    original_fields = [
        {
            "Field Name": "timestamp",
            "Field Type": "Original",
            "Formula / Rule": "—",
            "Description": "Transaction date and time from the source record.",
        },
        {
            "Field Name": "from_bank",
            "Field Type": "Original",
            "Formula / Rule": "—",
            "Description": "Bank identifier on the sending side.",
        },
        {
            "Field Name": "from_account",
            "Field Type": "Original",
            "Formula / Rule": "—",
            "Description": "Source account identifier.",
        },
        {
            "Field Name": "to_bank",
            "Field Type": "Original",
            "Formula / Rule": "—",
            "Description": "Bank identifier on the receiving side.",
        },
        {
            "Field Name": "to_account",
            "Field Type": "Original",
            "Formula / Rule": "—",
            "Description": "Destination account identifier.",
        },
        {
            "Field Name": "amount_received",
            "Field Type": "Original",
            "Formula / Rule": "—",
            "Description": "Amount recorded on the receiving side.",
        },
        {
            "Field Name": "receiving_currency",
            "Field Type": "Original",
            "Formula / Rule": "—",
            "Description": "Currency in which the receiving amount is recorded.",
        },
        {
            "Field Name": "amount_paid",
            "Field Type": "Original",
            "Formula / Rule": "—",
            "Description": "Amount recorded on the payment side.",
        },
        {
            "Field Name": "payment_currency",
            "Field Type": "Original",
            "Formula / Rule": "—",
            "Description": "Currency in which the payment amount is recorded.",
        },
        {
            "Field Name": "payment_format",
            "Field Type": "Original",
            "Formula / Rule": "—",
            "Description": "Transaction/payment method recorded by the source.",
        },
        {
            "Field Name": "is_laundering",
            "Field Type": "Original",
            "Formula / Rule": "—",
            "Description": "Source dataset laundering label for the transaction.",
        },
    ]

    derived_fields = [
        {
            "Field Name": "transaction_id",
            "Field Type": "Derived",
            "Formula / Rule": "'TX-' + retained row number formatted as 12 digits",
            "Description": "Stable transaction identifier used across app workflows.",
        },
        {
            "Field Name": "from_account_id",
            "Field Type": "Derived",
            "Formula / Rule": "str(from_bank) + ':' + from_account",
            "Description": "Creates a bank-qualified source-account identifier.",
        },
        {
            "Field Name": "to_account_id",
            "Field Type": "Derived",
            "Formula / Rule": "str(to_bank) + ':' + to_account",
            "Description": "Creates a bank-qualified destination-account identifier.",
        },
        {
            "Field Name": "transaction_date",
            "Field Type": "Derived",
            "Formula / Rule": "date(timestamp)",
            "Description": "Supports date-level grouping and filtering.",
        },
        {
            "Field Name": "year_month",
            "Field Type": "Derived",
            "Formula / Rule": "strftime(timestamp, '%Y-%m')",
            "Description": "Supports month-level trend analysis.",
        },
        {
            "Field Name": "hour",
            "Field Type": "Derived",
            "Formula / Rule": "hour(timestamp)",
            "Description": "Supports intraday transaction-pattern analysis.",
        },
        {
            "Field Name": "day_of_week",
            "Field Type": "Derived",
            "Formula / Rule": "day_name(timestamp)",
            "Description": "Supports weekday pattern analysis.",
        },
        {
            "Field Name": "is_weekend",
            "Field Type": "Derived",
            "Formula / Rule": "dayofweek(timestamp) >= 5",
            "Description": "Flags Saturday or Sunday activity.",
        },
        {
            "Field Name": "same_bank",
            "Field Type": "Derived",
            "Formula / Rule": "from_bank == to_bank",
            "Description": "Distinguishes same-bank from cross-bank activity.",
        },
        {
            "Field Name": "same_account",
            "Field Type": "Derived",
            "Formula / Rule": "from_account_id == to_account_id",
            "Description": "Flags transfers involving the same qualified account.",
        },
        {
            "Field Name": "cross_currency",
            "Field Type": "Derived",
            "Formula / Rule": "receiving_currency != payment_currency",
            "Description": "Flags transactions involving different currencies.",
        },
        {
            "Field Name": "amount_difference",
            "Field Type": "Derived",
            "Formula / Rule": "abs(amount_received - amount_paid)",
            "Description": "Measures the paid-versus-received value difference.",
        },
        {
            "Field Name": "conversion_ratio",
            "Field Type": "Derived",
            "Formula / Rule": (
                "amount_received / amount_paid when abs(amount_paid) > 0; "
                "otherwise null"
            ),
            "Description": "Captures the received-to-paid value relationship.",
        },
        {
            "Field Name": "log_amount_paid",
            "Field Type": "Derived",
            "Formula / Rule": "ln(1 + max(amount_paid, 0))",
            "Description": "Compresses skewed payment amounts for modeling.",
        },
    ]

    return original_fields + derived_fields



def _render_source_snapshot(
    repository: object,
    filters: TransactionFilters,
) -> None:
    """Render the complete prepared transaction snapshot and field lineage."""
    st.markdown(
        "<div style='height:0.34rem'></div>",
        unsafe_allow_html=True,
    )
    st.subheader("Source Data Snapshot")

    preparation_report = repository.preparation_report()
    validation_report = repository.quality_report()

    source_rows = int(
        preparation_report.get("input_rows")
        or 0
    )
    prepared_rows = int(
        preparation_report.get("output_rows")
        or 0
    )

    transaction_validation = validation_report.get(
        "transactions",
        {},
    )
    prepared_columns = (
        len(
            transaction_validation.get(
                "columns",
                [],
            )
        )
        if isinstance(
            transaction_validation,
            dict,
        )
        else 0
    ) or 25

    source_column_count = 11
    derived_column_count = max(
        prepared_columns - source_column_count,
        0,
    )

    snapshot, total_matching = repository.source_data_snapshot(
        filters,
        limit=repository.settings.maximum_table_rows,
    )

    minimum_date, maximum_date = repository.date_bounds()
    filters_applied = _filters_are_restrictive(
        filters,
        minimum_date=minimum_date,
        maximum_date=maximum_date,
    )
    displayed_count = len(snapshot.index)
    maximum_rows = int(
        repository.settings.maximum_table_rows
    )

    with st.expander(
        "Data Selection Guide",
        expanded=False,
    ):
        left_column, right_column = st.columns(
            2,
            gap="large",
        )

        with left_column:
            st.markdown("**Source Data**")
            if source_rows:
                st.markdown(
                    f"The original IBM AML transaction source contains "
                    f"**{source_rows:,} rows and {source_column_count} columns**."
                )
            else:
                st.markdown(
                    f"The IBM AML transaction source provides the "
                    f"**{source_column_count} original transaction fields** used "
                    "by the preparation workflow."
                )
            st.write("") #spacer
            st.markdown("**Prepared Data**")
            if prepared_rows:
                if repository.settings.data_mode == "cloud":
                    st.caption("The cloud sample intentionally retains a subset of source rows; omitted rows are not data-quality rejects.")
                st.markdown(
                    f"Preparation retained **{prepared_rows:,} transaction rows** "
                    f"and produced the **{prepared_columns}-column prepared table** "
                    f"used by the app: **{source_column_count} standardized source "
                    f"fields** plus **{derived_column_count} derived analytical fields**."
                )
            else:
                st.markdown(
                    f"The prepared transaction table contains "
                    f"**{prepared_columns} columns**: **{source_column_count} "
                    f"standardized source fields** plus **{derived_column_count} "
                    "derived analytical fields**."
                )

            st.markdown("**Displayed Snapshot**")
            st.markdown(
                f"The table below displays **{displayed_count:,} of "
                f"{total_matching:,} available rows** and includes all "
                f"**{prepared_columns} prepared transaction columns**."
            )

        with right_column:
            st.markdown("**Active Data Population**")
            if filters_applied:
                st.markdown(
                    f"The current **'Analysis Filters'** define a working population "
                    f"of **{total_matching:,} matching prepared transaction rows**."
                )
            else:
                st.markdown(
                    f"The current **'Analysis Filters'** retain the complete prepared "
                    f"population of **{total_matching:,} transaction rows**."
                )

            st.markdown("**Selection Method**")
            st.markdown(
                f"The snapshot uses **'Most Recent'** selection. Matching records are "
                f"ordered by **'Timestamp' from newest to oldest** before the app "
                f"applies its configured maximum of **{maximum_rows:,} displayed rows**."
            )

            st.markdown("**Filtered Dataset Export**")
            st.markdown(
                "The **'Download Filtered Dataset'** control in the sidebar exports "
                "the complete transaction result represented by the active "
                "**'Analysis Filters'**, including matching rows beyond the bounded "
                "snapshot displayed on this page."
            )

    if snapshot.empty:
        st.info(
            "No transaction records match the current Analysis Filters."
        )
    else:
        st.dataframe(
            snapshot,
            hide_index=True,
            width="stretch",
            height=470,
            row_height=30,
        )

    with st.expander(
        "Transaction Fields and Calculation Rules",
        expanded=False,
    ):
        left_column, right_column = st.columns(
            2,
            gap="large",
        )

        with left_column:
            st.markdown("**Original Fields**")
            st.markdown(
                "The 11 fields marked 'Original' come from the IBM AML source "
                "transaction schema. Their names are standardized during preparation, "
                "but their business meaning remains the same."
            )

        with right_column:
            st.markdown("**Derived Fields**")
            st.markdown(
                "The 14 fields marked 'Derived' are created by "
                "`scripts/data/prepare_aml_data.py`. The table below shows the "
                "exact calculation rule and the purpose of each derived field."
            )

        guide = pd.DataFrame(
            _transaction_field_guide()
        )

        st.dataframe(
            guide,
            hide_index=True,
            width="stretch",
            height=500,
            row_height=32,
        )



def render() -> None:
    repository = get_repository()
    health = repository.health()

    with st.container(
        key="overview_header_metrics",
    ):
        compact_page_header(
            "Overview",
            "AML Risk Intelligence Overview",
        )

        if not health.transactions_found:
            render_missing_data(
                "The prepared transaction dataset is required before the app can run.",
                "data/processed/aml_transactions.parquet",
            )

        # Rendering this component from the Overview page restores Analysis Filters
        # above Prepared Data Status in the sidebar.
        filters = render_transaction_filter_form(
            repository,
            "overview",
        )

        overview_metrics = repository.overview_metrics(
            filters
        )
        _render_overview_metrics(
            overview_metrics
        )

    _render_overview_guide()

    _render_roadmap()

    _render_app_sections()

    _render_source_snapshot(
        repository,
        filters,
    )

    quality_report = repository.quality_report()

    if quality_report:
        with st.expander(
            "Prepared Data-Quality Report",
            expanded=False,
        ):
            st.json(
                quality_report,
                expanded=False,
                width="stretch",
            )
    else:
        st.info(
            "Prepared data-quality evidence is not available in the "
            "configured project location."
        )

    # Display the cloud-sample notice at the bottom of the Overview page only.
    if repository.settings.data_mode == "cloud":
        with st.container(key="overview_cloud_sample_notice"):
            st.markdown(
                """
                <style>
                .st-key-overview_cloud_sample_notice [data-testid="stAlert"] p {
                    font-size: 0.88rem !important;
                    line-height: 1.42 !important;
                }
                </style>
                """,
                unsafe_allow_html=True,
            )
            st.warning(
                "Cloud Sample — all analytics and account histories use the representative subset. "
                "Totals and individual risk scores can differ from the full local data. "
                "Model performance and global explanations remain historical fitted-model evidence, "
                "not a new cloud-sample evaluation."
            )


