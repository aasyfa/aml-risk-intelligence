from __future__ import annotations

from pathlib import Path
from typing import Iterable

import streamlit as st

from apps.streamlit_app.bootstrap import APP_ROOT
from apps.streamlit_app.services.data_service import DataHealth


def load_styles() -> None:
    css_path = APP_ROOT / "assets" / "styles.css"

    if css_path.exists():
        st.markdown(
            f"<style>{css_path.read_text(encoding='utf-8')}</style>",
            unsafe_allow_html=True,
        )


def page_header(category: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="aml-page-header">
            <div class="aml-category">{category}</div>
            <h1>{title}</h1>
            <p>{description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def section_heading(title: str, caption: str | None = None) -> None:
    st.subheader(title)

    if caption:
        st.caption(caption)


def format_integer(value: object) -> str:
    try:
        return f"{int(float(value or 0)):,}"
    except (TypeError, ValueError):
        return "0"


def format_currency(value: object) -> str:
    try:
        numeric = float(value or 0)
    except (TypeError, ValueError):
        numeric = 0.0

    if abs(numeric) >= 1_000_000_000:
        return f"${numeric / 1_000_000_000:,.2f}B"

    if abs(numeric) >= 1_000_000:
        return f"${numeric / 1_000_000:,.2f}M"

    if abs(numeric) >= 1_000:
        return f"${numeric / 1_000:,.1f}K"

    return f"${numeric:,.2f}"


def format_percent(value: object) -> str:
    try:
        numeric = float(value or 0)
    except (TypeError, ValueError):
        numeric = 0.0

    if numeric > 1:
        numeric /= 100.0

    return f"{numeric:.2%}"


def render_metrics(items: Iterable[tuple[str, str, str | None]]) -> None:
    items = list(items)

    if not items:
        return

    columns = st.columns(len(items))

    for column, (label, value, help_text) in zip(columns, items):
        metric_help = help_text

        if metric_help and "**" not in metric_help:
            metric_help = f"**Meaning:** {metric_help}"

        column.metric(
            label=label,
            value=value,
            help=metric_help,
        )


def _render_status_item(
    label: str,
    available: bool,
    *,
    origin: str,
    file_path: str,
    created_by: str,
    artifact_type: str,
    persistence: str,
    used_by: str,
    runtime_note: str,
) -> None:
    """Render one Prepared Data Status row with compact provenance help."""
    status_column, help_column = st.columns(
        [5.25, 0.75],
        gap="small",
        vertical_alignment="center",
    )

    icon = "✅" if available else "○"
    status_column.write(f"{icon} {label}")

    with help_column.popover(
        "?",
        width="content",
    ):
        st.markdown(
            f"**Source artifact:** {origin}\n\n"
            f"File: `{file_path}`  \\n"
            f"Created by: `{created_by}`"
        )
        st.markdown(
            f"{artifact_type} {persistence}"
        )
        st.markdown(
            f"**Runtime use:** {runtime_note}\n\n"
            f"Used by: {used_by}"
        )



def _health_value(
    health: DataHealth,
    name: str,
    default: object = None,
) -> object:
    """Read DataHealth fields safely across Streamlit hot-reload schema changes."""
    return getattr(
        health,
        name,
        default,
    )


def render_data_health(health: DataHealth, repository: object | None = None) -> None:
    """Render the bottom-most sidebar provenance/status guide."""
    cloud_mode = getattr(getattr(repository, "settings", None), "data_mode", "full") == "cloud"
    data_builder = "scripts/data/prepare_cloud_sample.py" if cloud_mode else "scripts/data/prepare_aml_data.py"
    with st.sidebar.expander("Prepared Data Status", expanded=False):
        st.markdown(
            "**About Prepared Data Status**",
            help=(
                "**Purpose:** Confirm which prepared data, model, and evidence "
                "artifacts are currently available to the app.\n\n"
                "Open the ? beside an item to see where it came from, which file "
                "stores it, what created it, and whether it is permanent or "
                "runtime-only.\n\n"
                "**Use:** This section helps distinguish persistent project "
                "artifacts from temporary calculations created while the app runs."
            ),
            width="content",
        )

        _render_status_item(
            "Prepared Transactions",
            _health_value(health, "transactions_found", False),
            origin=(
                "The original IBM AML bank transaction source "
                "`data/raw/HI-Small_Trans.csv`. Original source fields are "
                "normalized and retained, then analytical features are added."
            ),
            file_path=(
                _health_value(health, "transactions_path", None)
                or "data/processed/aml_transactions.parquet"
            ),
            created_by=data_builder,
            artifact_type=(
                "Permanent transaction-level Parquet table containing "
                "source-aligned transaction fields plus derived analytical features."
            ),
            persistence="Permanent prepared artifact; not rebuilt on each app rerun.",
            used_by=(
                "Overview metrics, source-data filters, Executive Risk Analytics, "
                "Transaction Pattern Analysis, AML Investigation Center, and "
                "transaction-level model workflows."
            ),
            runtime_note=(
                "Read through `apps/streamlit_app/services/data_service.py` "
                "with bounded DuckDB/Pandas queries."
            ),
        )

        _render_status_item(
            "Account Features",
            _health_value(health, "accounts_found", False),
            origin=(
                "Aggregated from prepared source/destination account activity "
                "in the prepared transaction table."
            ),
            file_path=(
                _health_value(health, "accounts_path", None)
                or "data/processed/aml_account_risk_features.parquet"
            ),
            created_by=data_builder,
            artifact_type=(
                "Permanent account-level feature table with transaction counts, "
                "inflow/outflow, counterparties, laundering-label activity, "
                "cross-bank/currency activity, and account risk inputs."
            ),
            persistence="Permanent prepared artifact.",
            used_by="Account and Network Analysis and Account Risk Scoring.",
            runtime_note=(
                "Read when account-level pages are opened; it is not regenerated "
                "inside the deployed app."
            ),
        )

        _render_status_item(
            "Model Metrics",
            _health_value(health, "model_metrics_found", False),
            origin="Evaluation results produced while the fitted AML models are built.",
            file_path=(
                _health_value(health, "model_metrics_path", None)
                or "outputs/evaluation/aml_model_metrics.csv"
            ),
            created_by="scripts/models/build_aml_models.py",
            artifact_type=(
                "Permanent evaluation table containing model/metric/value rows "
                "such as Accuracy, Precision, Recall, F1, ROC AUC, PR AUC, "
                "threshold, and confusion-matrix counts."
            ),
            persistence="Permanent prepared model-evaluation evidence.",
            used_by="Model Performance and Governance.",
            runtime_note=(
                "Displayed as prepared evidence; these metrics are not recalculated "
                "every time the page renders."
            ),
        )

        _render_status_item(
            "Feature Importance",
            _health_value(health, "feature_importance_found", False),
            origin="Global feature-importance evidence generated from the fitted models.",
            file_path=(
                _health_value(health, "feature_importance_path", None)
                or "outputs/explanations/aml_feature_importance.csv"
            ),
            created_by="scripts/models/build_aml_models.py",
            artifact_type=(
                "Permanent explainability table containing model, feature, "
                "importance, direction, and related prepared explanation fields."
            ),
            persistence="Permanent prepared explainability evidence.",
            used_by="Model Explainability.",
            runtime_note=(
                "Read as global explanation evidence; local explanations may still "
                "be calculated at runtime for selected records."
            ),
        )

        _render_status_item(
            "Data-Quality Report",
            _health_value(health, "quality_report_found", False),
            origin=(
                "Validation of the prepared transaction and account datasets, "
                "including required columns and quality checks."
            ),
            file_path=(
                _health_value(health, "quality_report_path", None)
                or "outputs/data_quality/aml_local_data_validation_report.json"
            ),
            created_by=("scripts/data/prepare_cloud_sample.py" if cloud_mode else "scripts/validation/validate_prepared_aml_data.py"),
            artifact_type="Permanent JSON validation/quality evidence.",
            persistence="Permanent validation artifact.",
            used_by="Overview data-quality evidence and governance review.",
            runtime_note=(
                "Loaded as JSON evidence; quality validation is not rerun for every "
                "page interaction."
            ),
        )

        _render_status_item(
            "Transaction Classifier",
            _health_value(health, "transaction_model_found", False),
            origin="Supervised transaction-level AML model training.",
            file_path="models/transaction_classifier.joblib",
            created_by="scripts/models/build_aml_models.py",
            artifact_type="Fitted Joblib classification model.",
            persistence="Permanent fitted model artifact.",
            used_by="Transaction Risk and Anomaly and AML model explainability.",
            runtime_note=(
                "Loaded by `src/aml_risk/runtime/engine.py` when transaction "
                "classification is requested."
            ),
        )

        _render_status_item(
            "Anomaly Detector",
            _health_value(health, "anomaly_model_found", False),
            origin="Transaction-level anomaly-model training.",
            file_path="models/transaction_anomaly_detector.joblib",
            created_by="scripts/models/build_aml_models.py",
            artifact_type="Fitted Joblib anomaly-detection model.",
            persistence="Permanent fitted model artifact.",
            used_by="Transaction Risk and Anomaly and model explainability.",
            runtime_note=(
                "Loaded by `src/aml_risk/runtime/engine.py` when anomaly scoring "
                "is requested."
            ),
        )

        _render_status_item(
            "Account Risk Model",
            _health_value(health, "account_model_found", False),
            origin="Account-level model training from prepared account features.",
            file_path="models/account_risk_model.joblib",
            created_by="scripts/models/build_aml_models.py",
            artifact_type="Fitted Joblib account-risk model.",
            persistence="Permanent fitted model artifact.",
            used_by="Account Risk Scoring and model explainability.",
            runtime_note=(
                "Loaded by `src/aml_risk/runtime/engine.py` when an account score "
                "is requested."
            ),
        )

        _render_status_item(
            "Model Registry",
            _health_value(health, "model_registry_found", False),
            origin="Metadata written when the fitted AML model package is built.",
            file_path="models/model_registry.json",
            created_by="scripts/models/build_aml_models.py",
            artifact_type=(
                "Permanent model metadata containing artifact version, build time, "
                "model thresholds, and training metadata."
            ),
            persistence="Permanent model-governance artifact.",
            used_by="Runtime model metadata, explainability, and governance context.",
            runtime_note="Read as metadata; it is not a temporary in-memory table.",
        )

        with st.expander("Runtime-Only Data", expanded=False):
            preparation_report: dict[str, object] = {}
            validation_report: dict[str, object] = {}

            if repository is not None:
                preparation_loader = getattr(
                    repository,
                    "preparation_report",
                    None,
                )
                validation_loader = getattr(
                    repository,
                    "quality_report",
                    None,
                )

                if callable(preparation_loader):
                    preparation_report = preparation_loader() or {}

                if callable(validation_loader):
                    validation_report = validation_loader() or {}

            source_rows = int(
                preparation_report.get("input_rows")
                or 5_078_345
            )
            prepared_rows = int(
                preparation_report.get("output_rows")
                or source_rows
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

            account_validation = validation_report.get(
                "accounts",
                {},
            )
            account_rows = (
                int(
                    account_validation.get(
                        "row_count",
                        515_088,
                    )
                    or 515_088
                )
                if isinstance(
                    account_validation,
                    dict,
                )
                else 515_088
            )

            derived_columns = max(
                prepared_columns - 11,
                0,
            )

            runtime_story = (
                "<div style='font-size:0.78rem;line-height:1.46;'>"
                f"<p><strong>Original source:</strong> The IBM AML source used "
                f"for this build contains {source_rows:,} transaction rows and "
                "11 original columns.</p>"
                f"<p>The preparation workflow retained {prepared_rows:,} rows, "
                "standardized those source fields, and added "
                f"{derived_columns} derived analytical fields. The resulting "
                f"prepared transaction table therefore contains "
                f"{prepared_columns} columns. A separate account-level table "
                f"contains {account_rows:,} account rows.</p>"
                "<p><strong>Filters:</strong> Analysis Filters do not rewrite "
                "either permanent Parquet file. They create a narrower working "
                "view that is used by the active metrics, charts, tables, and "
                "investigation logic.</p>"
                "<p>Filtered DataFrames, KPI calculations, chart datasets, "
                "selected-transaction evidence, deterministic Gemini evidence "
                "summaries, and LLM responses exist only while the app/session "
                "is running. They become separately saved data only when an "
                "explicit export or download is created.</p>"
                "</div>"
            )

            st.markdown(
                runtime_story,
                unsafe_allow_html=True,
            )


def render_missing_data(message: str, expected_path: str) -> None:
    st.error(message)
    st.code(expected_path, language="text")
    st.stop()


def render_workflow() -> None:
    labels = (
        "Prepared Data",
        "Data Analysis",
        "AML Investigation",
        "Predictive Modeling",
        "Explainability and Governance",
        "Community Cloud",
    )
    columns = st.columns(len(labels))

    for index, (column, label) in enumerate(zip(columns, labels)):
        column.markdown(
            f"<div class='aml-workflow-node'>{index + 1}<br><strong>{label}</strong></div>",
            unsafe_allow_html=True,
        )
