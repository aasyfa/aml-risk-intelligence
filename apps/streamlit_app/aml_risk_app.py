r"""
Run the AML Risk Intelligence Streamlit application using the following command:

python -m streamlit run apps/streamlit_app/aml_risk_app.py

"""

from __future__ import annotations

import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from apps.streamlit_app.app_config import load_app_settings
from apps.streamlit_app.components.layout import (
    load_styles,
    render_data_health,
)
from apps.streamlit_app.pages import (
    account_network_analysis,
    account_risk_scoring,
    aml_investigation_center,
    executive_risk_analytics,
    model_explainability,
    model_performance_governance,
    multi_cloud_deployment,
    overview,
    transaction_pattern_analysis,
    transaction_risk_anomaly,
)
from apps.streamlit_app.services.data_service import get_repository


def main() -> None:
    try:
        settings = load_app_settings()
    except (OSError, ValueError, KeyError) as exc:
        st.set_page_config(page_title="Multi-Cloud AML Risk Intelligence Engine", layout="wide")
        st.error(f"Dataset configuration error: {exc}")
        st.stop()
        return

    st.set_page_config(
        page_title=settings.app_name,
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    load_styles()

    pages = {
        "Overview": [
            st.Page(
                overview.render,
                title="AML Risk Intelligence Overview",
                icon=":material/home:",
                url_path="overview",
                default=True,
            )
        ],
        "Data Analysis": [
            st.Page(
                executive_risk_analytics.render,
                title="Executive Risk Analytics",
                icon=":material/monitoring:",
                url_path="executive-risk-analytics",
            ),
            st.Page(
                transaction_pattern_analysis.render,
                title="Transaction Pattern Analysis",
                icon=":material/query_stats:",
                url_path="transaction-pattern-analysis",
            ),
            st.Page(
                account_network_analysis.render,
                title="Account and Network Analysis",
                icon=":material/account_tree:",
                url_path="account-network-analysis",
            ),
            st.Page(
                aml_investigation_center.render,
                title="AML Investigation Center",
                icon=":material/search:",
                url_path="aml-investigation-center",
            ),
        ],
        "Predictive Modeling": [
            st.Page(
                transaction_risk_anomaly.render,
                title="Transaction Risk and Anomaly",
                icon=":material/model_training:",
                url_path="transaction-risk-anomaly",
            ),
            st.Page(
                account_risk_scoring.render,
                title="Account Risk Scoring",
                icon=":material/score:",
                url_path="account-risk-scoring",
            ),
            st.Page(
                model_explainability.render,
                title="Model Explainability",
                icon=":material/psychology_alt:",
                url_path="model-explainability",
            ),
        ],
        "Governance and Architecture": [
            st.Page(
                model_performance_governance.render,
                title="Model Performance and Governance",
                icon=":material/fact_check:",
                url_path="model-performance-governance",
            ),
            st.Page(
                multi_cloud_deployment.render,
                title="Streamlit Community Cloud Architecture",
                icon=":material/cloud:",
                url_path="streamlit-community-cloud-architecture",
            ),
        ],
    }

    current_page = st.navigation(pages, position="sidebar")
    with st.sidebar:
        st.caption("Data mode: Full Local" if settings.data_mode == "full" else "Data mode: Cloud Sample")
    current_page.run()

    # Page-specific sidebar controls render while the active page runs.
    # Prepared Data Status is intentionally rendered afterward so it remains
    # the bottom-most sidebar section.
    repository = get_repository()

    with st.sidebar:
        st.markdown(
            (
                "<div style='border-top:1px solid var(--st-border-color);"
                "margin-top:0.04rem;margin-bottom:0.14rem;'></div>"
            ),
            unsafe_allow_html=True,
        )

    render_data_health(
        repository.health(),
        repository=repository,
    )


if __name__ == "__main__":
    main()
