from __future__ import annotations

import math
from html import escape

import pandas as pd
import streamlit as st

from apps.streamlit_app.pages.page_presentation import (
    compact_page_header,
)
from apps.streamlit_app.services.data_service import get_repository


PLOTLY_CONFIG = {
    "displaylogo": False,
    "responsive": True,
}

SCORE_METRICS = (
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "threshold",
)

COUNT_METRICS = (
    "true_negative",
    "false_positive",
    "false_negative",
    "true_positive",
)

SCORE_METRIC_COLORS = {
    "accuracy": "#0057B8",
    "precision": "#E66100",
    "recall": "#008A5A",
    "f1": "#C2185B",
    "roc_auc": "#6A3D9A",
    "pr_auc": "#A6761D",
    "threshold": "#4D4D4D",
}

COUNT_METRIC_COLORS = {
    "true_negative": "#00A6D6",
    "false_positive": "#D62728",
    "false_negative": "#8C2D9B",
    "true_positive": "#2E8B57",
}

METRIC_LABELS = {
    "accuracy": "Accuracy",
    "precision": "Precision",
    "recall": "Recall",
    "f1": "Precision–Recall Balance (F1)",
    "roc_auc": "Ranking Quality (ROC AUC)",
    "pr_auc": "Precision–Recall Area (PR AUC)",
    "threshold": "Decision Threshold",
    "true_negative": "True Negatives",
    "false_positive": "False Positives",
    "false_negative": "False Negatives",
    "true_positive": "True Positives",
}

SCORE_SELECTOR_KEY = "model_performance_score_metrics"
COUNT_SELECTOR_KEY = "model_performance_count_metrics"
SCORE_ALL_KEY = "model_performance_select_all_scores"
COUNT_ALL_KEY = "model_performance_select_all_counts"


def _table_height_for_rows(
    row_count: int,
    *,
    row_height: int = 32,
    header_height: int = 34,
    bottom_padding: int = 6,
) -> int:
    """Fit tables to complete populated rows without vertical scrolling."""
    visible_rows = max(int(row_count), 1)
    return (
        header_height
        + (visible_rows * row_height)
        + bottom_padding
    )


def _metric_label(metric: object) -> str:
    """Return a clean, analyst-facing metric label."""
    raw = str(metric or "").strip()
    return METRIC_LABELS.get(
        raw,
        raw.replace("_", " ").title() if raw else "—",
    )


def _model_label(value: object) -> str:
    """Return a clean model label."""
    text = str(value or "").strip()
    return text.replace("_", " ").title() if text else "—"


def _render_colored_metric_labels(
    metrics: list[str],
    color_map: dict[str, str],
) -> None:
    """Show stable metric colours used by the chart."""
    if not metrics:
        return

    labels = " &nbsp;&nbsp; ".join(
        (
            f"<span style='font-weight:600; color:{color_map.get(metric, '#4B5563')};'>"
            f"{_metric_label(metric)}</span>"
        )
        for metric in metrics
    )

    st.markdown(
        f"<div style='line-height:1.7; margin:2px 0 8px 0;'>{labels}</div>",
        unsafe_allow_html=True,
    )


def _normalized_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize compatible prepared model-performance artifacts."""
    if frame.empty:
        return frame

    lower = {
        column.lower(): column
        for column in frame.columns
    }
    model = (
        lower.get("model_name")
        or lower.get("model")
    )
    metric = (
        lower.get("metric")
        or lower.get("metric_name")
    )
    value = (
        lower.get("value")
        or lower.get("metric_value")
    )

    if not model or not metric or not value:
        return pd.DataFrame()

    normalized = frame[
        [model, metric, value]
    ].copy()
    normalized.columns = [
        "model_name",
        "metric",
        "value",
    ]
    normalized["model_name"] = (
        normalized["model_name"]
        .astype(str)
    )
    normalized["metric"] = (
        normalized["metric"]
        .astype(str)
        .str.strip()
        .str.lower()
    )
    normalized["value"] = pd.to_numeric(
        normalized["value"],
        errors="coerce",
    )

    return (
        normalized
        .dropna(subset=["value"])
        .reset_index(drop=True)
    )


def _available_group_metrics(
    metrics: pd.DataFrame,
    group_metrics: tuple[str, ...],
) -> list[str]:
    """Return group metrics that actually exist in the prepared file."""
    available = set(
        metrics["metric"]
        .dropna()
        .astype(str)
        .tolist()
    )

    return [
        metric
        for metric in group_metrics
        if metric in available
    ]


def _threshold_metrics(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Return operating-threshold and outcome-count evidence."""
    if metrics.empty:
        return metrics

    threshold_terms = {
        "threshold",
        "precision",
        "recall",
        "false_positive",
        "false_negative",
        "true_positive",
        "true_negative",
    }

    return metrics[
        metrics["metric"].isin(
            threshold_terms
        )
    ].copy()


def _default_count_axis_max(
    metrics: pd.DataFrame,
    selected_count_metrics: list[str],
) -> float:
    """Provide a rounded manual-axis default for selected outcome counts."""
    if metrics.empty or not selected_count_metrics:
        return 1000.0

    selected = metrics[
        metrics["metric"].isin(
            selected_count_metrics
        )
    ]["value"]

    numeric = pd.to_numeric(
        selected,
        errors="coerce",
    ).dropna()

    if numeric.empty:
        return 1000.0

    maximum = float(
        numeric.max()
    )

    if maximum <= 0:
        return 1000.0

    magnitude = 10 ** math.floor(
        math.log10(maximum)
    )
    rounded = math.ceil(
        maximum / magnitude
    ) * magnitude

    return max(
        rounded,
        1.0,
    )


def _render_metric_selection(
    metrics: pd.DataFrame,
) -> tuple[
    list[str],
    list[str],
    str,
    float,
    float | None,
]:
    """Render grouped metric selection and y-axis controls."""
    score_options = _available_group_metrics(
        metrics,
        SCORE_METRICS,
    )
    count_options = _available_group_metrics(
        metrics,
        COUNT_METRICS,
    )

    default_scores = [
        metric
        for metric in (
            "accuracy",
            "precision",
            "recall",
        )
        if metric in score_options
    ]

    if SCORE_SELECTOR_KEY not in st.session_state:
        st.session_state[
            SCORE_SELECTOR_KEY
        ] = default_scores

    if COUNT_SELECTOR_KEY not in st.session_state:
        st.session_state[
            COUNT_SELECTOR_KEY
        ] = []

    st.session_state[
        SCORE_SELECTOR_KEY
    ] = [
        metric
        for metric in st.session_state[
            SCORE_SELECTOR_KEY
        ]
        if metric in score_options
    ]
    st.session_state[
        COUNT_SELECTOR_KEY
    ] = [
        metric
        for metric in st.session_state[
            COUNT_SELECTOR_KEY
        ]
        if metric in count_options
    ]

    def sync_all_scores() -> None:
        st.session_state[
            SCORE_SELECTOR_KEY
        ] = (
            score_options.copy()
            if st.session_state.get(
                SCORE_ALL_KEY,
                False,
            )
            else []
        )

    def sync_all_counts() -> None:
        st.session_state[
            COUNT_SELECTOR_KEY
        ] = (
            count_options.copy()
            if st.session_state.get(
                COUNT_ALL_KEY,
                False,
            )
            else []
        )

    st.markdown(
        """
        <style>
        .st-key-performance_score_group span[data-baseweb="tag"] {
            background-color: #EEF3F8 !important;
            color: #34495E !important;
            border-color: #D6E0EA !important;
        }

        .st-key-outcome_count_group span[data-baseweb="tag"] {
            background-color: #F8F1EA !important;
            color: #5E4A38 !important;
            border-color: #E8DACA !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    score_column, count_column = st.columns(
        2,
        gap="large",
    )

    with score_column:
        with st.container(
            key="performance_score_group"
        ):
            st.markdown(
                "<div style='font-weight:700; color:#29465B; "
                "margin-bottom:4px;'>Performance Scores (0–1)</div>",
                unsafe_allow_html=True,
            )
            _render_colored_metric_labels(
                score_options,
                SCORE_METRIC_COLORS,
            )

            st.checkbox(
                "Select all Performance Scores",
                key=SCORE_ALL_KEY,
                on_change=sync_all_scores,
            )

            selected_scores = st.multiselect(
                "Performance Scores",
                options=score_options,
                format_func=_metric_label,
                label_visibility="collapsed",
                key=SCORE_SELECTOR_KEY,
                placeholder="Choose score metrics",
            )

    with count_column:
        with st.container(
            key="outcome_count_group"
        ):
            st.markdown(
                "<div style='font-weight:700; color:#6F573A; "
                "margin-bottom:4px;'>Outcome Counts</div>",
                unsafe_allow_html=True,
            )
            _render_colored_metric_labels(
                count_options,
                COUNT_METRIC_COLORS,
            )

            st.checkbox(
                "Select all Outcome Counts",
                key=COUNT_ALL_KEY,
                on_change=sync_all_counts,
            )

            selected_counts = st.multiselect(
                "Outcome Counts",
                options=count_options,
                format_func=_metric_label,
                label_visibility="collapsed",
                key=COUNT_SELECTOR_KEY,
                placeholder="Choose count metrics",
            )

    st.markdown(
        "<div style='height:4px;'></div>",
        unsafe_allow_html=True,
    )

    scale_column, score_axis_column, count_axis_column = st.columns(
        [1.0, 1.0, 1.25],
        gap="medium",
        vertical_alignment="bottom",
    )

    with scale_column:
        axis_mode = st.radio(
            "Y-Axis Range",
            (
                "Auto",
                "Manual",
            ),
            horizontal=True,
            key="model_performance_axis_mode",
        )

    score_axis_max = 1.0
    count_axis_max: float | None = None

    with score_axis_column:
        if axis_mode == "Manual":
            score_axis_max = float(
                st.number_input(
                    "Score Axis Maximum",
                    min_value=0.10,
                    max_value=2.00,
                    value=1.00,
                    step=0.05,
                    format="%.2f",
                )
            )
        else:
            st.caption(
                "Score axis: 0–1"
            )

    with count_axis_column:
        if axis_mode == "Manual":
            count_axis_max = float(
                st.number_input(
                    "Count Axis Maximum",
                    min_value=1.0,
                    value=float(
                        _default_count_axis_max(
                            metrics,
                            selected_counts,
                        )
                    ),
                    step=100.0,
                    format="%.0f",
                )
            )
        else:
            st.caption(
                "Count axis: automatic"
            )

    return (
        selected_scores,
        selected_counts,
        axis_mode,
        score_axis_max,
        count_axis_max,
    )


def _render_multiline_chart(
    frame: pd.DataFrame,
    selected_score_metrics: list[str],
    selected_count_metrics: list[str],
    title: str,
    axis_mode: str,
    score_axis_max: float,
    count_axis_max: float | None,
) -> None:
    """Render models on the x-axis with grouped metric scales."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    if frame.empty:
        st.info(
            "No prepared model metrics are available for the selected metrics."
        )
        return

    chart_height = 390

    selected_metrics = (
        selected_score_metrics
        + selected_count_metrics
    )

    chart_frame = frame[
        frame["metric"].isin(
            selected_metrics
        )
    ].copy()

    if chart_frame.empty:
        st.info(
            "No chart records are available for the current metric selection."
        )
        return

    model_order = (
        chart_frame[
            "model_name"
        ]
        .drop_duplicates()
        .tolist()
    )
    model_labels = [
        _model_label(model)
        for model in model_order
    ]

    has_scores = bool(
        selected_score_metrics
    )
    has_counts = bool(
        selected_count_metrics
    )
    dual_axis = (
        has_scores
        and has_counts
    )

    st.markdown(
        "<div style='height:2px;'></div>",
        unsafe_allow_html=True,
    )
    if selected_score_metrics:
        st.markdown(
            "<div style='font-weight:700; color:#29465B; "
            "margin-bottom:2px;'>Performance Scores (0–1)</div>",
            unsafe_allow_html=True,
        )
        _render_colored_metric_labels(
            selected_score_metrics,
            SCORE_METRIC_COLORS,
        )

    if selected_count_metrics:
        st.markdown(
            "<div style='font-weight:700; color:#6F573A; "
            "margin-top:2px; margin-bottom:2px;'>Outcome Counts</div>",
            unsafe_allow_html=True,
        )
        _render_colored_metric_labels(
            selected_count_metrics,
            COUNT_METRIC_COLORS,
        )

    figure = make_subplots(
        specs=[
            [
                {
                    "secondary_y": dual_axis
                }
            ]
        ]
    )

    for index, metric in enumerate(
        selected_score_metrics
    ):
        metric_frame = chart_frame[
            chart_frame["metric"]
            == metric
        ].copy()

        values_by_model = {
            row["model_name"]: row["value"]
            for _, row in metric_frame.iterrows()
        }

        figure.add_trace(
            go.Scatter(
                x=model_labels,
                y=[
                    values_by_model.get(
                        model
                    )
                    for model in model_order
                ],
                mode="lines+markers",
                name=_metric_label(metric),
                legendgroup="scores",
                legendgrouptitle_text=(
                    "Performance Scores (0–1)"
                    if index == 0
                    else None
                ),
                line={
                    "width": 2.6,
                    "color": SCORE_METRIC_COLORS.get(
                        metric,
                        "#082957",
                    ),
                    "dash": "solid",
                },
                marker={
                    "size": 8,
                    "color": SCORE_METRIC_COLORS.get(
                        metric,
                        "#082957",
                    ),
                },
                connectgaps=False,
            ),
            secondary_y=False,
        )

    for index, metric in enumerate(
        selected_count_metrics
    ):
        metric_frame = chart_frame[
            chart_frame["metric"]
            == metric
        ].copy()

        values_by_model = {
            row["model_name"]: row["value"]
            for _, row in metric_frame.iterrows()
        }

        figure.add_trace(
            go.Scatter(
                x=model_labels,
                y=[
                    values_by_model.get(
                        model
                    )
                    for model in model_order
                ],
                mode="lines+markers",
                name=_metric_label(metric),
                legendgroup="counts",
                legendgrouptitle_text=(
                    "Outcome Counts"
                    if index == 0
                    else None
                ),
                line={
                    "width": 2.6,
                    "color": COUNT_METRIC_COLORS.get(
                        metric,
                        "#ab5505",
                    ),
                    "dash": "solid",
                },
                marker={
                    "size": 8,
                    "color": COUNT_METRIC_COLORS.get(
                        metric,
                        "#ab5505",
                    ),
                },
                connectgaps=False,
            ),
            secondary_y=dual_axis,
        )

    figure.update_layout(
        height=chart_height,
        title={
            "text": title,
            "x": 0.01,
            "xanchor": "left",
        },
        margin={
            "l": 20,
            "r": 40,
            "t": 60,
            "b": 55,
        },
        showlegend=False,
        xaxis={
            "title": "Model",
            "tickangle": 0,
            "automargin": True,
            "categoryorder": "array",
            "categoryarray": model_labels,
        },
        hovermode="x unified",
    )

    if has_scores:
        figure.update_yaxes(
            title_text="Performance Score (0–1)",
            range=[
                0,
                (
                    score_axis_max
                    if axis_mode == "Manual"
                    else 1.0
                ),
            ],
            automargin=True,
            secondary_y=False,
        )

    if dual_axis:
        count_axis_settings = {
            "title_text": "Outcome Count",
            "automargin": True,
            "secondary_y": True,
        }

        if (
            axis_mode == "Manual"
            and count_axis_max is not None
        ):
            count_axis_settings[
                "range"
            ] = [
                0,
                count_axis_max,
            ]

        figure.update_yaxes(
            **count_axis_settings
        )

    elif has_counts and not has_scores:
        count_axis_settings = {
            "title_text": "Outcome Count",
            "automargin": True,
            "secondary_y": False,
        }

        if (
            axis_mode == "Manual"
            and count_axis_max is not None
        ):
            count_axis_settings[
                "range"
            ] = [
                0,
                count_axis_max,
            ]

        figure.update_yaxes(
            **count_axis_settings
        )

    st.plotly_chart(
        figure,
        width="stretch",
        config=PLOTLY_CONFIG,
    )


def _quality_band(
    value: float,
) -> str:
    """Return an illustrative quality band for 0-to-1 score metrics."""
    if value >= 0.95:
        return "Very strong"
    if value >= 0.85:
        return "Strong"
    if value >= 0.70:
        return "Good"
    if value >= 0.55:
        return "Moderate"
    return "Weak"


def _roc_auc_band(
    value: float,
) -> str:
    """Return an illustrative ROC AUC ranking-quality band."""
    if value >= 0.90:
        return "Excellent"
    if value >= 0.80:
        return "Strong"
    if value >= 0.70:
        return "Good"
    if value >= 0.60:
        return "Fair"
    if value >= 0.50:
        return "Weak"
    return "Below-random ranking"


def _threshold_band(
    value: float,
) -> str:
    """Describe the operating posture implied by a 0-to-1 threshold."""
    if value < 0.25:
        return "Very permissive"
    if value < 0.45:
        return "Lower threshold"
    if value <= 0.65:
        return "Mid-range threshold"
    if value <= 0.85:
        return "Higher threshold"
    return "Very conservative"


def _error_share_band(
    share: float,
) -> str:
    """Classify false-positive or false-negative share of evaluated cases."""
    if share <= 0.01:
        return "Very low"
    if share <= 0.05:
        return "Low"
    if share <= 0.10:
        return "Moderate"
    if share <= 0.20:
        return "High"
    return "Very high"


def _case_share_band(
    share: float,
) -> str:
    """Describe the size of a TP or TN share without treating it as quality."""
    if share < 0.01:
        return "Very small"
    if share < 0.05:
        return "Small"
    if share < 0.20:
        return "Moderate"
    if share < 0.50:
        return "Large"
    return "Very large"


def _count_totals_by_model(
    metrics: pd.DataFrame,
) -> dict[str, float]:
    """Calculate total evaluated cases from TP, TN, FP, and FN for each model."""
    if metrics.empty:
        return {}

    count_rows = metrics[
        metrics["metric"].isin(
            {
                "true_positive",
                "true_negative",
                "false_positive",
                "false_negative",
            }
        )
    ].copy()

    if count_rows.empty:
        return {}

    totals = (
        count_rows.groupby(
            "model_name",
            dropna=False,
        )["value"]
        .sum()
    )

    return {
        str(model): float(total)
        for model, total in totals.items()
        if pd.notna(total) and float(total) > 0
    }


def _score_inference(
    metric: str,
    value: float,
) -> tuple[str, str]:
    """Create performance and governance interpretation for score metrics."""
    if metric == "accuracy":
        band = _quality_band(value)
        performance = (
            f"{band} overall correctness ({value:.1%}). "
            "This is the share of evaluated cases classified correctly."
        )
        governance = (
            "Use as a high-level quality indicator alongside Precision, Recall, and "
            "alone in AML because class imbalance can make it look stronger than "
            "the model's ability to detect rare risky cases."
        )
        return performance, governance

    if metric == "precision":
        band = _quality_band(value)
        performance = (
            f"{band} precision ({value:.1%}). Among cases flagged positive, "
            f"about {value:.1%} were correct."
        )
        governance = (
            "Higher Precision generally reduces false-alert workload. Review it "
            "together with Recall because improving Precision can come at the "
            "cost of missing more true risky cases."
        )
        return performance, governance

    if metric == "recall":
        band = _quality_band(value)
        performance = (
            f"{band} recall ({value:.1%}). The model detected about "
            f"{value:.1%} of the positive cases in the evaluation set."
        )
        governance = (
            "Recall is especially important for missed-risk oversight. Lower "
            "Recall implies more false negatives and can justify threshold or "
            "model-review challenge."
        )
        return performance, governance

    if metric == "f1":
        band = _quality_band(value)
        performance = (
            f"{band} Precision–Recall balance ({value:.1%}). This summarizes "
            "how well Precision and Recall are balanced in one score."
        )
        governance = (
            "Use F1 when both false alerts and missed risky cases matter. A strong "
            "F1 is best interpreted together with Precision, Recall, and the "
            "underlying error counts separately."
        )
        return performance, governance

    if metric == "roc_auc":
        band = _roc_auc_band(value)
        performance = (
            f"{band} ranking quality (ROC AUC {value:.3f}). The score reflects "
            "how well higher-risk cases are ranked above lower-risk cases across "
            "possible thresholds."
        )
        governance = (
            "Use ROC AUC to assess ranking separation, then verify that the "
            "chosen operating threshold produces acceptable Precision, Recall, "
            "false-positive, and false-negative outcomes."
        )
        return performance, governance

    if metric == "pr_auc":
        band = _quality_band(value)
        performance = (
            f"{band} Precision–Recall area ({value:.3f}). This summarizes the "
            "Precision–Recall trade-off across thresholds."
        )
        governance = (
            "PR AUC is useful when positive AML cases are rare, but adequacy "
            "should be judged relative to the positive-class prevalence and the "
            "business cost of false positives and false negatives."
        )
        return performance, governance

    if metric == "threshold":
        posture = _threshold_band(value)
        performance = (
            f"{posture} operating cutoff ({value:.3f}). This is a decision "
            "setting that complements the model-quality measures."
        )
        governance = (
            "Review whether this cutoff is justified by the intended AML use "
            "case and whether its resulting Precision, Recall, false-positive, "
            "and false-negative trade-offs remain acceptable."
        )
        return performance, governance

    band = _quality_band(value)
    return (
        f"{band} score ({value:.3f}).",
        "Review this score together with the metric definition, operating "
        "threshold, validation evidence, and error profile.",
    )


def _count_inference(
    metric: str,
    count: float,
    share: float | None,
) -> tuple[str, str]:
    """Create performance and governance interpretation for confusion counts."""
    if share is None:
        return (
            f"{count:,.0f} evaluated cases.",
            "A percentage interpretation is unavailable because the complete "
            "TP/TN/FP/FN denominator could not be derived.",
        )

    share_text = f"{share:.1%}"

    if metric == "false_positive":
        band = _error_share_band(share)
        return (
            f"{band} false-positive burden: {count:,.0f} cases, or {share_text} "
            "of all evaluated cases, were incorrectly flagged positive.",
            (
                f"{band} false-positive share. "
                "Higher values can increase investigator workload and customer "
                "friction, so the threshold and alert-capacity impact should be reviewed."
            ),
        )

    if metric == "false_negative":
        band = _error_share_band(share)
        return (
            f"{band} false-negative burden: {count:,.0f} cases, or {share_text} "
            "of all evaluated cases, were positive cases the model missed.",
            (
                f"{band} missed-risk share. "
                "Higher values are a material AML governance concern because "
                "potentially risky activity may pass without model detection."
            ),
        )

    if metric == "true_positive":
        band = _case_share_band(share)
        return (
            f"{band} true-positive share: {count:,.0f} cases, or {share_text} "
            "of all evaluated cases, were correctly detected positives.",
            (
                "This is a correct-decision count, but its share depends on class "
                "prevalence. Governance review should pair it with Recall and "
                "False Negatives rather than interpreting the count alone."
            ),
        )

    if metric == "true_negative":
        band = _case_share_band(share)
        return (
            f"{band} true-negative share: {count:,.0f} cases, or {share_text} "
            "of all evaluated cases, were correctly identified negatives.",
            (
                "A large true-negative share can be expected in imbalanced AML "
                "data and can inflate overall Accuracy. Review it together with "
                "positive-class detection and error metrics."
            ),
        )

    return (
        f"{count:,.0f} cases ({share_text} of evaluated cases).",
        "Review this count in the context of class prevalence, threshold choice, "
        "and the corresponding error metrics.",
    )


def _format_evidence_value(
    metric: str,
    value: float,
    share: float | None,
) -> str:
    """Format evidence values, adding total-case share for count metrics."""
    if metric in COUNT_METRICS:
        if share is None:
            return f"{value:,.0f}"
        return f"{value:,.0f} ({share:.1%})"

    if float(value).is_integer():
        return f"{int(value):,}"

    return f"{float(value):.4f}".rstrip("0").rstrip(".")


def _build_interpreted_evidence_table(
    metrics: pd.DataFrame,
) -> pd.DataFrame:
    """Build the complete evidence table with rule-based sample inference."""
    if metrics.empty:
        return pd.DataFrame()

    totals = _count_totals_by_model(
        metrics
    )
    rows: list[dict[str, str]] = []

    for _, row in metrics.iterrows():
        model = str(
            row["model_name"]
        )
        metric = str(
            row["metric"]
        )
        value = float(
            row["value"]
        )

        total = totals.get(
            model
        )
        share = (
            value / total
            if (
                metric in COUNT_METRICS
                and total
                and total > 0
            )
            else None
        )

        if metric in COUNT_METRICS:
            performance, governance = _count_inference(
                metric,
                value,
                share,
            )
        else:
            performance, governance = _score_inference(
                metric,
                value,
            )

        rows.append(
            {
                "Model": _model_label(model),
                "Metric": _metric_label(metric),
                "Value": _format_evidence_value(
                    metric,
                    value,
                    share,
                ),
                "Performance Inference": performance,
                "Governance Inference": governance,
            }
        )

    return pd.DataFrame(
        rows
    )


def _render_interpreted_evidence_table(
    frame: pd.DataFrame,
) -> None:
    """Render a full-width, naturally sized interpretation table."""
    if frame.empty:
        st.info(
            "Prepared model evaluation evidence is not available."
        )
        return

    body_rows: list[str] = []

    for _, row in frame.iterrows():
        model = str(
            row["Model"]
        )
        anomaly_style = (
            "background-color:#fff8f0;"
            if "transaction anomaly detector" in model.lower()
            else ""
        )

        body_rows.append(
            "<tr style='" + anomaly_style + "'>"
            f"<td>{escape(model)}</td>"
            f"<td>{escape(str(row['Metric']))}</td>"
            f"<td>{escape(str(row['Value']))}</td>"
            f"<td>{escape(str(row['Performance Inference']))}</td>"
            f"<td>{escape(str(row['Governance Inference']))}</td>"
            "</tr>"
        )

    st.markdown(
        """
        <style>
        .interpreted-evidence-table {
            width: 100%;
            border-collapse: collapse;
            table-layout: fixed;
            font-size: 0.84rem;
            line-height: 1.38;
        }

        .interpreted-evidence-table th,
        .interpreted-evidence-table td {
            border: 1px solid #D9E2DE;
            padding: 8px 9px;
            text-align: left;
            vertical-align: top;
            overflow-wrap: anywhere;
        }

        .interpreted-evidence-table th {
            background-color: #E7F0EC;
            font-weight: 700;
        }

        .interpreted-evidence-table th:nth-child(1),
        .interpreted-evidence-table td:nth-child(1) {
            width: 15%;
        }

        .interpreted-evidence-table th:nth-child(2),
        .interpreted-evidence-table td:nth-child(2) {
            width: 14%;
        }

        .interpreted-evidence-table th:nth-child(3),
        .interpreted-evidence-table td:nth-child(3) {
            width: 11%;
        }

        .interpreted-evidence-table th:nth-child(4),
        .interpreted-evidence-table td:nth-child(4) {
            width: 29%;
        }

        .interpreted-evidence-table th:nth-child(5),
        .interpreted-evidence-table td:nth-child(5) {
            width: 31%;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    table_html = (
        "<table class='interpreted-evidence-table'>"
        "<thead><tr>"
        "<th>Model</th>"
        "<th>Metric</th>"
        "<th>Value</th>"
        "<th>Performance Inference</th>"
        "<th>Governance Inference</th>"
        "</tr></thead>"
        "<tbody>"
        + "".join(body_rows)
        + "</tbody></table>"
    )

    st.markdown(
        table_html,
        unsafe_allow_html=True,
    )


def _prepare_evidence_table(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    """Prepare readable model-metric evidence for display."""
    if frame.empty:
        return frame

    display = frame.copy()
    display["model_name"] = (
        display["model_name"]
        .map(_model_label)
    )
    display["metric"] = (
        display["metric"]
        .map(_metric_label)
    )
    display["value"] = pd.to_numeric(
        display["value"],
        errors="coerce",
    ).round(4)
    display.columns = [
        "Model",
        "Metric",
        "Value",
    ]

    return display


def _style_model_group_rows(
    frame: pd.DataFrame,
):
    """Lightly distinguish Transaction Anomaly Detector rows."""
    def style_row(row: pd.Series) -> list[str]:
        model = str(
            row.get("Model", "")
        ).strip().lower()

        if "transaction anomaly detector" in model:
            style = (
                "background-color: #fff8f0; "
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


def _render_performance_threshold_evidence(
    selected_frame: pd.DataFrame,
    all_metrics: pd.DataFrame,
    selected_score_metrics: list[str],
    selected_count_metrics: list[str],
) -> None:
    """Render chart context, full interpreted evidence, and governance guidance."""
    with st.expander(
        "Model Evaluation and Governance Evidence",
        expanded=False,
    ):
        context_column, boundary_column = st.columns(
            2,
            gap="large",
        )

        with context_column:
            st.markdown("**What the Evidence Table Contains**")
            st.markdown(
                "The table keeps the complete prepared metric set for all three "
                "models, including metrics beyond the current chart selection. "
                "For TP, TN, FP, and FN it also shows each count as a share of the "
                "model's total evaluated confusion-matrix cases."
            )

        with boundary_column:
            st.markdown("**How to Read the Inferences**")
            st.markdown(
                "'Performance Inference' explains the operational meaning of the "
                "prepared value. 'Governance Inference' explains the review question "
                "that value raises. These are portfolio guidance examples; formal "
                "regulatory thresholds or formal model-approval decisions."
            )

        st.markdown(
            "**Model Evaluation and Governance Interpretation**"
        )

        interpreted = _build_interpreted_evidence_table(
            all_metrics
        )
        _render_interpreted_evidence_table(
            interpreted
        )

        st.markdown(
            "<div style='height:12px;'></div>",
            unsafe_allow_html=True,
        )

        performance_column, governance_column = st.columns(
            2,
            gap="large",
        )

        with performance_column:
            st.markdown(
                "**How to Use the Performance Evidence**"
            )
            st.markdown(
                """
- Follow one chart line across all three models to compare the same selected metric consistently.
- Use the Performance Inference column as a sample interpretation of what each prepared value means operationally.
- Accuracy, Precision, Recall, F1, ROC AUC, and PR AUC are interpreted on their 0-to-1 scale, while Decision Threshold is treated as an operating cutoff rather than a quality score.
- TP, TN, FP, and FN are converted to a percentage of the model's total evaluated confusion-matrix cases before an inference is produced.
                """
            )

            st.markdown(
                "**Selected Chart Coverage**"
            )
            st.markdown(
                f"**{len(selected_score_metrics):,}** Performance Score metric"
                f"{'s' if len(selected_score_metrics) != 1 else ''} and "
                f"**{len(selected_count_metrics):,}** Outcome Count metric"
                f"{'s' if len(selected_count_metrics) != 1 else ''} are "
                "currently selected in the chart. The table itself retains the "
                "complete prepared evidence set."
            )

            st.markdown(
                "**Illustrative Performance Bands**"
            )
            st.markdown(
                """
- Most 0-to-1 quality scores use: **Weak < 0.55**, **Moderate 0.55–0.69**, **Good 0.70–0.84**, **Strong 0.85–0.94**, **Very strong ≥ 0.95**.
- ROC AUC uses ranking-specific bands beginning at 0.50 because 0.50 represents random ranking.
- False-positive and false-negative shares use: **Very low ≤ 1%**, **Low >1–5%**, **Moderate >5–10%**, **High >10–20%**, **Very high >20%**.
- TP and TN percentages are described as case-share size rather than automatically treated as good or bad because class prevalence affects those counts.
                """
            )

        with governance_column:
            st.markdown(
                "**How to Use the Governance Evidence**"
            )
            st.markdown(
                """
- Use the Governance Inference column to translate the same performance evidence into questions about threshold suitability, alert burden, missed-risk exposure, validation, limitations, and continued fitness for use.
- Review false positives and false negatives when strong headline scores may hide operationally important errors.
- Treat Accuracy cautiously in imbalanced AML data because a large true-negative population can make overall correctness look stronger than positive-case detection.
- Treat Decision Threshold as a governed operating choice that must be justified by its resulting Precision, Recall, and error trade-offs.
                """
            )

            st.markdown(
                "**Governance Controls**"
            )
            st.markdown(
                """
- Model training remains outside the Streamlit application.
- The app reads prepared evaluation and explanation artifacts.
- Expensive predictions run only after explicit user actions.
- Permanent investigations and audit decisions should be persisted outside `st.session_state`.
- Model versions, thresholds, validation dates, and limitations should be recorded in the model-card files under `docs/model_risk/`.
                """
            )

            st.markdown(
                "**Interpretation Boundary**"
            )
            st.markdown(
                "The generated inferences are deterministic examples intended "
                "to help visitors understand the metrics. Formal "
                "regulatory acceptability, independent model validation, or a "
                "formal governance approval decision."
            )




def _metric_total_for_model(
    metrics: pd.DataFrame,
    model_name: str,
) -> float | None:
    """Return the total represented by TP/TN/FP/FN for one model."""
    if metrics.empty:
        return None

    subset = metrics[
        (metrics["model_name"] == model_name)
        & metrics["metric"].isin(
            (
                "true_negative",
                "false_positive",
                "false_negative",
                "true_positive",
            )
        )
    ]

    if subset.empty:
        return None

    return float(
        pd.to_numeric(
            subset["value"],
            errors="coerce",
        )
        .dropna()
        .sum()
    )


def _integer_or_dash(value: object) -> str:
    try:
        return f"{int(round(float(value))):,}"
    except (TypeError, ValueError):
        return "—"



def _model_metric_value(
    metrics: pd.DataFrame,
    model_name: str,
    metric_name: str,
) -> float | None:
    """Return one numeric metric value for a model."""
    subset = metrics[
        (metrics["model_name"] == model_name)
        & (metrics["metric"] == metric_name)
    ]

    if subset.empty:
        return None

    value = pd.to_numeric(
        subset["value"],
        errors="coerce",
    ).dropna()

    if value.empty:
        return None

    return float(
        value.iloc[0]
    )


def _infer_transaction_test_rows(
    training_rows: int,
) -> int | None:
    """Infer the raw 15% test-row count from the saved 70% training-row count."""
    if training_rows <= 0:
        return None

    approximate_total = training_rows / 0.70
    lower = max(
        int(approximate_total) - 5,
        1,
    )
    upper = int(approximate_total) + 6

    candidates = [
        row_count
        for row_count in range(
            lower,
            upper,
        )
        if int(row_count * 0.70) == training_rows
    ]

    if not candidates:
        return None

    test_counts = {
        row_count - int(row_count * 0.85)
        for row_count in candidates
    }

    if len(test_counts) == 1:
        return int(
            next(iter(test_counts))
        )

    return None


def _green_model_heading(
    title: str,
) -> None:
    """Render a clear model-level heading."""
    st.markdown(
        (
            "<div style='"
            "color:#2F6F5E;"
            "font-size:1.16rem;"
            "font-weight:700;"
            "line-height:1.20;"
            "margin:0.34rem 0 0.24rem 0;"
            "'>"
            f"{escape(title)}"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def _render_model_detail_heading(
    title: str,
) -> None:
    """Render a consistent secondary heading within each model section."""
    st.markdown(
        (
            "<div style='"
            "color:var(--st-text-color);"
            "font-size:0.94rem;"
            "font-weight:700;"
            "line-height:1.18;"
            "margin:0 0 0.18rem 0;"
            "'>"
            f"{escape(title)}"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def _render_wrapped_model_comparison_table(
    comparison: pd.DataFrame,
) -> None:
    """Render the model comparison with wrapped text and no horizontal scrolling."""
    column_widths = {
        "Comparison Area": "13%",
        "Transaction Risk Classifier": "29%",
        "Transaction Anomaly Detector": "29%",
        "Account Risk Model": "29%",
    }

    header_cells = "".join(
        (
            f"<th style='width:{column_widths.get(column, '25%')};'>"
            f"{escape(str(column))}"
            "</th>"
        )
        for column in comparison.columns
    )

    body_rows: list[str] = []

    for _, row in comparison.iterrows():
        cells = "".join(
            (
                "<td>"
                f"{escape(str(row[column]))}"
                "</td>"
            )
            for column in comparison.columns
        )
        body_rows.append(
            f"<tr>{cells}</tr>"
        )

    html = f"""
<style>
.aml-model-comparison-table {{
    width:100%;
    border-collapse:separate;
    border-spacing:0;
    table-layout:fixed;
    border:1px solid #BFD1CA;
    border-radius:0.55rem;
    overflow:hidden;
    font-size:0.84rem;
    line-height:1.34;
}}
.aml-model-comparison-table th {{
    background:#DCE9E4;
    color:#24342F;
    font-weight:600;
    text-align:left;
    vertical-align:top;
    padding:0.48rem 0.52rem;
    border-right:1px solid #BFD1CA;
    border-bottom:1px solid #BFD1CA;
    white-space:normal;
    overflow-wrap:anywhere;
}}
.aml-model-comparison-table td {{
    background:#FFFFFF;
    color:var(--st-text-color);
    text-align:left;
    vertical-align:top;
    padding:0.46rem 0.52rem;
    border-right:1px solid #BFD1CA;
    border-bottom:1px solid #BFD1CA;
    white-space:normal;
    overflow-wrap:anywhere;
}}
.aml-model-comparison-table th:last-child,
.aml-model-comparison-table td:last-child {{
    border-right:none;
}}
.aml-model-comparison-table tbody tr:last-child td {{
    border-bottom:none;
}}
</style>
<table class="aml-model-comparison-table">
    <thead>
        <tr>{header_cells}</tr>
    </thead>
    <tbody>
        {''.join(body_rows)}
    </tbody>
</table>
"""

    st.markdown(
        html,
        unsafe_allow_html=True,
    )


def _render_evaluation_methodology(
    repository: object,
    metrics: pd.DataFrame,
) -> None:
    """Explain training, held-out testing, and outcome counts for each model."""
    quality_report = repository.quality_report()
    registry = repository.model_registry()

    transaction_quality = (
        quality_report.get("transactions", {})
        if isinstance(quality_report, dict)
        else {}
    )
    account_quality = (
        quality_report.get("accounts", {})
        if isinstance(quality_report, dict)
        else {}
    )
    models = (
        registry.get("models", {})
        if isinstance(registry, dict)
        else {}
    )
    transaction_registry = (
        models.get("transaction_classifier", {})
        if isinstance(models, dict)
        else {}
    )
    account_registry = (
        models.get("account_risk_model", {})
        if isinstance(models, dict)
        else {}
    )

    transaction_population_rows = int(
        transaction_registry.get(
            "transaction_population_rows",
            transaction_quality.get(
                "row_count",
                0,
            ),
        )
        or 0
    )
    transaction_development_rows = int(
        transaction_registry.get(
            "transaction_development_sample_rows",
            0,
        )
        or 0
    )
    transaction_training_rows = int(
        transaction_registry.get(
            "transaction_training_sample_rows",
            0,
        )
        or 0
    )
    transaction_validation_rows = int(
        transaction_registry.get(
            "transaction_validation_sample_rows",
            0,
        )
        or 0
    )
    transaction_test_rows = int(
        transaction_registry.get(
            "transaction_test_sample_rows",
            0,
        )
        or 0
    )
    transaction_weighted_test_rows = float(
        transaction_registry.get(
            "transaction_test_weighted_rows",
            0,
        )
        or 0
    )
    anomaly_training_normal_rows = int(
        transaction_registry.get(
            "transaction_anomaly_training_normal_rows",
            0,
        )
        or 0
    )

    if transaction_test_rows <= 0:
        transaction_test_rows = int(
            _infer_transaction_test_rows(
                transaction_training_rows
            )
            or 0
        )

    classifier_weighted_total = (
        _metric_total_for_model(
            metrics,
            "Transaction Risk Classifier",
        )
        or transaction_weighted_test_rows
        or 0.0
    )
    anomaly_weighted_total = (
        _metric_total_for_model(
            metrics,
            "Transaction Anomaly Detector",
        )
        or transaction_weighted_test_rows
        or 0.0
    )
    account_test_total = (
        _metric_total_for_model(
            metrics,
            "Account Risk Model",
        )
        or 0.0
    )

    def metric_value(
        model_name: str,
        metric_name: str,
    ) -> float:
        return float(
            _model_metric_value(
                metrics,
                model_name,
                metric_name,
            )
            or 0.0
        )

    classifier_tn = metric_value(
        "Transaction Risk Classifier",
        "true_negative",
    )
    classifier_fp = metric_value(
        "Transaction Risk Classifier",
        "false_positive",
    )
    classifier_fn = metric_value(
        "Transaction Risk Classifier",
        "false_negative",
    )
    classifier_tp = metric_value(
        "Transaction Risk Classifier",
        "true_positive",
    )

    anomaly_tn = metric_value(
        "Transaction Anomaly Detector",
        "true_negative",
    )
    anomaly_fp = metric_value(
        "Transaction Anomaly Detector",
        "false_positive",
    )
    anomaly_fn = metric_value(
        "Transaction Anomaly Detector",
        "false_negative",
    )
    anomaly_tp = metric_value(
        "Transaction Anomaly Detector",
        "true_positive",
    )

    current_account_rows = int(
        account_registry.get(
            "account_source_rows",
            account_quality.get(
                "row_count",
                0,
            ),
        )
        or 0
    )
    account_training_rows = int(
        account_registry.get(
            "account_training_rows",
            0,
        )
        or 0
    )
    account_validation_rows = int(
        account_registry.get(
            "account_validation_rows",
            0,
        )
        or 0
    )
    account_test_rows = int(
        account_registry.get(
            "account_test_rows",
            0,
        )
        or 0
    )

    if account_test_rows <= 0 and account_test_total > 0:
        account_test_rows = int(
            round(account_test_total)
        )

    account_tn = metric_value(
        "Account Risk Model",
        "true_negative",
    )
    account_fp = metric_value(
        "Account Risk Model",
        "false_positive",
    )
    account_fn = metric_value(
        "Account Risk Model",
        "false_negative",
    )
    account_tp = metric_value(
        "Account Risk Model",
        "true_positive",
    )

    st.markdown(
        """
<div style="
    color:#2F6F5E;
    font-size:1.20rem;
    font-weight:700;
    line-height:1.20;
    margin:0.10rem 0 0.32rem 0;
">
Model Training and Evaluation Scope
</div>
        """,
        unsafe_allow_html=True,
    )

    _green_model_heading(
        "Transaction Risk Classifier"
    )

    classifier_left, classifier_right = st.columns(
        2,
        gap="large",
    )

    with classifier_left:
        _render_model_detail_heading(
            "Training and Test Data"
        )
        st.markdown(
            f"The current model build starts from **{transaction_population_rows:,} "
            "prepared transaction rows**. The model-development sample contains "
            f"**{transaction_development_rows:,} rows** after retaining every "
            "**source-labelled positive transaction** and a **deterministic 4% "
            "sample of negative transactions**."
        )
        st.markdown(
            f"The development sample is ordered by timestamp and divided into "
            f"**{transaction_training_rows:,} training rows**, "
            f"**{transaction_validation_rows:,} validation rows**, and "
            f"**{transaction_test_rows:,} held-out test rows**. This implements the "
            "**70% training / 15% validation / 15% test** design."
        )
        st.markdown(
            "The validation split selects the classification threshold. Accuracy, "
            "Precision, Recall, F1, ROC AUC, PR AUC, and the confusion-matrix results "
            "are then calculated from the held-out test data."
        )

    with classifier_right:
        _render_model_detail_heading(
            "Evaluation Results and Outcome Counts"
        )
        st.markdown(
            f"The raw held-out test DataFrame contains **{transaction_test_rows:,} "
            "sampled transaction rows**. Negative test rows carry **sample weights** "
            "so the sampled negatives represent the much larger negative population "
            "from which the deterministic 4% sample was drawn."
        )
        st.markdown(
            f"After weighting, **TP + TN + FP + FN = "
            f"{classifier_weighted_total:,.0f} weighted test cases**. This is why the "
            "confusion-matrix total is much larger than the physical "
            f"{transaction_test_rows:,}-row test DataFrame."
        )
        st.markdown(
            f"The weighted classifier outcomes are approximately "
            f"**TN {classifier_tn:,.0f}**, **FP {classifier_fp:,.0f}**, "
            f"**FN {classifier_fn:,.0f}**, and **TP {classifier_tp:,.0f}**."
        )
        st.markdown(
            "Each classifier point in the comparison chart reads the complete "
            "prepared held-out test metric generated during this model build."
        )

    st.divider()

    _green_model_heading(
        "Transaction Anomaly Detector"
    )

    anomaly_left, anomaly_right = st.columns(
        2,
        gap="large",
    )

    with anomaly_left:
        _render_model_detail_heading(
            "Training and Test Data"
        )
        st.markdown(
            f"The anomaly detector uses the same **{transaction_development_rows:,}-row "
            "transaction development sample** and the same chronological "
            "**70% / 15% / 15% split** used by the classifier."
        )
        st.markdown(
            f"Isolation Forest training uses normal transactions from the "
            f"**{transaction_training_rows:,}-row training partition**, with the "
            f"normal training set capped at **{anomaly_training_normal_rows:,} rows** "
            "for resource-efficient fitting."
        )
        st.markdown(
            f"Evaluation uses the same **{transaction_test_rows:,} raw held-out test "
            "rows**. Historical laundering labels provide the evaluation reference "
            "for Accuracy, Precision, Recall, F1, ROC AUC, PR AUC, and outcome counts."
        )

    with anomaly_right:
        _render_model_detail_heading(
            "Evaluation Results and Outcome Counts"
        )
        st.markdown(
            f"The anomaly evaluation applies the same transaction sample weights, "
            f"giving approximately **{anomaly_weighted_total:,.0f} weighted test "
            "cases** represented by TP + TN + FP + FN."
        )
        st.markdown(
            f"The weighted anomaly-detector outcomes are approximately "
            f"**TN {anomaly_tn:,.0f}**, **FP {anomaly_fp:,.0f}**, "
            f"**FN {anomaly_fn:,.0f}**, and **TP {anomaly_tp:,.0f}**."
        )
        st.markdown(
            "The weighted evaluation population is the same as the classifier's "
            "because both transaction models use the same held-out transaction set "
            "and weighting framework; their outcome distributions differ according "
            "to each model's predictions."
        )
        st.markdown(
            "Each anomaly-detector point in the comparison chart reads the complete "
            "prepared held-out test metric generated during this model build."
        )

    st.divider()

    _green_model_heading(
        "Account Risk Model"
    )

    account_left, account_right = st.columns(
        2,
        gap="large",
    )

    with account_left:
        _render_model_detail_heading(
            "Training and Test Data"
        )
        st.markdown(
            f"The account model uses the prepared account table containing "
            f"**{current_account_rows:,} account rows**."
        )
        st.markdown(
            f"A stratified split creates **{account_training_rows:,} training rows**, "
            f"**{account_validation_rows:,} validation rows**, and "
            f"**{account_test_rows:,} held-out test rows**, following the "
            "**70% training / 15% validation / 15% test** design while preserving "
            "representation of both target classes."
        )
        st.markdown(
            "The validation split selects the account decision threshold. The "
            "displayed performance metrics are then calculated from the held-out "
            "account test set."
        )

    with account_right:
        _render_model_detail_heading(
            "Evaluation Results and Outcome Counts"
        )
        st.markdown(
            f"For the Account Risk Model, **TP + TN + FP + FN = "
            f"{account_test_total:,.0f} test accounts**. These counts correspond "
            "directly to the held-out account rows because the account evaluation "
            "uses the complete stratified account split."
        )
        st.markdown(
            f"The account outcomes are **TN {account_tn:,.0f}**, "
            f"**FP {account_fp:,.0f}**, **FN {account_fn:,.0f}**, and "
            f"**TP {account_tp:,.0f}**."
        )
        st.markdown(
            "Each account-model point in the comparison chart reads the complete "
            "held-out account test metric generated during this model build."
        )


def _render_guide_subheading(
    title: str,
) -> None:
    """Render a consistent green guide subsection heading."""
    st.markdown(
        (
            "<div style='"
            "color:#2F6F5E;"
            "font-size:1.04rem;"
            "font-weight:700;"
            "line-height:1.18;"
            "margin:0.34rem 0 0.18rem 0;"
            "'>"
            f"{escape(title)}"
            "</div>"
        ),
        unsafe_allow_html=True,
    )


def _render_page_overview_guide(
    repository: object,
    metrics: pd.DataFrame,
) -> None:
    """Explain model evaluation, comparison, governance, and evidence scope."""
    with st.expander(
        "Performance and Governance Guide",
        expanded=False,
    ):
        _render_evaluation_methodology(
            repository,
            metrics,
        )

        st.divider()

        left_column, right_column = st.columns(
            2,
            gap="large",
        )

        with left_column:
            _render_guide_subheading("Model Performance Comparison")
            st.markdown(
                "The chart places the **same selected metric** across the three "
                "fitted AML models so their prepared evaluation results can be "
                "compared on one view."
            )

            _render_guide_subheading("Performance Scores (0–1)")
            st.markdown(
                "Accuracy, Precision, Recall, F1, ROC AUC, PR AUC, and Decision "
                "Threshold use a **0-to-1 scale**. Accuracy, Precision, and Recall "
                "are selected by default."
            )

            _render_guide_subheading("Outcome Counts")
            st.markdown(
                "True Negatives, False Positives, False Negatives, and True "
                "Positives are **counts**. Transaction-model counts represent "
                "**sample-weighted held-out test cases**. Account-model counts "
                "represent **literal held-out account rows**."
            )

        with right_column:
            _render_guide_subheading("Governance Review")
            st.markdown(
                "**Governance uses the same prepared performance evidence** and "
                "reviews thresholds, false alerts, missed cases, model limitations, "
                "validation evidence, and continued fitness for the intended AML use."
            )

            _render_guide_subheading("Evidence Table")
            st.markdown(
                "The evidence expander below the chart contains the complete "
                "prepared metric set. **Performance Inference** explains the "
                "operational meaning of a value, while **Governance Inference** "
                "identifies the control, challenge, or monitoring consideration "
                "associated with that same result."
            )

            _render_guide_subheading("Interpretation Boundary")
            st.markdown(
                "The inference bands provide transparent portfolio guidance. "
                "Formal regulatory thresholds, independent validation conclusions, "
                "and model-approval decisions require their own governed review process."
            )

        st.markdown(
            (
                "<div style='color:#2F6F5E;font-size:1.10rem;font-weight:700;"
                "margin:0.38rem 0 0.22rem 0;'>"
                "Model Comparison at a Glance"
                "</div>"
            ),
            unsafe_allow_html=True,
        )

        comparison = pd.DataFrame(
            [
                {
                    "Comparison Area": "Primary Purpose",
                    "Transaction Risk Classifier": (
                        "Identify transactions that resemble labelled AML-risk patterns."
                    ),
                    "Transaction Anomaly Detector": (
                        "Identify transactions with unusual behaviour relative to learned normal activity."
                    ),
                    "Account Risk Model": (
                        "Identify accounts with sustained or concentrated risk behaviour across transactions."
                    ),
                },
                {
                    "Comparison Area": "Analytical Focus",
                    "Transaction Risk Classifier": (
                        "One transaction compared with known labelled patterns."
                    ),
                    "Transaction Anomaly Detector": (
                        "One transaction compared with learned normal behaviour."
                    ),
                    "Account Risk Model": (
                        "Aggregated account behaviour across many transactions."
                    ),
                },
                {
                    "Comparison Area": "Main Output",
                    "Transaction Risk Classifier": (
                        "Classification score, predicted label, and risk band."
                    ),
                    "Transaction Anomaly Detector": (
                        "Anomaly score and anomaly interpretation."
                    ),
                    "Account Risk Model": (
                        "Account score, review label, and risk band."
                    ),
                },
                {
                    "Comparison Area": "Operational Use",
                    "Transaction Risk Classifier": (
                        "Prioritizes transactions that resemble known AML patterns."
                    ),
                    "Transaction Anomaly Detector": (
                        "Surfaces unusual behaviour beyond labelled-pattern detection."
                    ),
                    "Account Risk Model": (
                        "Prioritizes accounts whose behaviour develops across many transactions."
                    ),
                },
                {
                    "Comparison Area": "Evaluation Evidence",
                    "Transaction Risk Classifier": (
                        "Held-out transaction test metrics with weighted outcome counts."
                    ),
                    "Transaction Anomaly Detector": (
                        "Same held-out transaction test framework with weighted outcome counts."
                    ),
                    "Account Risk Model": (
                        "Held-out account test metrics with literal account outcome counts."
                    ),
                },
                {
                    "Comparison Area": "Governance Focus",
                    "Transaction Risk Classifier": (
                        "Threshold selection, false alerts, missed cases, validation, and fitness for use."
                    ),
                    "Transaction Anomaly Detector": (
                        "Anomaly threshold, unusual-pattern coverage, false alerts, validation, and fitness for use."
                    ),
                    "Account Risk Model": (
                        "Account threshold, false alerts, missed accounts, validation, and fitness for use."
                    ),
                },
            ]
        )

        _render_wrapped_model_comparison_table(
            comparison
        )




def render() -> None:
    repository = get_repository()

    raw_metrics = repository.model_metrics()
    metrics = _normalized_metrics(
        raw_metrics
    )

    compact_page_header(
        "Governance and Architecture",
        "Model Performance and Governance",
    )

    _render_page_overview_guide(
        repository,
        metrics,
    )

    if metrics.empty:
        st.info(
            "No compatible prepared model-metrics file was found. Add one of "
            "the candidate files listed in configs/app_settings.json."
        )
        return

    label_column, selector_column = st.columns(
        [1.05, 7.95],
        gap="medium",
        vertical_alignment="center",
    )

    with label_column:
        st.markdown(
            "Select Metrics"
        )

    with selector_column:
        with st.expander(
            "Metric Selection",
            expanded=False,
        ):
            (
                selected_score_metrics,
                selected_count_metrics,
                axis_mode,
                score_axis_max,
                count_axis_max,
            ) = _render_metric_selection(
                metrics
            )


    selected_metrics = (
        selected_score_metrics
        + selected_count_metrics
    )

    if not selected_metrics:
        st.info(
            "Select at least one Performance Score or Outcome Count metric "
            "to display model comparison evidence."
        )
        return

    selected = metrics[
        metrics["metric"].isin(
            selected_metrics
        )
    ].copy()

    _render_multiline_chart(
        selected,
        selected_score_metrics,
        selected_count_metrics,
        title="Model Performance Comparison",
        axis_mode=axis_mode,
        score_axis_max=score_axis_max,
        count_axis_max=count_axis_max,
    )

    st.caption(
        "Evaluation scope: each chart point uses the complete prepared held-out "
        "test metric for that model. Transaction outcome counts are sample-weighted "
        "held-out test estimates, while Account Risk Model outcome counts are "
        "literal held-out account rows."
    )

    _render_performance_threshold_evidence(
        selected,
        metrics,
        selected_score_metrics,
        selected_count_metrics,
    )


if __name__ == "__main__":
    render()
