from __future__ import annotations

import altair as alt
import streamlit as st

from apps.streamlit_app.components.filters import render_transaction_filter_form
from apps.streamlit_app.components.layout import render_missing_data
from apps.streamlit_app.pages.page_presentation import (
    compact_page_header,
    render_chart_evidence,
    render_page_guide,
)
from apps.streamlit_app.services.data_service import get_repository


LAUNDERING_LINE_COLOR = "#B76565"


def _render_bar_chart(
    frame,
    *,
    x: str,
    y: str,
    title: str,
    x_label: str,
    y_label: str,
    color: str,
    bar_width: int,
    chart_height: int,
    caption: str,
    horizontal: bool = False,
    multiline_x_labels: bool = False,
) -> None:
    """Render one locally styled bar chart without changing shared files."""
    file_name = (
        "transaction_pattern_"
        + "".join(
            character.lower() if character.isalnum() else "_"
            for character in title
        ).strip("_")
    )

    if frame is None or frame.empty:
        st.info("No chart data are available for the active filters.")
        render_chart_evidence(
            frame,
            caption=caption,
            file_name=file_name,
            expander_label="Chart Guide and Source Records",
            show_download_button=False,
            single_column=True,
        )
        return

    chart_columns = [x, y]

    if "laundering_count" in frame.columns and "laundering_count" not in chart_columns:
        chart_columns.append("laundering_count")

    chart_frame = frame[chart_columns].dropna(subset=[x, y]).copy()

    if chart_frame.empty:
        st.info("No chart data are available for the active filters.")
        render_chart_evidence(
            chart_frame,
            caption=caption,
            file_name=file_name,
            expander_label="Chart Guide and Source Records",
            show_download_button=False,
            single_column=True,
        )
        return

    if horizontal:
        bar_chart = (
            alt.Chart(chart_frame)
            .mark_bar(
                size=bar_width,
                color=color,
                cursor="default",
            )
            .encode(
                x=alt.X(
                    y,
                    type="quantitative",
                    title=x_label,
                    axis=alt.Axis(
                        format="~s",
                        labelAngle=0,
                        labelFontSize=10,
                        labelPadding=6,
                        titlePadding=12,
                        labels=True,
                        ticks=True,
                        domain=True,
                        grid=True,
                    ),
                ),
                y=alt.Y(
                    x,
                    type="nominal",
                    title=y_label,
                    sort=None,
                    axis=alt.Axis(
                        labelAngle=0,
                        labelLimit=260,
                        labelPadding=7,
                        labelFontSize=9,
                        labelOverlap=False,
                        titlePadding=12,
                        labels=True,
                        ticks=True,
                        domain=True,
                    ),
                ),
                tooltip=[
                    alt.Tooltip(x, type="nominal", title=y_label),
                    alt.Tooltip(
                        y,
                        type="quantitative",
                        title=x_label,
                        format=",.0f",
                    ),
                ],
            )
        )
    else:
        bar_chart = (
            alt.Chart(chart_frame)
            .mark_bar(
                size=bar_width,
                color=color,
                cursor="default",
            )
            .encode(
                x=alt.X(
                    x,
                    type="ordinal",
                    title=x_label,
                    sort=None,
                    axis=alt.Axis(
                        labelAngle=0,
                        labelOverlap=False,
                        labelFontSize=9,
                        labelLimit=140,
                        labelPadding=7,
                        titlePadding=12,
                        labels=True,
                        ticks=True,
                        domain=True,
                        grid=False,
                        labelExpr=(
                            "["
                            "split(datum.label, ' → ')[0], "
                            "'→', "
                            "split(datum.label, ' → ')[1]"
                            "]"
                            if multiline_x_labels
                            else "datum.label"
                        ),
                    ),
                ),
                y=alt.Y(
                    y,
                    type="quantitative",
                    title=y_label,
                    axis=alt.Axis(
                        format="~s",
                        labelAngle=0,
                        labelFontSize=10,
                        labelPadding=6,
                        titlePadding=12,
                        labels=True,
                        ticks=True,
                        domain=True,
                        grid=True,
                    ),
                ),
                tooltip=[
                    alt.Tooltip(x, type="ordinal", title=x_label),
                    alt.Tooltip(
                        y,
                        type="quantitative",
                        title=y_label,
                        format=",.0f",
                    ),
                ],
            )
        )

    chart = bar_chart

    if "laundering_count" in chart_frame.columns:
        line_base = (
            alt.Chart(chart_frame)
            .mark_line(
                point=alt.OverlayMarkDef(
                    filled=True,
                    fill=LAUNDERING_LINE_COLOR,
                    stroke=LAUNDERING_LINE_COLOR,
                    size=32,
                ),
                strokeWidth=2,
                color=LAUNDERING_LINE_COLOR,
            )
        )

        if horizontal:
            laundering_line = line_base.encode(
                x=alt.X(
                    "laundering_count:Q",
                    title="Laundering Count",
                    axis=alt.Axis(
                        orient="top",
                        format="~s",
                        grid=False,
                        labelFontSize=9,
                        titleFontSize=10,
                        titlePadding=6,
                        labels=True,
                        ticks=True,
                        domain=True,
                    ),
                ),
                y=alt.Y(
                    x,
                    type="nominal",
                    title=y_label,
                    sort=None,
                    axis=alt.Axis(
                        labelAngle=0,
                        labelLimit=260,
                        labelPadding=7,
                        labelFontSize=9,
                        labelOverlap=False,
                        titlePadding=12,
                        labels=True,
                        ticks=True,
                        domain=True,
                    ),
                ),
                tooltip=[
                    alt.Tooltip(x, type="nominal", title=y_label),
                    alt.Tooltip(
                        "laundering_count:Q",
                        title="Laundering Count",
                        format=",.0f",
                    ),
                ],
            )
            chart = (bar_chart + laundering_line).resolve_scale(
                x="independent"
            )
        elif y == "laundering_count":
            laundering_line = line_base.encode(
                x=alt.X(
                    x,
                    type="ordinal",
                    title=x_label,
                    sort=None,
                    axis=alt.Axis(
                        labelAngle=0,
                        labelOverlap=False,
                        labelFontSize=9,
                        labelLimit=140,
                        labelPadding=7,
                        titlePadding=12,
                        labels=True,
                        ticks=True,
                        domain=True,
                        grid=False,
                        labelExpr=(
                            "["
                            "split(datum.label, ' → ')[0], "
                            "'→', "
                            "split(datum.label, ' → ')[1]"
                            "]"
                            if multiline_x_labels
                            else "datum.label"
                        ),
                    ),
                ),
                y=alt.Y(
                    "laundering_count:Q",
                    title=y_label,
                    axis=alt.Axis(
                        format="~s",
                        labelAngle=0,
                        labelFontSize=10,
                        labelPadding=6,
                        titlePadding=12,
                        labels=True,
                        ticks=True,
                        domain=True,
                        grid=True,
                    ),
                ),
                tooltip=[
                    alt.Tooltip(x, type="ordinal", title=x_label),
                    alt.Tooltip(
                        "laundering_count:Q",
                        title="Laundering Count",
                        format=",.0f",
                    ),
                ],
            )
            chart = bar_chart + laundering_line
        else:
            laundering_line = line_base.encode(
                x=alt.X(
                    x,
                    type="ordinal",
                    title=x_label,
                    sort=None,
                    axis=alt.Axis(
                        labelAngle=0,
                        labelOverlap=False,
                        labelFontSize=9,
                        labelLimit=140,
                        labelPadding=7,
                        titlePadding=12,
                        labels=True,
                        ticks=True,
                        domain=True,
                        grid=False,
                        labelExpr=(
                            "["
                            "split(datum.label, ' → ')[0], "
                            "'→', "
                            "split(datum.label, ' → ')[1]"
                            "]"
                            if multiline_x_labels
                            else "datum.label"
                        ),
                    ),
                ),
                y=alt.Y(
                    "laundering_count:Q",
                    title="Laundering Count",
                    axis=alt.Axis(
                        orient="right",
                        format="~s",
                        grid=False,
                        labelFontSize=9,
                        titleFontSize=10,
                        labels=True,
                        ticks=True,
                        domain=True,
                    ),
                ),
                tooltip=[
                    alt.Tooltip(x, type="ordinal", title=x_label),
                    alt.Tooltip(
                        "laundering_count:Q",
                        title="Laundering Count",
                        format=",.0f",
                    ),
                ],
            )
            chart = (bar_chart + laundering_line).resolve_scale(
                y="independent"
            )

    chart = (
        chart.properties(
            height=chart_height,
        )
        .configure_axis(
            labelFontSize=12,
            titleFontSize=13,
            titlePadding=10,
        )
        .configure_view(strokeOpacity=0)
    )

    title_column, legend_column = st.columns(
        [3.4, 1.6],
        gap="small",
        vertical_alignment="center",
    )

    with title_column:
        st.markdown(
            (
                "<div style='font-size:16px; font-weight:600; "
                "margin:0 0 6px 0; line-height:1.35;'>"
                f"{title}</div>"
            ),
            unsafe_allow_html=True,
        )

    with legend_column:
        if "laundering_count" in chart_frame.columns:
            st.markdown(
                (
                    "<div style='display:flex; justify-content:flex-end; "
                    "align-items:center; gap:5px; margin:0 0 6px 0; "
                    "font-size:10px; line-height:1.15; white-space:nowrap;'>"
                    f"<span style='color:{LAUNDERING_LINE_COLOR}; "
                    "font-size:12px;'>—●—</span>"
                    "<span>Laundering Count</span></div>"
                ),
                unsafe_allow_html=True,
            )

    st.altair_chart(chart, width="stretch")
    render_chart_evidence(
        chart_frame,
        caption=caption,
        file_name=file_name,
        table_height=220,
        expander_label="Chart Guide and Source Records",
        show_download_button=False,
        single_column=True,
    )


def render() -> None:
    repository = get_repository()

    compact_page_header("Data Analysis", "Transaction Pattern Analysis")

    render_page_guide(
        "Explore Overall Transaction Patterns",
        "Explore transaction volume, payment-format activity, timing "
        "behaviour, and currency-flow patterns without invoking predictive "
        "models.",
        (
            "Transaction volume across amount bands and payment formats, "
            "with laundering-count context overlaid on each chart.",
            "Hourly and weekday behaviour patterns with laundering-count "
            "context.",
            "Currency-pair transaction activity in a dedicated full-width "
            "chart for clearer corridor comparison.",
        ),
    )

    if not repository.health().transactions_found:
        render_missing_data(
            "Prepared transactions are not available.",
            "data/processed/aml_transactions.parquet",
        )

    filters = render_transaction_filter_form(repository, "transaction_patterns")
    view = st.radio(
        "Pattern analysis view",
        (
            "Volume and Payment Patterns",
            "Timing Patterns",
            "Currency Patterns",
        ),
        horizontal=True,
        label_visibility="collapsed",
    )
    st.markdown(
        "<div style='height:10px;'></div>",
        unsafe_allow_html=True,
    )  # custom spacer

    if view == "Volume and Payment Patterns":
        amount_data = repository.transaction_pattern_data(
            "Volume And Value",
            filters,
        )
        payment_data = repository.transaction_pattern_data(
            "Payment And Currency Patterns",
            filters,
        )

        left, right = st.columns(2)

        with left:
            _render_bar_chart(
                amount_data.get("Amount Bands"),
                x="amount_band",
                y="transaction_count",
                title="Transaction Count by Amount Band",
                x_label="Transaction Amount Band",
                y_label="Transaction Count",
                color="#7FA8C9",
                bar_width=40,
                chart_height=410,
                caption=(
                    "Transaction volume is grouped into amount bands so the "
                    "largest operational concentrations are immediately "
                    "visible. The laundering-count line adds labelled-risk "
                    "context for the same amount bands and helps identify "
                    "where deeper AML pattern review should begin."
                ),
            )

        with right:
            _render_bar_chart(
                payment_data.get("Payment Formats"),
                x="category",
                y="transaction_count",
                title="Transaction Count by Payment Format",
                x_label="Payment Format",
                y_label="Transaction Count",
                color="#6F9FA0",
                bar_width=40,
                chart_height=410,
                caption=(
                    "Payment-format usage compares transaction volume across "
                    "the available channels. The laundering-count line shows "
                    "labelled activity for those same formats so high-volume "
                    "channels can be compared with their AML-labelled "
                    "transaction exposure."
                ),
            )

    elif view == "Timing Patterns":
        data = repository.transaction_pattern_data(
            "Timing Patterns",
            filters,
        )
        left, right = st.columns(2)

        with left:
            _render_bar_chart(
                data.get("Hourly"),
                x="hour",
                y="transaction_count",
                title="Transaction Count by Hour of Day",
                x_label="Hour of Day",
                y_label="Transaction Count",
                color="#6F8FA8",
                bar_width=14,
                chart_height=410,
                caption=(
                    "Hourly activity reveals when filtered transactions are "
                    "most concentrated. The laundering-count line adds "
                    "labelled-risk context to help identify unusual peaks, "
                    "off-hours activity, and time windows for deeper review."
                ),
            )

        with right:
            _render_bar_chart(
                data.get("Weekday"),
                x="weekday",
                y="transaction_count",
                title="Transaction Count by Day of Week",
                x_label="Day of Week",
                y_label="Transaction Count",
                color="#9C8AB8",
                bar_width=40,
                chart_height=410,
                caption=(
                    "The weekday profile compares transaction activity across "
                    "the operating week. The laundering-count line adds "
                    "labelled-risk context so weekday and weekend activity can "
                    "be compared for unusual scheduling patterns."
                ),
            )

    else:
        data = repository.transaction_pattern_data(
            "Payment And Currency Patterns",
            filters,
        )
        frame = data.get("Currency Pairs")

        if frame is not None:
            frame = frame.sort_values(
                "transaction_count",
                ascending=False,
            )

        _render_bar_chart(
            frame,
            x="category",
            y="transaction_count",
            title="Transaction Count by Currency Pair",
            x_label="Payment-to-Receiving Currency Pair",
            y_label="Transaction Count",
            color="#6F9FB3",
            bar_width=28,
            chart_height=460,
            caption=(
                "Each vertical bar represents one payment-to-receiving "
                "currency pair and shows its transaction count in the current "
                "filtered view. The laundering-count line adds labelled-risk "
                "context for the same currency corridors. The chart uses the "
                "full page width and keeps currency-pair labels horizontal, "
                "showing the payment currency, direction arrow, and receiving "
                "currency on separate lines for readability."
            ),
            multiline_x_labels=True,
        )
