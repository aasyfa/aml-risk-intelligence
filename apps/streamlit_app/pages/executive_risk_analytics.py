from __future__ import annotations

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
    render_chart_evidence,
)
from apps.streamlit_app.services.data_service import get_repository


COMPACT_CHART_HEIGHT = 340
WIDE_CHART_HEIGHT = 350
LINE_CHART_COLOR = "#4C54BC"
PAYMENT_FORMAT_BAR_COLOR = "#418875"
PAYMENT_FORMAT_BAR_WIDTH = 0.55
SOURCE_BANK_BAR_COLOR = "#438BAE"
SOURCE_BANK_BAR_WIDTH = 0.50
TRANSACTION_VOLUME_BAR_COLOR = "#4F7FA1"
LAUNDERING_LINE_COLOR = "#B76565"
PAYMENT_FORMAT_PIE_COLOURS = [
    "#5A60B9",
    "#D1614E",
    "#51C5A6",
    "#9C6BD0",
    "#E4A06D",
    "#62BFCF",
    "#E06B8C",
    "#B1D28F",
]

PLOTLY_CONFIG = {
    "displaylogo": False,
    "responsive": True,
}


def _apply_compact_layout(
    figure: object,
    height: int,
) -> None:
    """Reduce vertical chart space while keeping titles readable."""
    figure.update_layout(
        height=height,
        margin={
            "l": 10,
            "r": 10,
            "t": 38,
            "b": 8,
        },
        title={
            "x": 0.01,
            "xanchor": "left",
            "y": 0.985,
            "yanchor": "top",
            "pad": {
                "b": 0,
                "l": 0,
                "r": 0,
                "t": 0,
            },
        },
    )


def _render_line_chart(
    frame: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    y_label: str,
    height: int = COMPACT_CHART_HEIGHT,
) -> None:
    """Render a compact line chart directly within this page file."""
    if frame.empty or x not in frame or y not in frame:
        st.info("No chart data is available for the selected view.")
        return

    import plotly.express as px

    figure = px.line(
        frame,
        x=x,
        y=y,
        markers=True,
        labels={x: "", y: y_label},
        title=title,
        render_mode="svg",
    )
    figure.update_traces(
        line={"color": LINE_CHART_COLOR},
        marker={"color": LINE_CHART_COLOR},
    )
    _apply_compact_layout(figure, height)

    st.plotly_chart(
        figure,
        width="stretch",
        config=PLOTLY_CONFIG,
    )



def _render_risk_trends_chart(
    frame: pd.DataFrame,
    height: int = COMPACT_CHART_HEIGHT,
) -> None:
    """Render transaction volume and labelled laundering activity together."""
    required_columns = {
        "period",
        "transaction_count",
        "laundering_count",
    }

    if frame.empty or not required_columns.issubset(frame.columns):
        st.info("No chart data is available for the selected view.")
        return

    from plotly.subplots import make_subplots
    import plotly.graph_objects as go

    figure = make_subplots(
        specs=[[{"secondary_y": True}]],
    )

    figure.add_trace(
        go.Bar(
            x=frame["period"],
            y=frame["transaction_count"],
            name="Transaction Volume",
            marker_color=TRANSACTION_VOLUME_BAR_COLOR,
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Transactions: %{y:,.0f}"
                "<extra></extra>"
            ),
        ),
        secondary_y=False,
    )

    figure.add_trace(
        go.Scatter(
            x=frame["period"],
            y=frame["laundering_count"],
            name="Labelled Laundering Activity",
            mode="lines+markers",
            line={
                "color": LAUNDERING_LINE_COLOR,
                "width": 2.2,
            },
            marker={
                "color": LAUNDERING_LINE_COLOR,
                "size": 6,
            },
            hovertemplate=(
                "<b>%{x}</b><br>"
                "Labelled Transactions: %{y:,.0f}"
                "<extra></extra>"
            ),
        ),
        secondary_y=True,
    )

    figure.update_layout(
        title={
            "text": (
                "Transaction Volume and Labelled Laundering Activity "
                "Over Time"
            ),
            "x": 0.01,
            "xanchor": "left",
            "y": 0.985,
            "yanchor": "top",
        },
        height=height,
        margin={
            "l": 10,
            "r": 10,
            "t": 48,
            "b": 8,
        },
        legend={
            "orientation": "h",
            "x": 1.0,
            "xanchor": "right",
            "y": 1.08,
            "yanchor": "bottom",
            "font": {"size": 10},
        },
        bargap=0.52,
    )

    figure.update_xaxes(
        title_text="Date",
        showticklabels=True,
        ticks="outside",
        showgrid=False,
    )
    figure.update_yaxes(
        title_text="Transactions",
        rangemode="tozero",
        showticklabels=True,
        ticks="outside",
        showgrid=True,
        secondary_y=False,
    )
    figure.update_yaxes(
        title_text="Labelled Transactions",
        rangemode="tozero",
        showticklabels=True,
        ticks="outside",
        showgrid=False,
        secondary_y=True,
    )

    st.plotly_chart(
        figure,
        width="stretch",
        config=PLOTLY_CONFIG,
    )

def _render_bar_chart(
    frame: pd.DataFrame,
    x: str,
    y: str,
    title: str,
    x_label: str = "",
    y_label: str = "",
    horizontal: bool = False,
    height: int = COMPACT_CHART_HEIGHT,
) -> None:
    """Render a compact bar chart directly within this page file."""
    if frame.empty or x not in frame or y not in frame:
        st.info("No chart data is available for the selected view.")
        return

    import plotly.express as px

    if horizontal:
        figure = px.bar(
            frame,
            x=y,
            y=x,
            orientation="h",
            title=title,
        )
        figure.update_xaxes(title_text=y_label)
        figure.update_yaxes(title_text=x_label)
    else:
        figure = px.bar(
            frame,
            x=x,
            y=y,
            labels={x: x_label, y: y_label},
            title=title,
        )

        figure.update_traces(
            marker_color=PAYMENT_FORMAT_BAR_COLOR,
            width=PAYMENT_FORMAT_BAR_WIDTH,
        )

    if "laundering_count" in frame.columns:
        if horizontal:
            figure.add_scatter(
                x=frame["laundering_count"],
                y=frame[x],
                mode="lines+markers",
                name="Laundering Count",
                line={"color": LAUNDERING_LINE_COLOR, "width": 2},
                marker={"color": LAUNDERING_LINE_COLOR, "size": 6},
                xaxis="x2",
                hovertemplate=(
                    "<b>%{y}</b><br>"
                    "Laundering Count: %{x:,.0f}"
                    "<extra></extra>"
                ),
            )
            figure.update_layout(
                xaxis2={
                    "title": "Laundering Count",
                    "overlaying": "x",
                    "side": "top",
                    "rangemode": "tozero",
                    "showgrid": False,
                }
            )
        else:
            figure.add_scatter(
                x=frame[x],
                y=frame["laundering_count"],
                mode="lines+markers",
                name="Laundering Count",
                line={"color": LAUNDERING_LINE_COLOR, "width": 2},
                marker={"color": LAUNDERING_LINE_COLOR, "size": 6},
                yaxis="y2",
                hovertemplate=(
                    "<b>%{x}</b><br>"
                    "Laundering Count: %{y:,.0f}"
                    "<extra></extra>"
                ),
            )
            figure.update_layout(
                yaxis2={
                    "title": "Laundering Count",
                    "overlaying": "y",
                    "side": "right",
                    "rangemode": "tozero",
                    "showgrid": False,
                }
            )

    _apply_compact_layout(figure, height)

    st.plotly_chart(
        figure,
        width="stretch",
        config=PLOTLY_CONFIG,
    )


def _render_donut_chart(
    frame: pd.DataFrame,
    names: str,
    values: str,
    title: str,
    height: int = COMPACT_CHART_HEIGHT,
) -> None:
    """Render a compact donut chart directly within this page file."""
    if frame.empty or names not in frame or values not in frame:
        st.info("No chart data is available for the selected view.")
        return

    import plotly.express as px

    figure = px.pie(
        frame,
        names=names,
        values=values,
        hole=0.55,
        title=title,
        color_discrete_sequence=PAYMENT_FORMAT_PIE_COLOURS,
    )
    _apply_compact_layout(figure, height)

    st.plotly_chart(
        figure,
        width="stretch",
        config=PLOTLY_CONFIG,
    )


def _render_chart_caption(
    frame: pd.DataFrame,
    text: str,
    file_name: str,
    *,
    single_column: bool = False,
) -> None:
    """Render chart context and source data with width-aware guide layout."""
    render_chart_evidence(
        frame,
        caption=text,
        file_name=file_name,
        table_height=220,
        expander_label="Chart Guide and Source Records",
        show_download_button=False,
        single_column=single_column,
    )


def _render_source_bank_chart(
    frame: pd.DataFrame,
    height: int = WIDE_CHART_HEIGHT,
) -> None:
    """Show one vertical bar for each source-bank identifier."""
    required_columns = {"category", "total_value"}

    if frame.empty or not required_columns.issubset(frame.columns):
        st.info("No source-bank concentration data is available.")
        return

    import plotly.express as px

    display_columns = ["category", "total_value"]

    if "laundering_count" in frame.columns:
        display_columns.append("laundering_count")

    display_frame = (
        frame.loc[:, display_columns]
        .dropna(subset=["category", "total_value"])
        .sort_values("total_value", ascending=False)
        .copy()
    )
    display_frame["source_bank_id"] = (
        display_frame["category"]
        .astype(str)
        .str.replace(r"\.0$", "", regex=True)
    )

    figure = px.bar(
        display_frame,
        x="source_bank_id",
        y="total_value",
        title="Top Source Banks by Transaction Value",
        labels={
            "source_bank_id": "Source Bank ID",
            "total_value": "Total Transaction Value",
        },
    )
    figure.update_traces(
        marker_color=SOURCE_BANK_BAR_COLOR,
        width=SOURCE_BANK_BAR_WIDTH,
        hovertemplate=(
            "<b>Source Bank ID: %{x}</b><br>"
            "Total Transaction Value: $%{y:,.2f}"
            "<extra></extra>"
        ),
    )

    if "laundering_count" in display_frame.columns:
        figure.add_scatter(
            x=display_frame["source_bank_id"],
            y=display_frame["laundering_count"],
            mode="lines+markers",
            name="Laundering Count",
            line={"color": LAUNDERING_LINE_COLOR, "width": 2},
            marker={"color": LAUNDERING_LINE_COLOR, "size": 6},
            yaxis="y2",
            hovertemplate=(
                "<b>Source Bank ID: %{x}</b><br>"
                "Laundering Count: %{y:,.0f}"
                "<extra></extra>"
            ),
        )
        figure.update_layout(
            yaxis2={
                "title": "Laundering Count",
                "overlaying": "y",
                "side": "right",
                "rangemode": "tozero",
                "showgrid": False,
            }
        )
    figure.update_xaxes(
        type="category",
        categoryorder="array",
        categoryarray=display_frame["source_bank_id"].tolist(),
        tickangle=-35,
        title_text="Source Bank ID",
    )
    figure.update_yaxes(
        title_text="Total Transaction Value",
        rangemode="tozero",
    )

    _apply_compact_layout(figure, height)

    st.plotly_chart(
        figure,
        width="stretch",
        config=PLOTLY_CONFIG,
    )


def _render_executive_metrics(
    metrics: tuple[tuple[str, str, object | None], ...],
) -> None:
    """Render seven metrics using widths matched to their content."""
    column_widths = (
        1.15,
        1.45,
        1.45,
        1.15,
        1.15,
        1.25,
        1.40,
    )
    columns = st.columns(
        column_widths,
        gap="small",
    )

    for column, (label, value, delta) in zip(
        columns,
        metrics,
        strict=True,
    ):
        column.metric(
            label=label,
            value=value,
            delta=delta,
        )


def _render_executive_page_guide() -> None:
    """Explain the executive page in two compact columns."""
    with st.expander(
        "Unlock the Portfolio Risk Story",
        expanded=False,
    ):
        left_column, right_column = st.columns(
            2,
            gap="large",
        )

        with left_column:
            st.markdown("**What This Page Shows**")
            st.markdown(
                "This page summarizes the transaction population remaining after "
                "the shared **Analysis Filters** are applied. Use it to understand "
                "source labels, cross-bank activity, time trends, payment formats, "
                "and source-bank concentration."
            )

            st.write("") #spacer
            st.markdown("**How Chart Records Are Selected**")
            st.markdown(
                "Each chart starts from the **filtered transactions** and then aggregates "
                "them by the chart's date/category field. The source table inside "
                "each 'Chart Guide and Source Records' expander contains the **exact aggregated rows** used to draw that chart."
            )

        with right_column:
            st.markdown("**Metric Guide**")
            st.markdown(
                "**Transactions:** Filtered transaction count.  \n"
                "**Total Value:** Combined value of filtered transactions.  \n"
                "**Labelled Transactions:** Transactions carrying the source "
                "laundering label.  \n"
                "**Laundering Rate:** Labelled transactions as a percentage of "
                "filtered transactions.  \n"
                "**Cross-Bank Rate:** Percentage moving between different banks.  \n"
                "**Source Accounts:** Distinct sending accounts.  \n"
                "**Destination Accounts:** Distinct receiving accounts."
            )



def render() -> None:
    repository = get_repository()

    compact_page_header(
        "Data Analysis",
        "Executive Risk Analytics",
    )

    if not repository.health().transactions_found:
        render_missing_data(
            "Prepared transactions are not available.",
            "data/processed/aml_transactions.parquet",
        )

    filters = render_transaction_filter_form(
        repository,
        "executive_risk",
    )
    kpis = repository.executive_kpis(filters)

    _render_executive_metrics(
        (
            (
                "Transactions",
                format_integer(kpis.get("transaction_count")),
                None,
            ),
            (
                "Total Value",
                format_currency(kpis.get("total_value")),
                None,
            ),
            (
                "Labelled Transactions",
                format_integer(kpis.get("laundering_count")),
                None,
            ),
            (
                "Laundering Rate",
                format_percent(kpis.get("laundering_rate")),
                None,
            ),
            (
                "Cross-Bank Rate",
                format_percent(kpis.get("cross_bank_rate")),
                None,
            ),
            (
                "Source Accounts",
                format_integer(kpis.get("source_accounts")),
                None,
            ),
            (
                "Destination Accounts",
                format_integer(kpis.get("destination_accounts")),
                None,
            ),
        )
    )

    _render_executive_page_guide()

    view = st.radio(
        "Executive analysis view",
        (
            "Risk Trends",
            "Portfolio Composition",
            "Concentration Analysis",
        ),
        horizontal=True,
        label_visibility="collapsed",
    )
    frame = repository.executive_view(view, filters)

    if view == "Risk Trends":
        _render_risk_trends_chart(
            frame,
            height=COMPACT_CHART_HEIGHT,
        )
        _render_chart_caption(
            frame,
            (
                "Transaction volume is shown as teal bars across the filtered "
                "period, while the red line shows the labelled laundering "
                "transaction count for the same dates. Use the combined view "
                "to compare changes in overall activity with changes in "
                "labelled AML exposure and identify dates where the two "
                "patterns diverge or rise together."
            ),
            "executive_transaction_and_laundering_trends",
        )

    elif view == "Portfolio Composition":
        left, right = st.columns(2)

        with left:
            _render_donut_chart(
                frame,
                names="category",
                values="transaction_count",
                title="Transactions by Payment Format",
            )
            _render_chart_caption(
                frame,
                "The payment-format mix compares how transaction volume is "
                "distributed across channels. Concentrated or unexpectedly large "
                "segments can guide where deeper AML pattern and risk-rate "
                "analysis should begin.",
                "executive_transactions_by_payment_format",
                single_column=True,
            )

        with right:
            _render_bar_chart(
                frame,
                x="category",
                y="total_value",
                title="Transaction Value by Payment Format",
                x_label="Payment Format",
                y_label="Value",
            )
            _render_chart_caption(
                frame,
                "Total monetary exposure by payment format complements the "
                "volume view. Formats processing fewer but materially larger "
                "transactions may warrant priority financial-impact review. The "
                "overlaid line shows the laundering-labelled transaction count "
                "for each payment format.",
                "executive_value_by_payment_format",
                single_column=True,
            )

    else:
        _render_source_bank_chart(
            frame,
            height=WIDE_CHART_HEIGHT,
        )
        _render_chart_caption(
            frame,
            "Each bar represents one source bank ID—the bank from which the "
            "transactions originated. Bar height shows the total value of all "
            "transactions originating from that bank in the current filtered "
            "view. Use the tallest bars to identify value concentration, then "
            "compare those banks with labelled activity and cross-bank movement. The "
            "overlaid line shows the laundering-labelled transaction count for "
            "each source bank.",
            "executive_source_bank_concentration",
        )
