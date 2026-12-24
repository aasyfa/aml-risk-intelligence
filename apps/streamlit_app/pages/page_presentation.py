from __future__ import annotations

from html import escape
from typing import Iterable, Mapping

import streamlit as st


_COMPACT_PAGE_CSS = """
<style>
/* Compact page header: title on the left, category badge on the far right. */
.aml-compact-page-header {
    align-items: center;
    display: flex;
    gap: 1rem;
    justify-content: space-between;
    margin: -0.35rem 0 0.35rem;
    width: 100%;
}

.aml-compact-page-header h1 {
    color: #175C52;
    font-family: var(--st-heading-font, "Roboto", sans-serif);
    font-size: clamp(1.9rem, 2.15vw, 2.2rem);
    font-weight: 600;
    letter-spacing: -0.015em;
    line-height: 1.05;
    margin: 0 0 0.3rem 0;
}

/* Consistent st.subheader subheadings across all pages. */
[data-testid="stHeadingWithActionElements"] h3 {
    color: #16695f !important;
    font-family: var(--st-heading-font, "Roboto", sans-serif) !important;
    font-size: clamp(1.08rem, 1.25vw, 1.28rem) !important;
    font-weight: 550 !important;
    letter-spacing: -0.005em;
    line-height: 1.2;
}

.aml-page-category-badge {
    background: var(--st-secondary-background-color);
    border: 1px solid var(--st-border-color, rgba(49, 51, 63, 0.18));
    border-radius: 999px;
    color: var(--st-primary-color);
    flex: 0 0 auto;
    font-size: 0.72rem;
    font-weight: 700;
    letter-spacing: 0.075em;
    padding: 0.32rem 0.66rem;
    text-transform: uppercase;
    white-space: nowrap;
}

/* Use more of the dashboard canvas and reduce unnecessary vertical scrolling. */
.block-container {
    padding-bottom: 1.75rem !important;
    padding-top: 0.8rem !important;
}

.block-container hr {
    margin: 0.45rem 0 !important;
}

/* More compact metric row while preserving readability. */
[data-testid="stMetric"] {
    min-height: 0 !important;
    padding-bottom: 0.2rem !important;
    padding-top: 0.2rem !important;
}

[data-testid="stMetricLabel"] p {
    font-size: 0.80rem !important;
    line-height: 1.15 !important;
}

/* Compact metric numbers across all pages */
[data-testid="stMetricValue"],
[data-testid="stMetricValue"] > div {
    font-size: clamp(1.1rem, 1.25vw, 1.4rem) !important;
    font-weight: 500;
    line-height: 1.05;
}

[data-testid="stMetricDelta"] {
    font-size: 0.72rem !important;
}

/* Keep the new page-guide expander compact. */
[data-testid="stExpander"] {
    margin-bottom: 0.2rem !important;
    margin-top: 0.15rem !important;
}

[data-testid="stExpander"] details summary p {
    font-weight: 600;
}

@media (max-width: 760px) {
    .aml-compact-page-header {
        align-items: flex-start;
        flex-direction: column-reverse;
        gap: 0.35rem;
    }

    .aml-page-category-badge {
        align-self: flex-end;
    }
}
</style>
"""


def compact_page_header(category: str, title: str) -> None:
    """Render a space-efficient page title with a right-aligned category badge."""
    st.markdown(_COMPACT_PAGE_CSS, unsafe_allow_html=True)
    st.markdown(
        (
            '<div class="aml-compact-page-header">'
            f'<h1>{escape(title)}</h1>'
            f'<span class="aml-page-category-badge">{escape(category)}</span>'
            '</div>'
        ),
        unsafe_allow_html=True,
    )


def _split_evenly(
    items: tuple[str, ...],
    *,
    left_initial_weight: int = 0,
    right_initial_weight: int = 0,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    int,
    int,
]:
    """Split text blocks while accounting for content already in each column."""
    left: list[str] = []
    right: list[str] = []
    left_weight = int(left_initial_weight)
    right_weight = int(right_initial_weight)

    for item in items:
        weight = max(
            len(str(item)),
            1,
        )

        if left_weight <= right_weight:
            left.append(item)
            left_weight += weight
        else:
            right.append(item)
            right_weight += weight

    return (
        tuple(left),
        tuple(right),
        left_weight,
        right_weight,
    )

def _render_page_guide_heading(
    title: str,
    *,
    add_top_space: bool = True,
) -> None:
    """Render a page-guide subsection heading with controlled spacing."""
    if add_top_space:
        st.markdown(
            "<div style='height:0.34rem'></div>",
            unsafe_allow_html=True,
        )

    st.markdown(
        f"**{title}**"
    )

def render_page_guide(
    title: str,
    description: str,
    highlights: Iterable[str] = (),
    metric_definitions: Mapping[str, str] | None = None,
    *,
    keep_sections_together: bool = False,
) -> None:
    """Render full-width page guidance in a compact two-column layout."""
    items = tuple(highlights)

    (
        left_items,
        right_items,
        left_weight,
        right_weight,
    ) = _split_evenly(
        items,
        left_initial_weight=len(str(description)),
    )

    metric_items = tuple(
        (str(label), str(meaning))
        for label, meaning in (metric_definitions or {}).items()
    )

    (
        metric_left,
        metric_right,
        _,
        _,
    ) = _split_evenly(
        tuple(
            f"**{label}:** {meaning}"
            for label, meaning in metric_items
        ),
        left_initial_weight=left_weight,
        right_initial_weight=right_weight,
    )

    with st.expander(
        title,
        expanded=False,
    ):
        left_column, right_column = st.columns(
            2,
            gap="large",
        )

        if keep_sections_together:
            with left_column:
                st.markdown(
                    f"**Page purpose:** {description}"
                )

                if metric_items:
                    _render_page_guide_heading(
                        "Metric Guide"
                    )
                    st.markdown(
                        "  \n".join(
                            f"**{label}:** {meaning}"
                            for label, meaning in metric_items
                        )
                    )

            with right_column:
                if items:
                    _render_page_guide_heading(
                        "What You Can Explore",
                        add_top_space=False,
                    )
                    st.markdown(
                        "\n".join(
                            f"- {item}"
                            for item in items
                        )
                    )
                else:
                    _render_page_guide_heading(
                        "How to Use It",
                        add_top_space=False,
                    )
                    st.markdown(
                        "**Start here:** Use the page controls first, then read the visible "
                        "metrics or tables. Open the evidence/guide expanders when the row "
                        "selection, chart source, or calculation method needs explanation."
                    )
            return

        with left_column:
            st.markdown(
                f"**Page purpose:** {description}"
            )

            if left_items:
                _render_page_guide_heading(
                    "What You Can Explore"
                )
                st.markdown(
                    "\n".join(
                        f"- {item}"
                        for item in left_items
                    )
                )

            if metric_left:
                _render_page_guide_heading(
                    "Metric Guide"
                )
                st.markdown(
                    "  \n".join(metric_left)
                )

        with right_column:
            if right_items:
                _render_page_guide_heading(
                    "What You Can Explore",
                    add_top_space=False,
                )
                st.markdown(
                    "\n".join(
                        f"- {item}"
                        for item in right_items
                    )
                )

            if metric_right:
                _render_page_guide_heading(
                    "Metric Guide",
                    add_top_space=bool(right_items),
                )
                st.markdown(
                    "  \n".join(metric_right)
                )

            if not right_items and not metric_right:
                _render_page_guide_heading(
                    "How to Use It",
                    add_top_space=False,
                )
                st.markdown(
                    "**Start here:** Use the page controls first, then read the visible "
                    "metrics or tables. Open the evidence/guide expanders when the row "
                    "selection, chart source, or calculation method needs explanation."
                )

def render_selection_strategy(
    *,
    population: str,
    strategy: str,
    result: str,
    note: str | None = None,
    label: str = "Selection Strategy",
) -> None:
    """Explain how a bounded table/selector was chosen from a larger population."""
    with st.expander(label, expanded=False):
        left_column, right_column = st.columns(
            2,
            gap="large",
        )

        with left_column:
            st.markdown("**Population**")
            st.markdown(population)

            st.markdown("**Strategy**")
            st.markdown(strategy)

        with right_column:
            st.markdown("**Displayed Result**")
            st.markdown(result)

            if note:
                st.markdown("**Important Note**")
                st.markdown(note)


def render_chart_evidence(
    frame,
    *,
    caption: str,
    file_name: str,
    total_records: int | None = None,
    table_height: int = 240,
    expander_label: str = "Chart Guide and Source Records",
    show_download_button: bool = True,
    selection_strategy: str | None = None,
    show_source_table: bool = True,
    single_column: bool = False,
) -> None:
    """Render chart guidance with a layout suited to the expander width."""
    del total_records

    with st.expander(expander_label, expanded=False):
        strategy_text = (
            selection_strategy
            or (
                "The **exact plotted rows** are shown in the source table. "
                "If the page uses **Analysis Filters**, those filters are applied "
                "first. The page then performs any chart-specific grouping, ranking, "
                "or row limit. No extra random sample is introduced by this expander."
            )
        )

        if single_column:
            st.markdown("**What the Chart Shows**")
            st.markdown(caption)

            st.markdown("**Selection Strategy**")
            st.markdown(strategy_text)
        else:
            left_column, right_column = st.columns(
                2,
                gap="large",
            )

            with left_column:
                st.markdown("**What the Chart Shows**")
                st.markdown(caption)

            with right_column:
                st.markdown("**Selection Strategy**")
                st.markdown(strategy_text)

        if not show_source_table:
            return

        if frame is None:
            return

        display_frame = frame.copy()

        if display_frame.empty:
            return

        st.dataframe(
            display_frame,
            hide_index=True,
            width="stretch",
            height=table_height,
        )
        st.caption(
            "The source table contains the exact rows used by this chart. "
            "The selection logic is described in the 'Selection Strategy' "
            "section above."
        )

        if show_download_button:
            _, download_column = st.columns(
                [4.0, 2.0],
                gap="small",
            )

            with download_column:
                with st.container(
                    horizontal=True,
                    horizontal_alignment="right",
                    vertical_alignment="center",
                ):
                    st.download_button(
                        "Download Chart Data",
                        data=display_frame.to_csv(index=False).encode("utf-8"),
                        file_name=f"{file_name}.csv",
                        mime="text/csv",
                        width="content",
                        type="secondary",
                        key=f"chart_data_download_{file_name}",
                    )
