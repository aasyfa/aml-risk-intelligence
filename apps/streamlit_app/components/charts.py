from __future__ import annotations

import pandas as pd
import streamlit as st


PLOTLY_CONFIG = {
    "displayModeBar": False,
    "responsive": True,
}


def _empty_chart(message: str) -> None:
    st.info(message)


def line_chart(
    frame: pd.DataFrame | None,
    x: str,
    y: str,
    title: str,
    y_label: str,
) -> None:
    if frame is None or frame.empty or x not in frame or y not in frame:
        _empty_chart("No chart data is available for the selected view.")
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
    figure.update_layout(margin=dict(l=10, r=10, t=55, b=10))

    st.plotly_chart(
        figure,
        width="stretch",
        config=PLOTLY_CONFIG,
    )


def bar_chart(
    frame: pd.DataFrame | None,
    x: str,
    y: str,
    title: str,
    x_label: str = "",
    y_label: str = "",
    horizontal: bool = False,
) -> None:
    if frame is None or frame.empty or x not in frame or y not in frame:
        _empty_chart("No chart data is available for the selected view.")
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

    figure.update_layout(margin=dict(l=10, r=10, t=55, b=10))

    st.plotly_chart(
        figure,
        width="stretch",
        config=PLOTLY_CONFIG,
    )


def donut_chart(
    frame: pd.DataFrame | None,
    names: str,
    values: str,
    title: str,
) -> None:
    if frame is None or frame.empty or names not in frame or values not in frame:
        _empty_chart("No chart data is available for the selected view.")
        return

    import plotly.express as px

    figure = px.pie(
        frame,
        names=names,
        values=values,
        hole=0.55,
        title=title,
    )
    figure.update_layout(margin=dict(l=10, r=10, t=55, b=10))

    st.plotly_chart(
        figure,
        width="stretch",
        config=PLOTLY_CONFIG,
    )
