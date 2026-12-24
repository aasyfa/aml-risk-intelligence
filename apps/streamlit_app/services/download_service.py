from __future__ import annotations

from datetime import datetime

import pandas as pd
import streamlit as st

from apps.streamlit_app.services.data_service import (
    DataRepository,
    TransactionFilters,
)


@st.cache_data(ttl=600, max_entries=20, show_spinner=False)
def dataframe_to_csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8")


@st.fragment
def render_csv_download(
    frame: pd.DataFrame,
    filename_prefix: str,
    label: str = "Download Current View",
) -> None:
    timestamp = datetime.now().strftime("%Y.%m.%d_%H.%M")
    filename = f"{filename_prefix}_{timestamp}.csv"

    st.download_button(
        label=label,
        data=dataframe_to_csv_bytes(frame),
        file_name=filename,
        mime="text/csv",
        width="content",
        on_click="ignore",
        disabled=frame.empty,
    )


@st.fragment
def render_filtered_dataset_download(
    repository: DataRepository,
    filters: TransactionFilters,
    *,
    key: str,
) -> None:
    """Generate the filtered source-aligned CSV only when it is requested."""
    timestamp = datetime.now().strftime("%Y.%m.%d_%H.%M")
    filename = f"aml_filtered_dataset_{timestamp}.csv"

    st.download_button(
        label="Download Filtered Dataset",
        data=lambda: repository.filtered_source_csv_bytes(filters),
        file_name=filename,
        mime="text/csv",
        key=key,
        width="stretch",
        type="secondary",
        on_click="ignore",
        help=(
            "**Download:** Export every source-aligned transaction row that matches "
            "the last applied 'Analysis Filters'. The CSV is created only when this "
            "button is selected."
        ),
    )
