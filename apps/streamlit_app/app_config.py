from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import streamlit as st

from apps.streamlit_app.bootstrap import PROJECT_ROOT
from apps.streamlit_app.data_mode import CLOUD_FILES, select_data_mode, verify_cloud_data


@dataclass(frozen=True)
class AppSettings:
    app_name: str
    app_caption: str
    data_mode: str
    preparation_report_candidates: tuple[str, ...]
    transactions_candidates: tuple[str, ...]
    accounts_candidates: tuple[str, ...]
    metrics_candidates: tuple[str, ...]
    feature_importance_candidates: tuple[str, ...]
    quality_report_candidates: tuple[str, ...]
    cloud_config_candidates: tuple[str, ...]
    default_table_rows: int
    maximum_table_rows: int
    distinct_value_limit: int
    cache_ttl_seconds: int
    cache_max_entries: int
    api_url_environment_variable: str
    api_timeout_seconds: int


@st.cache_data(ttl=900, max_entries=4, show_spinner=False)
def _read_json(path_string: str, modified_time: float) -> dict[str, Any]:
    del modified_time

    with Path(path_string).open("r", encoding="utf-8") as file:
        return json.load(file)


def load_json_config(relative_path: str) -> dict[str, Any]:
    path = PROJECT_ROOT / relative_path

    if not path.exists():
        return {}

    return _read_json(str(path), path.stat().st_mtime)


@st.cache_resource(show_spinner=False)
def _verify_cloud_cached(signature: tuple[tuple[str, int, int], ...]) -> bool:
    del signature
    verify_cloud_data(PROJECT_ROOT)
    return True


def load_app_settings() -> AppSettings:
    raw = load_json_config("configs/app_settings.json")
    # Explicit process setting takes precedence. Community Cloud can supply the
    # same setting via its top-level Streamlit Secrets without a local file.
    requested_mode = os.environ.get("AML_DATA_MODE")
    if requested_mode is None:
        try:
            requested_mode = st.secrets.get("AML_DATA_MODE")
        except FileNotFoundError:
            requested_mode = None
    if requested_mode is not None and not isinstance(requested_mode, str):
        raise ValueError("AML_DATA_MODE must be a string.")
    mode = select_data_mode(PROJECT_ROOT, requested_mode)
    if mode == "cloud":
        cloud = PROJECT_ROOT / "data/cloud_sample"
        files = [cloud / name for name in (*CLOUD_FILES, "cloud_sample_audit.json")]
        _verify_cloud_cached(tuple((str(p), p.stat().st_mtime_ns, p.stat().st_size) for p in files))
    data = {**raw.get("data", {}), **raw["data_modes"][mode]}
    limits = raw.get("limits", {})
    cache = raw.get("cache", {})
    api = raw.get("api", {})

    return AppSettings(
        app_name=raw.get(
            "app_name",
            "Multi-Cloud AML Risk Intelligence Engine",
        ),
        app_caption=raw.get(
            "app_caption",
            "AML analytics, predictive modeling, explainability, governance, "
            "and multi-cloud deployment comparison.",
        ),
        data_mode=mode,
        preparation_report_candidates=tuple(data.get("preparation_report", [])),
        transactions_candidates=tuple(data.get("transactions", [])),
        accounts_candidates=tuple(data.get("accounts", [])),
        metrics_candidates=tuple(data.get("model_metrics", [])),
        feature_importance_candidates=tuple(
            data.get("feature_importance", [])
        ),
        quality_report_candidates=tuple(data.get("quality_report", [])),
        cloud_config_candidates=tuple(data.get("cloud_config", [])),
        default_table_rows=int(limits.get("default_table_rows", 100)),
        maximum_table_rows=int(limits.get("maximum_table_rows", 500)),
        distinct_value_limit=int(limits.get("distinct_value_limit", 100)),
        cache_ttl_seconds=int(cache.get("ttl_seconds", 900)),
        cache_max_entries=int(cache.get("max_entries", 48)),
        api_url_environment_variable=api.get(
            "base_url_environment_variable",
            "AML_API_URL",
        ),
        api_timeout_seconds=int(api.get("timeout_seconds", 20)),
    )
