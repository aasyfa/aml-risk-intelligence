from __future__ import annotations

import math
import os
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd
import requests
import streamlit as st

from apps.streamlit_app.app_config import load_app_settings


@dataclass(frozen=True)
class PredictionResult:
    available: bool
    task: str
    score: float | None
    predicted_label: str | None
    risk_band: str | None
    source: str
    message: str
    raw_response: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@st.cache_resource(show_spinner=False)
def _get_http_session() -> requests.Session:
    return requests.Session()


@st.cache_resource(show_spinner=False)
def _get_local_runtime():
    """Load the fitted local AML runtime only when it is needed."""
    from src.aml_risk.runtime.engine import get_runtime_engine

    return get_runtime_engine()


def _clean_payload(record: dict[str, Any]) -> dict[str, Any]:
    cleaned: dict[str, Any] = {}

    for key, value in record.items():
        if isinstance(value, pd.Timestamp):
            cleaned[key] = value.isoformat()
        elif pd.isna(value):
            cleaned[key] = None
        elif hasattr(value, "item"):
            cleaned[key] = value.item()
        else:
            cleaned[key] = value

    return cleaned


def _first_numeric(
    record: dict[str, Any],
    names: tuple[str, ...],
) -> float | None:
    for name in names:
        value = record.get(name)

        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue

        if math.isfinite(numeric):
            return numeric

    return None


def _risk_band(score: float | None) -> str | None:
    if score is None:
        return None

    normalized = score / 100.0 if score > 1 else score

    if normalized >= 0.75:
        return "High"

    if normalized >= 0.45:
        return "Medium"

    return "Low"


def _prediction_result(
    *,
    task: str,
    response: dict[str, Any],
    source: str,
    message: str,
) -> PredictionResult:
    score = _first_numeric(
        response,
        (
            "score",
            "probability",
            "risk_score",
            "account_risk_score",
            "anomaly_score",
        ),
    )

    return PredictionResult(
        available=True,
        task=task,
        score=score,
        predicted_label=str(
            response.get("predicted_label")
            or response.get("label")
            or "Review"
        ),
        risk_band=str(
            response.get("risk_band")
            or _risk_band(score)
            or "Unknown"
        ),
        source=source,
        message=message,
        raw_response=response,
    )


class PredictionService:
    def __init__(self) -> None:
        settings = load_app_settings()
        self.base_url = os.getenv(
            settings.api_url_environment_variable,
            "",
        ).rstrip("/")
        self.timeout_seconds = settings.api_timeout_seconds

    def _call_api(
        self,
        endpoint: str,
        payload: dict[str, Any],
    ) -> dict[str, Any] | None:
        if not self.base_url:
            return None

        response = _get_http_session().post(
            f"{self.base_url}{endpoint}",
            json=payload,
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()

        return response.json()

    @staticmethod
    def _local_transaction_prediction(
        record: dict[str, Any],
        task: str,
    ) -> dict[str, Any]:
        runtime = _get_local_runtime()

        if task == "classification":
            return runtime.predict_transaction(record)

        if task == "anomaly":
            return runtime.predict_anomaly(record)

        raise ValueError(f"Unsupported transaction prediction task: {task}")

    def score_transaction(
        self,
        record: dict[str, Any],
        task: str,
    ) -> PredictionResult:
        cleaned = _clean_payload(record)

        if task not in {"classification", "anomaly"}:
            return PredictionResult(
                available=False,
                task=task,
                score=None,
                predicted_label=None,
                risk_band=None,
                source="Prediction Service",
                message=f"Unsupported transaction prediction task: {task}",
                raw_response={},
            )

        endpoint = (
            "/predict/transaction"
            if task == "classification"
            else "/predict/anomaly"
        )
        api_error: str | None = None

        try:
            response = self._call_api(
                endpoint,
                {"record": cleaned},
            )
        except requests.RequestException as error:
            response = None
            api_error = str(error)

        if response is not None:
            return _prediction_result(
                task=task,
                response=response,
                source="FastAPI",
                message=(
                    "The result was generated by the configured API service."
                ),
            )

        local_error: str | None = None

        try:
            response = self._local_transaction_prediction(
                cleaned,
                task,
            )
        except Exception as error:
            response = None
            local_error = str(error)

        if response is not None:
            return _prediction_result(
                task=task,
                response=response,
                source="Local Runtime",
                message=(
                    "The result was generated by the fitted local AML model."
                ),
            )

        if task == "classification":
            score = _first_numeric(
                cleaned,
                (
                    "classification_probability",
                    "risk_score",
                    "effective_risk_score",
                ),
            )
            label = cleaned.get("predicted_label")
        else:
            score = _first_numeric(
                cleaned,
                ("anomaly_score",),
            )
            label = (
                "Anomalous"
                if score is not None and score >= 0.5
                else "Within Range"
            )

        if score is not None:
            return PredictionResult(
                available=True,
                task=task,
                score=score,
                predicted_label=str(label or "Review"),
                risk_band=str(
                    cleaned.get("risk_band")
                    or _risk_band(score)
                    or "Unknown"
                ),
                source="Prepared Data",
                message=(
                    "The fitted prediction services were unavailable, so the "
                    "result uses a compatible precomputed prepared-data score."
                ),
                raw_response=cleaned,
            )

        diagnostic_parts = []

        if api_error:
            diagnostic_parts.append(
                "the configured API service could not be reached"
            )

        if local_error:
            diagnostic_parts.append(
                "the fitted local runtime could not generate a result"
            )

        if not diagnostic_parts:
            diagnostic_parts.append(
                "no configured API service or compatible local prediction "
                "runtime was available"
            )

        return PredictionResult(
            available=False,
            task=task,
            score=None,
            predicted_label=None,
            risk_band=None,
            source="Prediction Service",
            message=(
                "Transaction prediction is unavailable because "
                + " and ".join(diagnostic_parts)
                + ", and the selected prepared record does not contain a "
                "compatible precomputed score."
            ),
            raw_response={
                "api_error": api_error,
                "local_runtime_error": local_error,
            },
        )

    def score_account(
        self,
        record: dict[str, Any],
    ) -> PredictionResult:
        cleaned = _clean_payload(record)
        api_error: str | None = None

        try:
            response = self._call_api(
                "/predict/account",
                {"record": cleaned},
            )
        except requests.RequestException as error:
            response = None
            api_error = str(error)

        if response is not None:
            return _prediction_result(
                task="account_risk",
                response=response,
                source="FastAPI",
                message=(
                    "The result was generated by the configured API service."
                ),
            )

        local_error: str | None = None

        try:
            response = _get_local_runtime().predict_account(cleaned)
        except Exception as error:
            response = None
            local_error = str(error)

        if response is not None:
            return _prediction_result(
                task="account_risk",
                response=response,
                source="Local Runtime",
                message=(
                    "The result was generated by the fitted local AML model."
                ),
            )

        score = _first_numeric(
            cleaned,
            (
                "account_risk_score",
                "risk_score",
                "laundering_rate",
            ),
        )

        if score is not None:
            return PredictionResult(
                available=True,
                task="account_risk",
                score=score,
                predicted_label=str(
                    cleaned.get("predicted_label")
                    or cleaned.get("label")
                    or "Review"
                ),
                risk_band=str(
                    cleaned.get("risk_band")
                    or _risk_band(score)
                    or "Unknown"
                ),
                source="Prepared Data",
                message=(
                    "The fitted prediction services were unavailable, so the "
                    "result uses a compatible precomputed account score."
                ),
                raw_response=cleaned,
            )

        return PredictionResult(
            available=False,
            task="account_risk",
            score=None,
            predicted_label=None,
            risk_band=None,
            source="Prediction Service",
            message=(
                "Account-risk prediction is unavailable because neither the "
                "configured API service nor the fitted local runtime produced "
                "a result, and the selected account record does not contain "
                "a compatible precomputed score."
            ),
            raw_response={
                "api_error": api_error,
                "local_runtime_error": local_error,
            },
        )

    @staticmethod
    def _local_explanation(
        record: dict[str, Any],
        entity: str,
    ) -> dict[str, Any]:
        runtime = _get_local_runtime()

        if entity == "transaction":
            return runtime.explain_transaction(record)

        if entity in {"anomaly", "transaction_anomaly"}:
            return runtime.explain_anomaly(record)

        if entity == "account":
            return runtime.explain_account(record)

        raise ValueError(f"Unsupported explanation entity: {entity}")

    def explain_record(
        self,
        record: dict[str, Any],
        entity: str,
    ) -> dict[str, Any]:
        cleaned = _clean_payload(record)
        api_error: str | None = None

        try:
            response = self._call_api(
                f"/explain/{entity}",
                {"record": cleaned},
            )
        except requests.RequestException as error:
            response = None
            api_error = str(error)

        if response is not None:
            return {
                "available": True,
                "source": "FastAPI",
                "message": (
                    "Model-specific explanation returned by the API service."
                ),
                "drivers": response.get("drivers", []),
                "raw_response": response,
            }

        local_error: str | None = None

        try:
            response = self._local_explanation(
                cleaned,
                entity,
            )
        except Exception as error:
            response = None
            local_error = str(error)

        if response is not None:
            return {
                "available": True,
                "source": "Local Runtime",
                "message": (
                    "Model-specific explanation generated by the fitted "
                    "local AML runtime."
                ),
                "drivers": response.get("drivers", []),
                "raw_response": response,
            }

        candidate_fields = (
            "amount",
            "amount_paid",
            "amount_received",
            "risk_score",
            "classification_probability",
            "anomaly_score",
            "transaction_count",
            "total_value",
            "unique_counterparties",
            "laundering_rate",
            "cross_bank_rate",
            "cross_border_rate",
            "account_risk_score",
        )
        drivers = []

        for field in candidate_fields:
            value = cleaned.get(field)

            if value is not None:
                drivers.append(
                    {
                        "feature": field,
                        "value": value,
                    }
                )

        return {
            "available": bool(drivers),
            "source": "Prepared Data",
            "message": (
                "The fitted explanation services were unavailable. These are "
                "descriptive indicators from the prepared record rather than "
                "model-attribution values."
            ),
            "drivers": drivers,
            "raw_response": {
                "api_error": api_error,
                "local_runtime_error": local_error,
            },
        }


@st.cache_resource(show_spinner=False)
def get_prediction_service() -> PredictionService:
    return PredictionService()
