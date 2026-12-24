from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_ROOT = PROJECT_ROOT / "models"


@dataclass(frozen=True)
class ModelPaths:
    transaction_classifier: Path = MODEL_ROOT / "transaction_classifier.joblib"
    transaction_anomaly: Path = MODEL_ROOT / "transaction_anomaly_detector.joblib"
    account_risk: Path = MODEL_ROOT / "account_risk_model.joblib"
    registry: Path = MODEL_ROOT / "model_registry.json"


def _is_missing(value: Any) -> bool:
    if value is None:
        return True

    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _number(value: Any, default: float = 0.0) -> float:
    if _is_missing(value):
        return float(default)

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return float(default)

    if not math.isfinite(numeric):
        return float(default)

    return numeric


def _integer(value: Any, default: int = 0) -> int:
    return int(round(_number(value, default)))


def _boolean(value: Any) -> bool:
    if isinstance(value, bool):
        return value

    if _is_missing(value):
        return False

    return str(value).strip().lower() in {
        "1",
        "true",
        "yes",
        "y",
        "t",
    }


def _text(value: Any, default: str = "Unknown") -> str:
    if _is_missing(value):
        return default

    return str(value)


def _parse_timestamp(value: Any) -> pd.Timestamp | None:
    if _is_missing(value):
        return None

    timestamp = pd.to_datetime(value, errors="coerce")

    if pd.isna(timestamp):
        return None

    return timestamp


def _risk_band(score: float, high_threshold: float, medium_threshold: float) -> str:
    if score >= high_threshold:
        return "High"

    if score >= medium_threshold:
        return "Medium"

    return "Low"


def _clean_feature_name(value: str) -> str:
    cleaned = value.replace("num__", "").replace("cat__", "")
    cleaned = cleaned.replace("onehot__", "").replace("imputer__", "")
    return cleaned


class AMLRuntimeEngine:
    """Load the fitted AML artifacts and provide local or API-backed scoring."""

    def __init__(self, paths: ModelPaths | None = None) -> None:
        self.paths = paths or ModelPaths()
        self.transaction_classifier = self._load_artifact(
            self.paths.transaction_classifier
        )
        self.transaction_anomaly = self._load_artifact(
            self.paths.transaction_anomaly
        )
        self.account_risk = self._load_artifact(self.paths.account_risk)
        self.registry = self._load_registry()

    @staticmethod
    def _load_artifact(path: Path) -> dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"Required model artifact was not found: {path}")

        artifact = joblib.load(path)

        if not isinstance(artifact, dict) or "pipeline" not in artifact:
            raise ValueError(f"Invalid model artifact: {path}")

        return artifact

    def _load_registry(self) -> dict[str, Any]:
        if not self.paths.registry.exists():
            return {}

        with self.paths.registry.open("r", encoding="utf-8") as file:
            return json.load(file)

    def health(self) -> dict[str, Any]:
        return {
            "status": "healthy",
            "engine": "AMLRuntimeEngine",
            "artifacts": {
                "transaction_classifier": self.paths.transaction_classifier.exists(),
                "transaction_anomaly": self.paths.transaction_anomaly.exists(),
                "account_risk": self.paths.account_risk.exists(),
                "registry": self.paths.registry.exists(),
            },
            "registry": self.registry,
        }

    @staticmethod
    def _transaction_frame(record: dict[str, Any]) -> pd.DataFrame:
        timestamp = _parse_timestamp(record.get("timestamp"))
        amount_paid = _number(
            record.get("amount_paid", record.get("amount")),
        )
        amount_received = _number(
            record.get("amount_received", record.get("amount")),
        )
        payment_currency = _text(record.get("payment_currency"))
        receiving_currency = _text(record.get("receiving_currency"))
        from_bank = _text(record.get("from_bank"))
        to_bank = _text(record.get("to_bank"))
        from_account = _text(record.get("from_account"), "")
        to_account = _text(record.get("to_account"), "")

        amount_difference = _number(
            record.get("amount_difference"),
            abs(amount_paid - amount_received),
        )
        conversion_ratio = _number(
            record.get("conversion_ratio"),
            amount_received / amount_paid if amount_paid else 0.0,
        )
        log_amount_paid = _number(
            record.get("log_amount_paid"),
            math.log1p(max(amount_paid, 0.0)),
        )

        values = {
            "amount_received": amount_received,
            "amount_paid": amount_paid,
            "amount_difference": amount_difference,
            "conversion_ratio": conversion_ratio,
            "log_amount_paid": log_amount_paid,
            "hour": _integer(
                record.get("hour"),
                timestamp.hour if timestamp is not None else 0,
            ),
            "is_weekend": float(
                _boolean(record.get("is_weekend"))
                if "is_weekend" in record
                else bool(timestamp is not None and timestamp.dayofweek >= 5)
            ),
            "same_bank": float(
                _boolean(record.get("same_bank"))
                if "same_bank" in record
                else from_bank == to_bank
            ),
            "same_account": float(
                _boolean(record.get("same_account"))
                if "same_account" in record
                else bool(from_account and from_account == to_account)
            ),
            "cross_currency": float(
                _boolean(record.get("cross_currency"))
                if "cross_currency" in record
                else payment_currency != receiving_currency
            ),
            "from_bank": from_bank,
            "to_bank": to_bank,
            "payment_format": _text(record.get("payment_format")),
            "payment_currency": payment_currency,
            "receiving_currency": receiving_currency,
            "day_of_week": _text(
                record.get("day_of_week"),
                timestamp.day_name() if timestamp is not None else "Unknown",
            ),
        }

        return pd.DataFrame([values])

    @staticmethod
    def _account_frame(record: dict[str, Any]) -> pd.DataFrame:
        total_transactions = _number(
            record.get("total_transactions", record.get("transaction_count")),
        )
        outgoing_events = _number(
            record.get("outgoing_events"),
            total_transactions,
        )
        incoming_events = _number(
            record.get("incoming_events"),
            total_transactions,
        )
        total_outgoing = _number(
            record.get("total_outgoing_amount", record.get("total_outflow")),
        )
        total_incoming = _number(
            record.get("total_incoming_amount", record.get("total_inflow")),
        )
        unique_counterparties = _number(record.get("unique_counterparties"))

        first_timestamp = _parse_timestamp(record.get("first_activity_timestamp"))
        last_timestamp = _parse_timestamp(record.get("last_activity_timestamp"))

        if first_timestamp is not None and last_timestamp is not None:
            activity_duration_days = max(
                (last_timestamp - first_timestamp).total_seconds() / 86400.0,
                0.0,
            )
        else:
            activity_duration_days = _number(record.get("activity_duration_days"))

        cross_currency_count = _number(
            record.get("cross_currency_transaction_count"),
            _number(record.get("cross_currency_rate")) * total_transactions,
        )
        cross_bank_count = _number(
            record.get("cross_bank_transaction_count"),
            _number(record.get("cross_bank_rate")) * total_transactions,
        )

        values = {
            "total_transactions": total_transactions,
            "outgoing_events": outgoing_events,
            "incoming_events": incoming_events,
            "total_outgoing_amount": total_outgoing,
            "total_incoming_amount": total_incoming,
            "average_outgoing_amount": _number(
                record.get("average_outgoing_amount"),
                total_outgoing / outgoing_events if outgoing_events else 0.0,
            ),
            "average_incoming_amount": _number(
                record.get("average_incoming_amount"),
                total_incoming / incoming_events if incoming_events else 0.0,
            ),
            "maximum_transaction_amount": _number(
                record.get("maximum_transaction_amount")
            ),
            "unique_counterparties": unique_counterparties,
            "cross_currency_transaction_count": cross_currency_count,
            "cross_bank_transaction_count": cross_bank_count,
            "activity_duration_days": activity_duration_days,
        }

        return pd.DataFrame([values])

    def predict_transaction(self, record: dict[str, Any]) -> dict[str, Any]:
        artifact = self.transaction_classifier
        frame = self._transaction_frame(record)
        score = float(artifact["pipeline"].predict_proba(frame)[:, 1][0])
        high = float(artifact["threshold"])
        medium = float(artifact.get("medium_threshold", high * 0.5))
        label = "Elevated AML Risk" if score >= high else "Lower AML Risk"

        return {
            "task": "classification",
            "score": score,
            "probability": score,
            "predicted_label": label,
            "risk_band": _risk_band(score, high, medium),
            "decision_threshold": high,
            "model_name": artifact.get("model_name"),
            "model_version": artifact.get("artifact_version", "1.0"),
        }

    def predict_anomaly(self, record: dict[str, Any]) -> dict[str, Any]:
        artifact = self.transaction_anomaly
        frame = self._transaction_frame(record)
        features = artifact["feature_columns"]
        raw_score = float(-artifact["pipeline"].decision_function(frame[features])[0])
        score = float(
            np.interp(
                raw_score,
                np.asarray(artifact["quantile_scores"], dtype=float),
                np.asarray(artifact["quantile_probabilities"], dtype=float),
                left=0.0,
                right=1.0,
            )
        )
        threshold = float(artifact["threshold"])

        return {
            "task": "anomaly_detection",
            "score": score,
            "anomaly_score": score,
            "raw_anomaly_score": raw_score,
            "predicted_label": "Anomalous" if score >= threshold else "Within Range",
            "risk_band": _risk_band(score, threshold, 0.95),
            "decision_threshold": threshold,
            "model_name": artifact.get("model_name"),
            "model_version": artifact.get("artifact_version", "1.0"),
        }

    def predict_account(self, record: dict[str, Any]) -> dict[str, Any]:
        artifact = self.account_risk
        frame = self._account_frame(record)
        score = float(artifact["pipeline"].predict_proba(frame)[:, 1][0])
        high = float(artifact["threshold"])
        medium = float(artifact.get("medium_threshold", high * 0.5))

        return {
            "task": "account_risk",
            "score": score,
            "risk_score": score,
            "account_risk_score": score,
            "label": "Priority Review" if score >= high else "Standard Review",
            "predicted_label": (
                "Priority Review" if score >= high else "Standard Review"
            ),
            "risk_band": _risk_band(score, high, medium),
            "decision_threshold": high,
            "model_name": artifact.get("model_name"),
            "model_version": artifact.get("artifact_version", "1.0"),
        }

    @staticmethod
    def _linear_explanation(
        artifact: dict[str, Any],
        frame: pd.DataFrame,
        limit: int,
    ) -> list[dict[str, Any]]:
        pipeline = artifact["pipeline"]
        preprocessor = pipeline.named_steps.get("preprocessor")

        if preprocessor is not None:
            transformed = preprocessor.transform(frame)
            feature_names = preprocessor.get_feature_names_out()
        else:
            imputer = pipeline.named_steps.get("imputer")
            scaler = pipeline.named_steps.get("scaler")
            transformed = imputer.transform(frame)

            if scaler is not None:
                transformed = scaler.transform(transformed)

            feature_names = np.asarray(artifact["feature_columns"], dtype=object)

        model = pipeline.named_steps["model"]
        coefficients = np.asarray(model.coef_[0], dtype=float)

        if hasattr(transformed, "multiply"):
            contributions = transformed.multiply(coefficients).toarray()[0]
        else:
            contributions = np.asarray(transformed, dtype=float)[0] * coefficients

        order = np.argsort(np.abs(contributions))[::-1][:limit]
        drivers = []

        for index in order:
            contribution = float(contributions[index])
            drivers.append(
                {
                    "feature": _clean_feature_name(str(feature_names[index])),
                    "contribution": contribution,
                    "absolute_contribution": abs(contribution),
                    "direction": "Raises Risk" if contribution >= 0 else "Lowers Risk",
                }
            )

        return drivers

    def explain_transaction(
        self,
        record: dict[str, Any],
        limit: int = 12,
    ) -> dict[str, Any]:
        frame = self._transaction_frame(record)
        drivers = self._linear_explanation(
            self.transaction_classifier,
            frame,
            limit,
        )

        return {
            "entity": "transaction",
            "method": "Linear model contribution",
            "drivers": drivers,
            "prediction": self.predict_transaction(record),
        }

    def explain_anomaly(
        self,
        record: dict[str, Any],
        limit: int = 10,
    ) -> dict[str, Any]:
        artifact = self.transaction_anomaly
        frame = self._transaction_frame(record)
        drivers = []

        for feature in artifact["feature_columns"]:
            value = _number(frame.iloc[0].get(feature))
            median = _number(artifact["robust_median"].get(feature))
            iqr = max(_number(artifact["robust_iqr"].get(feature), 1.0), 1e-9)
            z_score = (value - median) / iqr
            drivers.append(
                {
                    "feature": feature,
                    "value": value,
                    "reference_median": median,
                    "robust_deviation": float(z_score),
                    "absolute_contribution": abs(float(z_score)),
                    "direction": "Above Reference" if z_score >= 0 else "Below Reference",
                }
            )

        drivers.sort(
            key=lambda item: item["absolute_contribution"],
            reverse=True,
        )

        return {
            "entity": "transaction_anomaly",
            "method": "Robust deviation from normal training behaviour",
            "drivers": drivers[:limit],
            "prediction": self.predict_anomaly(record),
        }

    def explain_account(
        self,
        record: dict[str, Any],
        limit: int = 12,
    ) -> dict[str, Any]:
        frame = self._account_frame(record)
        drivers = self._linear_explanation(
            self.account_risk,
            frame,
            limit,
        )

        return {
            "entity": "account",
            "method": "Linear model contribution",
            "drivers": drivers,
            "prediction": self.predict_account(record),
        }


@lru_cache(maxsize=1)
def get_runtime_engine() -> AMLRuntimeEngine:
    return AMLRuntimeEngine()
