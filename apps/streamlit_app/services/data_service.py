from __future__ import annotations

import json
import re
import tempfile
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Any, Iterable

import duckdb
import pandas as pd
import streamlit as st

from apps.streamlit_app.app_config import load_app_settings, load_json_config
from apps.streamlit_app.bootstrap import PROJECT_ROOT


@dataclass(frozen=True)
class TransactionFilters:
    start_date: str | None = None
    end_date: str | None = None
    from_banks: tuple[str, ...] = ()
    to_banks: tuple[str, ...] = ()
    payment_formats: tuple[str, ...] = ()
    currencies: tuple[str, ...] = ()
    from_accounts: tuple[str, ...] = ()
    to_accounts: tuple[str, ...] = ()
    laundering_labels: tuple[int, ...] = ()
    min_amount_paid: float | None = None
    max_amount_paid: float | None = None
    min_amount_received: float | None = None
    max_amount_received: float | None = None


@dataclass(frozen=True)
class DataHealth:
    transactions_found: bool
    accounts_found: bool
    model_metrics_found: bool
    feature_importance_found: bool
    quality_report_found: bool
    cloud_config_found: bool
    transactions_path: str | None
    accounts_path: str | None
    source_found: bool = False
    source_path: str | None = None
    model_metrics_path: str | None = None
    feature_importance_path: str | None = None
    quality_report_path: str | None = None
    transaction_model_found: bool = False
    anomaly_model_found: bool = False
    account_model_found: bool = False
    model_registry_found: bool = False


def _escape_path(path: Path) -> str:
    return str(path.resolve()).replace("'", "''")


def _quote_identifier(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _normalize_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", value.lower())


def _relation_sql(path: Path) -> str:
    escaped = _escape_path(path)

    if path.suffix.lower() == ".parquet":
        return f"read_parquet('{escaped}')"

    if path.suffix.lower() in {".csv", ".txt"}:
        return f"read_csv_auto('{escaped}', header=true)"

    raise ValueError(f"Unsupported data file: {path}")


@st.cache_data(ttl=900, max_entries=64, show_spinner=False)
def _run_query(sql: str, parameters: tuple[Any, ...] = ()) -> pd.DataFrame:
    with duckdb.connect(database=":memory:") as connection:
        return connection.execute(sql, list(parameters)).fetch_df()


@st.cache_data(ttl=900, max_entries=24, show_spinner=False)
def _get_columns(path_string: str, modified_time: float) -> tuple[str, ...]:
    del modified_time

    path = Path(path_string)
    relation = _relation_sql(path)
    description = _run_query(f"DESCRIBE SELECT * FROM {relation}")

    return tuple(description["column_name"].astype(str).tolist())


@st.cache_data(ttl=900, max_entries=16, show_spinner=False)
def _read_json_file(path_string: str, modified_time: float) -> dict[str, Any]:
    del modified_time

    with Path(path_string).open("r", encoding="utf-8") as file:
        return json.load(file)


class DataRepository:
    def __init__(self) -> None:
        self.settings = load_app_settings()
        self.contract = load_json_config("configs/data_contract.json")

        self.transactions_path = self._find_first(
            self.settings.transactions_candidates
        )
        self.accounts_path = self._find_first(
            self.settings.accounts_candidates
        )
        self.metrics_path = self._find_first(
            self.settings.metrics_candidates
        )
        self.feature_importance_path = self._find_first(
            self.settings.feature_importance_candidates
        )
        self.quality_report_path = self._find_first(
            self.settings.quality_report_candidates
        )
        self.preparation_report_path = self._find_first(
            self.settings.preparation_report_candidates,
        )
        self.cloud_config_path = self._find_first(
            self.settings.cloud_config_candidates
        )

        # The large raw IBM file is a preparation-time source and is not
        # required by the Streamlit runtime. These paths are tracked so
        # the sidebar can explain provenance without treating the raw file as
        # a runtime dependency.
        self.source_path = self._find_first(("data/raw/HI-Small_Trans.csv",))
        self.transaction_model_path = (
            PROJECT_ROOT / "models" / "transaction_classifier.joblib"
        )
        self.anomaly_model_path = (
            PROJECT_ROOT / "models" / "transaction_anomaly_detector.joblib"
        )
        self.account_model_path = (
            PROJECT_ROOT / "models" / "account_risk_model.joblib"
        )
        self.model_registry_path = PROJECT_ROOT / "models" / "model_registry.json"

    @staticmethod
    def _find_first(candidates: Iterable[str]) -> Path | None:
        for candidate in candidates:
            path = PROJECT_ROOT / candidate

            if path.exists():
                return path

        return None

    def health(self) -> DataHealth:
        def relative(path: Path | None) -> str | None:
            if path is None:
                return None

            try:
                return str(path.relative_to(PROJECT_ROOT))
            except ValueError:
                return str(path)

        return DataHealth(
            transactions_found=self.transactions_path is not None,
            accounts_found=self.accounts_path is not None,
            model_metrics_found=self.metrics_path is not None,
            feature_importance_found=self.feature_importance_path is not None,
            quality_report_found=self.quality_report_path is not None,
            cloud_config_found=self.cloud_config_path is not None,
            transactions_path=relative(self.transactions_path),
            accounts_path=relative(self.accounts_path),
            source_found=self.source_path is not None,
            source_path=relative(self.source_path),
            model_metrics_path=relative(self.metrics_path),
            feature_importance_path=relative(self.feature_importance_path),
            quality_report_path=relative(self.quality_report_path),
            transaction_model_found=self.transaction_model_path.exists(),
            anomaly_model_found=self.anomaly_model_path.exists(),
            account_model_found=self.account_model_path.exists(),
            model_registry_found=self.model_registry_path.exists(),
        )

    def _columns(self, path: Path) -> tuple[str, ...]:
        return _get_columns(str(path), path.stat().st_mtime)

    def _mapping(self, entity: str, path: Path) -> dict[str, str | None]:
        aliases = self.contract.get(entity, {}).get("aliases", {})
        columns = self._columns(path)
        normalized = {_normalize_name(column): column for column in columns}
        mapping: dict[str, str | None] = {}

        for canonical, candidate_aliases in aliases.items():
            candidates = [canonical, *candidate_aliases]
            match = None

            for candidate in candidates:
                normalized_candidate = _normalize_name(candidate)

                if normalized_candidate in normalized:
                    match = normalized[normalized_candidate]
                    break

            mapping[canonical] = match

        return mapping

    @staticmethod
    def _text_expression(mapping: dict[str, str | None], name: str) -> str:
        actual = mapping.get(name)

        if not actual:
            return "NULL"

        return f"CAST({_quote_identifier(actual)} AS VARCHAR)"

    @staticmethod
    def _numeric_expression(
        mapping: dict[str, str | None],
        name: str,
        default: str = "NULL",
    ) -> str:
        actual = mapping.get(name)

        if not actual:
            return default

        return f"TRY_CAST({_quote_identifier(actual)} AS DOUBLE)"

    @staticmethod
    def _timestamp_expression(mapping: dict[str, str | None]) -> str:
        actual = mapping.get("timestamp")

        if not actual:
            return "NULL"

        return f"TRY_CAST({_quote_identifier(actual)} AS TIMESTAMP)"

    @classmethod
    def _amount_expression(cls, mapping: dict[str, str | None]) -> str:
        candidates = [
            cls._numeric_expression(mapping, "amount"),
            cls._numeric_expression(mapping, "amount_paid"),
            cls._numeric_expression(mapping, "amount_received"),
        ]
        available = [value for value in candidates if value != "NULL"]

        if not available:
            return "0.0"

        return f"COALESCE({', '.join(available)}, 0.0)"

    @staticmethod
    def _laundering_expression(mapping: dict[str, str | None]) -> str:
        actual = mapping.get("is_laundering")

        if not actual:
            return "0"

        quoted = _quote_identifier(actual)

        return (
            "CASE WHEN LOWER(CAST(" + quoted + " AS VARCHAR)) "
            "IN ('1', 'true', 'yes', 'y') THEN 1 ELSE 0 END"
        )

    @classmethod
    def _risk_expression(cls, mapping: dict[str, str | None]) -> str:
        candidates = [
            cls._numeric_expression(mapping, "risk_score"),
            cls._numeric_expression(mapping, "classification_probability"),
            cls._numeric_expression(mapping, "anomaly_score"),
        ]
        available = [value for value in candidates if value != "NULL"]

        if not available:
            return "0.0"

        return f"COALESCE({', '.join(available)}, 0.0)"

    def _transaction_where(
        self,
        filters: TransactionFilters,
        mapping: dict[str, str | None],
    ) -> tuple[str, tuple[Any, ...]]:
        clauses: list[str] = []
        parameters: list[Any] = []
        timestamp = self._timestamp_expression(mapping)

        if filters.start_date and timestamp != "NULL":
            clauses.append(f"{timestamp} >= TRY_CAST(? AS DATE)")
            parameters.append(filters.start_date)

        if filters.end_date and timestamp != "NULL":
            clauses.append(
                f"{timestamp} < TRY_CAST(? AS DATE) + INTERVAL 1 DAY"
            )
            parameters.append(filters.end_date)

        filter_definitions = (
            ("from_bank", filters.from_banks),
            ("to_bank", filters.to_banks),
            ("payment_format", filters.payment_formats),
            ("from_account", filters.from_accounts),
            ("to_account", filters.to_accounts),
        )

        for canonical, values in filter_definitions:
            actual = mapping.get(canonical)

            if not actual or not values:
                continue

            placeholders = ", ".join("?" for _ in values)
            clauses.append(
                f"CAST({_quote_identifier(actual)} AS VARCHAR) "
                f"IN ({placeholders})"
            )
            parameters.extend(values)

        if filters.currencies:
            currency_columns = [
                mapping.get("payment_currency"),
                mapping.get("receiving_currency"),
            ]
            currency_columns = [value for value in currency_columns if value]

            if currency_columns:
                placeholders = ", ".join("?" for _ in filters.currencies)
                currency_clauses = [
                    f"CAST({_quote_identifier(column)} AS VARCHAR) "
                    f"IN ({placeholders})"
                    for column in currency_columns
                ]
                clauses.append("(" + " OR ".join(currency_clauses) + ")")

                for _ in currency_columns:
                    parameters.extend(filters.currencies)

        if filters.laundering_labels and mapping.get("is_laundering"):
            actual = _quote_identifier(mapping["is_laundering"] or "")
            placeholders = ", ".join("?" for _ in filters.laundering_labels)
            clauses.append(
                f"TRY_CAST({actual} AS INTEGER) IN ({placeholders})"
            )
            parameters.extend(int(value) for value in filters.laundering_labels)

        amount_filters = (
            (
                "amount_paid",
                filters.min_amount_paid,
                filters.max_amount_paid,
            ),
            (
                "amount_received",
                filters.min_amount_received,
                filters.max_amount_received,
            ),
        )

        for canonical, minimum, maximum in amount_filters:
            actual = mapping.get(canonical)

            if not actual:
                continue

            numeric = f"TRY_CAST({_quote_identifier(actual)} AS DOUBLE)"

            if minimum is not None:
                clauses.append(f"{numeric} >= ?")
                parameters.append(float(minimum))

            if maximum is not None:
                clauses.append(f"{numeric} <= ?")
                parameters.append(float(maximum))

        if not clauses:
            return "", tuple(parameters)

        return "WHERE " + " AND ".join(clauses), tuple(parameters)

    def filters_are_restrictive(
        self,
        filters: TransactionFilters | None,
    ) -> bool:
        """Return True when filters narrow the full prepared transaction dataset."""
        if filters is None:
            return False

        minimum_date, maximum_date = self.date_bounds()
        full_start = minimum_date.isoformat() if minimum_date else None
        full_end = maximum_date.isoformat() if maximum_date else None

        if filters.start_date != full_start:
            return True

        if filters.end_date != full_end:
            return True

        if any(
            (
                filters.from_banks,
                filters.to_banks,
                filters.payment_formats,
                filters.currencies,
                filters.from_accounts,
                filters.to_accounts,
                filters.laundering_labels,
            )
        ):
            return True

        return any(
            value is not None
            for value in (
                filters.min_amount_paid,
                filters.max_amount_paid,
                filters.min_amount_received,
                filters.max_amount_received,
            )
        )

    def require_transactions(self) -> Path:
        if self.transactions_path is None:
            expected = self.settings.transactions_candidates[0]
            raise FileNotFoundError(
                f"Prepared transactions were not found. Expected: {expected}"
            )

        return self.transactions_path

    def dataset_overview(self) -> dict[str, Any]:
        path = self.require_transactions()
        mapping = self._mapping("transactions", path)
        relation = _relation_sql(path)
        amount = self._amount_expression(mapping)
        laundering = self._laundering_expression(mapping)
        timestamp = self._timestamp_expression(mapping)

        from_account = self._text_expression(mapping, "from_account")
        to_account = self._text_expression(mapping, "to_account")

        sql = f"""
            SELECT
                COUNT(*) AS transaction_count,
                SUM({amount}) AS total_value,
                SUM({laundering}) AS laundering_count,
                MIN({timestamp}) AS minimum_timestamp,
                MAX({timestamp}) AS maximum_timestamp
            FROM {relation}
        """
        summary = _run_query(sql).iloc[0].to_dict()

        if from_account != "NULL" or to_account != "NULL":
            account_parts = []

            if from_account != "NULL":
                account_parts.append(
                    f"SELECT {from_account} AS account_id FROM {relation}"
                )

            if to_account != "NULL":
                account_parts.append(
                    f"SELECT {to_account} AS account_id FROM {relation}"
                )

            account_sql = (
                "SELECT COUNT(DISTINCT account_id) AS account_count FROM ("
                + " UNION ".join(account_parts)
                + ") WHERE account_id IS NOT NULL"
            )
            summary["account_count"] = int(
                _run_query(account_sql).iloc[0]["account_count"]
            )
        else:
            summary["account_count"] = 0

        transaction_count = int(summary.get("transaction_count") or 0)
        laundering_count = int(summary.get("laundering_count") or 0)
        summary["laundering_rate"] = (
            laundering_count / transaction_count
            if transaction_count
            else 0.0
        )

        return summary

    def date_bounds(self) -> tuple[date | None, date | None]:
        overview = self.dataset_overview()
        minimum = pd.to_datetime(
            overview.get("minimum_timestamp"),
            errors="coerce",
        )
        maximum = pd.to_datetime(
            overview.get("maximum_timestamp"),
            errors="coerce",
        )

        minimum_date = None if pd.isna(minimum) else minimum.date()
        maximum_date = None if pd.isna(maximum) else maximum.date()

        return minimum_date, maximum_date

    def filter_options(self) -> dict[str, list[str]]:
        path = self.require_transactions()
        mapping = self._mapping("transactions", path)
        relation = _relation_sql(path)
        limit = self.settings.distinct_value_limit
        result: dict[str, list[str]] = {}

        for canonical in (
            "from_bank",
            "to_bank",
            "payment_format",
            "payment_currency",
            "receiving_currency",
        ):
            actual = mapping.get(canonical)

            if not actual:
                result[canonical] = []
                continue

            quoted = _quote_identifier(actual)
            sql = f"""
                SELECT DISTINCT CAST({quoted} AS VARCHAR) AS value
                FROM {relation}
                WHERE {quoted} IS NOT NULL
                ORDER BY value
                LIMIT {int(limit)}
            """
            values = _run_query(sql)["value"].dropna().astype(str).tolist()
            result[canonical] = values

        currencies = sorted(
            set(result["payment_currency"])
            | set(result["receiving_currency"])
        )
        result["currencies"] = currencies

        return result

    def source_amount_bounds(
        self,
    ) -> dict[str, tuple[float | None, float | None]]:
        """Return min/max values for amount fields present in the source schema."""
        path = self.require_transactions()
        mapping = self._mapping("transactions", path)
        relation = _relation_sql(path)
        output: dict[str, tuple[float | None, float | None]] = {}

        for canonical in ("amount_paid", "amount_received"):
            actual = mapping.get(canonical)

            if not actual:
                output[canonical] = (None, None)
                continue

            numeric = f"TRY_CAST({_quote_identifier(actual)} AS DOUBLE)"
            sql = f"""
                SELECT
                    MIN({numeric}) AS minimum_value,
                    MAX({numeric}) AS maximum_value
                FROM {relation}
                WHERE {numeric} IS NOT NULL
            """
            row = _run_query(sql).iloc[0]
            minimum = row.get("minimum_value")
            maximum = row.get("maximum_value")
            output[canonical] = (
                None if pd.isna(minimum) else float(minimum),
                None if pd.isna(maximum) else float(maximum),
            )

        return output

    def _source_export_select(
        self,
        mapping: dict[str, str | None],
    ) -> str:
        """Return source-aligned export expressions using original field labels."""
        source_fields = (
            ("Timestamp", "timestamp", "timestamp"),
            ("From Bank", "from_bank", "text"),
            ("Account", "from_account", "text"),
            ("To Bank", "to_bank", "text"),
            ("Account.1", "to_account", "text"),
            ("Amount Received", "amount_received", "numeric"),
            ("Receiving Currency", "receiving_currency", "text"),
            ("Amount Paid", "amount_paid", "numeric"),
            ("Payment Currency", "payment_currency", "text"),
            ("Payment Format", "payment_format", "text"),
            ("Is Laundering", "is_laundering", "laundering"),
        )
        expressions = []

        for output_name, canonical, value_type in source_fields:
            if value_type == "timestamp":
                expression = self._timestamp_expression(mapping)
            elif value_type == "numeric":
                expression = self._numeric_expression(mapping, canonical)
            elif value_type == "laundering":
                expression = self._laundering_expression(mapping)
            else:
                expression = self._text_expression(mapping, canonical)

            expressions.append(
                f"{expression} AS {_quote_identifier(output_name)}"
            )

        return ", ".join(expressions)

    def filtered_source_csv_bytes(
        self,
        filters: TransactionFilters,
    ) -> bytes:
        """Export the last-applied source-aligned transaction view as CSV bytes."""
        path = self.require_transactions()
        mapping = self._mapping("transactions", path)
        relation = _relation_sql(path)
        where, parameters = self._transaction_where(filters, mapping)
        select_list = self._source_export_select(mapping)
        sql = f"""
            SELECT {select_list}
            FROM {relation}
            {where}
        """

        temporary_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                suffix=".csv",
                delete=False,
            ) as temporary_file:
                temporary_path = Path(temporary_file.name)

            with duckdb.connect(database=":memory:") as connection:
                escaped_output = _escape_path(temporary_path)
                connection.execute(
                    f"""
                    COPY ({sql})
                    TO '{escaped_output}'
                    (FORMAT CSV, HEADER TRUE)
                    """,
                    list(parameters),
                )

            return temporary_path.read_bytes()
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)


    def overview_metrics(
        self,
        filters: TransactionFilters,
    ) -> dict[str, Any]:
        """Return the seven Overview metrics for the active source-data filters."""
        path = self.require_transactions()
        mapping = self._mapping("transactions", path)
        relation = _relation_sql(path)
        where, parameters = self._transaction_where(filters, mapping)

        amount = self._amount_expression(mapping)
        laundering = self._laundering_expression(mapping)

        cross_bank = "0"
        if mapping.get("from_bank") and mapping.get("to_bank"):
            from_bank_column = _quote_identifier(mapping["from_bank"] or "")
            to_bank_column = _quote_identifier(mapping["to_bank"] or "")
            cross_bank = (
                f"CASE WHEN CAST({from_bank_column} AS VARCHAR) <> "
                f"CAST({to_bank_column} AS VARCHAR) THEN 1 ELSE 0 END"
            )

        summary_sql = f"""
            SELECT
                COUNT(*) AS transaction_count,
                SUM({amount}) AS total_value,
                AVG({amount}) AS average_value,
                SUM({laundering}) AS laundering_count,
                SUM({cross_bank}) AS cross_bank_count
            FROM {relation}
            {where}
        """
        summary = _run_query(
            summary_sql,
            parameters,
        ).iloc[0].to_dict()

        def distinct_union_count(
            left_canonical: str,
            right_canonical: str,
        ) -> int:
            parts: list[str] = []
            combined_parameters: list[Any] = []

            for canonical in (
                left_canonical,
                right_canonical,
            ):
                actual = mapping.get(canonical)

                if not actual:
                    continue

                parts.append(
                    f"""
                    SELECT
                        CAST({_quote_identifier(actual)} AS VARCHAR) AS value
                    FROM {relation}
                    {where}
                    """
                )
                combined_parameters.extend(parameters)

            if not parts:
                return 0

            count_sql = f"""
                SELECT COUNT(DISTINCT value) AS distinct_count
                FROM (
                    {' UNION ALL '.join(parts)}
                )
                WHERE value IS NOT NULL
            """
            result = _run_query(
                count_sql,
                tuple(combined_parameters),
            )

            if result.empty:
                return 0

            return int(
                result.iloc[0]["distinct_count"]
                or 0
            )

        transaction_count = int(
            summary.get("transaction_count")
            or 0
        )
        laundering_count = int(
            summary.get("laundering_count")
            or 0
        )
        cross_bank_count = int(
            summary.get("cross_bank_count")
            or 0
        )

        summary["account_count"] = distinct_union_count(
            "from_account",
            "to_account",
        )
        summary["bank_count"] = distinct_union_count(
            "from_bank",
            "to_bank",
        )
        summary["laundering_rate"] = (
            laundering_count / transaction_count
            if transaction_count
            else 0.0
        )
        summary["cross_bank_rate"] = (
            cross_bank_count / transaction_count
            if transaction_count
            else 0.0
        )

        return summary

    def source_data_snapshot(
        self,
        filters: TransactionFilters,
        *,
        limit: int | None = None,
    ) -> tuple[pd.DataFrame, int]:
        """Return a bounded 25-column prepared transaction snapshot."""
        path = self.require_transactions()
        mapping = self._mapping("transactions", path)
        relation = _relation_sql(path)
        where, parameters = self._transaction_where(filters, mapping)

        prepared_column_order = (
            "transaction_id",
            "timestamp",
            "from_bank",
            "from_account",
            "to_bank",
            "to_account",
            "amount_received",
            "receiving_currency",
            "amount_paid",
            "payment_currency",
            "payment_format",
            "is_laundering",
            "from_account_id",
            "to_account_id",
            "transaction_date",
            "year_month",
            "hour",
            "day_of_week",
            "is_weekend",
            "same_bank",
            "same_account",
            "cross_currency",
            "amount_difference",
            "conversion_ratio",
            "log_amount_paid",
        )

        available_columns = set(
            self._columns(path)
        )
        selected_columns = [
            column
            for column in prepared_column_order
            if column in available_columns
        ]

        if not selected_columns:
            return pd.DataFrame(), 0

        select_list = ", ".join(
            _quote_identifier(column)
            for column in selected_columns
        )

        row_limit = min(
            int(
                limit
                or self.settings.maximum_table_rows
            ),
            int(self.settings.maximum_table_rows),
        )

        count_sql = f"""
            SELECT COUNT(*) AS record_count
            FROM {relation}
            {where}
        """
        count_result = _run_query(
            count_sql,
            parameters,
        )
        total_matching = (
            int(
                count_result.iloc[0]["record_count"]
                or 0
            )
            if not count_result.empty
            else 0
        )

        timestamp = self._timestamp_expression(mapping)
        order_clause = (
            f"ORDER BY {timestamp} DESC NULLS LAST"
            if timestamp != "NULL"
            else ""
        )

        snapshot_sql = f"""
            SELECT {select_list}
            FROM {relation}
            {where}
            {order_clause}
            LIMIT {row_limit}
        """

        frame = _run_query(
            snapshot_sql,
            parameters,
        )

        return frame, total_matching


    def executive_kpis(
        self,
        filters: TransactionFilters,
    ) -> dict[str, Any]:
        path = self.require_transactions()
        mapping = self._mapping("transactions", path)
        relation = _relation_sql(path)
        where, parameters = self._transaction_where(filters, mapping)

        amount = self._amount_expression(mapping)
        laundering = self._laundering_expression(mapping)
        from_account = self._text_expression(mapping, "from_account")
        to_account = self._text_expression(mapping, "to_account")
        cross_bank = "0"

        if mapping.get("from_bank") and mapping.get("to_bank"):
            from_bank = _quote_identifier(mapping["from_bank"] or "")
            to_bank = _quote_identifier(mapping["to_bank"] or "")
            cross_bank = (
                f"CASE WHEN CAST({from_bank} AS VARCHAR) <> "
                f"CAST({to_bank} AS VARCHAR) THEN 1 ELSE 0 END"
            )

        sql = f"""
            SELECT
                COUNT(*) AS transaction_count,
                SUM({amount}) AS total_value,
                AVG({amount}) AS average_value,
                SUM({laundering}) AS laundering_count,
                SUM({cross_bank}) AS cross_bank_count,
                COUNT(DISTINCT {from_account}) AS source_accounts,
                COUNT(DISTINCT {to_account}) AS destination_accounts
            FROM {relation}
            {where}
        """
        row = _run_query(sql, parameters).iloc[0].to_dict()
        transaction_count = int(row.get("transaction_count") or 0)
        laundering_count = int(row.get("laundering_count") or 0)
        cross_bank_count = int(row.get("cross_bank_count") or 0)

        row["laundering_rate"] = (
            laundering_count / transaction_count
            if transaction_count
            else 0.0
        )
        row["cross_bank_rate"] = (
            cross_bank_count / transaction_count
            if transaction_count
            else 0.0
        )

        return row

    def executive_view(
        self,
        view: str,
        filters: TransactionFilters,
    ) -> pd.DataFrame:
        path = self.require_transactions()
        mapping = self._mapping("transactions", path)
        relation = _relation_sql(path)
        where, parameters = self._transaction_where(filters, mapping)
        amount = self._amount_expression(mapping)
        laundering = self._laundering_expression(mapping)

        if view == "Risk Trends":
            timestamp = self._timestamp_expression(mapping)

            if timestamp == "NULL":
                return pd.DataFrame()

            sql = f"""
                SELECT
                    CAST(DATE_TRUNC('day', {timestamp}) AS DATE) AS period,
                    COUNT(*) AS transaction_count,
                    SUM({amount}) AS total_value,
                    SUM({laundering}) AS laundering_count
                FROM {relation}
                {where}
                GROUP BY 1
                ORDER BY 1
            """
            return _run_query(sql, parameters)

        if view == "Portfolio Composition":
            actual = mapping.get("payment_format")

            if not actual:
                return pd.DataFrame()

            quoted = _quote_identifier(actual)
            sql = f"""
                SELECT
                    COALESCE(CAST({quoted} AS VARCHAR), 'Unknown') AS category,
                    COUNT(*) AS transaction_count,
                    SUM({amount}) AS total_value,
                    SUM({laundering}) AS laundering_count
                FROM {relation}
                {where}
                GROUP BY 1
                ORDER BY transaction_count DESC
                LIMIT 20
            """
            return _run_query(sql, parameters)

        actual = mapping.get("from_bank")

        if not actual:
            return pd.DataFrame()

        quoted = _quote_identifier(actual)
        sql = f"""
            SELECT
                COALESCE(CAST({quoted} AS VARCHAR), 'Unknown') AS category,
                COUNT(*) AS transaction_count,
                SUM({amount}) AS total_value,
                SUM({laundering}) AS laundering_count
            FROM {relation}
            {where}
            GROUP BY 1
            ORDER BY total_value DESC
            LIMIT 20
        """

        return _run_query(sql, parameters)

    def transaction_pattern_data(
        self,
        view: str,
        filters: TransactionFilters,
    ) -> dict[str, pd.DataFrame]:
        path = self.require_transactions()
        mapping = self._mapping("transactions", path)
        relation = _relation_sql(path)
        where, parameters = self._transaction_where(filters, mapping)
        amount = self._amount_expression(mapping)
        laundering = self._laundering_expression(mapping)

        if view == "Volume And Value":
            sql = f"""
                SELECT
                    CASE
                        WHEN {amount} < 1000 THEN 'Under 1K'
                        WHEN {amount} < 10000 THEN '1K–10K'
                        WHEN {amount} < 100000 THEN '10K–100K'
                        WHEN {amount} < 1000000 THEN '100K–1M'
                        ELSE '1M+'
                    END AS amount_band,
                    COUNT(*) AS transaction_count,
                    SUM({amount}) AS total_value,
                    SUM({laundering}) AS laundering_count
                FROM {relation}
                {where}
                GROUP BY 1
            """
            frame = _run_query(sql, parameters)
            order = ["Under 1K", "1K–10K", "10K–100K", "100K–1M", "1M+"]
            frame["amount_band"] = pd.Categorical(
                frame["amount_band"],
                categories=order,
                ordered=True,
            )
            frame = frame.sort_values("amount_band")

            return {"Amount Bands": frame}

        if view == "Timing Patterns":
            timestamp = self._timestamp_expression(mapping)

            if timestamp == "NULL":
                return {"Hourly": pd.DataFrame(), "Weekday": pd.DataFrame()}

            hourly_sql = f"""
                SELECT
                    EXTRACT('hour' FROM {timestamp}) AS hour,
                    COUNT(*) AS transaction_count,
                    SUM({laundering}) AS laundering_count
                FROM {relation}
                {where}
                GROUP BY 1
                ORDER BY 1
            """
            weekday_sql = f"""
                SELECT
                    STRFTIME({timestamp}, '%A') AS weekday,
                    EXTRACT('dow' FROM {timestamp}) AS weekday_number,
                    COUNT(*) AS transaction_count,
                    SUM({laundering}) AS laundering_count
                FROM {relation}
                {where}
                GROUP BY 1, 2
                ORDER BY 2
            """

            return {
                "Hourly": _run_query(hourly_sql, parameters),
                "Weekday": _run_query(weekday_sql, parameters),
            }

        payment_format = mapping.get("payment_format")
        payment_currency = mapping.get("payment_currency")
        receiving_currency = mapping.get("receiving_currency")
        output: dict[str, pd.DataFrame] = {}

        if payment_format:
            quoted = _quote_identifier(payment_format)
            format_sql = f"""
                SELECT
                    COALESCE(CAST({quoted} AS VARCHAR), 'Unknown') AS category,
                    COUNT(*) AS transaction_count,
                    SUM({amount}) AS total_value,
                    SUM({laundering}) AS laundering_count
                FROM {relation}
                {where}
                GROUP BY 1
                ORDER BY transaction_count DESC
                LIMIT 20
            """
            output["Payment Formats"] = _run_query(format_sql, parameters)

        if payment_currency or receiving_currency:
            payment = (
                f"CAST({_quote_identifier(payment_currency)} AS VARCHAR)"
                if payment_currency
                else "'Unknown'"
            )
            receiving = (
                f"CAST({_quote_identifier(receiving_currency)} AS VARCHAR)"
                if receiving_currency
                else "'Unknown'"
            )
            currency_sql = f"""
                SELECT
                    COALESCE({payment}, 'Unknown') || ' → ' ||
                    COALESCE({receiving}, 'Unknown') AS category,
                    COUNT(*) AS transaction_count,
                    SUM({amount}) AS total_value,
                    SUM({laundering}) AS laundering_count
                FROM {relation}
                {where}
                GROUP BY 1
                ORDER BY transaction_count DESC
                LIMIT 20
            """
            output["Currency Pairs"] = _run_query(currency_sql, parameters)

        return output

    @staticmethod
    def _investigation_identifier_candidates(
        value: str | None,
    ) -> tuple[str, ...]:
        """Return exact string variants for bank identifiers."""
        text = str(value or "").strip()

        if not text:
            return ()

        candidates = [text]

        if text.endswith(".0") and text[:-2].lstrip("-").isdigit():
            normalized = text[:-2]

            if normalized not in candidates:
                candidates.append(normalized)
        elif text.lstrip("-").isdigit():
            decimal_variant = f"{text}.0"

            if decimal_variant not in candidates:
                candidates.append(decimal_variant)

        return tuple(candidates)

    def _investigation_where(
        self,
        filters: TransactionFilters,
        mapping: dict[str, str | None],
        *,
        transaction_id_contains: str | None = None,
        sending_bank: str | None = None,
        receiving_bank: str | None = None,
    ) -> tuple[str, tuple[Any, ...]]:
        """Combine shared Analysis Filters with page-specific investigation search."""
        shared_where, shared_parameters = self._transaction_where(
            filters,
            mapping,
        )
        clauses = (
            [shared_where.removeprefix("WHERE ")]
            if shared_where
            else []
        )
        parameters = list(shared_parameters)

        if transaction_id_contains and mapping.get("transaction_id"):
            actual = _quote_identifier(
                mapping["transaction_id"] or ""
            )
            clauses.append(
                f"CAST({actual} AS VARCHAR) ILIKE ?"
            )
            parameters.append(
                f"%{str(transaction_id_contains).strip()}%"
            )

        search_definitions = (
            (
                "from_bank",
                self._investigation_identifier_candidates(
                    sending_bank
                ),
            ),
            (
                "to_bank",
                self._investigation_identifier_candidates(
                    receiving_bank
                ),
            ),
        )

        for canonical, values in search_definitions:
            actual = mapping.get(canonical)

            if not actual or not values:
                continue

            placeholders = ", ".join(
                "?"
                for _ in values
            )
            clauses.append(
                f"CAST({_quote_identifier(actual)} AS VARCHAR) "
                f"IN ({placeholders})"
            )
            parameters.extend(values)

        final_where = (
            "WHERE " + " AND ".join(clauses)
            if clauses
            else ""
        )

        return final_where, tuple(parameters)

    def investigation_population_summary(
        self,
        filters: TransactionFilters,
        *,
        transaction_id_contains: str | None = None,
        sending_bank: str | None = None,
        receiving_bank: str | None = None,
    ) -> dict[str, Any]:
        """Summarize every record matching filters + Investigation Search."""
        path = self.require_transactions()
        mapping = self._mapping("transactions", path)
        relation = _relation_sql(path)
        where, parameters = self._investigation_where(
            filters,
            mapping,
            transaction_id_contains=transaction_id_contains,
            sending_bank=sending_bank,
            receiving_bank=receiving_bank,
        )

        amount = self._amount_expression(mapping)
        laundering = self._laundering_expression(mapping)
        risk = self._risk_expression(mapping)
        timestamp = self._timestamp_expression(mapping)

        if mapping.get("from_bank") and mapping.get("to_bank"):
            from_bank_column = _quote_identifier(
                mapping["from_bank"] or ""
            )
            to_bank_column = _quote_identifier(
                mapping["to_bank"] or ""
            )
            cross_bank = (
                f"CASE WHEN CAST({from_bank_column} AS VARCHAR) <> "
                f"CAST({to_bank_column} AS VARCHAR) THEN 1 ELSE 0 END"
            )
        else:
            cross_bank = "0"

        if (
            mapping.get("payment_currency")
            and mapping.get("receiving_currency")
        ):
            payment_currency = _quote_identifier(
                mapping["payment_currency"] or ""
            )
            receiving_currency = _quote_identifier(
                mapping["receiving_currency"] or ""
            )
            cross_currency = (
                f"CASE WHEN CAST({payment_currency} AS VARCHAR) <> "
                f"CAST({receiving_currency} AS VARCHAR) THEN 1 ELSE 0 END"
            )
        else:
            cross_currency = "0"

        summary_sql = f"""
            SELECT
                COUNT(*) AS transaction_count,
                SUM({amount}) AS total_value,
                AVG({amount}) AS average_value,
                MAX({amount}) AS maximum_value,
                MIN({timestamp}) AS minimum_timestamp,
                MAX({timestamp}) AS maximum_timestamp,
                AVG({risk}) AS average_risk_score,
                MAX({risk}) AS maximum_risk_score,
                SUM({laundering}) AS laundering_count,
                SUM({cross_bank}) AS cross_bank_count,
                SUM({cross_currency}) AS cross_currency_count
            FROM {relation}
            {where}
        """
        summary_frame = _run_query(
            summary_sql,
            parameters,
        )

        if summary_frame.empty:
            return {
                "transaction_count": 0,
            }

        summary = summary_frame.iloc[0].to_dict()
        transaction_count = int(
            summary.get("transaction_count")
            or 0
        )
        laundering_count = int(
            summary.get("laundering_count")
            or 0
        )
        cross_bank_count = int(
            summary.get("cross_bank_count")
            or 0
        )
        cross_currency_count = int(
            summary.get("cross_currency_count")
            or 0
        )

        summary["laundering_rate"] = (
            laundering_count / transaction_count
            if transaction_count
            else 0.0
        )
        summary["cross_bank_rate"] = (
            cross_bank_count / transaction_count
            if transaction_count
            else 0.0
        )
        summary["cross_currency_rate"] = (
            cross_currency_count / transaction_count
            if transaction_count
            else 0.0
        )

        def top_values(
            canonical: str,
            *,
            limit: int = 5,
        ) -> list[dict[str, object]]:
            actual = mapping.get(canonical)

            if not actual:
                return []

            quoted = _quote_identifier(actual)
            sql = f"""
                SELECT
                    COALESCE(
                        CAST({quoted} AS VARCHAR),
                        'Unknown'
                    ) AS value,
                    COUNT(*) AS records
                FROM {relation}
                {where}
                GROUP BY 1
                ORDER BY records DESC, value
                LIMIT {int(limit)}
            """
            frame = _run_query(
                sql,
                parameters,
            )

            return [
                {
                    "value": str(row["value"]),
                    "records": int(row["records"]),
                }
                for _, row in frame.iterrows()
            ]

        summary["source_banks"] = top_values("from_bank")
        summary["destination_banks"] = top_values("to_bank")
        summary["source_accounts"] = top_values("from_account")
        summary["destination_accounts"] = top_values("to_account")
        summary["payment_formats"] = top_values("payment_format")
        summary["payment_currencies"] = top_values(
            "payment_currency"
        )
        summary["receiving_currencies"] = top_values(
            "receiving_currency"
        )

        return summary

    def investigation_records(
        self,
        filters: TransactionFilters | None = None,
        limit: int | None = None,
        transaction_id: str | None = None,
        account_id: str | None = None,
        maximum_limit: int | None = None,
        transaction_id_contains: str | None = None,
        sending_bank: str | None = None,
        receiving_bank: str | None = None,
        load_strategy: str = "Investigation Priority",
    ) -> pd.DataFrame:
        """Return bounded investigation rows using a deterministic load strategy."""
        path = self.require_transactions()
        mapping = self._mapping("transactions", path)
        relation = _relation_sql(path)
        filters = filters or TransactionFilters()

        where, parameters = self._investigation_where(
            filters,
            mapping,
            transaction_id_contains=transaction_id_contains,
            sending_bank=sending_bank,
            receiving_bank=receiving_bank,
        )
        clauses = (
            [where.removeprefix("WHERE ")]
            if where
            else []
        )
        parameter_list = list(parameters)

        # Backward-compatible exact Transaction ID and account lookup.
        if transaction_id and mapping.get("transaction_id"):
            actual = _quote_identifier(
                mapping["transaction_id"] or ""
            )
            clauses.append(
                f"CAST({actual} AS VARCHAR) = ?"
            )
            parameter_list.append(transaction_id)

        if account_id:
            account_clauses = []

            for canonical in (
                "from_account",
                "to_account",
            ):
                actual = mapping.get(canonical)

                if actual:
                    account_clauses.append(
                        f"CAST({_quote_identifier(actual)} AS VARCHAR) = ?"
                    )
                    parameter_list.append(account_id)

            if account_clauses:
                clauses.append(
                    "(" + " OR ".join(account_clauses) + ")"
                )

        final_where = (
            "WHERE " + " AND ".join(clauses)
            if clauses
            else ""
        )

        requested_columns = (
            "transaction_id",
            "timestamp",
            "from_bank",
            "from_account",
            "to_bank",
            "to_account",
            "amount_paid",
            "payment_currency",
            "amount_received",
            "receiving_currency",
            "payment_format",
            "is_laundering",
            "hour",
            "day_of_week",
            "is_weekend",
            "same_bank",
            "same_account",
            "cross_currency",
            "amount_difference",
            "conversion_ratio",
            "log_amount_paid",
            "classification_probability",
            "predicted_label",
            "anomaly_score",
            "risk_score",
            "risk_band",
        )

        public_expressions = []

        for canonical in requested_columns:
            if canonical == "timestamp":
                expression = self._timestamp_expression(mapping)
            elif canonical in {
                "amount_paid",
                "amount_received",
                "hour",
                "is_weekend",
                "same_bank",
                "same_account",
                "cross_currency",
                "amount_difference",
                "conversion_ratio",
                "log_amount_paid",
                "classification_probability",
                "anomaly_score",
                "risk_score",
            }:
                expression = self._numeric_expression(
                    mapping,
                    canonical,
                )
            elif canonical == "is_laundering":
                expression = self._laundering_expression(mapping)
            else:
                expression = self._text_expression(
                    mapping,
                    canonical,
                )

            public_expressions.append(
                f"{expression} AS {_quote_identifier(canonical)}"
            )

        amount = self._amount_expression(mapping)
        risk = self._risk_expression(mapping)
        timestamp = self._timestamp_expression(mapping)
        laundering = self._laundering_expression(mapping)

        if mapping.get("from_bank") and mapping.get("to_bank"):
            from_bank_column = _quote_identifier(
                mapping["from_bank"] or ""
            )
            to_bank_column = _quote_identifier(
                mapping["to_bank"] or ""
            )
            cross_bank = (
                f"CASE WHEN CAST({from_bank_column} AS VARCHAR) <> "
                f"CAST({to_bank_column} AS VARCHAR) THEN 1.0 ELSE 0.0 END"
            )
        else:
            cross_bank = "0.0"

        if (
            mapping.get("payment_currency")
            and mapping.get("receiving_currency")
        ):
            payment_currency = _quote_identifier(
                mapping["payment_currency"] or ""
            )
            receiving_currency = _quote_identifier(
                mapping["receiving_currency"] or ""
            )
            cross_currency = (
                f"CASE WHEN CAST({payment_currency} AS VARCHAR) <> "
                f"CAST({receiving_currency} AS VARCHAR) THEN 1.0 ELSE 0.0 END"
            )
        else:
            cross_currency = "0.0"

        row_cap = int(
            maximum_limit
            if maximum_limit is not None
            else self.settings.maximum_table_rows
        )
        row_limit = min(
            int(
                limit
                or self.settings.default_table_rows
            ),
            row_cap,
        )

        public_select = ", ".join(
            _quote_identifier(column)
            for column in (
                *requested_columns,
                "amount",
                "effective_risk_score",
            )
        )

        strategy = str(
            load_strategy
            or "Investigation Priority"
        ).strip()

        # Simple deterministic orderings.
        if strategy == "Highest Value":
            sql = f"""
                SELECT
                    {', '.join(public_expressions)},
                    {amount} AS amount,
                    {risk} AS effective_risk_score
                FROM {relation}
                {final_where}
                ORDER BY amount DESC NULLS LAST,
                         effective_risk_score DESC NULLS LAST
                LIMIT {row_limit}
            """
            return _run_query(
                sql,
                tuple(parameter_list),
            )

        if strategy == "Most Recent":
            order_expression = (
                f"{timestamp} DESC NULLS LAST, "
                if timestamp != "NULL"
                else ""
            )
            sql = f"""
                SELECT
                    {', '.join(public_expressions)},
                    {amount} AS amount,
                    {risk} AS effective_risk_score
                FROM {relation}
                {final_where}
                ORDER BY
                    {order_expression}
                    effective_risk_score DESC NULLS LAST,
                    amount DESC NULLS LAST
                LIMIT {row_limit}
            """
            return _run_query(
                sql,
                tuple(parameter_list),
            )

        recency_percentile = (
            f"PERCENT_RANK() OVER (ORDER BY {timestamp})"
            if timestamp != "NULL"
            else "0.0"
        )

        # The score supports record selection only; it is not a replacement AML model.
        scored_cte = f"""
            WITH base AS (
                SELECT
                    {', '.join(public_expressions)},
                    {amount} AS amount,
                    {risk} AS effective_risk_score,
                    {laundering} AS _laundering_signal,
                    {cross_bank} AS _cross_bank_signal,
                    {cross_currency} AS _cross_currency_signal,
                    PERCENT_RANK() OVER (
                        ORDER BY {amount}
                    ) AS _value_percentile,
                    {recency_percentile} AS _recency_percentile,
                    ROW_NUMBER() OVER () AS _row_id
                FROM {relation}
                {final_where}
            ),
            scored AS (
                SELECT
                    *,
                    (
                        0.40 * LEAST(
                            GREATEST(
                                CASE
                                    WHEN COALESCE(effective_risk_score, 0.0) > 1
                                    THEN COALESCE(effective_risk_score, 0.0) / 100.0
                                    ELSE COALESCE(effective_risk_score, 0.0)
                                END,
                                0.0
                            ),
                            1.0
                        )
                        + 0.25 * COALESCE(_value_percentile, 0.0)
                        + 0.15 * COALESCE(_laundering_signal, 0.0)
                        + 0.08 * COALESCE(_cross_bank_signal, 0.0)
                        + 0.06 * COALESCE(_cross_currency_signal, 0.0)
                        + 0.06 * COALESCE(_recency_percentile, 0.0)
                    ) AS _review_priority
                FROM base
            )
        """

        if strategy == "Balanced Risk View":
            sql = f"""
                {scored_cte},
                bucketed AS (
                    SELECT
                        *,
                        CASE
                            WHEN PERCENT_RANK() OVER (
                                ORDER BY _review_priority
                            ) < 0.333333 THEN 1
                            WHEN PERCENT_RANK() OVER (
                                ORDER BY _review_priority
                            ) < 0.666667 THEN 2
                            ELSE 3
                        END AS _priority_bucket
                    FROM scored
                ),
                ranked AS (
                    SELECT
                        *,
                        ROW_NUMBER() OVER (
                            PARTITION BY _priority_bucket
                            ORDER BY
                                _review_priority DESC,
                                amount DESC NULLS LAST
                        ) AS _bucket_rank
                    FROM bucketed
                )
                SELECT {public_select}
                FROM ranked
                ORDER BY
                    _bucket_rank,
                    _priority_bucket DESC,
                    _review_priority DESC
                LIMIT {row_limit}
            """
        else:
            sql = f"""
                {scored_cte}
                SELECT {public_select}
                FROM scored
                ORDER BY
                    _review_priority DESC,
                    effective_risk_score DESC NULLS LAST,
                    amount DESC NULLS LAST
                LIMIT {row_limit}
            """

        return _run_query(
            sql,
            tuple(parameter_list),
        )


    def account_summary(
        self,
        limit: int | None = None,
        filters: TransactionFilters | None = None,
    ) -> pd.DataFrame:
        """Return account features aligned to the active transaction filters."""
        row_limit = min(
            int(limit or self.settings.maximum_table_rows),
            self.settings.maximum_table_rows,
        )

        if filters is not None and self.filters_are_restrictive(filters):
            return self._derive_account_summary(
                row_limit,
                filters=filters,
            )

        if self.accounts_path:
            path = self.accounts_path
            mapping = self._mapping("accounts", path)
            relation = _relation_sql(path)
            requested = (
                "account_id",
                "bank_id",
                "total_transactions",
                "outgoing_events",
                "incoming_events",
                "total_outgoing_amount",
                "total_incoming_amount",
                "average_outgoing_amount",
                "average_incoming_amount",
                "maximum_transaction_amount",
                "unique_counterparties",
                "laundering_transaction_count",
                "cross_currency_transaction_count",
                "cross_bank_transaction_count",
                "first_activity_timestamp",
                "last_activity_timestamp",
                "has_laundering_activity",
                "laundering_transaction_rate",
                "anomaly_score",
                "account_risk_score",
                "risk_band",
            )
            numeric_columns = {
                "total_transactions",
                "outgoing_events",
                "incoming_events",
                "total_outgoing_amount",
                "total_incoming_amount",
                "average_outgoing_amount",
                "average_incoming_amount",
                "maximum_transaction_amount",
                "unique_counterparties",
                "laundering_transaction_count",
                "cross_currency_transaction_count",
                "cross_bank_transaction_count",
                "has_laundering_activity",
                "laundering_transaction_rate",
                "anomaly_score",
                "account_risk_score",
            }
            expressions = []

            for canonical in requested:
                if canonical in numeric_columns:
                    expression = self._numeric_expression(mapping, canonical)
                else:
                    expression = self._text_expression(mapping, canonical)

                expressions.append(
                    f"{expression} AS {_quote_identifier(canonical)}"
                )

            sql = f"""
                SELECT {', '.join(expressions)}
                FROM {relation}
                ORDER BY
                    "laundering_transaction_count" DESC NULLS LAST,
                    "maximum_transaction_amount" DESC NULLS LAST,
                    "total_transactions" DESC NULLS LAST
                LIMIT {row_limit}
            """
            frame = _run_query(sql)

            frame["transaction_count"] = frame["total_transactions"]
            frame["total_inflow"] = frame["total_incoming_amount"]
            frame["total_outflow"] = frame["total_outgoing_amount"]
            frame["total_value"] = (
                frame["total_incoming_amount"].fillna(0)
                + frame["total_outgoing_amount"].fillna(0)
            )
            frame["laundering_count"] = frame[
                "laundering_transaction_count"
            ]
            frame["laundering_rate"] = frame[
                "laundering_transaction_rate"
            ]
            denominator = frame["total_transactions"].replace(0, pd.NA)
            frame["cross_bank_rate"] = (
                frame["cross_bank_transaction_count"] / denominator
            ).fillna(0)
            frame["cross_currency_rate"] = (
                frame["cross_currency_transaction_count"] / denominator
            ).fillna(0)

            first_activity = pd.to_datetime(
                frame["first_activity_timestamp"],
                errors="coerce",
            )
            last_activity = pd.to_datetime(
                frame["last_activity_timestamp"],
                errors="coerce",
            )
            frame["activity_duration_days"] = (
                last_activity - first_activity
            ).dt.total_seconds().div(86400).fillna(0).clip(lower=0)

            return frame

        return self._derive_account_summary(
            row_limit,
            filters=filters,
        )

    def _derive_account_summary(
        self,
        limit: int,
        filters: TransactionFilters | None = None,
    ) -> pd.DataFrame:
        """Aggregate account features directly from the filtered transaction view."""
        path = self.require_transactions()
        mapping = self._mapping("transactions", path)
        relation = _relation_sql(path)
        columns = set(self._columns(path))
        filters = filters or TransactionFilters()
        where, parameters = self._transaction_where(filters, mapping)

        if "from_account_id" in columns:
            from_account_id = (
                f"CAST({_quote_identifier('from_account_id')} AS VARCHAR)"
            )
        elif mapping.get("from_bank") and mapping.get("from_account"):
            from_account_id = (
                f"CAST({_quote_identifier(mapping['from_bank'] or '')} AS VARCHAR)"
                " || ':' || "
                f"CAST({_quote_identifier(mapping['from_account'] or '')} AS VARCHAR)"
            )
        else:
            from_account_id = self._text_expression(mapping, "from_account")

        if "to_account_id" in columns:
            to_account_id = (
                f"CAST({_quote_identifier('to_account_id')} AS VARCHAR)"
            )
        elif mapping.get("to_bank") and mapping.get("to_account"):
            to_account_id = (
                f"CAST({_quote_identifier(mapping['to_bank'] or '')} AS VARCHAR)"
                " || ':' || "
                f"CAST({_quote_identifier(mapping['to_account'] or '')} AS VARCHAR)"
            )
        else:
            to_account_id = self._text_expression(mapping, "to_account")

        if from_account_id == "NULL" and to_account_id == "NULL":
            return pd.DataFrame()

        from_bank = self._text_expression(mapping, "from_bank")
        to_bank = self._text_expression(mapping, "to_bank")
        amount_paid = self._numeric_expression(
            mapping,
            "amount_paid",
            default="0.0",
        )
        amount_received = self._numeric_expression(
            mapping,
            "amount_received",
            default="0.0",
        )
        laundering = self._laundering_expression(mapping)
        timestamp = self._timestamp_expression(mapping)

        if mapping.get("cross_currency"):
            cross_currency = (
                "CASE WHEN LOWER(CAST("
                + _quote_identifier(mapping["cross_currency"] or "")
                + " AS VARCHAR)) IN ('1', 'true', 'yes', 'y') "
                "THEN 1 ELSE 0 END"
            )
        elif mapping.get("payment_currency") and mapping.get("receiving_currency"):
            cross_currency = (
                "CASE WHEN CAST("
                + _quote_identifier(mapping["payment_currency"] or "")
                + " AS VARCHAR) <> CAST("
                + _quote_identifier(mapping["receiving_currency"] or "")
                + " AS VARCHAR) THEN 1 ELSE 0 END"
            )
        else:
            cross_currency = "0"

        if mapping.get("same_bank"):
            cross_bank = (
                "1 - CASE WHEN LOWER(CAST("
                + _quote_identifier(mapping["same_bank"] or "")
                + " AS VARCHAR)) IN ('1', 'true', 'yes', 'y') "
                "THEN 1 ELSE 0 END"
            )
        elif mapping.get("from_bank") and mapping.get("to_bank"):
            cross_bank = (
                "CASE WHEN CAST("
                + _quote_identifier(mapping["from_bank"] or "")
                + " AS VARCHAR) <> CAST("
                + _quote_identifier(mapping["to_bank"] or "")
                + " AS VARCHAR) THEN 1 ELSE 0 END"
            )
        else:
            cross_bank = "0"

        parts: list[str] = []
        parameter_list: list[Any] = []

        if from_account_id != "NULL":
            parts.append(
                f"""
                SELECT
                    {self._text_expression(mapping, "transaction_id")} AS transaction_id,
                    {from_account_id} AS account_id,
                    {from_bank} AS bank_id,
                    {to_account_id} AS counterparty,
                    'outgoing' AS direction,
                    {timestamp} AS activity_timestamp,
                    {amount_paid} AS transaction_amount,
                    {laundering} AS laundering_flag,
                    {cross_currency} AS cross_currency_flag,
                    {cross_bank} AS cross_bank_flag
                FROM {relation}
                {where}
                """
            )
            parameter_list.extend(parameters)

        if to_account_id != "NULL":
            parts.append(
                f"""
                SELECT
                    {self._text_expression(mapping, "transaction_id")} AS transaction_id,
                    {to_account_id} AS account_id,
                    {to_bank} AS bank_id,
                    {from_account_id} AS counterparty,
                    'incoming' AS direction,
                    {timestamp} AS activity_timestamp,
                    {amount_received} AS transaction_amount,
                    {laundering} AS laundering_flag,
                    {cross_currency} AS cross_currency_flag,
                    {cross_bank} AS cross_bank_flag
                FROM {relation}
                {where}
                """
            )
            parameter_list.extend(parameters)

        if not parts:
            return pd.DataFrame()

        sql = f"""
            WITH account_events AS (
                {' UNION ALL '.join(parts)}
            )
            SELECT
                account_id,
                MAX(bank_id) AS bank_id,
                COUNT(DISTINCT transaction_id) AS total_transactions,
                COUNT(*) FILTER (WHERE direction = 'outgoing') AS outgoing_events,
                COUNT(*) FILTER (WHERE direction = 'incoming') AS incoming_events,
                SUM(transaction_amount) FILTER (
                    WHERE direction = 'outgoing'
                ) AS total_outgoing_amount,
                SUM(transaction_amount) FILTER (
                    WHERE direction = 'incoming'
                ) AS total_incoming_amount,
                AVG(transaction_amount) FILTER (
                    WHERE direction = 'outgoing'
                ) AS average_outgoing_amount,
                AVG(transaction_amount) FILTER (
                    WHERE direction = 'incoming'
                ) AS average_incoming_amount,
                MAX(transaction_amount) AS maximum_transaction_amount,
                COUNT(DISTINCT counterparty) AS unique_counterparties,
                COUNT(DISTINCT transaction_id) FILTER (
                    WHERE laundering_flag = 1
                ) AS laundering_transaction_count,
                COUNT(DISTINCT transaction_id) FILTER (
                    WHERE cross_currency_flag = 1
                ) AS cross_currency_transaction_count,
                COUNT(DISTINCT transaction_id) FILTER (
                    WHERE cross_bank_flag = 1
                ) AS cross_bank_transaction_count,
                MIN(activity_timestamp) AS first_activity_timestamp,
                MAX(activity_timestamp) AS last_activity_timestamp,
                MAX(laundering_flag) AS has_laundering_activity,
                (
                    COUNT(DISTINCT transaction_id) FILTER (
                        WHERE laundering_flag = 1
                    )::DOUBLE
                    / NULLIF(COUNT(DISTINCT transaction_id), 0)
                ) AS laundering_transaction_rate,
                NULL::DOUBLE AS anomaly_score,
                NULL::DOUBLE AS account_risk_score,
                NULL::VARCHAR AS risk_band
            FROM account_events
            WHERE account_id IS NOT NULL
            GROUP BY account_id
            ORDER BY
                laundering_transaction_count DESC,
                maximum_transaction_amount DESC,
                total_transactions DESC
            LIMIT {int(limit)}
        """

        frame = _run_query(
            sql,
            tuple(parameter_list),
        )

        if frame.empty:
            return frame

        frame["transaction_count"] = frame["total_transactions"]
        frame["total_inflow"] = frame["total_incoming_amount"]
        frame["total_outflow"] = frame["total_outgoing_amount"]
        frame["total_value"] = (
            frame["total_incoming_amount"].fillna(0)
            + frame["total_outgoing_amount"].fillna(0)
        )
        frame["laundering_count"] = frame[
            "laundering_transaction_count"
        ]
        frame["laundering_rate"] = frame[
            "laundering_transaction_rate"
        ].fillna(0)

        denominator = frame["total_transactions"].replace(0, pd.NA)
        frame["cross_bank_rate"] = (
            frame["cross_bank_transaction_count"] / denominator
        ).fillna(0)
        frame["cross_currency_rate"] = (
            frame["cross_currency_transaction_count"] / denominator
        ).fillna(0)

        first_activity = pd.to_datetime(
            frame["first_activity_timestamp"],
            errors="coerce",
        )
        last_activity = pd.to_datetime(
            frame["last_activity_timestamp"],
            errors="coerce",
        )
        frame["activity_duration_days"] = (
            last_activity - first_activity
        ).dt.total_seconds().div(86400).fillna(0).clip(lower=0)

        return frame

    def account_counterparties(
        self,
        account_id: str,
        limit: int = 30,
    ) -> pd.DataFrame:
        path = self.require_transactions()
        mapping = self._mapping("transactions", path)
        relation = _relation_sql(path)
        from_account = self._text_expression(mapping, "from_account")
        to_account = self._text_expression(mapping, "to_account")
        amount = self._amount_expression(mapping)
        laundering = self._laundering_expression(mapping)

        if from_account == "NULL" or to_account == "NULL":
            return pd.DataFrame()

        sql = f"""
            WITH relationships AS (
                SELECT
                    {to_account} AS counterparty,
                    {amount} AS amount,
                    {laundering} AS laundering_flag
                FROM {relation}
                WHERE {from_account} = ?

                UNION ALL

                SELECT
                    {from_account} AS counterparty,
                    {amount} AS amount,
                    {laundering} AS laundering_flag
                FROM {relation}
                WHERE {to_account} = ?
            )
            SELECT
                counterparty,
                COUNT(*) AS transaction_count,
                SUM(amount) AS total_value,
                SUM(laundering_flag) AS laundering_count
            FROM relationships
            WHERE counterparty IS NOT NULL
            GROUP BY counterparty
            ORDER BY total_value DESC
            LIMIT {int(limit)}
        """

        return _run_query(sql, (account_id, account_id))

    def model_metrics(self) -> pd.DataFrame:
        if self.metrics_path is None:
            return pd.DataFrame()

        relation = _relation_sql(self.metrics_path)
        return _run_query(f"SELECT * FROM {relation} LIMIT 5000")

    def feature_importance(self) -> pd.DataFrame:
        if self.feature_importance_path is None:
            return pd.DataFrame()

        relation = _relation_sql(self.feature_importance_path)
        return _run_query(f"SELECT * FROM {relation} LIMIT 5000")

    def model_registry(self) -> dict[str, Any]:
        """Return the saved fitted-model registry metadata."""
        if not self.model_registry_path.exists():
            return {}

        return _read_json_file(
            str(self.model_registry_path),
            self.model_registry_path.stat().st_mtime,
        )

    def quality_report(self) -> dict[str, Any]:
        if self.quality_report_path is None:
            return {}

        return _read_json_file(
            str(self.quality_report_path),
            self.quality_report_path.stat().st_mtime,
        )

    def preparation_report(self) -> dict[str, Any]:
        """Return the data-preparation report for source/prepared provenance."""
        if self.preparation_report_path is None:
            return {}

        return _read_json_file(
            str(self.preparation_report_path),
            self.preparation_report_path.stat().st_mtime,
        )

    def cloud_deployments(self) -> dict[str, Any]:
        if self.cloud_config_path is None:
            return {}

        return _read_json_file(
            str(self.cloud_config_path),
            self.cloud_config_path.stat().st_mtime,
        )


def get_repository() -> DataRepository:
    """Return the current repository implementation.

    DataRepository is intentionally not cached as a resource. It is lightweight,
    while the expensive file/SQL reads are already protected by st.cache_data.
    Keeping the repository object uncached also prevents stale class instances
    after filter, health, or repository methods are added during development.
    """
    return DataRepository()
