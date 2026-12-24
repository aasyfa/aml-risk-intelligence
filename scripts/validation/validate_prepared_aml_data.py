r"""
========================================================================================================================================
Project: Multi-Cloud AML Risk Intelligence Engine — Streamlit V2
Script:  validate_prepared_aml_data.py
Purpose: Checking the Full Prepared AML Data Before Using the Application
========================================================================================================================================

1. Introduction
----------------------------------------------------------------------------------------------------------------------------------------
Before using the full AML dataset for analytics and machine learning, we need to confirm that the prepared transaction and account
files contain the required information. This script uses DuckDB to inspect both Parquet files without changing their contents.
It checks required columns, unique transaction/account identifiers and the presence of two target classes in each dataset. It also
reports row counts, file sizes, missing values, target distributions and selected categories for further review.

2. Input Data and Generated Report
----------------------------------------------------------------------------------------------------------------------------------------
Input Files:
    data/processed/aml_transactions.parquet                   - Full prepared transaction records and analytical features.
    data/processed/aml_account_risk_features.parquet          - Full account-level risk features.
Generated Report:
    outputs/data_quality/aml_local_data_validation_report.json - Validation results, dataset statistics and SHA-256 file fingerprints.

3. How to Run This Script
----------------------------------------------------------------------------------------------------------------------------------------
Open the project folder in Visual Studio Code (VS Code), select Terminal > New Terminal, and use PowerShell at the project root.
Use the project Python environment configured in the implementation guide. For a new terminal, set $PY to the interpreter path:
    $PY = (Resolve-Path ".\multi_cloud_aml_env\Scripts\python.exe").Path
If your environment has a different name, adjust the path. Complete the environment setup in the guide before running these commands.

Step 1: Download and Prepare the Full Dataset (First Project Setup)
For the first project setup, the original CSV and prepared data are not included. Install KaggleHub and run the full-data preparation
script to download HI-Small_Trans.csv from Kaggle, save it in data/raw/, and generate the two full Parquet files and preparation report:
    & $PY -m pip install kagglehub
    & $PY scripts/data/prepare_aml_data.py

Step 2: Validate the Prepared Dataset
    After the full preparation script completes successfully (or reports SKIPPED for an existing pair), run:
    & $PY scripts/validation/validate_prepared_aml_data.py
    Alternatively, with the correct Python environment activated: python scripts/validation/validate_prepared_aml_data.py
Step 3: Review the Validation Results
    Open the validation report in VS Code Explorer and confirm that validation_status is "passed" and all six checks are true.
    Review the reported dataset statistics separately; not every reported statistic is a pass/fail check.

4. How the Script Handles Existing Data and Reports
----------------------------------------------------------------------------------------------------------------------------------------
    Valid previous report + unchanged files : Reuse the passing report when both SHA-256 fingerprints and report checks match; print SKIPPED.
    Missing, invalid, failed or older report : Run fresh read-only validation, including when fingerprints are missing or files have changed.
    Missing, empty or unreadable data        : Stop safely; restore the complete matching pair or follow the full preparation workflow.
    Failed validation checks                : Return a nonzero exit status and write a review_required report where possible.
    Files changed during validation         : Stop without publishing a new report; rerun once the files are stable.
To force validation again, move or delete only the local validation JSON report. Do not remove the Parquet files. This script never
creates, replaces or deletes either dataset; it refreshes the validation report only when fresh validation completes.

5. Next Step
----------------------------------------------------------------------------------------------------------------------------------------
Once validation passes, continue with the local Streamlit setup in the implementation guide. For a new cloud deployment dataset,
run scripts/data/prepare_cloud_data_sample.py after the full pair has passed validation.

========================================================================================================================================
"""

from __future__ import annotations

import json
import hashlib
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import duckdb


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRANSACTIONS_PATH = PROJECT_ROOT / "data/processed/aml_transactions.parquet"
ACCOUNTS_PATH = PROJECT_ROOT / "data/processed/aml_account_risk_features.parquet"
VALIDATION_REPORT_VERSION = 1
OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs/data_quality/aml_local_data_validation_report.json"
)

TRANSACTION_REQUIRED_COLUMNS = {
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
    "hour",
    "day_of_week",
    "is_weekend",
    "same_bank",
    "same_account",
    "cross_currency",
    "amount_difference",
    "conversion_ratio",
    "log_amount_paid",
}

ACCOUNT_REQUIRED_COLUMNS = {
    "account_id",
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
}


def _escape(path: Path) -> str:
    return str(path.resolve()).replace("'", "''")


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _relation(path: Path) -> str:
    return f"read_parquet('{_escape(path)}')"


def _columns(connection: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    frame = connection.execute(
        f"DESCRIBE SELECT * FROM {_relation(path)}"
    ).fetch_df()

    return frame["column_name"].astype(str).tolist()


def _null_counts(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    columns: list[str],
) -> dict[str, int]:
    expressions = [
        f"SUM(CASE WHEN {_quote(column)} IS NULL THEN 1 ELSE 0 END) "
        f"AS {_quote(column)}"
        for column in columns
    ]
    row = connection.execute(
        f"SELECT {', '.join(expressions)} FROM {_relation(path)}"
    ).fetchone()

    return {
        column: int(value or 0)
        for column, value in zip(columns, row)
    }


def _target_distribution(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    target: str,
) -> dict[str, int]:
    rows = connection.execute(
        f"""
        SELECT CAST({_quote(target)} AS VARCHAR), COUNT(*)
        FROM {_relation(path)}
        GROUP BY 1
        ORDER BY 1
        """
    ).fetchall()

    return {str(value): int(count) for value, count in rows}


def _duplicate_count(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    identifier: str,
) -> int:
    row_count, distinct_count = connection.execute(
        f"""
        SELECT COUNT(*), COUNT(DISTINCT {_quote(identifier)})
        FROM {_relation(path)}
        """
    ).fetchone()

    return int(row_count - distinct_count)


def _distinct_values(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    column: str,
    limit: int = 100,
) -> list[str]:
    rows = connection.execute(
        f"""
        SELECT DISTINCT CAST({_quote(column)} AS VARCHAR)
        FROM {_relation(path)}
        WHERE {_quote(column)} IS NOT NULL
        ORDER BY 1
        LIMIT {int(limit)}
        """
    ).fetchall()

    return [str(row[0]) for row in rows]


def _dataset_report(
    connection: duckdb.DuckDBPyConnection,
    path: Path,
    identifier: str,
    target: str,
    categorical_columns: tuple[str, ...] = (),
) -> dict:
    columns = _columns(connection, path)
    row_count = int(
        connection.execute(
            f"SELECT COUNT(*) FROM {_relation(path)}"
        ).fetchone()[0]
    )

    return {
        "path": str(path.relative_to(PROJECT_ROOT)),
        "file_size_bytes": path.stat().st_size,
        "row_count": row_count,
        "column_count": len(columns),
        "columns": columns,
        "null_counts": _null_counts(connection, path, columns),
        "duplicate_identifier_count": _duplicate_count(
            connection,
            path,
            identifier,
        ),
        "target_distribution": _target_distribution(
            connection,
            path,
            target,
        ),
        "categorical_values": {
            column: _distinct_values(connection, path, column)
            for column in categorical_columns
            if column in columns
        },
    }


def fingerprint(path: Path) -> dict:
    """Hash actual contents, not only the file name or modification date."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"size_bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def source_fingerprints() -> dict:
    return {path.name: fingerprint(path) for path in (TRANSACTIONS_PATH, ACCOUNTS_PATH)}


def reusable_report(fingerprints: dict) -> bool:
    if not OUTPUT_PATH.is_file():
        return False
    try:
        report = json.loads(OUTPUT_PATH.read_text(encoding="utf-8"))
        checks = report.get("checks", {})
        expected_checks = {
            "transactions_schema_complete", "accounts_schema_complete",
            "transaction_ids_unique", "account_ids_unique",
            "transaction_target_has_two_classes", "account_target_has_two_classes",
        }
        return (report.get("validation_report_version") == VALIDATION_REPORT_VERSION
                and report.get("validation_status") == "passed"
                and set(checks) == expected_checks
                and all(value is True for value in checks.values())
                and report.get("source_files") == fingerprints
                and isinstance(report.get("transactions"), dict)
                and isinstance(report.get("accounts"), dict))
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def write_report(report: dict) -> None:
    """Refresh only the JSON report atomically; never touch the datasets."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".aml_validation_", dir=OUTPUT_PATH.parent) as folder:
        staged = Path(folder) / OUTPUT_PATH.name
        staged.write_text(json.dumps(report, indent=2), encoding="utf-8")
        staged.replace(OUTPUT_PATH)


def validate_full_data() -> int:
    missing = [
        str(path.relative_to(PROJECT_ROOT))
        for path in (TRANSACTIONS_PATH, ACCOUNTS_PATH)
        if not path.is_file() or path.stat().st_size == 0
    ]

    if missing:
        raise FileNotFoundError(
            "Prepared data is missing or empty: " + ", ".join(missing)
            + ". Restore the complete matching pair or prepare it first. "
              "Existing files were not changed."
        )

    fingerprints = source_fingerprints()
    if reusable_report(fingerprints):
        print("SKIPPED: Full prepared data already has a passing validation report "
              "with matching file fingerprints.")
        print("Validation status: passed")
        print(f"Report: {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
        return 0

    print("Validating the full prepared pair (new, changed or not yet verified)...")
    with duckdb.connect(database=":memory:") as connection:
        transactions = _dataset_report(
            connection,
            TRANSACTIONS_PATH,
            identifier="transaction_id",
            target="is_laundering",
            categorical_columns=(
                "payment_format",
                "payment_currency",
                "receiving_currency",
                "day_of_week",
            ),
        )
        accounts = _dataset_report(
            connection,
            ACCOUNTS_PATH,
            identifier="account_id",
            target="has_laundering_activity",
        )

    transaction_columns = set(transactions["columns"])
    account_columns = set(accounts["columns"])
    checks = {
        "transactions_schema_complete": (
            TRANSACTION_REQUIRED_COLUMNS <= transaction_columns
        ),
        "accounts_schema_complete": ACCOUNT_REQUIRED_COLUMNS <= account_columns,
        "transaction_ids_unique": (
            transactions["duplicate_identifier_count"] == 0
        ),
        "account_ids_unique": accounts["duplicate_identifier_count"] == 0,
        "transaction_target_has_two_classes": (
            len(transactions["target_distribution"]) == 2
        ),
        "account_target_has_two_classes": (
            len(accounts["target_distribution"]) == 2
        ),
    }
    status = "passed" if all(checks.values()) else "review_required"
    if source_fingerprints() != fingerprints:
        raise RuntimeError("The prepared files changed during validation. "
                           "No validation report was published; rerun when stable.")
    report = {
        "validation_report_version": VALIDATION_REPORT_VERSION,
        "source_files": fingerprints,
        "validation_status": status,
        "validated_at": datetime.now(timezone.utc).isoformat(),
        "checks": checks,
        "transactions": transactions,
        "accounts": accounts,
    }

    write_report(report)
    print(f"Validation status: {status}")
    print(f"Report: {OUTPUT_PATH.relative_to(PROJECT_ROOT)}")
    return 0 if status == "passed" else 1


def main() -> int:
    try:
        return validate_full_data()
    except KeyboardInterrupt:
        print("Validation interrupted. No dataset was changed.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Validation stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
