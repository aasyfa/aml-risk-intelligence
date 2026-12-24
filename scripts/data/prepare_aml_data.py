"""
========================================================================================================================================
Project: Multi-Cloud AML Risk Intelligence Engine
Script:  prepare_aml_data.py
Purpose: Preparing the Data for AML Risk Analysis and Machine Learning
========================================================================================================================================

1. Introduction
----------------------------------------------------------------------------------------------------------------------------------------
Before we can analyze financial transactions, identify suspicious activities, and assess account-level risks, we need to prepare the
underlying transaction data. This script automates the data preparation process using the IBM Anti-Money Laundering (AML) dataset from Kaggle.

The script downloads the source dataset if required, cleans and standardizes the data, creates transaction-level features, and uses DuckDB
to generate account-level risk features. It processes the data in smaller batches to manage computer memory efficiently and saves the
prepared datasets in compressed Parquet format for faster analytics and machine learning.

2. Source Data and Generated Files
----------------------------------------------------------------------------------------------------------------------------------------
Source Dataset:
    data/raw/HI-Small_Trans.csv                              - Original IBM AML synthetic financial transaction dataset.

Generated Files:
    data/processed/aml_transactions.parquet                  - Prepared transactions and transaction-level analytical features.
    data/processed/aml_account_risk_features.parquet         - Aggregated account-level information and risk assessment features.
    outputs/data_quality/aml_data_quality_report.json        - Data preparation summary and data quality information.

3. How to Run This Script
----------------------------------------------------------------------------------------------------------------------------------------
The initial project setup does not include the original IBM AML transaction dataset or the prepared data files. This script will
automatically download the source dataset from Kaggle, prepare the required datasets, and save them in their respective folders.

Step 1: Open the Project in VS Code
    Open the project folder in Visual Studio Code (VS Code), select Terminal > New Terminal, and use the PowerShell terminal.
    Make sure the project Python environment has been configured as described in the project implementation guide.

Step 2: Install KaggleHub
    KaggleHub is a Python package that enables the automatic download of datasets from Kaggle. Install it using the following command:
    & $PY -m pip install kagglehub

Step 3: Download and Prepare the Dataset
    Run the following command to automatically download the original IBM AML transaction dataset (HI-Small_Trans.csv), save it in the
    data/raw/ folder, process the transaction records, generate both prepared Parquet files, and create the data quality report:
    & $PY scripts/data/prepare_aml_data.py

    Alternatively, if your project Python environment is already activated, run:
    python scripts/data/prepare_aml_data.py

Step 4: Review the Generated Files
    Once the script completes successfully, use the VS Code Explorer to confirm that the following files are available:

    data/raw/HI-Small_Trans.csv                              - Original dataset downloaded from Kaggle.
    data/processed/aml_transactions.parquet                  - Prepared transaction-level dataset.
    data/processed/aml_account_risk_features.parquet         - Prepared account-level risk dataset.
    outputs/data_quality/aml_data_quality_report.json        - Data preparation and quality report.

The download and preparation process may take several minutes depending on your internet connection and computer resources.
This setup is normally performed only once, as subsequent executions automatically reuse the existing data files.

4. How the Script Handles Existing Data
----------------------------------------------------------------------------------------------------------------------------------------
The script follows a reuse-first approach to avoid unnecessary downloads, repeated processing, and accidental replacement of existing data.

    Both prepared files exist      : If both files have readable, nonempty Parquet metadata, report SKIPPED and exit successfully.
                                     No downloads, data processing, or changes to the existing data quality report are performed.
    Only the original CSV exists   : Reuse the local CSV and generate both prepared Parquet files without downloading the dataset again.
    No data files exist            : Download the original CSV from Kaggle and generate both prepared Parquet files.
    Incomplete or unreadable data  : If only one Parquet exists or either file is unreadable, stop safely and provide recovery instructions.
                                     No existing prepared file is automatically replaced.

5. Optional Execution Commands
----------------------------------------------------------------------------------------------------------------------------------------
    & $PY scripts/data/prepare_aml_data.py --skip-download       - Use a local CSV without allowing a new download.
    & $PY scripts/data/prepare_aml_data.py --chunk-size 100000   - Process 100,000 rows per batch to reduce memory requirements.
    & $PY scripts/data/prepare_aml_data.py --force-download      - Legacy option; does not delete or overwrite an existing raw CSV.

The --skip-download option requires the original CSV to be available locally if data preparation is necessary. By default, the script
automatically reuses an existing raw CSV, even when this option is not specified.

6. Rebuilding the Prepared Data (Only If Required)
----------------------------------------------------------------------------------------------------------------------------------------
Under normal circumstances, data preparation only needs to be performed once. To deliberately rebuild the prepared datasets:

    1. Stop any running application or data processing job.
    2. Back up both prepared Parquet files and move them out of data/processed/, or delete them after creating a backup.
    3. Retain the original CSV to reuse the same source dataset, or move it away if a fresh download is required.
    4. Run the data preparation script again.

The existing data quality report is replaced only after successful preparation. If the source dataset changes, also back up and move
the complete cloud sample data bundle before generating a new representative subset. Existing cloud samples are not automatically replaced.

7. Next Step: Validate the Prepared Data
----------------------------------------------------------------------------------------------------------------------------------------
After completing data preparation, run the following validation script to verify the prepared datasets:

    & $PY scripts/validation/validate_prepared_aml_data.py

Validation is required even if data preparation was skipped because both prepared files already existed. Once validation is successful,
proceed to the next stage of the project implementation guide.

========================================================================================================================================
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from datetime import datetime, timezone
from pathlib import Path
import shutil
import os
import tempfile
from contextlib import ExitStack

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


LOGGER = logging.getLogger("prepare_aml_data")

DEFAULT_KAGGLE_DATASET = (
    "ealtman2019/ibm-transactions-for-anti-money-laundering-aml"
)
DEFAULT_KAGGLE_FILE = "HI-Small_Trans.csv"

EXPECTED_COLUMNS = [
    "Timestamp",
    "From Bank",
    "Account",
    "To Bank",
    "Account.1",
    "Amount Received",
    "Receiving Currency",
    "Amount Paid",
    "Payment Currency",
    "Payment Format",
    "Is Laundering",
]

COLUMN_MAP = {
    "Timestamp": "timestamp",
    "From Bank": "from_bank",
    "Account": "from_account",
    "To Bank": "to_bank",
    "Account.1": "to_account",
    "Amount Received": "amount_received",
    "Receiving Currency": "receiving_currency",
    "Amount Paid": "amount_paid",
    "Payment Currency": "payment_currency",
    "Payment Format": "payment_format",
    "Is Laundering": "is_laundering",
}

MANDATORY_COLUMNS = [
    "timestamp",
    "from_bank",
    "from_account",
    "to_bank",
    "to_account",
    "amount_received",
    "amount_paid",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare IBM Synthetic AML transaction data."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw/HI-Small_Trans.csv"),
        help="Path to the downloaded IBM AML transaction CSV.",
    )
    parser.add_argument(
        "--kaggle-dataset",
        default=DEFAULT_KAGGLE_DATASET,
        help="Kaggle dataset handle used when the source CSV is missing.",
    )
    parser.add_argument(
        "--kaggle-file",
        default=DEFAULT_KAGGLE_FILE,
        help="Specific Kaggle dataset file to download.",
    )
    parser.add_argument(
        "--skip-download",
        action="store_true",
        help="Do not attempt an automatic Kaggle download when input is missing.",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Legacy option: download missing raw data, never overwrite an existing local CSV.",
    )
    parser.add_argument(
        "--transactions-output",
        type=Path,
        default=Path("data/processed/aml_transactions.parquet"),
        help="Output path for prepared transaction-level Parquet data.",
    )
    parser.add_argument(
        "--accounts-output",
        type=Path,
        default=Path("data/processed/aml_account_risk_features.parquet"),
        help="Output path for account-level analytical features.",
    )
    parser.add_argument(
        "--report-output",
        type=Path,
        default=Path("outputs/data_quality/aml_data_quality_report.json"),
        help="Output path for the data-quality report.",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=250_000,
        help="Number of CSV rows processed per chunk.",
    )
    return parser.parse_args()


def configure_logging() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )



def locate_downloaded_file(
    returned_path: Path,
    expected_path: Path,
    dataset_file: str,
) -> Path | None:
    candidates = [
        expected_path,
        returned_path,
        returned_path / dataset_file,
        expected_path.parent / dataset_file,
    ]

    for candidate in candidates:
        if candidate.is_file() and candidate.name == dataset_file:
            return candidate

    for search_root in [returned_path, expected_path.parent]:
        if search_root.exists() and search_root.is_dir():
            match = next(search_root.rglob(dataset_file), None)
            if match is not None and match.is_file():
                return match

    return None


def download_source_file(
    input_path: Path,
    dataset_handle: str,
    dataset_file: str,
    force_download: bool,
) -> Path:
    try:
        import kagglehub
    except ImportError as exc:
        raise RuntimeError(
            "Automatic download requires the `kagglehub` package. "
            "Install the project dependencies with "
            "`python -m pip install kagglehub`."
        ) from exc

    input_path.parent.mkdir(parents=True, exist_ok=True)

    LOGGER.info(
        "Downloading %s from Kaggle dataset %s.",
        dataset_file,
        dataset_handle,
    )

    try:
        returned = Path(
            kagglehub.dataset_download(
                dataset_handle,
                path=dataset_file,
                output_dir=str(input_path.parent),
                force_download=force_download,
            )
        )
    except Exception as exc:
        raise RuntimeError(
            "The automatic Kaggle download failed. Confirm that the dataset "
            "page is accessible and, when authentication is requested, sign "
            "in with `python -c \"import kagglehub; kagglehub.login()\"` or "
            "set the KAGGLE_API_TOKEN environment variable. Kaggle credentials "
            "must never be committed to the project."
        ) from exc

    downloaded_path = locate_downloaded_file(
        returned_path=returned,
        expected_path=input_path,
        dataset_file=dataset_file,
    )
    if downloaded_path is None:
        raise FileNotFoundError(
            "Kaggle reported a completed download, but the expected file "
            f"`{dataset_file}` could not be located under {input_path.parent}."
        )

    if downloaded_path.resolve() != input_path.resolve():
        shutil.copy2(downloaded_path, input_path)

    if not input_path.exists() or input_path.stat().st_size == 0:
        raise FileNotFoundError(
            f"The downloaded source file is missing or empty: {input_path}"
        )

    LOGGER.info(
        "Dataset download completed: %s (%s bytes).",
        input_path,
        f"{input_path.stat().st_size:,}",
    )
    return input_path


def ensure_source_file(
    input_path: Path,
    dataset_handle: str,
    dataset_file: str,
    skip_download: bool,
    force_download: bool,
) -> Path:
    if input_path.is_file():
        if input_path.stat().st_size == 0:
            raise ValueError(f"Existing raw CSV is empty: {input_path}. "
                             "Move it away manually before downloading again.")
        if force_download:
            LOGGER.info("--force-download does not overwrite a local source; "
                        "move the existing CSV away first to download anew.")
        LOGGER.info("Using existing source dataset: %s", input_path)
        return input_path
    if input_path.exists() or input_path.is_symlink():
        raise ValueError(f"Expected a regular source file: {input_path}")

    if skip_download:
        raise FileNotFoundError(
            f"Source file not found: {input_path}\n"
            "Automatic download was disabled with --skip-download."
        )

    return download_source_file(
        input_path=input_path,
        dataset_handle=dataset_handle,
        dataset_file=dataset_file,
        force_download=force_download,
    )


def validate_source_header(input_path: Path) -> None:
    header = pd.read_csv(input_path, nrows=0).columns.tolist()
    missing = sorted(set(EXPECTED_COLUMNS) - set(header))
    if missing:
        raise ValueError(
            "The source file does not match the expected IBM AML schema. "
            f"Missing columns: {missing}"
        )


def clean_text(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.strip()
        .replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})
    )


def prepare_chunk(
    raw_chunk: pd.DataFrame,
    starting_row_number: int,
) -> tuple[pd.DataFrame, dict[str, int]]:
    chunk = raw_chunk.rename(columns=COLUMN_MAP).copy()

    chunk["timestamp"] = pd.to_datetime(
        chunk["timestamp"],
        format="%Y/%m/%d %H:%M",
        errors="coerce",
    )

    for column in ["from_bank", "to_bank"]:
        chunk[column] = pd.to_numeric(chunk[column], errors="coerce").astype("Int64")

    for column in ["amount_received", "amount_paid"]:
        chunk[column] = pd.to_numeric(chunk[column], errors="coerce")

    for column in [
        "from_account",
        "to_account",
        "receiving_currency",
        "payment_currency",
        "payment_format",
    ]:
        chunk[column] = clean_text(chunk[column])

    chunk["is_laundering"] = (
        pd.to_numeric(chunk["is_laundering"], errors="coerce")
        .fillna(0)
        .clip(lower=0, upper=1)
        .astype("int8")
    )

    invalid_timestamp_rows = int(chunk["timestamp"].isna().sum())
    missing_mandatory_rows = int(chunk[MANDATORY_COLUMNS].isna().any(axis=1).sum())

    input_rows = len(chunk)
    chunk = chunk.dropna(subset=MANDATORY_COLUMNS).reset_index(drop=True)
    output_rows = len(chunk)

    row_numbers = np.arange(
        starting_row_number,
        starting_row_number + output_rows,
        dtype=np.int64,
    )
    chunk.insert(
        0,
        "transaction_id",
        pd.Series(row_numbers).map(lambda value: f"TX-{value:012d}"),
    )

    chunk["from_bank"] = chunk["from_bank"].astype("int32")
    chunk["to_bank"] = chunk["to_bank"].astype("int32")
    chunk["amount_received"] = chunk["amount_received"].astype("float64")
    chunk["amount_paid"] = chunk["amount_paid"].astype("float64")

    chunk["from_account_id"] = (
        chunk["from_bank"].astype("string") + ":" + chunk["from_account"]
    )
    chunk["to_account_id"] = (
        chunk["to_bank"].astype("string") + ":" + chunk["to_account"]
    )

    chunk["transaction_date"] = chunk["timestamp"].dt.date
    chunk["year_month"] = chunk["timestamp"].dt.strftime("%Y-%m")
    chunk["hour"] = chunk["timestamp"].dt.hour.astype("int8")
    chunk["day_of_week"] = chunk["timestamp"].dt.day_name()
    chunk["is_weekend"] = chunk["timestamp"].dt.dayofweek.ge(5)
    chunk["same_bank"] = chunk["from_bank"].eq(chunk["to_bank"])
    chunk["same_account"] = chunk["from_account_id"].eq(chunk["to_account_id"])
    chunk["cross_currency"] = chunk["receiving_currency"].ne(
        chunk["payment_currency"]
    )
    chunk["amount_difference"] = (
        chunk["amount_received"] - chunk["amount_paid"]
    ).abs()
    chunk["conversion_ratio"] = np.where(
        chunk["amount_paid"].abs() > 0,
        chunk["amount_received"] / chunk["amount_paid"],
        np.nan,
    )
    chunk["log_amount_paid"] = np.log1p(chunk["amount_paid"].clip(lower=0))

    quality = {
        "input_rows": input_rows,
        "output_rows": output_rows,
        "dropped_rows": input_rows - output_rows,
        "invalid_timestamp_rows": invalid_timestamp_rows,
        "missing_mandatory_rows": missing_mandatory_rows,
        "laundering_rows": int(chunk["is_laundering"].sum()),
    }
    return chunk, quality


def write_transaction_parquet(
    input_path: Path,
    output_path: Path,
    chunk_size: int,
) -> dict[str, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer: pq.ParquetWriter | None = None
    next_transaction_number = 1
    totals = {
        "input_rows": 0,
        "output_rows": 0,
        "dropped_rows": 0,
        "invalid_timestamp_rows": 0,
        "missing_mandatory_rows": 0,
        "laundering_rows": 0,
        "chunks_processed": 0,
    }

    try:
        csv_reader = pd.read_csv(
            input_path,
            chunksize=chunk_size,
            low_memory=False,
        )

        for chunk_number, raw_chunk in enumerate(csv_reader, start=1):
            prepared_chunk, quality = prepare_chunk(
                raw_chunk,
                starting_row_number=next_transaction_number,
            )

            next_transaction_number += len(prepared_chunk)
            table = pa.Table.from_pandas(prepared_chunk, preserve_index=False)

            if writer is None:
                writer = pq.ParquetWriter(
                    output_path,
                    table.schema,
                    compression="zstd",
                    use_dictionary=True,
                )

            writer.write_table(table)

            for key in [
                "input_rows",
                "output_rows",
                "dropped_rows",
                "invalid_timestamp_rows",
                "missing_mandatory_rows",
                "laundering_rows",
            ]:
                totals[key] += quality[key]

            totals["chunks_processed"] += 1
            LOGGER.info(
                "Processed chunk %s | source rows: %s | retained rows: %s",
                chunk_number,
                f"{quality['input_rows']:,}",
                f"{quality['output_rows']:,}",
            )
    finally:
        if writer is not None:
            writer.close()

    if writer is None:
        raise ValueError("The source CSV contained no readable data rows.")

    return totals


def sql_path(path: Path) -> str:
    return path.resolve().as_posix().replace("'", "''")


def create_account_features(
    transactions_path: Path,
    accounts_output_path: Path,
) -> None:
    accounts_output_path.parent.mkdir(parents=True, exist_ok=True)

    transactions_sql_path = sql_path(transactions_path)
    accounts_sql_path = sql_path(accounts_output_path)

    query = f"""
    COPY (
        WITH account_events AS (
            SELECT
                transaction_id,
                from_account_id AS account_id,
                to_account_id AS counterparty_account_id,
                'outgoing' AS direction,
                timestamp,
                amount_paid AS transaction_amount,
                is_laundering,
                cross_currency,
                NOT same_bank AS cross_bank
            FROM read_parquet('{transactions_sql_path}')

            UNION ALL

            SELECT
                transaction_id,
                to_account_id AS account_id,
                from_account_id AS counterparty_account_id,
                'incoming' AS direction,
                timestamp,
                amount_received AS transaction_amount,
                is_laundering,
                cross_currency,
                NOT same_bank AS cross_bank
            FROM read_parquet('{transactions_sql_path}')
        )
        SELECT
            account_id,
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
            COUNT(DISTINCT counterparty_account_id) AS unique_counterparties,
            COUNT(DISTINCT transaction_id) FILTER (
                WHERE is_laundering = 1
            ) AS laundering_transaction_count,
            COUNT(DISTINCT transaction_id) FILTER (
                WHERE cross_currency
            ) AS cross_currency_transaction_count,
            COUNT(DISTINCT transaction_id) FILTER (
                WHERE cross_bank
            ) AS cross_bank_transaction_count,
            MIN(timestamp) AS first_activity_timestamp,
            MAX(timestamp) AS last_activity_timestamp,
            MAX(is_laundering) AS has_laundering_activity,
            (
                COUNT(DISTINCT transaction_id) FILTER (
                    WHERE is_laundering = 1
                )::DOUBLE
                / NULLIF(COUNT(DISTINCT transaction_id), 0)
            ) AS laundering_transaction_rate
        FROM account_events
        GROUP BY account_id
        ORDER BY account_id
    )
    TO '{accounts_sql_path}'
    (FORMAT PARQUET, COMPRESSION ZSTD);
    """

    connection = duckdb.connect()
    try:
        connection.execute(query)
    finally:
        connection.close()


def enrich_report(
    report: dict[str, int],
    transactions_path: Path,
    accounts_path: Path,
) -> dict[str, object]:
    transactions_sql_path = sql_path(transactions_path)
    accounts_sql_path = sql_path(accounts_path)

    connection = duckdb.connect()
    try:
        summary = connection.execute(
            f"""
            SELECT
                MIN(timestamp) AS min_timestamp,
                MAX(timestamp) AS max_timestamp,
                COUNT(DISTINCT from_account_id) AS unique_source_accounts,
                COUNT(DISTINCT to_account_id) AS unique_destination_accounts,
                COUNT(DISTINCT payment_format) AS payment_format_count,
                COUNT(DISTINCT payment_currency) AS payment_currency_count
            FROM read_parquet('{transactions_sql_path}')
            """
        ).fetchone()

        account_count = connection.execute(
            f"SELECT COUNT(*) FROM read_parquet('{accounts_sql_path}')"
        ).fetchone()[0]
    finally:
        connection.close()

    output = dict(report)
    output.update(
        {
            "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
            "minimum_timestamp": summary[0].isoformat() if summary[0] else None,
            "maximum_timestamp": summary[1].isoformat() if summary[1] else None,
            "unique_source_accounts": int(summary[2]),
            "unique_destination_accounts": int(summary[3]),
            "payment_format_count": int(summary[4]),
            "payment_currency_count": int(summary[5]),
            "account_feature_rows": int(account_count),
            "laundering_rate": (
                report["laundering_rows"] / report["output_rows"]
                if report["output_rows"]
                else math.nan
            ),
            "transactions_output": str(transactions_path),
            "accounts_output": str(accounts_path),
        }
    )
    return output


def inspect_prepared_pair(transactions_path: Path, accounts_path: Path) -> bool:
    """Return True only for a complete, readable pair; never modify either file."""
    paths = (transactions_path, accounts_path)
    present = [path for path in paths if path.exists() or path.is_symlink()]
    if not present:
        return False

    if len(present) != len(paths):
        missing = [str(path) for path in paths if path not in present]
        raise RuntimeError(
            "The prepared dataset is incomplete. Missing: " + ", ".join(missing)
            + ". Restore the matching file, or back up and move BOTH prepared "
            "Parquets away before running again. Existing files are unchanged."
        )

    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Prepared file is not a nonempty file: {path}. "
                             "Back up and move the prepared pair away before rebuilding.")
        try:
            parquet = pq.ParquetFile(path)
            try:
                if parquet.metadata.num_rows <= 0:
                    raise ValueError("Parquet contains no rows.")
            finally:
                parquet.close()
        except Exception as error:
            raise ValueError(f"Existing Parquet is not readable: {path}. "
                             "Restore the matching pair or move both files away "
                             "before rebuilding; nothing was replaced.") from error
    return True


def prepare_full_data(args: argparse.Namespace) -> None:
    """Create only when both output Parquets are absent; stage before publication."""
    input_path = args.input.resolve()
    transactions_path = args.transactions_output.resolve()
    accounts_path = args.accounts_output.resolve()
    report_path = args.report_output.resolve()
    if len({input_path, transactions_path, accounts_path, report_path}) != 4:
        raise ValueError("The raw input, both Parquets and report must have different paths.")

    if inspect_prepared_pair(transactions_path, accounts_path):
        LOGGER.info("SKIPPED: Both full prepared Parquets already exist. "
                    "No data was downloaded, regenerated or overwritten.")
        LOGGER.info("Transactions: %s", transactions_path)
        LOGGER.info("Account features: %s", accounts_path)
        if not report_path.is_file():
            LOGGER.info("Preparation report is missing; the existing Parquets are "
                        "preserved. Run the validation script for current validation evidence.")
        LOGGER.info("Next: run scripts/validation/validate_prepared_aml_data.py")
        return

    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive.")

    transactions_path.parent.mkdir(parents=True, exist_ok=True)
    # A lock plus exclusive publication protects the output pair from competing runs.
    lock = transactions_path.parent / ".full_build_lock"
    try:
        lock.mkdir()
    except FileExistsError:
        raise RuntimeError(f"Another preparation may be running, or {lock} is left "
                           "from an interrupted run. Check that no job is running "
                           "before removing the empty lock directory and retrying.") from None

    try:
        # Check again under the lock; the other run may have completed meanwhile.
        if inspect_prepared_pair(transactions_path, accounts_path):
            LOGGER.info("SKIPPED: Both full prepared Parquets already exist.")
            return

        input_path = ensure_source_file(
            input_path=input_path,
            dataset_handle=args.kaggle_dataset,
            dataset_file=args.kaggle_file,
            skip_download=args.skip_download,
            force_download=args.force_download,
        )
        validate_source_header(input_path)
        accounts_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.parent.mkdir(parents=True, exist_ok=True)

        with ExitStack() as stack:
            # Keep temporary files on their destination filesystem. No partial
            # transaction/account outputs appear at the final paths during processing.
            def staged_file(path: Path) -> Path:
                folder = stack.enter_context(tempfile.TemporaryDirectory(
                    prefix=".aml_full_build_", dir=path.parent))
                return Path(folder) / path.name

            staged_tx = staged_file(transactions_path)
            staged_ac = staged_file(accounts_path)
            staged_report = staged_file(report_path)
            LOGGER.info("Preparing transaction data from %s", input_path)
            report = write_transaction_parquet(
                input_path=input_path, output_path=staged_tx, chunk_size=args.chunk_size)
            LOGGER.info("Creating account-level analytical features.")
            create_account_features(staged_tx, staged_ac)
            inspect_prepared_pair(staged_tx, staged_ac)

            full_report = enrich_report(report, staged_tx, staged_ac)
            full_report.update(transactions_output=str(transactions_path),
                               accounts_output=str(accounts_path))
            staged_report.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

            # An existing destination must never be overwritten. Hard links
            # publish fully written files exclusively (including local NTFS).
            # Roll back only links created by this run if publication fails.
            published = []
            try:
                for stage, path in ((staged_tx, transactions_path),
                                    (staged_ac, accounts_path)):
                    os.link(stage, path)
                    published.append((stage, path))
                # A historical report can be supplied in the ZIP; refresh it
                # only after successfully generating the new pair.
                staged_report.replace(report_path)
            except BaseException:
                for stage, path in reversed(published):
                    if path.exists() and path.samefile(stage):
                        path.unlink()
                raise

        LOGGER.info("Data preparation completed.")
        LOGGER.info("Transactions: %s", transactions_path)
        LOGGER.info("Account features: %s", accounts_path)
        LOGGER.info("Quality report: %s", report_path)
    finally:
        lock.rmdir()


def main() -> int:
    configure_logging()
    args = parse_args()
    try:
        prepare_full_data(args)
    except KeyboardInterrupt:
        LOGGER.warning("Preparation interrupted. Check the existing files before retrying.")
        return 130
    except Exception as error:
        LOGGER.error("Preparation stopped: %s", error)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
