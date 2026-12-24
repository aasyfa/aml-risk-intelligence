r"""
========================================================================================================================================
Project: Multi-Cloud AML Risk Intelligence Engine — Streamlit V2
Script:  prepare_cloud_data_sample.py
Purpose: Creating a Smaller, Representative AML Dataset for Cloud Deployment
========================================================================================================================================

1. Introduction
----------------------------------------------------------------------------------------------------------------------------------------
The full AML dataset supports detailed local analysis, but a smaller, representative dataset is useful for cloud hosting and
deployment comparisons. This script creates a portable sample using the full prepared IBM AML data, retaining important transaction
categories, rare groups and extreme values. It recalculates account features from the selected transactions (not full account histories).
Using DuckDB, it compares the sample with the full data and publishes the sample only after all 21 audit checks pass. The same approved
bundle can be reused with Streamlit Community Cloud, OCI, Azure, Google Cloud, AWS or Databricks; no cloud account is needed to create it.

2. Input Data and Generated Files
----------------------------------------------------------------------------------------------------------------------------------------
Keep this script in scripts/data/ within the project folder. The full prepared data remains unchanged throughout sample preparation.
Input Files:
    data/processed/aml_transactions.parquet                   - Full prepared transaction dataset.
    data/processed/aml_account_risk_features.parquet          - Full prepared account-level risk dataset.
Generated Files (all five are stored together under data/cloud_sample/):
    aml_transactions.parquet                                 - Representative transaction sample.
    aml_account_risk_features.parquet                        - Account features recalculated from sampled transactions.
    aml_cloud_data_validation_report.json                    - Cloud sample validation results and dataset statistics.
    aml_data_quality_report.json                             - Sample preparation summary.
    cloud_sample_audit.json                                  - Comparison with full data, 21 quality checks and file fingerprints.

3. How to Run This Script
----------------------------------------------------------------------------------------------------------------------------------------
Open the project folder in Visual Studio Code (VS Code), select Terminal > New Terminal, and use PowerShell at the project root.
Use the project Python environment configured in the implementation guide. For a new terminal, set $PY to the interpreter path:
    $PY = (Resolve-Path ".\multi_cloud_aml_env\Scripts\python.exe").Path
If your environment has a different name, adjust the path. Complete the environment setup in the guide before running these commands.
Stop any running application, API, data job or notebook using the sample files; keep the full source files stable during preparation.
The standalone sample script requires DuckDB; the project environment normally includes it through requirements.txt:
    & $PY -m pip install "duckdb>=1.4,<2.0"

Step 1: Download and Prepare the Full Dataset (First Project Setup)
For the first project setup, the original CSV and prepared data are not included. Install KaggleHub and run the full-data preparation
script to download HI-Small_Trans.csv from Kaggle, save it in data/raw/, and generate the two full Parquet files and preparation report:
    & $PY -m pip install kagglehub
    & $PY scripts/data/prepare_aml_data.py
Step 2: Validate the Full Prepared Dataset
    & $PY scripts/validation/validate_prepared_aml_data.py
    Confirm validation_status is "passed" before creating a new sample. If the full data has already been prepared and validated,
    you can proceed directly to Step 3.

Step 3: Generate the Cloud Sample
    & $PY scripts/data/prepare_cloud_data_sample.py
    Alternatively, with the correct Python environment activated: python scripts/data/prepare_cloud_data_sample.py
    Run these commands from the project root; there is no need to change into scripts/data/.

Step 4: Review the Results
    Confirm the terminal displays [6/6] Approved sample ready, or SKIPPED for an existing approved bundle. Open cloud_sample_audit.json
    in VS Code Explorer and confirm status is "passed" and all 21 checks are true. Keep the five approved files together.

4. Sampling and Quality Checks
----------------------------------------------------------------------------------------------------------------------------------------
The default initial target is 950,000 transactions with seed 42; extra original records may be added to retain rare groups and extremes.
The script uses deterministic selection and exact continuous quantiles for repeatable measurements with the same source/settings and
compatible DuckDB version. Checks cover schema, unique IDs, target classes, category coverage, distributions, account links and size.
The combined Parquet size must be at most 70 MiB, and each Parquet must be smaller than 50 MiB. The reference full dataset produced
996,203 transactions, 369,805 accounts and 54.72 MiB of Parquet data; actual results depend on the inputs and sampling settings.

5. How the Script Handles Existing Samples
----------------------------------------------------------------------------------------------------------------------------------------
    No sample or empty folder       : Build and audit a new sample using the full prepared pair; publish only after all checks pass.
    Complete approved sample        : Verify the five files and fingerprints; print SKIPPED without regenerating or replacing files.
    Approved sample without full data: Reuse it in a cloud-only checkout; no full-data download is required for this verification.
    Sample differs from full source : Stop if both full files are present but their fingerprints differ from the sample's source audit.
    Partial, damaged or extra files : Stop safely; restore the matching approved bundle or move the existing files to a safe location.
    New candidate fails audit      : Do not publish it; review data/cloud_sample_failed_audit.json.
If a different target or seed is requested for an approved sample, it is preserved. To deliberately rebuild, stop any running apps or
data jobs, back up and move the entire data/cloud_sample/ folder away (or remove all five files after backup), then rerun this script.
Keep the full prepared pair intact; if the source changes, validate the new full pair before rebuilding. For leftover locks or recovery
backups, follow the terminal instructions and inspect them before removing an empty lock directory.

6. Optional Execution Commands
----------------------------------------------------------------------------------------------------------------------------------------
From the project root in the same PowerShell terminal:
    & $PY scripts/data/prepare_cloud_data_sample.py --target 950000 --seed 42  - Set the initial target and repeatable selection seed.
    & $PY scripts/data/prepare_cloud_data_sample.py --no-overwrite           - Legacy option; approved samples are protected by default.
    & $PY scripts/data/prepare_cloud_data_sample.py --help                   - Display available options.
On Linux/macOS, use the project Python environment (create it with python3.12 -m venv multi_cloud_aml_env when needed), activate it
with source multi_cloud_aml_env/bin/activate, install "duckdb>=1.4,<2.0" with python -m pip, then run the same project-root script
commands using python instead of & $PY.

7. Next Step: Use the Approved Data for Cloud Deployment
----------------------------------------------------------------------------------------------------------------------------------------
For Streamlit Community Cloud, stage the five approved files and required application/runtime files as directed in the project guide,
then run scripts/data/verify_cloud_git.py before committing or pushing to GitHub. For other cloud platforms, copy or upload the bundle
to the chosen storage or ingest the Parquet tables and retain the JSON reports as evidence. Use the same approved sample and settings
across providers for fair comparisons. Cloud storage, permissions, connectivity, training, and deployment are separate steps;
this script does not upload data, train models or deploy the application.

========================================================================================================================================
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile

try:
    import duckdb
except ImportError:
    raise SystemExit(
        "DuckDB is missing. In VS Code, select the project's Python environment "
        'and run: python -m pip install "duckdb>=1.4,<2.0". '
        "See the instructions at the top of this file."
    )

# Keep the original names and schema, but in a different data subdirectory.
TX = "aml_transactions.parquet"
AC = "aml_account_risk_features.parquet"
QUALITY = "aml_cloud_data_validation_report.json"
PREPARATION = "aml_data_quality_report.json"
AUDIT = "cloud_sample_audit.json"
MIB = 1024 ** 2
DIMENSIONS = (
    "transaction_date", "year_month", "payment_format", "payment_currency",
    "receiving_currency", "is_laundering", "hour", "day_of_week",
    "is_weekend", "same_bank", "same_account", "cross_currency",
    "from_bank", "to_bank",
)
JOINTS = (
    "transaction_date, payment_format, is_laundering",
    "payment_format, payment_currency, receiving_currency, is_laundering",
)
Q = (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)


# The script is independent of your terminal's working directory.
# Place it in scripts/data (recommended) or anywhere under the project root.
ARTIFACTS = {TX, AC, QUALITY, PREPARATION, AUDIT}


def find_project_root() -> Path:
    """Find the containing project, not a folder based on the shell location."""
    for parent in Path(__file__).resolve().parents:
        # Full data and scripts are sufficient in a provider-neutral project.
        # The requirements file is an alternative marker for the original project
        # when full data has not yet been prepared.
        if (parent / "scripts").is_dir() and (
            (parent / "data/processed").is_dir() or (parent / "requirements.txt").is_file()
        ):
            return parent
    raise FileNotFoundError(
        "Project root not found. Place this file inside the AML project at "
        "scripts/data/prepare_cloud_data_sample.py under the project root. "
        "Keep scripts/ and data/processed/ in the same project. "
        "An existing requirements.txt can also identify the root before data preparation."
    )


def configure_duckdb(connection) -> None:
    """Use a moderate memory budget on a local computer."""
    connection.execute("SET threads=4")
    connection.execute("SET memory_limit='3GB'")


def get_input_paths(root: Path) -> tuple[Path, Path]:
    """Keep the source pair separate from everything this script writes."""
    full_dir = root / "data/processed"
    full_tx, full_ac = full_dir / TX, full_dir / AC
    if not (full_tx.is_file() and full_ac.is_file()):
        missing = [str(p) for p in (full_tx, full_ac) if not p.is_file()]
        raise FileNotFoundError(
            "Missing full prepared input(s):\n  " + "\n  ".join(missing) +
            "\nPrepare the full dataset first. If your project supplies the original "
            "full-data preparation script, run python scripts/data/prepare_aml_data.py "
            "from the project root. Then return to scripts/data and run this script again."
        )
    return full_tx, full_ac


def is_link_or_junction(path: Path) -> bool:
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def check_existing_sample(final_dir: Path) -> bool:
    """Return True for an intact approved bundle; preserve all other files."""
    if is_link_or_junction(final_dir) or (final_dir.exists() and not final_dir.is_dir()):
        raise ValueError(f"Expected an ordinary sample directory: {final_dir}")
    if not final_dir.exists():
        return False
    entries = list(final_dir.iterdir())
    if not entries:
        return False
    unexpected = [p.name for p in entries
                  if p.name not in ARTIFACTS or not p.is_file()
                  or is_link_or_junction(p)]
    if unexpected:
        raise ValueError(
            "The sample folder contains unexpected entries: "
            + ", ".join(sorted(unexpected))
            + ". Move them somewhere safe; no existing files were removed."
        )
    missing = ARTIFACTS - {p.name for p in entries}
    if missing:
        raise RuntimeError(
            "The existing cloud sample bundle is incomplete. Missing: "
            + ", ".join(sorted(missing))
            + ". Restore the matching five-file bundle or back up and move "
              "the entire cloud_sample folder away before rebuilding. "
              "No existing files were removed."
        )
    try:
        verify_candidate(final_dir)
    except Exception as error:
        raise RuntimeError(
            f"The existing sample could not be verified: {error}. "
            "Restore the approved bundle or back up and move the entire "
            "cloud_sample folder away before rebuilding. Nothing was replaced."
        ) from error
    return True


def verify_candidate(stage: Path) -> None:
    """Check the complete file set and hashes before publishing it."""
    if {p.name for p in stage.iterdir()} != ARTIFACTS:
        raise RuntimeError("Candidate does not contain exactly five expected files.")
    audit = json.loads((stage / AUDIT).read_text(encoding="utf-8"))
    checks = audit.get("checks", {})
    if audit.get("status") != "passed" or len(checks) != 21 or not all(
        result is True for result in checks.values()
    ):
        raise RuntimeError("Candidate audit did not pass all 21 checks.")
    for name in ARTIFACTS - {AUDIT}:
        path = stage / name
        entry = audit["cloud_files"].get(name, {})
        if (not path.is_file() or path.stat().st_size != entry.get("size_bytes")
                or sha256(path) != entry.get("sha256")):
            raise RuntimeError(f"Candidate file failed integrity check: {name}")


def promote_candidate(stage: Path, final_dir: Path) -> None:
    """Publish only to an absent or empty sample directory after all checks pass."""
    verify_candidate(stage)
    if check_existing_sample(final_dir):
        raise RuntimeError("An approved sample appeared during preparation. "
                           "It was preserved; run again to reuse it.")
    if final_dir.exists():
        # rmdir is deliberately non-recursive and refuses nonempty folders.
        final_dir.rmdir()
    stage.rename(final_dir)


def run_preparation(target: int, seed: int) -> None:
    """Reuse a verified sample; otherwise lock, build and publish only when absent."""
    root = find_project_root()
    final_dir = root / "data/cloud_sample"
    full_dir = root / "data/processed"
    if final_dir.resolve() == full_dir.resolve():
        raise ValueError("The sample directory must not be the full data directory.")

    # Check the sample before requiring full inputs: a valid sample-only
    # checkout should be reusable as a standalone deployment dataset.
    if check_existing_sample(final_dir):
        audit = json.loads((final_dir / AUDIT).read_text(encoding="utf-8"))
        print(f"SKIPPED: Approved sample already exists: {final_dir}", flush=True)
        print("All 21 audit checks passed and the stored file fingerprints match.", flush=True)
        full_paths = [full_dir / TX, full_dir / AC]
        if all(p.is_file() for p in full_paths):
            current = {p.name: {"size_bytes": p.stat().st_size, "sha256": sha256(p)}
                       for p in full_paths}
            if current != audit.get("source_files"):
                print("WARNING: The existing approved sample belongs to different "
                      "full source files. It was preserved. Back up and move the "
                      "complete sample away if you intend to sample the current full data.",
                      file=sys.stderr, flush=True)
                # A valid but stale sample is not approved for comparison to
                # the current full pair; stop the subsequent deployment workflow.
                raise RuntimeError("Existing sample is valid but does not match the current full data.")
        if audit.get("target") != target or audit.get("seed") != seed:
            print("Note: Requested target/seed do not change an existing approved sample. "
                  "Move the complete bundle away first to rebuild with new settings.", flush=True)
        print("No sample files were regenerated, overwritten or deleted.", flush=True)
        return

    full_tx, full_ac = get_input_paths(root)
    lock = final_dir.parent / ".cloud_build_lock"
    try:
        lock.mkdir()
    except FileExistsError:
        raise RuntimeError(
            f"Another build may be running, or an interrupted run left {lock}. "
            "Check that no build is running. Inspect any recovery backups "
            "(data/.cloud_build_previous_*/previous); only then remove the empty "
            "lock directory manually and retry."
        ) from None
    try:
        # Preserve backups made by older versions of this script.
        leftovers = list(final_dir.parent.glob(".cloud_build_previous_*/previous"))
        if leftovers:
            raise RuntimeError(
                "A recovery backup from an earlier run exists: "
                + ", ".join(str(p) for p in leftovers)
                + ". Inspect it first. Restore the previous sample if appropriate, "
                  "or move the backup to a safe location before retrying."
            )
        if check_existing_sample(final_dir):
            print(f"SKIPPED: Approved sample already exists: {final_dir}", flush=True)
            return
        print(f"Project: {root}", flush=True)
        print(f"Target: {target:,} transactions before coverage additions; seed: {seed}",
              flush=True)
        build(full_tx, full_ac, final_dir, target, seed)
    finally:
        lock.rmdir()


# Account features: the same aggregation used for the full dataset.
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
        configure_duckdb(connection)
        if accounts_output_path.exists():
            raise FileExistsError(f"Candidate account file already exists: {accounts_output_path}")
        connection.execute(query)
    finally:
        connection.close()


# Dataset validation: same required schema and report as the original validator.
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
    return path.resolve().as_posix().replace("'", "''")


def _quote(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def _relation(path: Path) -> str:
    return f"read_parquet('{_escape(path)}')"


def _columns(connection: duckdb.DuckDBPyConnection, path: Path) -> list[str]:
    rows = connection.execute(
        f"DESCRIBE SELECT * FROM {_relation(path)}"
    ).fetchall()
    return [str(row[0]) for row in rows]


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
        "path": f"data/cloud_sample/{path.name}",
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


# Selection, measurements, and validation: original 21-rule sampling method.
def relation(path: Path) -> str:
    return "read_parquet('" + path.resolve().as_posix().replace("'", "''") + "')"


def sql_string(path: Path) -> str:
    return "'" + path.resolve().as_posix().replace("'", "''") + "'"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, default=str, allow_nan=False), encoding="utf-8")


def distribution(c, table: str, columns: str) -> dict:
    return {tuple(str(x) for x in row[:-1]): int(row[-1])
            for row in c.execute(f"SELECT {columns}, count(*) FROM {table} GROUP BY ALL").fetchall()}


def compare_distribution(c, columns: str, n_full: int, n_sample: int) -> dict:
    full = distribution(c, "full_tx", columns)
    sample = distribution(c, "sample_tx", columns)
    missing = sorted(set(full) - set(sample))
    extra = sorted(set(sample) - set(full))
    tvd = .5 * sum(abs(full.get(k, 0) / n_full - sample.get(k, 0) / n_sample)
                   for k in set(full) | set(sample))
    report = {
        "full_categories": len(full), "sample_categories": len(sample),
        "missing_category_count": len(missing), "missing_examples": missing[:20],
        "unexpected_categories": extra[:20], "total_variation_distance": tvd,
        "min_sample_group_count": min(sample.values(), default=0),
        "groups_below_three_where_full_at_least_three": sum(
            sample.get(k, 0) < 3 for k, v in full.items() if v >= 3),
        "groups_below_five_where_full_at_least_five": sum(
            sample.get(k, 0) < 5 for k, v in full.items() if v >= 5),
    }
    if len(full) <= 400:
        report["groups"] = [{"category": k, "full_count": v, "sample_count": sample.get(k, 0),
                             "full_share": v/n_full, "sample_share": sample.get(k, 0)/n_sample}
                            for k, v in sorted(full.items())]
    return report


def quantile_comparison(c, table1, table2, column, group=None):
    # Exact continuous quantiles avoid run-to-run variation in approximate,
    # parallel aggregate estimates. The same probabilities and tolerances apply.
    def scan(table):
        group_sql = f"{group}," if group else "'all',"
        return {str(r[0]): {"rows": int(r[1]), "finite": int(r[2]), "min": r[3], "max": r[4], "quantiles": r[5]}
                for r in c.execute(f"""
                  SELECT {group_sql} count(*), count(*) FILTER (WHERE isfinite({column})),
                    min({column}) FILTER (WHERE isfinite({column})),
                    max({column}) FILTER (WHERE isfinite({column})),
                    quantile_cont({column}, {list(Q)}) FILTER (WHERE isfinite({column}))
                  FROM {table} GROUP BY 1
                """).fetchall()}
    full, sample = scan(table1), scan(table2)
    result = {}
    for k, a in full.items():
        b = sample.get(k)
        if not b or not a["quantiles"] or not b["quantiles"]:
            result[k] = {"full": a, "sample": b, "quantile_relative_errors": None}
            continue
        errors = [abs(x-y) / max(abs(x), 1.0) for x,y in zip(a["quantiles"],b["quantiles"])]
        result[k] = {"full": a, "sample": b, "quantile_relative_errors": errors,
                     "finite_share_difference": abs(a["finite"]/a["rows"]-b["finite"]/b["rows"])}
    return result


def build(full_tx: Path, full_ac: Path, final_dir: Path,
          target: int, seed: int) -> None:
    if target < 10000:
        raise ValueError("Target must be at least 10,000; tiny samples cannot support this audit.")
    # The complete source is read only. Compare fingerprints before/after the build.
    source_before = {p.name: {"size_bytes": p.stat().st_size, "sha256": sha256(p)}
                     for p in (full_tx, full_ac)}
    print("[1/6] Reading and sampling the full transactions...", flush=True)
    with tempfile.TemporaryDirectory(prefix=".cloud_build_", dir=final_dir.parent) as tmp:
        stage = Path(tmp) / "candidate"
        stage.mkdir()
        t, a = stage / TX, stage / AC
        with duckdb.connect() as c:
            configure_duckdb(c)
            c.execute(f"CREATE VIEW full_tx AS SELECT * FROM {relation(full_tx)}")
            c.execute(f"CREATE VIEW full_ac AS SELECT * FROM {relation(full_ac)}")
            n = c.execute("SELECT count(*) FROM full_tx").fetchone()[0]
            if target >= n:
                raise ValueError("Cloud target must be smaller than the full dataset.")
            frac = target / n
            # A prepared IBM source must contain both labels and all required rows.
            if set(x[0] for x in c.execute("SELECT DISTINCT is_laundering FROM full_tx").fetchall()) != {0, 1}:
                raise ValueError("Full transactions must contain both source labels 0 and 1.")
            # Rank deterministic MD5 hashes within date × payment format × source label.
            # Minimum 5 per existing primary stratum, or all rows if the stratum has fewer.
            c.execute(f"""
                CREATE TEMP TABLE selected AS
                SELECT transaction_id FROM (
                  SELECT transaction_id,
                    row_number() OVER (PARTITION BY {JOINTS[0]} ORDER BY
                      md5(transaction_id || ':{seed}'), transaction_id) AS rn,
                    count(*) OVER (PARTITION BY {JOINTS[0]}) AS n_stratum
                  FROM full_tx
                ) WHERE rn <= least(n_stratum, greatest(5, round(n_stratum * {frac})))
            """)
            base = c.execute("SELECT count(*) FROM selected").fetchone()[0]

            print(f"[2/6] Base rows: {base:,}. Adding rare groups and time/amount extremes...", flush=True)
            # Supplement rare categories using actual, unmodified source records only.
            # Minimum three examples per bank; five per observed corridor/label,
            # temporal or flag group. Account identifiers are entities, not categorical coverage targets.
            for cols, floor in [("from_bank", 3), ("to_bank", 3), (JOINTS[1], 5)] + [
                (d, 5) for d in DIMENSIONS if d not in ("from_bank", "to_bank")
            ]:
                c.execute(f"""
                  INSERT INTO selected
                  WITH current_counts AS (
                    SELECT {cols}, count(*) AS already
                    FROM full_tx SEMI JOIN selected USING(transaction_id)
                    GROUP BY ALL
                  ), candidates AS (
                    SELECT transaction_id, {cols},
                      row_number() OVER (PARTITION BY {cols} ORDER BY
                        md5(transaction_id || ':{seed}'), transaction_id) AS rn
                    FROM full_tx ANTI JOIN selected USING(transaction_id)
                  )
                  SELECT candidates.transaction_id
                  FROM candidates LEFT JOIN current_counts USING ({cols})
                  WHERE rn <= greatest({floor} - coalesce(already, 0), 0)
                """)
            # Preserve temporal endpoints and real min/max paid and received records per currency.
            for column, group in [("timestamp", "year_month"), ("amount_paid", "payment_currency"),
                                  ("amount_received", "receiving_currency")]:
                for direction in ["ASC", "DESC"]:
                    c.execute(f"""
                      INSERT INTO selected
                      SELECT transaction_id FROM (
                        SELECT transaction_id,
                          row_number() OVER (PARTITION BY {group} ORDER BY
                            {column} {direction} NULLS LAST, transaction_id) AS rn
                        FROM full_tx
                      ) WHERE rn=1 AND transaction_id NOT IN (SELECT transaction_id FROM selected)
                    """)
            c.execute(f"""
              COPY (SELECT f.* FROM full_tx f SEMI JOIN selected s USING(transaction_id)
                    ORDER BY timestamp, transaction_id)
              TO {sql_string(t)} (FORMAT PARQUET, COMPRESSION ZSTD)
            """)
        print("[3/6] Rebuilding linked account features from selected transactions...", flush=True)
        # Reuse the original account feature SQL, embedded in this file.
        create_account_features(t, a)
        print("[4/6] Comparing categories, amounts, account links and quality checks...", flush=True)
        with duckdb.connect() as c:
            configure_duckdb(c)
            for name, path in [("full_tx",full_tx), ("full_ac",full_ac), ("sample_tx",t),("sample_ac",a)]:
                c.execute(f"CREATE VIEW {name} AS SELECT * FROM {relation(path)}")
            nt = c.execute("SELECT count(*) FROM sample_tx").fetchone()[0]
            na = c.execute("SELECT count(*) FROM sample_ac").fetchone()[0]
            if not 0 < nt < n:
                raise ValueError("The selected sample must contain fewer rows than the full dataset.")
            nfa = c.execute("SELECT count(*) FROM full_ac").fetchone()[0]
            cat = {cols: compare_distribution(c, cols, n, nt) for cols in (*DIMENSIONS,*JOINTS)}
            numeric = {col: quantile_comparison(c,"full_tx","sample_tx",col,group)
                       for col, group in [("amount_paid","payment_currency"),("amount_received","receiving_currency"),
                                          ("log_amount_paid",None),("conversion_ratio",None)]}
            # Account counts/quantiles naturally change when links are omitted; disclose rather than claim parity.
            account_diagnostics = {col: quantile_comparison(c,"full_ac","sample_ac",col)
                for col in ("total_transactions","unique_counterparties","maximum_transaction_amount",
                            "laundering_transaction_count","laundering_transaction_rate")}
            tx_report = _dataset_report(c,t,"transaction_id","is_laundering",
                ("payment_format","payment_currency","receiving_currency","day_of_week"))
            ac_report = _dataset_report(c,a,"account_id","has_laundering_activity")
            tx_report["path"] = f"data/cloud_sample/{TX}"
            ac_report["path"] = f"data/cloud_sample/{AC}"
            unmatched = c.execute("""
                SELECT count(*) FROM (
                  SELECT from_account_id AS account_id FROM sample_tx
                  UNION SELECT to_account_id AS account_id FROM sample_tx
                ) ids ANTI JOIN sample_ac USING(account_id)
            """).fetchone()[0]
            extras = c.execute("""
                SELECT count(*) FROM sample_ac ANTI JOIN (
                  SELECT from_account_id AS account_id FROM sample_tx
                  UNION SELECT to_account_id AS account_id FROM sample_tx
                ) ids USING(account_id)
            """).fetchone()[0]
            totals = c.execute("""SELECT sum(outgoing_events),sum(incoming_events)
                                  FROM sample_ac""").fetchone()
            # No new records: exact original ID lineage (all columns were copied verbatim).
            unknown = c.execute("SELECT count(*) FROM sample_tx ANTI JOIN full_tx USING(transaction_id)").fetchone()[0]
            full_label = c.execute("SELECT count(*) FROM full_tx WHERE is_laundering=1").fetchone()[0]
            cloud_label = int(tx_report["target_distribution"].get("1",0))
            finite_ok = all(item.get("finite_share_difference",1) <= .002
                            for comp in numeric.values() for item in comp.values())
            # Gate robust quantiles for well-populated currency groups; report tail errors separately.
            # Small denominators and highly skewed extreme amounts are not suitable universal gates.
            robust_ok = all(max(item["quantile_relative_errors"][:5]) <= .20
                for col, comp in numeric.items() for item in comp.values()
                if (col in ("amount_paid","amount_received","log_amount_paid") and
                    item["sample"] and item["sample"]["rows"] >= 1000 and item["quantile_relative_errors"] is not None))
            low_card = [d for d in cat if d not in ("from_bank","to_bank")]
            checks = {
                "transactions_schema_complete": TRANSACTION_REQUIRED_COLUMNS <= set(tx_report["columns"]),
                "accounts_schema_complete": ACCOUNT_REQUIRED_COLUMNS <= set(ac_report["columns"]),
                "transaction_schema_matches_full": c.execute("DESCRIBE full_tx").fetchall()==c.execute("DESCRIBE sample_tx").fetchall(),
                "account_columns_match_full": set(ac_report["columns"]) == {r[0] for r in c.execute("DESCRIBE full_ac").fetchall()},
                "transaction_ids_unique": tx_report["duplicate_identifier_count"]==0,
                "account_ids_unique": ac_report["duplicate_identifier_count"]==0,
                "transaction_target_has_two_classes": set(tx_report["target_distribution"])=={"0","1"},
                "account_target_has_two_classes": set(ac_report["target_distribution"])=={"0","1"},
                "transaction_nulls_zero": not any(tx_report["null_counts"].values()),
                "account_endpoints_exact": unmatched==0 and extras==0,
                "account_direction_counts_reconcile": list(totals)==[nt,nt],
                "source_transaction_ids_preserved": unknown==0,
                "all_audited_categories_retained": all(v["missing_category_count"]==0 and not v["unexpected_categories"] for v in cat.values()),
                "five_records_where_available_non_bank": all(cat[d]["groups_below_five_where_full_at_least_five"]==0 for d in low_card),
                "three_bank_records_where_available": all(cat[d]["groups_below_three_where_full_at_least_three"]==0 for d in ("from_bank","to_bank")),
                "low_cardinality_tvd_at_most_0_03": all(cat[d]["total_variation_distance"]<=.03 for d in low_card),
                "bank_tvd_at_most_0_10": all(cat[d]["total_variation_distance"]<=.10 for d in ("from_bank","to_bank")),
                "positive_rate_relative_difference_at_most_25pct": abs(cloud_label/nt-full_label/n)/(full_label/n)<=.25,
                "finite_share_difference_at_most_0_002": finite_ok,
                "robust_amount_quantiles_within_20pct": robust_ok,
                "size_budget": (t.stat().st_size+a.stat().st_size)<=70*MIB and max(t.stat().st_size,a.stat().st_size)<50*MIB,
            }
            status = "passed" if all(checks.values()) else "review_required"
            now = datetime.now(timezone.utc).isoformat()
            report = {"validation_status":status,"validated_at":now,"checks":checks,"transactions":tx_report,"accounts":ac_report}
            write_json(stage/QUALITY,report)
            write_json(stage/PREPARATION,{
                "input_rows":n,"output_rows":nt,"dropped_rows":0,
                "intentionally_excluded_by_sampling":n-nt,"minimum_timestamp":str(c.execute("SELECT min(timestamp) FROM sample_tx").fetchone()[0]),
                "maximum_timestamp":str(c.execute("SELECT max(timestamp) FROM sample_tx").fetchone()[0]),
                "account_feature_rows":na,"laundering_rows":cloud_label,"laundering_rate":cloud_label/nt,
                "sampling_note":"Intentional sample exclusion, not rejected or invalid source records.",
                "prepared_at_utc":now
            })
            source_after = {p.name: {"size_bytes": p.stat().st_size, "sha256": sha256(p)}
                            for p in (full_tx, full_ac)}
            if source_after != source_before:
                raise RuntimeError("Full source files changed during preparation. No sample was replaced.")
            audit = {"status":status,"generated_at":now,"target":target,"seed":seed,
                     "base_rows":base,"coverage_rows_added":nt-base,
                     "full_transactions":n,"sample_transactions":nt,"retained_fraction":nt/n,
                     "full_accounts":nfa,"sample_accounts":na,"full_positive_transactions":full_label,
                     "sample_positive_transactions":cloud_label,"full_positive_rate":full_label/n,
                     "sample_positive_rate":cloud_label/nt,"checks":checks,
                     "category_comparison":cat,"numeric_quantile_probabilities":Q,
                     "numeric_quantile_method":"exact_continuous",
                     "numeric_comparison":numeric,"account_diagnostics_not_parity_checks":account_diagnostics,
                     "account_scope":"Recomputed from sampled transactions only; not full histories.",
                     "source_files":source_after,
                     "cloud_files":{p.name:{"size_bytes":p.stat().st_size,"sha256":sha256(p)} for p in (t,a,stage/QUALITY,stage/PREPARATION)}}
            write_json(stage/AUDIT,audit)
        print(json.dumps({k:audit[k] for k in ("status","target","base_rows","coverage_rows_added","full_transactions","sample_transactions","full_accounts","sample_accounts","full_positive_transactions","sample_positive_transactions","full_positive_rate","sample_positive_rate","checks")},indent=2))
        if status != "passed":
            # Keep audit for diagnosis, never promote unapproved data into the active sample folder.
            diagnostic = final_dir.parent / "cloud_sample_failed_audit.json"
            (stage / AUDIT).replace(diagnostic)
            raise RuntimeError(
                f"Sample failed audit. The existing sample was not replaced. "
                f"See {diagnostic}; review failed checks and adjust the target/design."
            )
        print("[5/6] All 21 checks passed. Verifying and promoting the complete sample...", flush=True)
        promote_candidate(stage, final_dir)
        print(f"[6/6] Approved sample ready: {final_dir}", flush=True)
        print(f"Transactions: {nt:,}; accounts: {na:,}; size: "
              f"{sum((final_dir / p).stat().st_size for p in (TX, AC))/MIB:.2f} MiB", flush=True)
        print("Full source pair remains unchanged. The approved Parquet and JSON bundle is ready for use in your chosen deployment.", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Reuse an approved AML sample or generate one only when it is absent."
    )
    parser.add_argument("--target", type=int, default=950000,
                        help="Initial target before rare-group additions (default: 950000).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Repeatable hash selection seed (default: 42).")
    parser.add_argument("--no-overwrite", action="store_true",
                        help="Legacy option; default behavior always reuses a complete approved sample.")
    args = parser.parse_args()
    try:
        run_preparation(args.target, args.seed)
    except KeyboardInterrupt:
        print("Preparation interrupted. Check the active sample and any recovery message.", file=sys.stderr)
        return 130
    except Exception as error:
        print(f"Preparation stopped: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
