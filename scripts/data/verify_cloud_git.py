r"""
========================================================================================================================================
Project: Multi-Cloud AML Risk Intelligence Engine — Streamlit V2
Script:  verify_cloud_git.py
Purpose: Checking GitHub Deployment Readiness Before Publishing the Streamlit App
========================================================================================================================================

1. Introduction
----------------------------------------------------------------------------------------------------------------------------------------
Before publishing the AML Streamlit application to GitHub for cloud deployment, we need to confirm that the repository contains
the correct application files and the approved smaller dataset, without accidentally including full datasets or restricted local files.
This script performs read-only checks on the cloud sample, the Git staging area (index) and named paths in existing Git history.
It does not download, generate, delete, replace or stage data, create commits or push files to GitHub.

2. What This Script Checks
----------------------------------------------------------------------------------------------------------------------------------------
    Cloud sample integrity  : All five approved artifacts, 21 passing audit checks and matching file fingerprints.
    Source consistency      : When both full local Parquet files exist, confirm the sample belongs to those exact full source files.
    Repository readiness    : Git is initialized in the project folder, required runtime files are in the index, and no merge conflicts exist.
    Restricted files        : Check index and named history paths for full/raw data, excluded files, credentials-related names and environments.
    File size and type      : Reject indexed blobs at or above 50 MiB and submodule entries; check sample files are regular staged blobs.
    Exact staged bytes      : Compare staged cloud sample objects to the audited local files, including the JSON report line endings.

3. How to Run This Script
----------------------------------------------------------------------------------------------------------------------------------------
Open the project folder in Visual Studio Code (VS Code), select Terminal > New Terminal, and use PowerShell at the project root.
Use the project Python environment configured in the implementation guide. For a new terminal, set $PY to the interpreter path:
    $PY = (Resolve-Path ".\multi_cloud_aml_env\Scripts\python.exe").Path
If your environment has a different name, adjust the path. Complete the environment setup in the guide before running these commands.
Step 1: Prepare and Validate the Data (First Project Setup)
    The initial project does not include the original CSV or prepared datasets. Follow the data preparation sequence in the guide:
    & $PY -m pip install kagglehub
    & $PY scripts/data/prepare_aml_data.py
    & $PY scripts/validation/validate_prepared_aml_data.py
    & $PY scripts/data/prepare_cloud_data_sample.py
    Confirm each stage succeeds before proceeding. If an approved cloud bundle already exists, a cloud-only checkout can reuse it
    without downloading or preparing the full dataset.

Step 2: Prepare the Git Repository and Stage the Approved Files
    Complete the Git setup and model/runtime preparation steps in the implementation guide. Check git status and stage the required
    Streamlit application files, configuration, trained models, evaluation/explanation outputs, requirements.txt, .gitignore and
    the five approved files under data/cloud_sample/. Do not stage raw/full data, virtual environments or secrets.

    To prevent Git from changing the line endings of audited files on Windows or Linux, add these rules to .gitattributes in the
    project root (preserve any existing rules):
        data/cloud_sample/*.json -text
        data/cloud_sample/*.parquet -text
    Then stage the attributes file and approved sample again:
        git add -- .gitattributes data/cloud_sample/aml_transactions.parquet data/cloud_sample/aml_account_risk_features.parquet
        git add -- data/cloud_sample/aml_cloud_data_validation_report.json data/cloud_sample/aml_data_quality_report.json
        git add -- data/cloud_sample/cloud_sample_audit.json

Step 3: Run the Deployment Readiness Check
    & $PY scripts/data/verify_cloud_git.py
    Alternatively, with the correct Python environment activated: python scripts/data/verify_cloud_git.py
    Confirm the terminal displays PASS: Git readiness checks completed. This script produces terminal results, not a new report file.

Step 4: Review the Staged Changes Before Publishing
    git diff --cached --name-only
    git diff --cached
    Review the staged paths and content for unexpected secrets or files, then follow the guide to commit or push. Repeat verification
    before every commit or push, because the Git index or history may have changed.

4. How the Script Handles Existing Data and Verification Issues
----------------------------------------------------------------------------------------------------------------------------------------
    Approved sample exists         : Reuse and verify the existing files; no data is regenerated. Git readiness checks are never skipped.
    Sample missing                 : Run scripts/data/prepare_cloud_data_sample.py first if the sample has not been created.
    Sample partial, damaged or stale: Restore the matching approved bundle or back it up and move the entire bundle away before rebuilding.
    Staged sample bytes differ     : Correct .gitattributes and restage the approved files; do not edit the audit or regenerate valid data.
    Missing/blocked Git files      : Review the index and history, correct the issue and rerun verification before committing or pushing.
The script returns a nonzero status on a detected failure. A PASS means these specific integrity, path and size checks passed; it is
not a comprehensive secret scan, full history content scan or a test of whether the cloud deployment itself will succeed.

========================================================================================================================================
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
# Do not create a Python cache while importing the read-only runtime verifier.
sys.dont_write_bytecode = True
from apps.streamlit_app.data_mode import verify_cloud_data

CLOUD_DIR = ROOT / "data/cloud_sample"
AUDIT = "cloud_sample_audit.json"
CLOUD = {
    "data/cloud_sample/aml_transactions.parquet",
    "data/cloud_sample/aml_account_risk_features.parquet",
    "data/cloud_sample/aml_cloud_data_validation_report.json",
    "data/cloud_sample/aml_data_quality_report.json",
    f"data/cloud_sample/{AUDIT}",
}
FULL = (
    ROOT / "data/processed/aml_transactions.parquet",
    ROOT / "data/processed/aml_account_risk_features.parquet",
)
REQUIRED = CLOUD | {
    "apps/streamlit_app/aml_risk_app.py", "apps/streamlit_app/data_mode.py",
    "apps/streamlit_app/app_config.py", "configs/app_settings.json",
    "models/transaction_classifier.joblib", "models/transaction_anomaly_detector.joblib",
    "models/account_risk_model.joblib", "models/model_registry.json",
    "outputs/evaluation/aml_model_metrics.csv", "outputs/explanations/aml_feature_importance.csv",
    "requirements.txt", ".gitignore",
}
MAX_BLOB_BYTES = 50 * 1024**2


def git(*args: str) -> str:
    """Run a Git inspection command without optional index writes."""
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0")
    try:
        result = subprocess.run(
            ["git", *args], cwd=ROOT, env=env, check=True,
            capture_output=True, encoding="utf-8", errors="surrogateescape",
        )
    except FileNotFoundError as exc:
        raise RuntimeError("Git is not installed or is not available in this terminal.") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"Git inspection failed: {exc.stderr.strip()}") from exc
    return result.stdout


def forbidden(path: str) -> bool:
    """Keep the existing deployment exclusions."""
    p = path.lower().replace("\\", "/")
    parts = p.split("/")
    name = parts[-1]
    return (
        (p.startswith("data/") and path not in CLOUD and name != ".gitkeep")
        or (name.endswith((".parquet", ".csv", ".zip", ".pem", ".key")) and
            path not in CLOUD and not p.startswith(("outputs/evaluation/", "outputs/explanations/")))
        or any(x in parts for x in ("__pycache__", ".venv", "venv", "env", "multi_cloud_aml_env", ".git"))
        or name == ".env" or name.startswith(".env.") or name == "secrets.toml"
        or "credentials" in name or "service-account" in name
    )


def fingerprint(path: Path) -> dict:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return {"size_bytes": path.stat().st_size, "sha256": digest.hexdigest()}


def check_sample() -> None:
    missing = sorted(p for p in CLOUD if not (ROOT / p).is_file())
    if missing:
        raise RuntimeError(
            f"Missing approved sample artifacts: {missing}. "
            "If the sample has not yet been prepared, run "
            "scripts/data/prepare_cloud_data_sample.py. If it is incomplete, "
            "restore the full bundle or back it up and move it away before rebuilding."
        )

    # Use the same runtime integrity checks used by the Streamlit app.
    verify_cloud_data(ROOT)
    audit = json.loads((CLOUD_DIR / AUDIT).read_text(encoding="utf-8"))
    checks = audit.get("checks", {})
    if not isinstance(checks, dict) or len(checks) != 21 or not all(
        v is True for v in checks.values()
    ):
        raise RuntimeError("The approved sample must have all 21 audit checks passing.")

    # A cloud-only checkout does not require the full local dataset. When the
    # full pair is available, confirm that this sample was made from that pair.
    if all(p.is_file() for p in FULL):
        current = {p.name: fingerprint(p) for p in FULL}
        if current != audit.get("source_files"):
            raise RuntimeError(
                "The approved sample belongs to different full source files. "
                "Existing data is preserved. Restore the matching full pair or "
                "back up and move the complete sample away before regenerating it."
            )
    print("PASS: existing cloud sample reused; all 21 audit checks and file fingerprints match.")


def check_index() -> None:
    # Do not accidentally verify the parent Projects folder's repository.
    top = Path(git("rev-parse", "--show-toplevel").strip()).resolve()
    if top != ROOT:
        raise RuntimeError("Initialize Git in this project folder, not its parent.")

    # Read staged object IDs and reject unresolved merge conflicts.
    index = {}
    for record in git("ls-files", "--stage", "-z").split("\0"):
        if not record:
            continue
        metadata, path = record.split("\t", 1)
        mode, oid, stage = metadata.split()
        if stage != "0":
            raise RuntimeError(f"Resolve the Git merge conflict in {path} first.")
        index[path] = (mode, oid)
    tracked = set(index)
    missing = REQUIRED - tracked
    blocked = {p for p in tracked if forbidden(p)}

    # Inspect named historical objects from local refs, including remote-tracking
    # refs. This is a path-based check, not a comprehensive history secret scan.
    history = git("rev-list", "--objects", "--all").splitlines()
    for line in history:
        fields = line.split(" ", 1)
        if len(fields) == 2 and forbidden(fields[1]):
            blocked.add(fields[1])

    oversized = []
    for path, (mode, oid) in sorted(index.items()):
        if mode == "160000":  # Submodule entries are not regular staged blobs.
            blocked.add(path)
            continue
        size = int(git("cat-file", "-s", oid).strip())
        if size >= MAX_BLOB_BYTES:
            oversized.append((path, size))

    if missing or blocked or oversized:
        raise RuntimeError(
            f"Git readiness check failed: missing={sorted(missing)}; "
            f"blocked={sorted(blocked)}; oversized={oversized}. "
            "Review the index and history before committing or pushing."
        )

    # Compare the exact staged bytes with the locally audited bytes, not just
    # Git's usual working-tree diff (which can normalize CRLF line endings).
    different = []
    for path in sorted(CLOUD):
        mode, staged_oid = index[path]
        raw_oid = git("hash-object", "--no-filters", "--", path).strip()
        if mode not in ("100644", "100755") or raw_oid != staged_oid:
            different.append(path)
    if different:
        raise RuntimeError(
            f"Staged cloud artifacts differ from the audited file bytes: {different}. "
            "Stage the complete approved bundle. If Git is converting line endings, "
            "use a .gitattributes file with 'data/cloud_sample/*.json -text' and "
            "'data/cloud_sample/*.parquet -text', then stage the attributes file "
            "and approved bundle again. Do not edit the audit or regenerate valid data "
            "merely to fix Git staging."
        )

    print(
        f"PASS: {len(tracked)} staged/index paths; five byte-matched approved "
        "sample artifacts, required runtime files, no detected forbidden "
        "index/history paths and no staged blob at or above 50 MiB."
    )


def main() -> int:
    print("Checking deployment readiness (read-only; no data or Git changes).")
    try:
        check_sample()
        check_index()
    except (OSError, ValueError, RuntimeError, KeyError, TypeError) as exc:
        print(f"STOP: {exc}", file=sys.stderr)
        print("Existing data and Git files have not been changed.", file=sys.stderr)
        return 1
    print("PASS: Git readiness checks completed. Review git diff --cached before committing.")
    print("Repeat these checks before every commit or push; verification is never skipped.")
    print("This is a path, integrity and size gate, not a full secret scanner.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
