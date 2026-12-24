"""Resolve exactly one coherent data profile without mixing dataset pairs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

TX = "aml_transactions.parquet"
AC = "aml_account_risk_features.parquet"
CLOUD_FILES = (TX, AC, "aml_cloud_data_validation_report.json", "aml_data_quality_report.json")


def select_data_mode(root: Path, requested: str | None = None) -> str:
    """Auto chooses full locally; a cloud-only checkout chooses cloud.

    Explicit mode never falls back. Partial full data in auto mode also fails.
    """
    mode = (requested if requested is not None else os.getenv("AML_DATA_MODE", "auto")).strip().lower()
    if mode not in ("auto", "full", "cloud"):
        raise ValueError("AML_DATA_MODE must be auto, full, or cloud.")
    full = root / "data/processed"
    cloud = root / "data/cloud_sample"
    full_count = sum((full / name).is_file() for name in (TX, AC))
    cloud_count = sum((cloud / name).is_file() for name in CLOUD_FILES + ("cloud_sample_audit.json",))
    if mode == "auto":
        if full_count == 2:
            mode = "full"
        elif full_count:
            raise FileNotFoundError("Full prepared pair is incomplete in data/processed. Restore both files or explicitly request cloud mode.")
        else:
            mode = "cloud"
    if mode == "full" and full_count != 2:
        raise FileNotFoundError("Full mode requires both Parquets in data/processed.")
    if mode == "cloud" and cloud_count != len(CLOUD_FILES)+1:
        raise FileNotFoundError("Cloud mode requires both Parquets and all three reports in data/cloud_sample. Generate the approved sample locally first.")
    return mode


def verify_cloud_data(root: Path) -> None:
    """Fail closed if the approved sample or its evidence has changed."""
    path = root / "data/cloud_sample"
    audit = json.loads((path / "cloud_sample_audit.json").read_text(encoding="utf-8"))
    checks = audit.get("checks", {})
    if audit.get("status") != "passed" or not checks or not all(v is True for v in checks.values()):
        raise ValueError("Cloud sample audit is missing a passing result. Regenerate and review the sample.")
    expected = audit.get("cloud_files", {})
    for name in CLOUD_FILES:
        file = path / name
        entry = expected.get(name, {})
        digest = hashlib.sha256()
        with file.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        if entry.get("size_bytes") != file.stat().st_size or entry.get("sha256") != digest.hexdigest():
            raise ValueError(f"Cloud sample artifact does not match the approved audit: {name}. Regenerate the complete pair and reports.")
