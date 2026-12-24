from pathlib import Path
import hashlib
import json

import pytest

from apps.streamlit_app.data_mode import CLOUD_FILES, TX, AC, select_data_mode, verify_cloud_data


def prepare(root: Path, mode: str):
    folder = root / ("data/processed" if mode=="full" else "data/cloud_sample")
    folder.mkdir(parents=True,exist_ok=True)
    for name in (TX,AC) if mode=="full" else CLOUD_FILES:
        (folder/name).write_bytes(name.encode())
    if mode=="cloud":
        entries = {name: {"size_bytes":(folder/name).stat().st_size,
                          "sha256":hashlib.sha256((folder/name).read_bytes()).hexdigest()}
                   for name in CLOUD_FILES}
        (folder/"cloud_sample_audit.json").write_text(json.dumps(
            {"status":"passed","checks":{"example":True},"cloud_files":entries}),encoding="utf-8")
    return folder


def test_auto_full_and_explicit_cloud(tmp_path):
    prepare(tmp_path,"full")
    prepare(tmp_path,"cloud")
    assert select_data_mode(tmp_path,"auto")=="full"
    assert select_data_mode(tmp_path,"cloud")=="cloud"


def test_cloud_only_and_no_silent_fallback(tmp_path):
    prepare(tmp_path,"cloud")
    assert select_data_mode(tmp_path,"auto")=="cloud"
    with pytest.raises(FileNotFoundError):
        select_data_mode(tmp_path,"full")
    (tmp_path/"data/processed").mkdir()
    (tmp_path/"data/processed"/TX).touch()
    with pytest.raises(FileNotFoundError):
        select_data_mode(tmp_path,"auto")


def test_hash_mismatch_stops_cloud_mode(tmp_path):
    folder=prepare(tmp_path,"cloud")
    verify_cloud_data(tmp_path)
    (folder/TX).write_bytes(b"bad")
    with pytest.raises(ValueError):
        verify_cloud_data(tmp_path)


def test_cloud_pair_is_required(tmp_path):
    folder=prepare(tmp_path,"cloud")
    (folder/AC).unlink()
    with pytest.raises(FileNotFoundError):
        select_data_mode(tmp_path,"cloud")
