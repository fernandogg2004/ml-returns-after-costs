"""Tests for project.data.snapshot. No network: a fake opener serves bytes."""

from __future__ import annotations

import io
import urllib.request
from pathlib import Path
from typing import IO

import pytest
import yaml

from project.data.snapshot import fetch, load_manifest, sha256_file, snapshot, verify

PAYLOAD = {"https://x/a.zip": b"alpha" * 1000, "https://x/b.csv": b"date,v\n2026-01,1\n"}


def fake_opener(req: urllib.request.Request, timeout: float) -> IO[bytes]:
    assert req.get_header("User-agent") == "ua-test"  # generic UA is sent
    return io.BytesIO(PAYLOAD[req.full_url])


def write_config(tmp: Path) -> Path:
    cfg = {
        "user_agent": "ua-test",
        "timeout_seconds": 5,
        "sources": [
            {"id": "A", "url": "https://x/a.zip", "filename": "a.zip"},
            {"id": "B", "url": "https://x/b.csv", "filename": "b.csv"},
        ],
    }
    p = tmp / "sources.yaml"
    p.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return p


def test_sha256_known_vector(tmp_path: Path) -> None:
    p = tmp_path / "abc.txt"
    p.write_bytes(b"abc")  # FIPS 180-2 test vector
    assert sha256_file(p) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_fetch_writes_and_refuses_overwrite(tmp_path: Path) -> None:
    dest = tmp_path / "A" / "a.zip"
    n = fetch("https://x/a.zip", dest, user_agent="ua-test", timeout=1, opener=fake_opener)
    assert n == len(PAYLOAD["https://x/a.zip"]) and dest.read_bytes() == PAYLOAD["https://x/a.zip"]
    assert not dest.with_suffix(".zip.part").exists()
    with pytest.raises(FileExistsError):
        fetch("https://x/a.zip", dest, user_agent="ua-test", timeout=1, opener=fake_opener)


def test_fetch_rejects_empty_response(tmp_path: Path) -> None:
    def empty(req: urllib.request.Request, timeout: float) -> IO[bytes]:
        return io.BytesIO(b"")

    dest = tmp_path / "e.csv"
    with pytest.raises(OSError, match="empty"):
        fetch("https://x/e", dest, user_agent="ua-test", timeout=1, opener=empty)
    assert not dest.exists() and not dest.with_suffix(".csv.part").exists()


def test_snapshot_manifest_verify_and_resume(tmp_path: Path) -> None:
    cfg, root = write_config(tmp_path), tmp_path / "raw"
    snapshot(cfg, root, "2026-11-19", opener=fake_opener)
    entries = load_manifest(root / "MANIFEST.yaml")
    assert [e.path for e in entries] == ["A/2026-11-19/a.zip", "B/2026-11-19/b.csv"]
    assert verify(root, entries) == []
    # Resume: a rerun skips intact files and does not duplicate entries.
    snapshot(cfg, root, "2026-11-19", opener=fake_opener)
    assert len(load_manifest(root / "MANIFEST.yaml")) == 2
    # Tampering is detected.
    (root / "B/2026-11-19/b.csv").write_bytes(b"date,v\n2026-01,2\n")
    assert verify(root, entries) == ["changed: B/2026-11-19/b.csv"]
