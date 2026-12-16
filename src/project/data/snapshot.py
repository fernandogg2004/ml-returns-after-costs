"""Raw-data snapshot: download once, hash, and record a manifest.

Implements the snapshot protocol of docs/math/data_layer.md §1: each source is
downloaded once into ``data/raw/<id>/<date>/``, its SHA-256 is recorded in
``data/raw/MANIFEST.yaml``, and every later stage reads only verified files.
Existing snapshot files are never overwritten.

Run:  python -m project.data.snapshot --date YYYY-MM-DD
"""

from __future__ import annotations

import argparse
import hashlib
import os
import urllib.request
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

import yaml

Opener = Callable[[urllib.request.Request, float], IO[bytes]]
CHUNK = 1 << 16


def sha256_file(path: Path) -> str:
    """Hex SHA-256 of a file, read in chunks."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


@dataclass(frozen=True)
class ManifestEntry:
    source_id: str
    url: str
    path: str  # relative to the raw-data root, POSIX separators
    bytes: int
    sha256: str
    downloaded_utc: str


def _default_opener(req: urllib.request.Request, timeout: float) -> IO[bytes]:
    return urllib.request.urlopen(req, timeout=timeout)  # type: ignore[no-any-return]


def fetch(
    url: str,
    dest: Path,
    *,
    user_agent: str,
    timeout: float,
    opener: Opener = _default_opener,
    api_key: str | None = None,
) -> int:
    """Download ``url`` to ``dest`` atomically; refuse to overwrite. Returns bytes written.
    ``api_key`` is appended as ``&api_key=`` to the request only: no message names it."""
    if dest.exists():
        raise FileExistsError(f"snapshot file already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    full = url if api_key is None else f"{url}&api_key={api_key}"
    req = urllib.request.Request(full, headers={"User-Agent": user_agent})
    n = 0
    with opener(req, timeout) as resp, tmp.open("wb") as out:
        while block := resp.read(CHUNK):
            out.write(block)
            n += len(block)
    if n == 0:
        tmp.unlink()
        raise OSError(f"empty response from {url}")
    tmp.replace(dest)  # atomic on the same filesystem
    return n


def load_manifest(path: Path) -> list[ManifestEntry]:
    if not path.exists():
        return []
    raw: list[dict[str, Any]] = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    return [ManifestEntry(**r) for r in raw]


def save_manifest(path: Path, entries: list[ManifestEntry]) -> None:
    text = yaml.safe_dump([asdict(e) for e in entries], sort_keys=False, allow_unicode=True)
    path.write_text(text, encoding="utf-8")


def verify(root: Path, entries: list[ManifestEntry]) -> list[str]:
    """Return a list of problems (missing file, size or hash mismatch); empty means OK."""
    problems = []
    for e in entries:
        p = root / e.path
        if not p.exists():
            problems.append(f"missing: {e.path}")
        elif p.stat().st_size != e.bytes or sha256_file(p) != e.sha256:
            problems.append(f"changed: {e.path}")
    return problems


def snapshot(config: Path, root: Path, date: str, opener: Opener = _default_opener) -> None:
    """Download every configured source for ``date`` and append to the manifest."""
    cfg = yaml.safe_load(config.read_text(encoding="utf-8"))
    manifest_path = root / "MANIFEST.yaml"
    entries = load_manifest(manifest_path)
    for s in cfg["sources"]:
        rel = Path(s["id"]) / date / s["filename"]
        done = [e for e in entries if e.path == rel.as_posix()]
        if done and not verify(root, done):  # resume: already downloaded and intact
            print(f"{s['id']:18s} already in snapshot, skipped")
            continue
        env = s.get("key_env")
        key = os.environ.get(env) if env else None
        if env and not key:
            raise RuntimeError(f"{s['id']}: set the environment variable {env} (API key)")
        n = fetch(
            s["url"],
            root / rel,
            user_agent=cfg["user_agent"],
            timeout=float(cfg["timeout_seconds"]),
            opener=opener,
            api_key=key,
        )
        stamp = datetime.now(UTC).isoformat(timespec="seconds")
        digest = sha256_file(root / rel)
        entries.append(ManifestEntry(s["id"], s["url"], rel.as_posix(), n, digest, stamp))
        save_manifest(manifest_path, entries)  # after each file: partial runs stay recorded
        print(f"{s['id']:18s} {n:>10,d} B  {digest[:12]}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", required=True, help="snapshot date, YYYY-MM-DD")
    ap.add_argument("--config", type=Path, default=Path("config/data_sources.yaml"))
    ap.add_argument("--root", type=Path, default=Path("data/raw"))
    args = ap.parse_args()
    datetime.strptime(args.date, "%Y-%m-%d")  # validate format
    snapshot(args.config, args.root, args.date)


if __name__ == "__main__":
    main()
