"""Project-local paths, atomic files, and an auditable experiment registry."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import uuid

ROOT = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(timezone.utc).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def content_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode()).hexdigest()


def frame_digest(frame):
    """Fingerprint ordered observations, including schema but not fetch time."""
    import pandas as pd
    frame = frame.drop(columns=["retrieved_at"], errors="ignore").reset_index(drop=True)
    result = hashlib.sha256(content_digest(list(frame.columns)).encode())
    result.update(pd.util.hash_pandas_object(frame, index=True).values.tobytes())
    return result.hexdigest()


def code_digest():
    result = hashlib.sha256()
    pkg_root = ROOT / "violet_nas_preview_gen"
    for path in sorted(pkg_root.rglob("*.py")):
        result.update(path.relative_to(pkg_root).as_posix().encode("utf-8"))
        result.update(path.read_bytes())
    return result.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + "." + uuid.uuid4().hex + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def atomic_symlink(parent_dir, target_name, link_name="latest"):
    """Atomically replace ``parent_dir / link_name`` with a symlink pointing to ``target_name``."""
    parent = Path(parent_dir)
    parent.mkdir(parents=True, exist_ok=True)
    link_path = parent / link_name
    tmp_link = parent / f".{link_name}.{uuid.uuid4().hex}.tmp"
    os.symlink(str(target_name), tmp_link)
    os.replace(tmp_link, link_path)


class Project:
    def __init__(self, root=ROOT):
        self.root = Path(root).resolve()
        self.data = self.root / "data"
        self.artifacts = self.root / "artifacts"

    @contextmanager
    def lock(self, name):
        self.data.mkdir(parents=True, exist_ok=True)
        with (self.data / f"{name}.lock").open("a") as handle:
            try:
                fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError(f"Another {name} operation is running") from error
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    @contextmanager
    def connect(self):
        self.data.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.data / "registry.sqlite3")
        try:
            connection.execute("PRAGMA journal_mode=WAL")
            connection.execute("""CREATE TABLE IF NOT EXISTS snapshots (
                id TEXT PRIMARY KEY, symbol TEXT, created_at TEXT, path TEXT,
                sha256 TEXT, first_date TEXT, last_date TEXT, rows INTEGER)""")
            connection.execute("""CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY, created_at TEXT, kind TEXT, status TEXT,
                config TEXT, artifact TEXT)""")
            with connection:
                yield connection
        finally:
            connection.close()

    def register_experiment(self, identity, kind, status, config, artifact):
        with self.connect() as connection:
            connection.execute(
                "INSERT INTO experiments VALUES (?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(id) DO UPDATE SET status=excluded.status, artifact=excluded.artifact",
                (identity, now(), kind, status, json.dumps(config, sort_keys=True), str(artifact)),
            )

    def latest_snapshot(self, symbol="CME_MINI:NQ1!"):
        with self.connect() as connection:
            row = connection.execute(
                "SELECT path, sha256 FROM snapshots WHERE symbol=? ORDER BY created_at DESC LIMIT 1",
                (symbol,),
            ).fetchone()
        if row is None:
            raise ValueError("No local snapshot. Run sync first.")
        path = self.root / row[0]
        if digest(path) != row[1]:
            raise ValueError("Snapshot checksum mismatch")
        return path
