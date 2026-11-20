"""Small offline persistence helpers for dataset integration commands."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path


def digest(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_json(path: Path, value) -> None:
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + '\n')


def write_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(value, encoding='utf-8')
    temporary.replace(path)


def write_jsonl(path: Path, rows) -> None:
    write_text(path, ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows))


def bind_manifest(path: Path, expected: dict, *, create=True) -> None:
    if path.exists():
        if json.loads(path.read_text(encoding='utf-8')) != expected:
            raise ValueError(f'incompatible resume: {path}; use a separate output directory')
    elif create:
        write_json(path, expected)


@contextlib.contextmanager
def directory_lock(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.integration.lock').open('a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f'another process is using {directory}') from exc
        yield


def append_event(path: Path, row: dict) -> None:
    # Persist each candidate before validation, including on interruption.
    with path.open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def read_events(path: Path, *, recover=False) -> list[dict]:
    if not path.exists():
        return []
    data = path.read_bytes()
    rows = []
    offset = 0
    for line in data.splitlines(keepends=True):
        try:
            row = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            if recover and offset + len(line) == len(data) and not line.endswith(b'\n'):
                # Archive a torn final write before truncating only that fragment.
                path.with_suffix('.interrupted-tail').write_bytes(line)
                with path.open('r+b') as handle:
                    handle.truncate(offset)
                break
            raise ValueError(f'invalid event log at byte {offset}: {path}') from None
        rows.append(row)
        offset += len(line)
    if recover and data and not data.endswith(b'\n') and offset == len(data):
        with path.open('ab') as handle:
            handle.write(b'\n')
    return rows
