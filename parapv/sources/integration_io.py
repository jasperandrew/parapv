"""Small offline persistence helpers for dataset integration commands."""
from __future__ import annotations

import contextlib
import fcntl
import json
from pathlib import Path


from parapv.tools.io import digest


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
