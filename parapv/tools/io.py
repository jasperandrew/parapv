"""Durable local persistence; no dependencies on the earlier experiment code."""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_bytes(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def write_json(path, value):
    write_bytes(path, (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + '\n').encode())


def write_jsonl(path, rows):
    write_bytes(path, ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True) + '\n' for row in rows).encode())


def read_jsonl(path):
    with Path(path).open(encoding='utf-8') as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def bind(path, expected, *, create=True):
    path = Path(path)
    if path.exists():
        if read_json(path) != expected:
            raise ValueError(f'incompatible configuration: {path}; use a new work directory')
    elif create:
        write_json(path, expected)


@contextlib.contextmanager
def lock(directory, *, shared=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / '.lock').open('a') as handle:
        try:
            fcntl.flock(handle, (fcntl.LOCK_SH if shared else fcntl.LOCK_EX) | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f'another process is using {directory}') from exc
        yield


def append(path, event):
    with Path(path).open('a', encoding='utf-8') as handle:
        handle.write(json.dumps(event, sort_keys=True, ensure_ascii=False) + '\n')
        handle.flush()
        os.fsync(handle.fileno())


def events(path, *, recover=False):
    """Only a torn final write may be archived and truncated, under a writer lock."""
    path = Path(path)
    if not path.exists():
        return []
    data = path.read_bytes()
    rows, offset = [], 0
    for line in data.splitlines(keepends=True):
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError('expected an object')
        except (ValueError, UnicodeDecodeError):
            if recover and offset + len(line) == len(data) and not line.endswith(b'\n'):
                tail = path.with_name(f'{path.name}.interrupted-{hashlib.sha256(line).hexdigest()}')
                write_bytes(tail, line)
                with path.open('r+b') as handle:
                    handle.truncate(offset)
                    handle.flush()
                    os.fsync(handle.fileno())
                return rows
            raise ValueError(f'invalid log at byte {offset}: {path}') from None
        rows.append(row)
        offset += len(line)
    if recover and data and not data.endswith(b'\n'):
        with path.open('ab') as handle:
            handle.write(b'\n')
            handle.flush()
            os.fsync(handle.fileno())
    return rows
