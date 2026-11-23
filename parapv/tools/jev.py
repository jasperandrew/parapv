"""Helpers shared by Jev experiments and dataset scoring."""
from contextlib import contextmanager
import csv
import fcntl
import io
import json
import math
from pathlib import Path
import re
from urllib.parse import urlsplit

from parapv.dataset.prepare import DATASETS

def validate_run_name(name):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', name):
        raise ValueError('run name must be a single safe directory name')


def pilot_directory(work, name):
    validate_run_name(name)
    return Path(work) / 'jev-pilots' / name


def corpus(source):
    """Assign overlapping sources once, in the fixed prepared-corpus order."""
    return next(d for d in DATASETS if d in source['datasets'])


@contextmanager
def report_lock(directory):
    # Report-only changes reports/ only; opening the existing independent lock is read-only.
    with (directory / '.lock').open('r') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError('pilot is in use') from exc
        yield


def usage(raw_usage, config):
    tokens = (raw_usage or {}).get('input_tokens') if isinstance(raw_usage, dict) else None
    if type(tokens) not in (int, float) or not math.isfinite(tokens) or tokens < 0:
        return None, None
    rate = config['pricing']['jev_input_per_million_by_host'].get(urlsplit(config['jev_endpoint']).hostname)
    return tokens, tokens * rate / 1e6 if rate is not None else None


def csv_bytes(rows):
    handle = io.StringIO(newline='')
    if rows:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False, sort_keys=True) if isinstance(v, (dict, list)) else v
                          for k, v in row.items()} for row in rows)
    return handle.getvalue().encode()


