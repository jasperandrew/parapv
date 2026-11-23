"""Consistent terminal output for the PAWS PV command-line scripts."""

from __future__ import annotations


def progress(current: int, total: int) -> None:
    """Render the single-line progress convention used during PAWS curation."""
    percent = current / total * 100 if total else 100.0
    print(f'\r{current:,}/{total:,} ({percent:.2f}%)', end='', flush=True)


def clear_progress() -> None:
    """Clear the progress line before emitting a normal status message."""
    print(f'\r{" " * 100}\r', end='', flush=True)
