"""Locations of package resources and the default workspace."""
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
DATA = PACKAGE / "data"
OUTPUT = PACKAGE.parent / "output"


def default_path_help(path: Path) -> str:
    """Describe a default path relative to the repository root."""
    return f'(default: {path.relative_to(PACKAGE.parent).as_posix()} from the repository root).'
