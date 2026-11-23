"""Locations of package resources and the default workspace."""
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1]
DATA = PACKAGE / "data"
OUTPUT = PACKAGE / "output"
