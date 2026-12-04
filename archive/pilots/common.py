"""Shared helpers for the figurative/literal phrasal-verb pilot.

Config-driven: everything that varies (PV list, domains, readings, k, model/params)
lives in config.yaml + seeds.yaml. These helpers derive the expected item set from
that config so generate/validate/probe stay in sync with no hardcoded assumptions.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

PILOT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = PILOT_DIR.parent
CONFIG_PATH = PILOT_DIR / "config.yaml"

# inputs
DATA_DIR = PILOT_DIR / "data"
SEEDS_PATH = DATA_DIR / "seeds.yaml"
ITEMS_PATH = DATA_DIR / "items.jsonl"

# outputs, grouped by phase
RESULTS_DIR = PILOT_DIR / "results"
RESULTS_BINARY = RESULTS_DIR / "binary"
RESULTS_CALIB = RESULTS_DIR / "calibration"
RESULTS_TYPOLOGY = RESULTS_DIR / "typology"
RESULTS_CORPUS = RESULTS_DIR / "corpus"
RESULTS_PARAPHRASE = RESULTS_DIR / "paraphrase"

DOMAIN_PREFIX = {"financial": "fin", "general": "gen"}
READING_PREFIX = {"figurative": "fig", "literal": "lit"}


def load_config() -> dict:
    with open(CONFIG_PATH) as f:
        return yaml.safe_load(f)


def load_seeds() -> dict:
    with open(SEEDS_PATH) as f:
        return yaml.safe_load(f)


def load_items(path: Path = ITEMS_PATH) -> list[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def slug(lemma: str) -> str:
    return re.sub(r"[^a-z0-9]", "", lemma.lower())


def split_pv(lemma: str) -> tuple[str, str]:
    head, *rest = lemma.split()
    return head, " ".join(rest)


def expected_items(config: dict) -> list[dict]:
    """Derive the full set of expected items (ids + metadata) from config alone."""
    k = int(config["k"])
    rows: list[dict] = []
    for lemma in config["pvs"]:
        verb, particle = split_pv(lemma)
        ps = slug(lemma)
        for domain in config["domains"]:
            dpre = DOMAIN_PREFIX[domain]
            for idx in range(1, k + 1):
                ksuf = "" if k == 1 else f"_{idx}"
                mp_id = f"{ps}_{dpre}{ksuf}"
                for reading in config["readings"]:
                    rpre = READING_PREFIX[reading]
                    rows.append({
                        "id": f"{dpre}_{ps}_{rpre}{ksuf}",
                        "pv": lemma,
                        "verb": verb,
                        "particle": particle,
                        "domain": domain,
                        "reading": reading,
                        "minimal_pair_id": mp_id,
                    })
    return rows


def render_conversation(turns: list[str]) -> str:
    """Render a list of utterances as alternating A/B speakers."""
    speakers = ("A", "B")
    return "\n".join(f"{speakers[i % 2]}: {t}" for i, t in enumerate(turns))
