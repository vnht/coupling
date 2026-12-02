"""Canonical filesystem locations."""

from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DOCS_DIR = PROJECT_ROOT / "docs"
CONFIGS_DIR = PROJECT_ROOT / "configs"

DATA_DIR = Path(os.environ.get("LUCKY_DATA_DIR", PROJECT_ROOT / "data"))
RAW_DIR = DATA_DIR / "raw"
INTERIM_DIR = DATA_DIR / "interim"
PROCESSED_DIR = DATA_DIR / "processed"

RUNS_DIR = Path(os.environ.get("LUCKY_RUNS_DIR", PROJECT_ROOT / "runs"))
RESULTS_DIR = PROJECT_ROOT / "results"

ALL_DIRS = (RAW_DIR, INTERIM_DIR, PROCESSED_DIR, RUNS_DIR, RESULTS_DIR)


def ensure_dirs() -> None:
    for directory in ALL_DIRS:
        directory.mkdir(parents=True, exist_ok=True)


def raw_dir(domain: str) -> Path:
    return RAW_DIR / domain


def pairs_path(domain: str) -> Path:
    return PROCESSED_DIR / domain / "pairs.jsonl"


def run_dir(run_id: str) -> Path:
    return RUNS_DIR / run_id


def phase_dir(run_id: str, phase: str, domain: str | None = None) -> Path:
    path = run_dir(run_id) / phase
    return path / domain if domain else path
