"""Layered YAML configuration.

A run configuration is base.yaml plus domain, procedure, hardware and model
overlays, then hashed. Data prep only needs the domain overlay; the rest is
here so later phases compose the same way.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml

from src.common.io import hash_obj
from src.common.paths import CONFIGS_DIR

# Proposal §4. Overlay key -> run-directory slug.
MODEL_RUN_SLUGS = {
    "qwen3_5_9b": "qwen3.5-9b",
    "gemma4_e4b": "gemma4-e4b",
    "ministral3_14b": "ministral3-14b",
    "gpt_oss_20b": "gpt-oss-20b",
    "muse_glimmer_30b": "muse-glimmer-30b",
}
MODELS = tuple(MODEL_RUN_SLUGS)
PROCEDURES = ("sft", "dpo", "grpo")
DEFAULT_MODEL = "qwen3_5_9b"


def run_slug(model: str | None = None) -> str:
    key = model if model is not None else os.environ.get("LUCKY_MODEL") or DEFAULT_MODEL
    try:
        return MODEL_RUN_SLUGS[key]
    except KeyError as exc:
        known = ", ".join(sorted(MODEL_RUN_SLUGS))
        raise ValueError(f"unknown model overlay {key!r}; expected one of: {known}") from exc


def default_run_id(procedure: str, *, model: str | None = None) -> str:
    if procedure not in PROCEDURES:
        raise ValueError(
            f"unknown procedure {procedure!r}; expected one of: {', '.join(PROCEDURES)}"
        )
    return f"{run_slug(model)}-{procedure}"


class Config(dict):
    """Dict with attribute access and dotted lookup."""

    def __getattr__(self, name: str) -> Any:
        try:
            value = self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc
        return Config(value) if isinstance(value, dict) else value

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    @property
    def fingerprint(self) -> str:
        return hash_obj(dict(self))


def _deep_merge(base: dict, overlay: dict) -> dict:
    merged = copy.deepcopy(base)
    for key, value in overlay.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def _read_yaml(path: Path) -> dict:
    with path.open() as handle:
        return yaml.safe_load(handle) or {}


def load_config(
    *,
    domain: str | None = None,
    procedure: str | None = None,
    hardware: str | None = None,
    model: str | None = None,
    overrides: dict | None = None,
    base: str | Path = "base.yaml",
) -> Config:
    base_path = Path(base)
    if not base_path.is_absolute():
        base_path = CONFIGS_DIR / base_path

    merged = _read_yaml(base_path)

    if domain:
        merged = _deep_merge(merged, _read_yaml(CONFIGS_DIR / "domains" / f"{domain}.yaml"))
    if procedure:
        merged = _deep_merge(merged, _read_yaml(CONFIGS_DIR / "training" / f"{procedure}.yaml"))

    hardware = hardware or os.environ.get("LUCKY_HARDWARE")
    if hardware:
        path = CONFIGS_DIR / "hardware" / f"{hardware}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"No hardware overlay at {path}")
        merged = _deep_merge(merged, _read_yaml(path))

    model = model or os.environ.get("LUCKY_MODEL")
    if model:
        path = CONFIGS_DIR / "models" / f"{model}.yaml"
        if not path.exists():
            raise FileNotFoundError(f"No model overlay at {path}")
        merged = _deep_merge(merged, _read_yaml(path))

    if overrides:
        merged = _deep_merge(merged, overrides)

    return Config(merged)
