"""Environment and secret handling."""

from __future__ import annotations

import os

from dotenv import load_dotenv

from src.common.paths import PROJECT_ROOT

_loaded = False


def load_env(override: bool = False) -> None:
    global _loaded
    if _loaded and not override:
        return
    load_dotenv(PROJECT_ROOT / ".env", override=override)
    _loaded = True


def get_env(name: str, default: str | None = None) -> str | None:
    load_env()
    return os.environ.get(name, default)


def require_env(name: str) -> str:
    value = get_env(name)
    if not value:
        raise RuntimeError(f"{name} is not set. Copy .env.example to .env and fill it in.")
    return value


def hf_token() -> str | None:
    return get_env("HF_TOKEN")
