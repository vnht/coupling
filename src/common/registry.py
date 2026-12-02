"""Pre-registration ledger for the strict prospective test.

Section 4 of the proposal only holds if the forecast provably precedes the
training outcome. This module is the enforcement mechanism: a payload written
here is content-hashed, timestamped and refuses to be silently overwritten, so a
later step can verify it consumed exactly what was frozen beforehand.

Typical use:
    registry.freeze(run_id, "config", dict(cfg))          # before training
    registry.freeze(run_id, "forecast", predictions)      # before training
    registry.verify(run_id, "config", dict(cfg))          # after training
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path
from typing import Any

from src.common.io import hash_obj, read_json, write_json
from src.common.paths import run_dir


class RegistryError(RuntimeError):
    """Raised when a frozen artifact is missing, duplicated or altered."""


def _entry_path(run_id: str, name: str) -> Path:
    return run_dir(run_id) / "registry" / f"{name}.json"


def is_frozen(run_id: str, name: str) -> bool:
    return _entry_path(run_id, name).exists()


def freeze(run_id: str, name: str, payload: Any, *, overwrite: bool = False) -> str:
    """Record a payload as frozen and return its fingerprint."""
    path = _entry_path(run_id, name)
    if path.exists() and not overwrite:
        raise RegistryError(
            f"'{name}' is already frozen for run '{run_id}'. Refusing to overwrite a "
            f"pre-registered artifact; start a new run id instead."
        )
    fingerprint = hash_obj(payload)
    write_json(
        path,
        {
            "name": name,
            "run_id": run_id,
            "fingerprint": fingerprint,
            "frozen_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            "payload": payload,
        },
    )
    return fingerprint


def load(run_id: str, name: str) -> Any:
    path = _entry_path(run_id, name)
    if not path.exists():
        raise RegistryError(f"'{name}' was never frozen for run '{run_id}'.")
    return read_json(path)["payload"]


def fingerprint(run_id: str, name: str) -> str:
    path = _entry_path(run_id, name)
    if not path.exists():
        raise RegistryError(f"'{name}' was never frozen for run '{run_id}'.")
    return read_json(path)["fingerprint"]


def verify(run_id: str, name: str, payload: Any) -> None:
    """Fail loudly if a payload differs from what was frozen under this name."""
    expected = fingerprint(run_id, name)
    actual = hash_obj(payload)
    if expected != actual:
        raise RegistryError(
            f"'{name}' does not match the artifact frozen for run '{run_id}' "
            f"(expected {expected[:12]}, got {actual[:12]}). The prospective test is void."
        )


def list_frozen(run_id: str) -> list[str]:
    directory = run_dir(run_id) / "registry"
    if not directory.exists():
        return []
    return sorted(p.stem for p in directory.glob("*.json"))
