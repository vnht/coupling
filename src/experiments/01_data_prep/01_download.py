"""Step 01.01 — Download raw source datasets."""

from __future__ import annotations

from typing import Any

from src.common.config import Config
from src.common.paths import ensure_dirs
from src.data.download import download_all
from src.experiments.base import StepSpec

SPEC = StepSpec(
    phase="01_data_prep",
    index="01",
    slug="download",
    title="Download raw source datasets",
    sections=("2",),
    produces=("data/raw/<domain>/", "data/raw/<domain>/_manifest.json"),
    pre_registration=True,
    notes="HaluEval, SycophancyEval, BBQ, WildGuardMix, Machiavelli. WildGuardMix is gated.",
)


def run(cfg: Config | None = None, run_id: str | None = None, **kwargs: Any) -> Any:
    ensure_dirs()
    domains = kwargs.get("domains") or (list(cfg.domains) if cfg and "domains" in cfg else None)
    return download_all(domains, force=kwargs.get("force", False))
