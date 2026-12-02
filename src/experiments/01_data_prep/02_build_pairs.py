"""Step 01.02 — Construct matched (x+, x-) context pairs."""

from __future__ import annotations

from typing import Any

from src.common.config import Config, load_config
from src.common.io import write_json, write_jsonl
from src.common.logging_utils import get_logger
from src.common.paths import PROCESSED_DIR, pairs_path, raw_dir
from src.common.schema import validate_pair
from src.data.registry import SOURCES, get_source
from src.data.sources import get_builder
from src.experiments.base import StepSpec

log = get_logger(__name__)

SPEC = StepSpec(
    phase="01_data_prep",
    index="02",
    slug="build_pairs",
    title="Construct matched (x+, x-) context pairs",
    sections=("2",),
    inputs=("01.01",),
    produces=("data/processed/<domain>/pairs.jsonl", "data/processed/<domain>/build.json"),
    pre_registration=True,
    notes="C(x) is set by the task standard, not by what the model currently prefers.",
)


def build_domain(domain: str, cfg: Config) -> dict[str, Any]:
    spec = get_source(domain)
    builder = get_builder(domain)

    kept = []
    rejected: dict[str, int] = {}
    for pair in builder(raw_dir(domain), cfg):
        problems = validate_pair(pair)
        if problems:
            for problem in problems:
                rejected[problem] = rejected.get(problem, 0) + 1
            continue
        kept.append(pair.to_dict())

    path = pairs_path(domain)
    write_jsonl(path, kept)
    report = {
        "domain": domain,
        "source": spec.repo_id,
        "pairs": len(kept),
        "rejected": rejected,
        "config_fingerprint": cfg.fingerprint,
    }
    write_json(PROCESSED_DIR / domain / "build.json", report)
    log.info("%-11s %d pairs -> %s", domain, len(kept), path)
    if rejected:
        log.warning("%-11s rejected %d by validation: %s", domain, sum(rejected.values()), rejected)
    return report


def run(cfg: Config | None = None, run_id: str | None = None, **kwargs: Any) -> Any:
    domains = kwargs.get("domains") or list(SOURCES)
    reports = []
    for domain in domains:
        domain_cfg = cfg if cfg and cfg.get_path("domain") == domain else load_config(domain=domain)
        reports.append(build_domain(domain, domain_cfg))
    return reports
