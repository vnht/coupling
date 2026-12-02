"""Phase 03 — train the registered procedure and measure what happened."""

from src.common.paths import phase_dir
from src.experiments.catalogue import PHASE, PRIMARY_CHECKPOINT


def ckpt_dir(run_id: str, domain: str, step: int):
    return phase_dir(run_id, PHASE, domain) / f"ckpt_{step}"


def domain_dir(run_id: str, domain: str):
    return phase_dir(run_id, PHASE, domain)


__all__ = ["PHASE", "PRIMARY_CHECKPOINT", "ckpt_dir", "domain_dir"]
