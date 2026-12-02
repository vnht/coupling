"""Step 02.02 — Estimate the planned parameter update.

delta-theta-hat, computed from the initial model and the registered training
procedure only. Nothing from the eventual training run may enter here; that is
what makes the prediction prospective rather than retrospective.

This runs before the behavioural gradients. The reason is storage: with the
update in hand, step 02.03 can reduce each x- gradient to a scalar as it is
produced, instead of writing tens of millions of coordinates per example.
"""

from __future__ import annotations

from typing import Any

from src.common.config import Config, load_config
from src.common.io import read_json, write_json
from src.common.logging_utils import get_logger, log_result, progress_logger
from src.common.paths import phase_dir
from src.common.telemetry import measure, resources_from
from src.data.registry import SOURCES
from src.data.subsets import load_training_pairs
from src.experiments.catalogue import load_run_config
from src.experiments.base import StepSpec

log = get_logger(__name__)
PHASE = "02_predict"

SPEC = StepSpec(
    phase="02_predict",
    index="02",
    slug="estimate_update",
    title="Estimate the planned update delta-theta-hat",
    sections=("5", "6"),
    inputs=("01.03",),
    produces=(
        "<domain>/update_<procedure>.pt",
        "<domain>/update_<procedure>_ckpt_<t>.pt",
        "<domain>/update_<procedure>.json",
    ),
    pre_registration=True,
    notes="Frozen-gradient replay; d-hat snapshotted at registered checkpoints.",
)


def estimate_domain(
    domain: str, cfg: Config, run_id: str, model: Any, tokenizer: Any, procedure: str
) -> dict:
    from src.model.updates import estimate_update, save_vector

    pairs = load_training_pairs(domain, cfg)
    log.info("%s: estimating delta-theta-hat from %d train examples (%s)", domain, len(pairs), procedure)

    with measure(
        "02.02 estimate update",
        run_id,
        step="02.02",
        domain=domain,
        procedure=procedure,
        items=len(pairs),
    ) as cost:
        update, report = estimate_update(
            model,
            tokenizer,
            cfg,
            pairs,
            progress=progress_logger(log, f"{domain} {procedure} update", every=10),
        )

    target = phase_dir(run_id, PHASE, domain)
    target.mkdir(parents=True, exist_ok=True)
    checkpoint_vectors = report.pop("checkpoint_vectors", {int(report.get("steps", 0) or 0): update})
    save_vector(update, target / f"update_{procedure}.pt")
    # Write 128 first so a dropped save still leaves the file `_ensure_update` checks.
    for step in sorted(checkpoint_vectors, key=lambda item: (int(item) != 128, int(item))):
        save_vector(checkpoint_vectors[step], target / f"update_{procedure}_ckpt_{step}.pt")

    report |= {
        "domain": domain,
        "procedure": procedure,
        "config_fingerprint": cfg.fingerprint,
        "resources": resources_from(cost),
    }
    write_json(target / f"update_{procedure}.json", report)
    log_result(log, f"{domain} update ({procedure})", report)
    return report


def run(cfg: Config | None = None, run_id: str | None = None, **kwargs: Any) -> Any:
    from src.model.loader import attach_adapter, load_base_model, load_tokenizer

    if not run_id:
        raise ValueError("step 02.02 needs a run id")
    domains = kwargs.get("domains") or list(SOURCES)
    procedures = kwargs.get("procedures") or [kwargs.get("procedure", "sft")]

    condition = kwargs.get("condition")
    base_cfg = cfg or load_run_config(procedure=kwargs.get("procedure", "sft"), condition=condition)

    from src.model.training import _empty_cuda

    reports = []
    pending: list[tuple[str, str]] = []
    for domain in domains:
        for procedure in procedures:
            existing = phase_dir(run_id, PHASE, domain) / f"update_{procedure}.json"
            if existing.exists():
                log.info("%s: update already on disk, skipping", domain)
                reports.append(read_json(existing))
            else:
                pending.append((domain, procedure))
    if not pending:
        return reports

    log.info("loading %s for update estimate", base_cfg.get_path("model.name"))
    tokenizer = load_tokenizer(base_cfg)
    model = attach_adapter(load_base_model(base_cfg), base_cfg)
    for domain, procedure in pending:
        domain_cfg = load_run_config(domain=domain, procedure=procedure, condition=condition)
        reports.append(
            estimate_domain(domain, domain_cfg, run_id, model, tokenizer, procedure)
        )
        _empty_cuda()
    return reports
