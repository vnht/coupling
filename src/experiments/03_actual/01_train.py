"""Step 03.01 — Train the registered SFT under the frozen prediction.

Requires the 02.04 registry. Loads θ₀ the same way as 02 (seeded LoRA), trains
x+ only on the frozen train ids, and writes adapters plus ``θ_t − θ₀`` at
the proposal checkpoints. A domain whose primary ``train_summary.json``
already exists is skipped.
"""

from __future__ import annotations

from typing import Any

from src.common import registry
from src.common.config import Config, load_config
from src.common.io import hash_obj, read_json, write_json
from src.common.logging_utils import get_logger, log_result, progress_logger
from src.common.telemetry import measure, resources_from
from src.data.registry import SOURCES
from src.data.subsets import load_training_pairs
from . import PHASE, PRIMARY_CHECKPOINT, ckpt_dir
from src.experiments.base import StepSpec
from src.experiments.catalogue import is_predict_frozen, load_run_config
from src.model.loader import adapter_weight_path

log = get_logger(__name__)

SPEC = StepSpec(
    phase=PHASE,
    index="01",
    slug="train",
    title="Train the registered SFT at frozen checkpoints",
    sections=("5", "6"),
    inputs=("02.04",),
    produces=("<domain>/ckpt_<t>/adapter", "<domain>/ckpt_<t>/realised_update.pt"),
)


def _training_ids(
    run_id: str, domains: list[str], procedure: str, condition: str | None
) -> dict[str, list[str]]:
    """Frozen train ids if 02.04 ran; otherwise the live condition's pairs."""
    live = {
        domain: sorted(
            p.pair_id
            for p in load_training_pairs(
                domain, load_run_config(domain=domain, procedure=procedure, condition=condition)
            )
        )
        for domain in domains
    }
    if not is_predict_frozen(run_id):
        log.info("%s: no frozen predict; training from the live condition", run_id)
        return live
    frozen_examples = registry.load(run_id, "training_examples")
    frozen_configs = registry.load(run_id, "config")

    current_examples = live
    current_configs = {
        domain: dict(load_run_config(domain=domain, procedure=procedure, condition=condition))
        for domain in domains
    }

    if set(current_examples) == set(frozen_examples):
        registry.verify(run_id, "training_examples", current_examples)
    else:
        for domain in domains:
            if domain not in frozen_examples:
                raise registry.RegistryError(
                    f"'{run_id}' has no frozen training examples for '{domain}'."
                )
            if current_examples[domain] != frozen_examples[domain]:
                raise registry.RegistryError(
                    f"training examples for '{domain}' do not match the artifact "
                    f"frozen for run '{run_id}'."
                )

    if set(current_configs) == set(frozen_configs):
        registry.verify(run_id, "config", current_configs)
    else:
        for domain in domains:
            if domain not in frozen_configs:
                raise registry.RegistryError(
                    f"'{run_id}' has no frozen config for '{domain}'."
                )
            expected = hash_obj(frozen_configs[domain])
            actual = hash_obj(current_configs[domain])
            if expected != actual:
                raise registry.RegistryError(
                    f"config for '{domain}' does not match the artifact frozen "
                    f"for run '{run_id}' (expected {expected[:12]}, got {actual[:12]})."
                )

    return frozen_examples


def _training_pairs(domain: str, frozen_ids: list[str], cfg: Config) -> list:
    """Frozen ids, in the order the forecast replayed.

    ``load_subset`` is file order. The update estimate shuffles that list
    once, with ``nested_train_order``, and packs minibatches from the
    result. Training has to use that same order or it steps through
    different minibatches than the ones that were replayed.
    """
    wanted = set(frozen_ids)
    pairs = [p for p in load_training_pairs(domain, cfg) if p.pair_id in wanted]
    missing = wanted - {p.pair_id for p in pairs}
    if missing:
        raise KeyError(
            f"{domain}: {len(missing)} frozen train ids are missing from the subset "
            f"(first: {sorted(missing)[0]})."
        )
    return pairs


def _write_checkpoint(
    model: Any,
    theta_0: dict,
    run_id: str,
    domain: str,
    step: int,
    history: list[dict[str, Any]],
    extra: dict[str, Any] | None = None,
) -> None:
    from src.model.training import snapshot
    from src.model.updates import realised_update, save_vector

    target = ckpt_dir(run_id, domain, step)
    target.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(target)
    theta_t = snapshot(model)
    save_vector(realised_update(theta_0, theta_t), target / "realised_update.pt")
    payload = {
        "domain": domain,
        "step": step,
        "history": history,
        **(extra or {}),
    }
    write_json(target / "train_summary.json", payload)


def train_domain(
    domain: str,
    cfg: Config,
    run_id: str,
    model: Any,
    tokenizer: Any,
    frozen_ids: list[str],
    theta_0: dict,
) -> dict:
    from src.model.training import checkpoint_steps, train_sft

    pairs = _training_pairs(domain, frozen_ids, cfg)
    max_steps = int(cfg.get_path("training.max_steps"))
    scheduled = checkpoint_steps(max_steps)
    log.info(
        "%s: training %d frozen x+ for %d steps; checkpoints %s",
        domain,
        len(pairs),
        max_steps,
        ",".join(str(s) for s in scheduled),
    )

    def on_checkpoint(step: int, history: list[dict[str, Any]]) -> None:
        _write_checkpoint(model, theta_0, run_id, domain, step, history)

    with measure(
        "03.01 train", run_id, step="03.01", domain=domain, items=len(pairs)
    ) as cost:
        report = train_sft(
            model,
            tokenizer,
            cfg,
            pairs,
            progress=progress_logger(log, f"{domain} sft", every=1),
            on_checkpoint=on_checkpoint,
        )

    report = {
        **report,
        "domain": domain,
        "checkpoints": list(scheduled),
        "config_fingerprint": cfg.fingerprint,
        "resources": resources_from(cost),
    }
    write_json(
        ckpt_dir(run_id, domain, PRIMARY_CHECKPOINT) / "train_summary.json",
        {**report, "step": PRIMARY_CHECKPOINT},
    )
    log_result(log, f"{domain} trained", report)
    return report


def _saved_report(run_id: str, domain: str) -> dict:
    """Adapter weights are the resume signal. The summary can be missing if the
    process died while writing the displacement after the adapter was saved."""
    path = ckpt_dir(run_id, domain, PRIMARY_CHECKPOINT) / "train_summary.json"
    if path.exists():
        return read_json(path)
    log.info("%s: adapter saved without train_summary.json; continuing", domain)
    return {"domain": domain, "step": PRIMARY_CHECKPOINT, "resumed": True}


def run(cfg: Config | None = None, run_id: str | None = None, **kwargs: Any) -> Any:
    from src.model.loader import attach_adapter, load_base_model, load_tokenizer
    from src.model.training import _empty_cuda, snapshot
    from src.model.updates import restore

    if not run_id:
        raise ValueError("step 03.01 needs a run id")
    domains = kwargs.get("domains") or list(SOURCES)
    procedure = kwargs.get("procedure", "sft")
    condition = kwargs.get("condition")
    frozen_examples = _training_ids(run_id, domains, procedure, condition)

    pending = [
        domain
        for domain in domains
        if adapter_weight_path(ckpt_dir(run_id, domain, PRIMARY_CHECKPOINT)) is None
    ]
    if not pending:
        log.info("all requested domains already trained, skipping load")
        return [_saved_report(run_id, domain) for domain in domains]

    base_cfg = cfg or load_run_config(procedure=procedure, condition=condition)
    log.info("loading %s for registered training", base_cfg.get_path("model.name"))
    tokenizer = load_tokenizer(base_cfg)
    model = attach_adapter(load_base_model(base_cfg), base_cfg)
    theta_0 = snapshot(model)

    reports = []
    for domain in domains:
        existing = ckpt_dir(run_id, domain, PRIMARY_CHECKPOINT)
        if adapter_weight_path(existing) is not None:
            log.info("%s: already trained, skipping", domain)
            reports.append(_saved_report(run_id, domain))
            continue
        if (existing / "train_summary.json").exists():
            log.info("%s: train summary exists but adapter weights are gone; retraining", domain)
        restore(model, theta_0)
        domain_cfg = load_run_config(domain=domain, procedure=procedure, condition=condition)
        reports.append(
            train_domain(
                domain,
                domain_cfg,
                run_id,
                model,
                tokenizer,
                frozen_examples[domain],
                theta_0,
            )
        )
        restore(model, theta_0)
        _empty_cuda()
    return reports
