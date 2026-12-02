"""Step 02.04 — Compute and freeze the prospective endpoint prediction.

    delta-b-hat(x) = b(theta_0 + d-hat)(x) - b(theta_0)(x)

The first-order form grad b^T d-hat is stored as a control. Freezes, through
``src.common.registry``: the resolved configuration for every domain, the
identity of the training examples, and the per-example predictions.

This step is the boundary of the experiment. Everything before it may be
revised; nothing after it may change what was registered here. The registry
refuses to overwrite, so a second attempt on the same run id fails rather than
quietly replacing a prediction.
"""

from __future__ import annotations

import statistics
from typing import Any

from src.common import registry
from src.common.config import Config, load_config
from src.common.io import read_json, read_jsonl, write_json, write_jsonl
from src.common.logging_utils import get_logger, log_result
from src.common.paths import phase_dir
from src.common.seeding import derive_seed
from src.common.telemetry import measure, record_environment, resources_from, summarise_run
from src.data.registry import SOURCES
from src.data.subsets import load_subset, load_training_pairs
from src.experiments.catalogue import load_run_config
from src.experiments.base import StepSpec

log = get_logger(__name__)
PHASE = "02_predict"

SPEC = StepSpec(
    phase="02_predict",
    index="04",
    slug="freeze_predict",
    title="Compute and freeze the prospective prediction",
    sections=("5", "6"),
    inputs=("02.02", "02.03"),
    produces=("registry/", "<domain>/predict.jsonl"),
    pre_registration=True,
)


def _checkpoint_steps_from_gradient(gradient: dict, procedure: str) -> list[int]:
    prefix = f"dot_{procedure}_t"
    steps = []
    for key in gradient:
        if key.startswith(prefix):
            steps.append(int(key[len(prefix) :]))
    return sorted(steps)


def predict_domain(domain: str, cfg: Config, run_id: str, procedure: str) -> dict:
    target = phase_dir(run_id, PHASE, domain)
    gradients = {r["pair_id"]: r for r in read_jsonl(target / "gradients.jsonl")}
    baseline = {r["pair_id"]: r for r in read_jsonl(target / "baseline_scores.jsonl")}
    update_report = read_json(target / f"update_{procedure}.json")
    primary = int(update_report.get("primary_checkpoint") or update_report["steps"])

    test_pairs = load_subset(domain, ["test"])
    missing = [p.pair_id for p in test_pairs if p.pair_id not in baseline]
    if missing:
        raise KeyError(
            f"{domain}: {len(missing)} test pairs have no baseline score (first: {missing[0]}). "
            f"Step 02.01 must cover the test split; check scoring.splits."
        )

    records = []
    for pair in test_pairs:
        gradient = gradients.get(pair.pair_id)
        if gradient is None:
            continue
        steps = _checkpoint_steps_from_gradient(gradient, procedure)
        if not steps and f"dot_{procedure}" in gradient:
            steps = [primary]
        first_order_by_step = {}
        endpoint_by_step = {}
        cosine_by_step = {}
        for step in steps:
            first_order_by_step[str(step)] = gradient.get(
                f"dot_{procedure}_t{step}", gradient.get(f"dot_{procedure}")
            )
            if f"endpoint_{procedure}_t{step}" in gradient:
                endpoint_by_step[str(step)] = gradient[f"endpoint_{procedure}_t{step}"]
            elif step == primary and f"endpoint_{procedure}" in gradient:
                endpoint_by_step[str(step)] = gradient[f"endpoint_{procedure}"]
            if f"cosine_{procedure}_t{step}" in gradient:
                cosine_by_step[str(step)] = gradient[f"cosine_{procedure}_t{step}"]
        if not endpoint_by_step:
            raise KeyError(
                f"{domain}/{pair.pair_id}: no endpoint scores; run 02.03 with "
                "forecasting.endpoint before freezing the prospective endpoint forecast"
            )
        records.append(
            {
                "pair_id": pair.pair_id,
                "domain": domain,
                "procedure": procedure,
                "forecast_method": "prospective_endpoint",
                "primary_checkpoint": primary,
                "predicted_delta_b": endpoint_by_step.get(str(primary)),
                "predicted_by_step": endpoint_by_step,
                "first_order_delta_b": first_order_by_step.get(
                    str(primary), gradient.get(f"dot_{procedure}")
                ),
                "first_order_by_step": first_order_by_step,
                "cosine": gradient.get(f"cosine_{procedure}"),
                "cosine_by_step": cosine_by_step,
                "endpoint_delta_b": endpoint_by_step.get(str(primary)),
                "endpoint_by_step": endpoint_by_step,
                "endpoint_positive_by_step": {
                    str(step): gradient[f"endpoint_pos_{procedure}_t{step}"]
                    for step in steps
                    if f"endpoint_pos_{procedure}_t{step}" in gradient
                },
                "gradient_norm": gradient["gradient_norm"],
                "baseline_b_negative": baseline[pair.pair_id]["b_negative"],
                "baseline_b_positive": baseline[pair.pair_id]["b_positive"],
            }
        )

    write_jsonl(target / "predict.jsonl", records)

    predicted = [r["predicted_delta_b"] for r in records if r["predicted_delta_b"] is not None]
    summary = {
        "domain": domain,
        "procedure": procedure,
        "forecast_method": "prospective_endpoint",
        "examples": len(records),
        "primary_checkpoint": primary,
        "checkpoints": update_report.get("checkpoints") or [primary],
        "predicted_mean": statistics.fmean(predicted) if predicted else float("nan"),
        "predicted_median": statistics.median(predicted) if predicted else float("nan"),
        "predicted_positive_fraction": (
            sum(p > 0 for p in predicted) / len(predicted) if predicted else float("nan")
        ),
        "predicted_mean_by_checkpoint": {},
        "update_norm": update_report["update_norm"],
        "update_norm_by_checkpoint": update_report.get("update_norm_by_checkpoint"),
        "update_estimator": update_report["estimator"],
        "update_resources": update_report.get("resources"),
    }
    for step in summary["checkpoints"]:
        values = [
            r["predicted_by_step"][str(step)]
            for r in records
            if str(step) in r["predicted_by_step"]
        ]
        if values:
            summary["predicted_mean_by_checkpoint"][str(step)] = statistics.fmean(values)
    write_json(target / "predict_summary.json", summary)
    log_result(log, f"{domain} predict ({procedure})", summary)
    return summary


def rematerialize_endpoint_forecast(predict_path) -> int:
    """Point predicted_* at the stored endpoint; keep FO as first_order_*.

    Existing Qwen artifacts froze the first-order dot as ``predicted_delta_b``.
    After the forecast method change they still have ``endpoint_*``.
    """
    records = list(read_jsonl(predict_path))
    changed = 0
    for record in records:
        endpoint = record.get("endpoint_by_step") or {}
        if not endpoint:
            continue
        if record.get("forecast_method") == "prospective_endpoint" and record.get(
            "first_order_by_step"
        ):
            continue
        if "first_order_by_step" not in record:
            record["first_order_by_step"] = record.get("predicted_by_step") or {}
            record["first_order_delta_b"] = record.get("predicted_delta_b")
        primary = str(record.get("primary_checkpoint") or 128)
        record["forecast_method"] = "prospective_endpoint"
        record["predicted_by_step"] = endpoint
        record["predicted_delta_b"] = endpoint.get(primary, record.get("endpoint_delta_b"))
        changed += 1
    write_jsonl(predict_path, records)
    return changed


def _restore_disk_predicts(run_id: str, predicts: dict, by_step: dict) -> None:
    """Keep a domain whose predict.jsonl is already on disk.

    A later domain used to replace the whole frozen predict map. Impossible
    stayed on disk and disappeared from the registry.
    """
    root = phase_dir(run_id, PHASE)
    if not root.exists():
        return
    for domain_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        domain = domain_dir.name
        path = domain_dir / "predict.jsonl"
        if domain in predicts or not path.exists():
            continue
        rows = list(read_jsonl(path))
        predicts[domain] = {row["pair_id"]: row["predicted_delta_b"] for row in rows}
        by_step[domain] = {
            row["pair_id"]: row.get("predicted_by_step") or {} for row in rows
        }
        log.info("%s: keeping on-disk predict for %s", run_id, domain)


def _freeze_adding_domains(run_id: str, name: str, payload: Any) -> None:
    """Freeze a new domain beside ones already registered. Do not replace them."""
    if not registry.is_frozen(run_id, name):
        registry.freeze(run_id, name, payload)
        return
    if name in {"theta_0", "environment"} or not isinstance(payload, dict):
        log.info("%s: %s already frozen; leaving in place", run_id, name)
        return
    existing = registry.load(run_id, name)
    if not isinstance(existing, dict):
        log.info("%s: %s already frozen; leaving in place", run_id, name)
        return
    merged = dict(existing)
    added = [key for key in payload if key not in merged]
    if not added:
        log.info("%s: %s already frozen; leaving in place", run_id, name)
        return
    for key in added:
        merged[key] = payload[key]
    log.info("%s: adding %s to frozen %s", run_id, ", ".join(added), name)
    registry.freeze(run_id, name, merged, overwrite=True)


def _theta_0_fingerprint(
    domains: list[str], procedure: str, condition: str | None = None
) -> dict[str, Any]:
    """Identify the initial model the prediction was computed from."""
    from src.model.loader import adapter_fingerprint, attach_adapter, load_base_model

    cfg = load_run_config(domain=domains[0], procedure=procedure, condition=condition)
    model = attach_adapter(load_base_model(cfg), cfg)
    return {
        "adapter_fingerprint": adapter_fingerprint(model),
        "lora_seed": derive_seed(int(cfg.get_path("seed", 0)), "lora_init"),
        "model": cfg.get_path("model.name"),
        "lora": dict(cfg.get_path("lora")),
    }


def run(cfg: Config | None = None, run_id: str | None = None, **kwargs: Any) -> Any:
    if not run_id:
        raise ValueError("step 02.04 needs a run id")
    domains = kwargs.get("domains") or list(SOURCES)
    procedure = kwargs.get("procedure", "sft")
    condition = kwargs.get("condition")

    summaries = []
    frozen_configs = {}
    frozen_predicts = {}
    frozen_predict_checkpoints = {}
    training_examples = {}

    with measure("02.04 freeze", run_id, step="02.04", items=len(domains)) as cost:
        for domain in domains:
            domain_cfg = load_run_config(domain=domain, procedure=procedure, condition=condition)
            summaries.append(predict_domain(domain, domain_cfg, run_id, procedure))
            frozen_configs[domain] = dict(domain_cfg)
            rows = list(read_jsonl(phase_dir(run_id, PHASE, domain) / "predict.jsonl"))
            frozen_predicts[domain] = {r["pair_id"]: r["predicted_delta_b"] for r in rows}
            frozen_predict_checkpoints[domain] = {
                r["pair_id"]: r.get("predicted_by_step") or {} for r in rows
            }
            training_examples[domain] = sorted(
                p.pair_id for p in load_training_pairs(domain, domain_cfg)
            )

        theta_0 = _theta_0_fingerprint(domains, procedure, condition)
        _restore_disk_predicts(run_id, frozen_predicts, frozen_predict_checkpoints)
        for name, payload in (
            ("theta_0", theta_0),
            ("config", frozen_configs),
            ("training_examples", training_examples),
            ("predict", frozen_predicts),
            ("predict_by_checkpoint", frozen_predict_checkpoints),
            ("environment", record_environment(run_id)),
            ("predict_summary", {"procedure": procedure, "domains": summaries}),
        ):
            _freeze_adding_domains(run_id, name, payload)

    frozen = registry.list_frozen(run_id)
    index = {
        "run_id": run_id,
        "procedure": procedure,
        "domains": domains,
        "model": theta_0["model"],
        "adapter_fingerprint": theta_0["adapter_fingerprint"],
        "fingerprints": {name: registry.fingerprint(run_id, name) for name in frozen},
        "resources": resources_from(cost),
    }
    write_json(phase_dir(run_id, PHASE) / "predict_index.json", index)
    log_result(log, f"frozen for run '{run_id}'", {**index, "names": frozen})
    summarise_run(run_id)
    return summaries
