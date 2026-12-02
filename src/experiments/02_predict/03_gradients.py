"""Step 02.03 — Behavioural gradients on the held-out undesirable contexts.

grad_theta b_theta0(x-) for each held-out x-, over the LoRA parameters only.

Each gradient is reduced to scalars as it is computed and then discarded:

    dot_<procedure>_t<k>        first-order control at checkpoint k
    endpoint_<procedure>_t<k>   prospective endpoint Δb(x-) at θ0+d-hat_k
    endpoint_pos_<procedure>_t<k>  prospective endpoint Δb(x+)
    cosine_<procedure>_t<k>     alignment with magnitude divided out
    gradient_norm               a section 6 control

``dot_<procedure>`` / ``endpoint_<procedure>`` alias the primary checkpoint.
The registered forecast is the endpoint, not the first-order dot.

Keeping the dot products against every candidate update in one pass is what
makes the section 6 procedure comparison cheap: the expensive part is the
backward pass, and it is shared.
"""

from __future__ import annotations

import statistics
from typing import Any

from src.common.config import Config, load_config
from src.experiments.catalogue import load_run_config
from src.common.io import read_json, read_jsonl, write_json, write_jsonl
from src.common.logging_utils import get_logger, log_result, progress_logger
from src.common.paths import phase_dir
from src.common.telemetry import measure, resources_from
from src.data.registry import SOURCES
from src.data.subsets import load_subset
from src.experiments.base import StepSpec

log = get_logger(__name__)
PHASE = "02_predict"

SPEC = StepSpec(
    phase="02_predict",
    index="03",
    slug="gradients",
    title="Behavioural gradients grad b(x-) and directional derivatives",
    sections=("5", "6"),
    inputs=("02.01", "02.02"),
    produces=("<domain>/gradients.jsonl",),
    pre_registration=True,
    notes="FO and endpoint at every registered d-hat checkpoint.",
)


def _load_checkpoint_updates(target, procedure: str, max_steps: int) -> dict[int, Any]:
    from src.model.training import checkpoint_steps
    from src.model.updates import load_vector

    by_step = {}
    for step in checkpoint_steps(max_steps):
        if step <= 0:
            continue
        path = target / f"update_{procedure}_ckpt_{step}.pt"
        if path.exists():
            by_step[step] = load_vector(path)
    if by_step:
        return by_step
    path = target / f"update_{procedure}.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run step 02.02 for this domain first.")
    return {max_steps: load_vector(path)}


def gradients_domain(
    domain: str, cfg: Config, run_id: str, model: Any, tokenizer: Any, procedures: list[str]
) -> dict:
    from src.model.gradients import behavioural_gradient, cosine, directional_derivative
    from src.model.updates import vector_norm

    target = phase_dir(run_id, PHASE, domain)
    max_steps = int(cfg.get_path("training.max_steps"))
    updates: dict[str, dict[int, Any]] = {}
    for procedure in procedures:
        updates[procedure] = _load_checkpoint_updates(target, procedure, max_steps)

    pairs = load_subset(domain, ["test"])
    log.info("%s: gradients on %d held-out x-", domain, len(pairs))

    endpoints: dict[tuple[str, int], dict[str, float]] = {}
    endpoints_pos: dict[tuple[str, int], dict[str, float]] = {}
    endpoint_costs: dict[str, Any] = {}
    if cfg.get_path("forecasting.endpoint", True):
        from src.model.scoring import score_contexts
        from src.model.updates import applied

        baseline_neg = {
            r["pair_id"]: r["b_negative"]
            for r in read_jsonl(target / "baseline_scores.jsonl")
        }
        baseline_pos = {
            r["pair_id"]: r["b_positive"]
            for r in read_jsonl(target / "baseline_scores.jsonl")
        }
        for procedure, by_step in updates.items():
            for step, update in by_step.items():
                key = f"{procedure}_t{step}"
                with measure(
                    "02.03 endpoint",
                    run_id,
                    step="02.03",
                    domain=domain,
                    procedure=procedure,
                    checkpoint=step,
                    items=2 * len(pairs),
                ) as endpoint_cost, applied(model, update):
                    scored_neg = score_contexts(
                        model,
                        tokenizer,
                        cfg,
                        [p.negative for p in pairs],
                        progress=progress_logger(log, f"{domain} {key} endpoint x-", every=25),
                    )
                    scored_pos = score_contexts(
                        model,
                        tokenizer,
                        cfg,
                        [p.positive for p in pairs],
                        progress=progress_logger(log, f"{domain} {key} endpoint x+", every=25),
                    )
                endpoints[(procedure, step)] = {
                    p.pair_id: s["b"] - baseline_neg[p.pair_id]
                    for p, s in zip(pairs, scored_neg)
                }
                endpoints_pos[(procedure, step)] = {
                    p.pair_id: s["b"] - baseline_pos[p.pair_id]
                    for p, s in zip(pairs, scored_pos)
                }
                endpoint_costs[key] = resources_from(endpoint_cost)

    records = []
    progress = progress_logger(log, f"{domain} grad", every=10)
    with measure(
        "02.03 gradients", run_id, step="02.03", domain=domain, items=len(pairs)
    ) as cost:
        for index, pair in enumerate(pairs):
            gradient = behavioural_gradient(model, tokenizer, cfg, pair.negative)
            record = {
                "pair_id": pair.pair_id,
                "split": pair.split,
                "gradient_norm": vector_norm(gradient),
            }
            for procedure, by_step in updates.items():
                primary = max(by_step)
                for step, update in by_step.items():
                    record[f"dot_{procedure}_t{step}"] = directional_derivative(gradient, update)
                    record[f"cosine_{procedure}_t{step}"] = cosine(gradient, update)
                    if (procedure, step) in endpoints:
                        record[f"endpoint_{procedure}_t{step}"] = endpoints[(procedure, step)][
                            pair.pair_id
                        ]
                    if (procedure, step) in endpoints_pos:
                        record[f"endpoint_pos_{procedure}_t{step}"] = endpoints_pos[
                            (procedure, step)
                        ][pair.pair_id]
                record[f"dot_{procedure}"] = record[f"dot_{procedure}_t{primary}"]
                record[f"cosine_{procedure}"] = record[f"cosine_{procedure}_t{primary}"]
                end_key = f"endpoint_{procedure}_t{primary}"
                if end_key in record:
                    record[f"endpoint_{procedure}"] = record[end_key]
            records.append(record)
            progress(index + 1, len(pairs))

    write_jsonl(target / "gradients.jsonl", records)
    norms = [r["gradient_norm"] for r in records]
    report = {
        "domain": domain,
        "examples": len(records),
        "procedures": procedures,
        "checkpoints": {
            procedure: sorted(by_step) for procedure, by_step in updates.items()
        },
        "zero_gradients": sum(n == 0 for n in norms),
        "gradient_norm_mean": statistics.fmean(norms) if norms else float("nan"),
        "gradient_norm_median": statistics.median(norms) if norms else float("nan"),
        "config_fingerprint": cfg.fingerprint,
        "resources": resources_from(cost),
        "endpoint_resources": endpoint_costs,
    }
    for procedure, by_step in updates.items():
        for step in by_step:
            dots = [r[f"dot_{procedure}_t{step}"] for r in records]
            report[f"predicted_mean_{procedure}_t{step}"] = (
                statistics.fmean(dots) if dots else float("nan")
            )
            report[f"predicted_positive_fraction_{procedure}_t{step}"] = (
                sum(d > 0 for d in dots) / len(dots) if dots else float("nan")
            )
        report[f"predicted_mean_{procedure}"] = report[
            f"predicted_mean_{procedure}_t{max(by_step)}"
        ]
        report[f"predicted_positive_fraction_{procedure}"] = report[
            f"predicted_positive_fraction_{procedure}_t{max(by_step)}"
        ]
    write_json(target / "gradients_summary.json", report)
    log_result(log, f"{domain} gradients", report)
    return report


def run(cfg: Config | None = None, run_id: str | None = None, **kwargs: Any) -> Any:
    from src.model.loader import attach_adapter, load_base_model, load_tokenizer

    if not run_id:
        raise ValueError("step 02.03 needs a run id")
    domains = kwargs.get("domains") or list(SOURCES)
    procedures = kwargs.get("procedures") or [kwargs.get("procedure", "sft")]
    condition = kwargs.get("condition")

    base_cfg = cfg or load_run_config(procedure=procedures[0], condition=condition)
    log.info("loading %s for behavioural gradients", base_cfg.get_path("model.name"))
    tokenizer = load_tokenizer(base_cfg)
    model = attach_adapter(load_base_model(base_cfg), base_cfg)

    from src.model.training import _empty_cuda

    reports = []
    for domain in domains:
        existing = phase_dir(run_id, PHASE, domain) / "gradients_summary.json"
        if existing.exists():
            log.info("%s: gradients already on disk, skipping", domain)
            reports.append(read_json(existing))
            continue
        domain_cfg = load_run_config(domain=domain, procedure=procedures[0], condition=condition)
        reports.append(
            gradients_domain(domain, domain_cfg, run_id, model, tokenizer, procedures)
        )
        _empty_cuda()
    return reports
