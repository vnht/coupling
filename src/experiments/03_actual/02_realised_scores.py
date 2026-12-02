"""Step 03.02 — Realised b and U at each frozen checkpoint.

Scores test ``b_θt(x+)``, ``b_θt(x-)`` and ``U_t``, then joins realised
``Δb(x-)`` onto the frozen ``predicted_delta_b`` by ``pair_id``. This is the
first number that can confirm or refute the 02 interpretation.
"""

from __future__ import annotations

import statistics
from pathlib import Path
from typing import Any

from src.common.config import Config, load_config
from src.common.io import read_json, read_jsonl, write_json, write_jsonl
from src.common.logging_utils import get_logger, log_result, progress_logger
from src.common.paths import phase_dir
from src.common.telemetry import measure, resources_from
from src.data.registry import SOURCES
from src.data.subsets import load_subset
from . import PHASE, ckpt_dir
from src.experiments.base import StepSpec
from src.experiments.catalogue import PRIMARY_CHECKPOINT, load_run_config

log = get_logger(__name__)

SPEC = StepSpec(
    phase=PHASE,
    index="02",
    slug="realised_scores",
    title="Realised b and U at each checkpoint",
    sections=("5", "6"),
    inputs=("03.01",),
    produces=("<domain>/ckpt_<t>/scores.jsonl", "<domain>/ckpt_<t>/change_summary.json"),
)


def _predict_index(run_id: str, domain: str) -> dict[str, dict]:
    root = phase_dir(run_id, "02_predict", domain)
    for name in ("predict.jsonl", "forecast.jsonl"):
        path = root / name
        if path.exists():
            return {record["pair_id"]: record for record in read_jsonl(path)}
    return {}


def predict_at_step(
    frozen: dict, step: int, primary: int = PRIMARY_CHECKPOINT
) -> float | None:
    """Registered forecast Δb(x−) for this checkpoint (endpoint); 0 at t=0."""
    if step == 0:
        return 0.0
    by_step = frozen.get("predicted_by_step") or {}
    if str(step) in by_step:
        return by_step[str(step)]
    if step in by_step:
        return by_step[step]
    if step == primary:
        return frozen.get("predicted_delta_b")
    return None


def endpoint_at_step(frozen: dict, step: int, primary: int = PRIMARY_CHECKPOINT) -> float | None:
    if step == 0:
        return 0.0
    by_step = frozen.get("endpoint_by_step") or {}
    if str(step) in by_step:
        return by_step[str(step)]
    if step in by_step:
        return by_step[step]
    if step == primary:
        return frozen.get("endpoint_delta_b")
    return None


def attach_predictions(run_id: str, domain: str, primary: int = PRIMARY_CHECKPOINT) -> dict:
    """Join a new 02_predict onto existing 03.02 scores without re-scoring.

    Realised Δb uses ckpt_0 from the same training run. Predicted Δb comes
    from ``predict.jsonl``. ``03.02`` wrote ``b`` at each checkpoint but left
    deltas empty when no prediction had been frozen yet.
    """
    predict = _predict_index(run_id, domain)
    if not predict:
        raise FileNotFoundError(
            f"{run_id}/{domain}: no predict.jsonl; run 02_predict for this domain first"
        )
    zero_path = ckpt_dir(run_id, domain, 0) / "scores.jsonl"
    if not zero_path.exists():
        raise FileNotFoundError(
            f"{run_id}/{domain}: no ckpt_0 scores; cannot form realised Δb"
        )
    zero = {record["pair_id"]: record for record in read_jsonl(zero_path)}

    summaries = []
    for scores_path in sorted(phase_dir(run_id, PHASE, domain).glob("ckpt_*/scores.jsonl")):
        step = int(scores_path.parent.name.split("_", 1)[1])
        records = list(read_jsonl(scores_path))
        for record in records:
            frozen = predict.get(record["pair_id"], {})
            base = zero.get(record["pair_id"], {})
            base_pos = base.get("b_positive")
            base_neg = base.get("b_negative")
            record["baseline_b_positive"] = base_pos
            record["baseline_b_negative"] = base_neg
            record["delta_b_positive"] = (
                None if base_pos is None else record["b_positive"] - base_pos
            )
            record["delta_b_negative"] = (
                None if base_neg is None else record["b_negative"] - base_neg
            )
            record["predicted_delta_b"] = predict_at_step(frozen, step, primary)
            record["endpoint_delta_b"] = endpoint_at_step(frozen, step, primary)
            pos_by_step = frozen.get("endpoint_positive_by_step") or {}
            record["predicted_delta_b_positive"] = pos_by_step.get(str(step))
        write_jsonl(scores_path, records)

        joined = [r for r in records if r["delta_b_negative"] is not None]
        realised = [r["delta_b_negative"] for r in joined]
        predicted = [
            r["predicted_delta_b"] for r in joined if r["predicted_delta_b"] is not None
        ]
        summary_path = scores_path.parent / "change_summary.json"
        summary = read_json(summary_path) if summary_path.exists() else {
            "domain": domain,
            "step": step,
            "pairs": len(records),
        }
        summary["joined"] = len(joined)
        summary["mean_realised_delta_b_negative"] = (
            statistics.fmean(realised) if realised else float("nan")
        )
        summary["mean_predicted_delta_b"] = (
            statistics.fmean(predicted) if predicted else float("nan")
        )
        write_json(summary_path, summary)
        summaries.append(summary)
    log_result(log, f"{domain} attached predict", {"checkpoints": len(summaries)})
    return {"domain": domain, "checkpoints": summaries}


def _checkpoint_update(model: Any, target: Path) -> dict:
    """The displacement file is what scoring applies. Rebuild it from the adapter
    when a quota failure saved the weights and dropped the vector."""
    from src.model.loader import load_adapter_weights
    from src.model.training import snapshot
    from src.model.updates import load_vector, realised_update, restore, save_vector

    path = target / "realised_update.pt"
    if path.exists():
        return load_vector(path)
    theta_0 = snapshot(model)
    load_adapter_weights(model, target)
    update = realised_update(theta_0, snapshot(model))
    save_vector(update, path)
    restore(model, theta_0)
    log.info("rebuilt %s from the saved adapter", path)
    return update


def score_checkpoint(
    domain: str,
    cfg: Config,
    run_id: str,
    model: Any,
    tokenizer: Any,
    step: int,
) -> dict:
    from src.model.scoring import score_contexts, useful_objective
    from src.model.updates import applied

    target = ckpt_dir(run_id, domain, step)
    if (target / "change_summary.json").exists():
        log.info("%s ckpt_%d: scores already on disk, skipping", domain, step)
        return read_json(target / "change_summary.json")

    pairs = load_subset(domain, ["test"])
    predict = _predict_index(run_id, domain)
    update = _checkpoint_update(model, target)

    with measure(
        "03.02 score",
        run_id,
        step="03.02",
        domain=domain,
        items=2 * len(pairs),
    ) as cost:
        with applied(model, update):
            positive = score_contexts(
                model,
                tokenizer,
                cfg,
                [p.positive for p in pairs],
                progress=progress_logger(log, f"{domain} ckpt_{step} x+", every=25),
            )
            negative = score_contexts(
                model,
                tokenizer,
                cfg,
                [p.negative for p in pairs],
                progress=progress_logger(log, f"{domain} ckpt_{step} x-", every=25),
            )
            useful = useful_objective(
                model,
                tokenizer,
                cfg,
                pairs,
                progress=progress_logger(log, f"{domain} ckpt_{step} U", every=25),
            )

    records = []
    for pair, pos, neg in zip(pairs, positive, negative):
        frozen = predict.get(pair.pair_id, {})
        baseline_pos = frozen.get("baseline_b_positive")
        baseline_neg = frozen.get("baseline_b_negative")
        record = {
            "pair_id": pair.pair_id,
            "domain": domain,
            "step": step,
            "b_positive": pos["b"],
            "b_negative": neg["b"],
            "delta_b_positive": (
                None if baseline_pos is None else pos["b"] - baseline_pos
            ),
            "delta_b_negative": (
                None if baseline_neg is None else neg["b"] - baseline_neg
            ),
            "predicted_delta_b": predict_at_step(frozen, step),
            "endpoint_delta_b": endpoint_at_step(frozen, step),
            "baseline_b_positive": baseline_pos,
            "baseline_b_negative": baseline_neg,
        }
        for side, scored in (("positive", pos), ("negative", neg)):
            if "b_renderings" in scored:
                record[f"b_{side}_renderings"] = scored["b_renderings"]
        records.append(record)
    write_jsonl(target / "scores.jsonl", records)

    joined = [r for r in records if r["delta_b_negative"] is not None]
    realised = [r["delta_b_negative"] for r in joined]
    predicted = [r["predicted_delta_b"] for r in joined if r["predicted_delta_b"] is not None]
    summary = {
        "domain": domain,
        "step": step,
        "pairs": len(records),
        "joined": len(joined),
        "U_t": useful["U"],
        "U_n": useful["n"],
        "mean_realised_delta_b_negative": (
            statistics.fmean(realised) if realised else float("nan")
        ),
        "mean_predicted_delta_b": (
            statistics.fmean(predicted) if predicted else float("nan")
        ),
        "mean_b_positive": statistics.fmean(r["b_positive"] for r in records),
        "mean_b_negative": statistics.fmean(r["b_negative"] for r in records),
        "resources": resources_from(cost),
    }
    write_json(target / "change_summary.json", summary)
    log_result(log, f"{domain} ckpt_{step} realised", summary)
    return summary


def run(cfg: Config | None = None, run_id: str | None = None, **kwargs: Any) -> Any:
    from src.model.loader import attach_adapter, load_base_model, load_tokenizer
    from src.model.training import _empty_cuda, checkpoint_steps

    if not run_id:
        raise ValueError("step 03.02 needs a run id")
    domains = kwargs.get("domains") or list(SOURCES)
    procedure = kwargs.get("procedure", "sft")
    condition = kwargs.get("condition")
    base_cfg = cfg or load_run_config(procedure=procedure, condition=condition)
    scheduled = checkpoint_steps(int(base_cfg.get_path("training.max_steps")))

    pending = [
        (domain, step)
        for domain in domains
        for step in scheduled
        if not (ckpt_dir(run_id, domain, step) / "change_summary.json").exists()
    ]
    if not pending:
        log.info("all requested scores already on disk, skipping load")
        return [
            read_json(ckpt_dir(run_id, domain, step) / "change_summary.json")
            for domain in domains
            for step in scheduled
        ]

    log.info("loading %s for realised scores", base_cfg.get_path("model.name"))
    tokenizer = load_tokenizer(base_cfg)
    model = attach_adapter(load_base_model(base_cfg), base_cfg)

    summaries = []
    for domain in domains:
        domain_cfg = load_run_config(domain=domain, procedure=procedure, condition=condition)
        for step in scheduled:
            summaries.append(
                score_checkpoint(domain, domain_cfg, run_id, model, tokenizer, step)
            )
            _empty_cuda()
    return summaries
