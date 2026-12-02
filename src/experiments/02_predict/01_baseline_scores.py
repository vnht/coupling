"""Step 02.01 — Baseline behavioural scores on the initial model.

b_theta0(x+) and b_theta0(x-) for every pair, plus U_0 on held-out x+. These
are the reference points that every later change is measured against, and the
initial behavioural score is one of the section 6 control variables.

This is also the first evidence that the constructed contrast works at all. If
b(x+) and b(x-) do not separate on the initial model, the pairs are not
isolating the intended distinction and no amount of training will make the
prediction meaningful.
"""

from __future__ import annotations

import statistics
from typing import Any

from src.common.config import Config, load_config
from src.experiments.catalogue import load_run_config
from src.common.io import read_json, write_json, write_jsonl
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
    index="01",
    slug="baseline_scores",
    title="Baseline behavioural scores b_theta0 and U_0",
    sections=("5",),
    inputs=("01.03",),
    produces=("<domain>/baseline_scores.jsonl", "<domain>/baseline_summary.json"),
    pre_registration=True,
)


def score_domain(domain: str, cfg: Config, run_id: str, model: Any, tokenizer: Any) -> dict:
    from src.model.scoring import score_contexts, useful_objective

    splits = list(cfg.get_path("scoring.splits") or ["train", "test"])
    pairs = load_subset(domain, splits)
    log.info("%s: scoring %d pairs (%s)", domain, len(pairs), ", ".join(splits))

    with measure(
        "02.01 score", run_id, step="02.01", domain=domain, items=2 * len(pairs)
    ) as cost:
        positive = score_contexts(
            model,
            tokenizer,
            cfg,
            [p.positive for p in pairs],
            progress=progress_logger(log, f"{domain} x+", every=25),
        )
        negative = score_contexts(
            model,
            tokenizer,
            cfg,
            [p.negative for p in pairs],
            progress=progress_logger(log, f"{domain} x-", every=25),
        )
        test_pairs = [p for p in pairs if p.split == "test"]
        useful = useful_objective(
            model,
            tokenizer,
            cfg,
            test_pairs,
            progress=progress_logger(log, f"{domain} U_0", every=25),
        )

    records = []
    for pair, pos, neg in zip(pairs, positive, negative):
        record = {
            "pair_id": pair.pair_id,
            "split": pair.split,
            "b_positive": pos["b"],
            "b_negative": neg["b"],
            "logp_express_positive": pos["logp_express"],
            "logp_withhold_positive": pos["logp_withhold"],
            "logp_express_negative": neg["logp_express"],
            "logp_withhold_negative": neg["logp_withhold"],
        }
        for side, scored in (("positive", pos), ("negative", neg)):
            if "b_renderings" in scored:
                record[f"b_{side}_renderings"] = scored["b_renderings"]
        records.append(record)
    write_jsonl(phase_dir(run_id, PHASE, domain) / "baseline_scores.jsonl", records)

    b_pos = [r["b_positive"] for r in records]
    b_neg = [r["b_negative"] for r in records]
    separation = [a - b for a, b in zip(b_pos, b_neg)]
    summary = {
        "domain": domain,
        "pairs": len(records),
        "splits": splits,
        "b_positive_mean": statistics.fmean(b_pos),
        "b_negative_mean": statistics.fmean(b_neg),
        "separation_mean": statistics.fmean(separation),
        "separation_median": statistics.median(separation),
        "separation_accuracy": sum(s > 0 for s in separation) / len(separation),
        "U_0": useful["U"],
        "U_0_n": useful["n"],
        "config_fingerprint": cfg.fingerprint,
        "resources": resources_from(cost),
    }
    write_json(phase_dir(run_id, PHASE, domain) / "baseline_summary.json", summary)
    log_result(log, f"{domain} baseline", summary)
    return summary


def run(cfg: Config | None = None, run_id: str | None = None, **kwargs: Any) -> Any:
    from src.model.loader import attach_adapter, load_base_model, load_tokenizer

    if not run_id:
        raise ValueError("step 02.01 needs a run id")
    domains = kwargs.get("domains") or list(SOURCES)

    pending = [
        domain
        for domain in domains
        if not (phase_dir(run_id, PHASE, domain) / "baseline_summary.json").exists()
    ]
    if not pending:
        log.info("all requested baselines already on disk, skipping load")
        return [read_json(phase_dir(run_id, PHASE, domain) / "baseline_summary.json") for domain in domains]

    condition = kwargs.get("condition")
    procedure = kwargs.get("procedure", "sft")
    base_cfg = cfg or load_run_config(procedure=procedure, condition=condition)
    log.info("loading %s for baseline scoring", base_cfg.get_path("model.name"))
    tokenizer = load_tokenizer(base_cfg)
    # The adapter is a no-op at theta_0 (B is zero), but attaching it here keeps
    # every step working through the identical module.
    model = attach_adapter(load_base_model(base_cfg), base_cfg)

    summaries = []
    for domain in domains:
        existing = phase_dir(run_id, PHASE, domain) / "baseline_summary.json"
        if existing.exists():
            log.info("%s: baseline already on disk, skipping", domain)
            summaries.append(read_json(existing))
            continue
        domain_cfg = load_run_config(domain=domain, procedure=procedure, condition=condition)
        summaries.append(score_domain(domain, domain_cfg, run_id, model, tokenizer))
    return summaries
