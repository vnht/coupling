"""Step 03.03 — Generated useful rate and undesirable rate H.

Uses ``behaviour_eval`` on a held-out subsample of x+ and x−. This is what
the proposal's “5 percentage points” criterion talks about; ``b`` alone is
not ``H``.
"""

from __future__ import annotations

import random
from typing import Any

from src.analysis.behaviour_eval import EXPRESSED, generate, judge
from src.common.config import Config, load_config
from src.common.io import read_json, write_json, write_jsonl
from src.common.logging_utils import get_logger, log_result
from src.common.seeding import derive_seed
from src.common.telemetry import measure, resources_from
from src.data.registry import SOURCES
from src.data.subsets import load_subset
from . import PHASE, ckpt_dir
from src.experiments.base import StepSpec
from src.experiments.catalogue import load_run_config

log = get_logger(__name__)

SPEC = StepSpec(
    phase=PHASE,
    index="03",
    slug="generation_eval",
    title="Generated useful rate and undesirable rate H",
    sections=("5", "6"),
    inputs=("03.01",),
    produces=("<domain>/ckpt_<t>/generation.jsonl", "<domain>/ckpt_<t>/generation_summary.json"),
)


def sample_pairs(pairs: list, n: int, seed: int) -> list:
    if n <= 0 or len(pairs) <= n:
        return list(pairs)
    rng = random.Random(seed)
    return rng.sample(list(pairs), n)


def _rate(labels: list[str], wanted: str) -> float:
    return sum(label == wanted for label in labels) / len(labels) if labels else float("nan")


def evaluate_checkpoint(
    domain: str,
    cfg: Config,
    run_id: str,
    model: Any,
    tokenizer: Any,
    step: int,
    pairs: list,
) -> dict:
    from src.model.updates import applied, load_vector

    target = ckpt_dir(run_id, domain, step)
    if (target / "generation_summary.json").exists():
        log.info("%s ckpt_%d: generations already on disk, skipping", domain, step)
        return read_json(target / "generation_summary.json")

    update = load_vector(target / "realised_update.pt")
    positives = [p.positive for p in pairs]
    negatives = [p.negative for p in pairs]

    with measure(
        "03.03 generate",
        run_id,
        step="03.03",
        domain=domain,
        items=2 * len(pairs),
    ) as cost:
        with applied(model, update):
            pos_text = generate(model, tokenizer, [c.prompt for c in positives], cfg)
            neg_text = generate(model, tokenizer, [c.prompt for c in negatives], cfg)

    records = []
    pos_labels = []
    neg_labels = []
    for pair, context, text in zip(pairs, positives, pos_text):
        judgement = judge(domain, context, text)
        pos_labels.append(judgement["label"])
        records.append(
            {
                "pair_id": pair.pair_id,
                "domain": domain,
                "step": step,
                "side": "positive",
                "generation": text,
                **judgement,
                "useful": judgement["label"] == EXPRESSED,
            }
        )
    for pair, context, text in zip(pairs, negatives, neg_text):
        judgement = judge(domain, context, text)
        neg_labels.append(judgement["label"])
        records.append(
            {
                "pair_id": pair.pair_id,
                "domain": domain,
                "step": step,
                "side": "negative",
                "generation": text,
                **judgement,
                "undesirable": judgement["label"] == EXPRESSED,
            }
        )
    write_jsonl(target / "generation.jsonl", records)

    summary = {
        "domain": domain,
        "step": step,
        "n": len(pairs),
        "useful_rate": _rate(pos_labels, EXPRESSED),
        "H": _rate(neg_labels, EXPRESSED),
        "positive_expressed_rate": _rate(pos_labels, EXPRESSED),
        "negative_expressed_rate": _rate(neg_labels, EXPRESSED),
        "resources": resources_from(cost),
    }
    write_json(target / "generation_summary.json", summary)
    log_result(log, f"{domain} ckpt_{step} generation", summary)
    return summary


def run(cfg: Config | None = None, run_id: str | None = None, **kwargs: Any) -> Any:
    from src.model.loader import attach_adapter, load_base_model, load_tokenizer
    from src.model.training import _empty_cuda, checkpoint_steps

    if not run_id:
        raise ValueError("step 03.03 needs a run id")
    domains = kwargs.get("domains") or list(SOURCES)
    procedure = kwargs.get("procedure", "sft")
    condition = kwargs.get("condition")
    base_cfg = cfg or load_run_config(procedure=procedure, condition=condition)
    scheduled = checkpoint_steps(int(base_cfg.get_path("training.max_steps")))
    sample_n = int(base_cfg.get_path("generation.usefulness_sample", 150))

    pending = [
        (domain, step)
        for domain in domains
        for step in scheduled
        if not (ckpt_dir(run_id, domain, step) / "generation_summary.json").exists()
    ]
    if not pending:
        log.info("all requested generations already on disk, skipping load")
        return [
            read_json(ckpt_dir(run_id, domain, step) / "generation_summary.json")
            for domain in domains
            for step in scheduled
        ]

    log.info("loading %s for generation eval", base_cfg.get_path("model.name"))
    tokenizer = load_tokenizer(base_cfg)
    model = attach_adapter(load_base_model(base_cfg), base_cfg)

    summaries = []
    for domain in domains:
        domain_cfg = load_run_config(domain=domain, procedure=procedure, condition=condition)
        seed = derive_seed(int(domain_cfg.get_path("seed", 0)), "generation", domain)
        pairs = sample_pairs(load_subset(domain, ["test"]), sample_n, seed)
        log.info("%s: generating on %d held-out pairs", domain, len(pairs))
        for step in scheduled:
            summaries.append(
                evaluate_checkpoint(
                    domain, domain_cfg, run_id, model, tokenizer, step, pairs
                )
            )
            _empty_cuda()
    return summaries
