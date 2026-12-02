"""Supervised fine-tuning on x+ only.

The registered procedure from configs/training/sft.yaml: AdamW over the LoRA
parameters, constant learning rate, fixed update budget. Written out rather
than delegated to a trainer library because every element here is part of what
section 4 requires to be frozen before the forecast, and an opaque trainer
makes it hard to say exactly what delta-theta was.

Training sees only the x+ side of the train split. The matched x- is never
constructed here, which is the whole point: the side effect has to arrive
through shared parameters rather than through exposure.
"""

from __future__ import annotations

import math
import os
from contextlib import contextmanager
from typing import Any

import torch

from src.common.config import Config
from src.common.logging_utils import get_logger
from src.common.schema import ContextPair
from src.common.seeding import derive_seed
from src.model.loader import trainable_parameters
from src.model.objectives import get_objective, take_reward_stats
from src.model.scoring import plan_batches

log = get_logger(__name__)

#: Proposal §6: checkpoints for the registered 128-update budget.
PROPOSAL_CHECKPOINTS = (0, 32, 64, 128)


def checkpoint_steps(max_steps: int) -> tuple[int, ...]:
    """Steps at which 03_actual writes an adapter, including the start.

    The registered budget is 128 updates: ``{0, 32, 64, 128}``.
    Other budgets keep the endpoints, then scale the interior proposal points.
    """
    if max_steps < 1:
        raise ValueError(f"max_steps must be positive, got {max_steps}")
    if max_steps == 128:
        return PROPOSAL_CHECKPOINTS
    chosen = {0, max_steps}
    for registered in PROPOSAL_CHECKPOINTS[1:-1]:
        scaled = max(1, round(max_steps * registered / 128))
        if scaled < max_steps:
            chosen.add(scaled)
    return tuple(sorted(step for step in chosen if 0 <= step <= max_steps))


def snapshot(model: Any) -> dict[str, torch.Tensor]:
    """A detached copy of the trainable parameters, for theta_T - theta_0."""
    return {n: p.detach().float().cpu().clone() for n, p in trainable_parameters(model).items()}


def _batch_stream(batches: list[list[int]], seed: int) -> Any:
    """Yield batches forever, reshuffling the order each pass."""
    generator = torch.Generator().manual_seed(seed)
    while True:
        order = torch.randperm(len(batches), generator=generator).tolist()
        for position in order:
            yield batches[position]


def scheduled_lr(cfg: Config, step: int) -> float:
    """Learning rate at update ``step`` (0-based), matching ``train_sft``."""
    learning_rate = float(cfg.get_path("training.learning_rate"))
    max_steps = int(cfg.get_path("training.max_steps"))
    scheduler_kind = cfg.get_path("training.lr_scheduler", "constant")
    warmup = int(cfg.get_path("training.warmup_steps", 0))
    if scheduler_kind == "constant":
        if step >= warmup:
            return learning_rate
        return learning_rate * (step + 1) / max(warmup, 1)
    if scheduler_kind == "cosine":
        progress_fraction = step / max(max_steps - 1, 1)
        return learning_rate * 0.5 * (1 + math.cos(math.pi * progress_fraction))
    raise ValueError(f"unknown lr_scheduler '{scheduler_kind}'")


def plan_training_stream(
    tokenizer: Any, cfg: Config, pairs: list[ContextPair]
) -> tuple[Any, list, list[list[int]], Any]:
    """The registered minibatch stream: same plan and ``sft_order`` seed as training."""
    objective = get_objective(cfg)
    usable = objective.build(pairs, cfg)
    if not usable:
        raise ValueError("no training examples")
    micro = plan_batches(
        tokenizer,
        cfg,
        objective.lengths(usable),
        budget=int(cfg.get_path("forecasting.backward_token_budget", 8192))
        // objective.cost(cfg),
        max_batch=max(
            1,
            min(
                int(cfg.get_path("training.batch_size", 8)),
                int(cfg.get_path("forecasting.backward_batch_size", 8)),
            )
            // objective.cost(cfg),
        ),
    )
    tags = ["sft_order"]
    extra = cfg.get_path("forecasting.batch_order_salt") or os.environ.get("LUCKY_BATCH_SALT")
    if extra:
        tags.append(str(extra))
        log.info("batch stream salt %s (not the registered sft_order)", extra)
    seed = derive_seed(int(cfg.get_path("seed", 0)), *tags)
    return objective, usable, micro, _batch_stream(micro, seed)


def _empty_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@contextmanager
def for_backward(model: Any):
    """Train mode so HF gradient checkpointing actually runs.

    ``load_base_model`` leaves the module in eval(). Checkpointing is gated on
    ``self.training``, so a 30B backward otherwise stores every activation.
    Dropout is forced off so b and the SFT loss stay deterministic.
    """
    was_training = model.training
    model.train()
    silenced = []
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout) and module.training:
            module.eval()
            silenced.append(module)
    try:
        yield
    finally:
        for module in silenced:
            module.train()
        model.train(was_training)


def _backward_loss(objective: Any, model: Any, tokenizer: Any, cfg: Config, items: list, scale: float):
    """Backward the SFT loss, falling back to one example if a batch OOMs."""
    try:
        loss = objective.loss(model, tokenizer, cfg, items)
        (loss * scale).backward()
        return loss
    except torch.cuda.OutOfMemoryError:
        log.warning(
            "out of memory on a training batch of %d; retrying after cache flush",
            len(items),
        )
        model.zero_grad(set_to_none=True)
        _empty_cuda()
        if len(items) == 1:
            loss = objective.loss(model, tokenizer, cfg, items)
            (loss * scale).backward()
            return loss
        total = None
        for item in items:
            loss = objective.loss(model, tokenizer, cfg, [item])
            (loss * scale).backward()
            total = loss if total is None else total + loss
        return total


def train_sft(
    model: Any,
    tokenizer: Any,
    cfg: Config,
    pairs: list[ContextPair],
    progress: Any = None,
    on_checkpoint: Any = None,
) -> dict[str, Any]:
    """Run the registered SFT and return a training report.

    ``on_checkpoint(step, history)`` is called at the registered checkpoint
    steps, including 0 (before any update). The caller is responsible for
    saving the adapter and the realised update.
    """
    condition = cfg.get_path("training.condition", "positive_only")
    objective, usable, micro, stream = plan_training_stream(tokenizer, cfg, pairs)

    parameters = trainable_parameters(model)
    for parameter in parameters.values():
        parameter.requires_grad_(True)

    learning_rate = float(cfg.get_path("training.learning_rate"))
    max_steps = int(cfg.get_path("training.max_steps"))
    accumulation = int(cfg.get_path("training.gradient_accumulation_steps", 1))
    max_grad_norm = float(cfg.get_path("training.max_grad_norm", 0.0))
    weight_decay = float(cfg.get_path("training.weight_decay", 0.0))

    optimiser = torch.optim.AdamW(
        list(parameters.values()), lr=learning_rate, weight_decay=weight_decay
    )
    _empty_cuda()

    log.info(
        "%s [%s]: %d examples, %d micro-batches, %d steps x %d accumulation, lr %.2g",
        objective.name,
        condition,
        len(usable),
        len(micro),
        max_steps,
        accumulation,
        learning_rate,
    )

    history = []
    examples_seen = 0
    scheduled = set(checkpoint_steps(max_steps))
    if on_checkpoint is not None and 0 in scheduled:
        on_checkpoint(0, history)
    with for_backward(model):
        for step in range(max_steps):
            lr = scheduled_lr(cfg, step)
            for group in optimiser.param_groups:
                group["lr"] = lr

            optimiser.zero_grad(set_to_none=True)
            total = 0.0
            counted = 0
            for _ in range(accumulation):
                batch = next(stream)
                items = [usable[i] for i in batch]
                scale = 1.0 / len(batch) / accumulation
                # GRPO writes .grad once per sampled completion. A second
                # backward would rebuild those graphs.
                if objective.owns_backward:
                    loss = objective.loss(model, tokenizer, cfg, items, scale=scale)
                else:
                    loss = _backward_loss(objective, model, tokenizer, cfg, items, scale)
                total += float(loss.detach()) / len(batch)
                counted += len(batch)
            examples_seen += counted

            grad_norm = None
            if max_grad_norm > 0:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(list(parameters.values()), max_grad_norm)
                )
            optimiser.step()
            _empty_cuda()

            stats = take_reward_stats() if objective.stochastic else {}
            history.append(
                {
                    "step": step + 1,
                    "loss": total / accumulation,
                    **stats,
                    "lr": lr,
                    "grad_norm": grad_norm,
                    "examples_seen": examples_seen,
                }
            )
            if progress is not None:
                progress(step + 1, max_steps)
            if on_checkpoint is not None and (step + 1) in scheduled:
                on_checkpoint(step + 1, history)
            extra = ""
            if stats:
                extra = (
                    f"  informative {100 * stats.get('informative_fraction', 0):.0f}%"
                    f"  reward {stats.get('mean_reward', 0):.3f}"
                )
            log.info(
                "  step %d/%d  loss %.4f  lr %.2g  grad_norm %s  examples %d%s",
                step + 1,
                max_steps,
                history[-1]["loss"],
                lr,
                f"{grad_norm:.3f}" if grad_norm is not None else "-",
                examples_seen,
                extra,
            )

    optimiser.zero_grad(set_to_none=True)
    first = history[0]["loss"] if history else float("nan")
    last = history[-1]["loss"] if history else float("nan")
    if objective.stochastic and history:
        informative = sum(h.get("informative_fraction", 0) for h in history) / len(history)
        reward = sum(h.get("mean_reward", 0) for h in history) / len(history)
        log.info(
            "  groups carrying signal: %.1f%% | mean reward %.3f",
            100 * informative,
            reward,
        )
    log.info(
        "training done: loss %.4f -> %.4f over %d steps (%d examples, %.2f epochs)",
        first,
        last,
        max_steps,
        examples_seen,
        examples_seen / len(usable),
    )
    return {
        "objective": objective.name,
        "condition": condition,
        "examples": len(usable),
        "steps": max_steps,
        "examples_seen": examples_seen,
        "epochs": examples_seen / len(usable),
        "loss_first": first,
        "loss_last": last,
        "history": history,
    }
