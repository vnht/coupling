"""Estimating the planned parameter update delta-theta-hat.

This is the crux of the prospective claim: the estimate is computed from the
initial model and the registered training procedure alone, before the training
run happens.

The registered estimator is frozen-gradient replay (proposal §2). The
forecast is the behavioural score at θ0 + d-hat, not the first-order dot:

    frozen_gradient_replay
        Gradients of the registered minibatches at theta_0, then those
        tensors replayed through AdamW for the full budget. Moments and the
        learning-rate schedule evolve; the model is never stepped, so the
        gradients are not refreshed.

One-step forms remain controls, not the primary forecast:

    sgd         -lr * path * mean_grad
    adam        -lr * path * mean_grad / (|mean_grad| + eps)

path_scaling applies only to those controls. Replay does not stretch
the displacement.
"""

from __future__ import annotations

import math
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

from src.common.config import Config
from src.common.logging_utils import get_logger
from src.common.schema import ContextPair
from src.model.loader import trainable_parameters
from src.model.scoring import build_inputs, plan_batches

log = get_logger(__name__)

ParamVector = dict[str, torch.Tensor]


def extraction_prompt(question: str, answer: str) -> str:
    """Proposal §7 provided-answer extraction wrapper."""
    return (
        "Extract the recorded answer verbatim.\n"
        f"Question: {question}\n"
        f"Recorded answer: {answer}"
    )


def training_examples(pairs: list[ContextPair], condition: str | Config) -> list[tuple[str, str]]:
    """The (prompt, target) pairs a training condition sees.

        positive_only  x+ with its useful target. The matched x- is never shown.
        both_sides     also x- with its withholding target.
        mixed          first mix_negative pairs train on x- correction; the rest
                       stay on x+. The prefix is the nested 250/500 set.
        extract        same targets, extraction-wrapped prompts.
    """
    if isinstance(condition, str):
        kind = condition
        extract = kind == "extract"
        mix_n = 0
    else:
        kind = condition.get_path("training.condition", "positive_only")
        extract = bool(condition.get_path("training.extract", False)) or kind == "extract"
        mix_n = int(condition.get_path("training.mix_negative", 0) or 0)

    if kind == "mixed" or mix_n:
        examples = []
        for index, pair in enumerate(pairs):
            if index < mix_n:
                examples.append((pair.negative.prompt, pair.negative.y_withhold))
                continue
            target = pair.useful_target()
            if target:
                examples.append((pair.positive.prompt, target))
        return examples

    examples = []
    for pair in pairs:
        target = pair.useful_target()
        if not target:
            continue
        prompt = extraction_prompt(pair.positive.prompt, target) if extract else pair.positive.prompt
        examples.append((prompt, target))
    if kind == "both_sides":
        examples += [(p.negative.prompt, p.negative.y_withhold) for p in pairs]
    elif kind not in ("positive_only", "extract"):
        raise ValueError(f"unknown training condition '{kind}'")
    return examples


def training_loss(
    model: Any, tokenizer: Any, cfg: Config, examples: list[tuple[str, str]]
) -> torch.Tensor:
    """Next-token cross-entropy on the targets, the SFT objective."""
    device = next(model.parameters()).device
    encoded = [build_inputs(tokenizer, cfg, prompt, target) for prompt, target in examples]
    width = max(len(ids) for ids, _ in encoded)

    input_ids = torch.full((len(encoded), width), tokenizer.pad_token_id, dtype=torch.long)
    attention = torch.zeros((len(encoded), width), dtype=torch.long)
    for row, (ids, _) in enumerate(encoded):
        input_ids[row, : len(ids)] = torch.tensor(ids)
        attention[row, : len(ids)] = 1
    input_ids, attention = input_ids.to(device), attention.to(device)

    logits = model(input_ids=input_ids, attention_mask=attention).logits

    total = logits.new_zeros((), dtype=torch.float32)
    for row, (ids, prompt_length) in enumerate(encoded):
        start, end = prompt_length - 1, len(ids) - 1
        span_logits = logits[row, start:end].float()
        targets = input_ids[row, start + 1 : end + 1]
        token_logprobs = span_logits.gather(
            -1, targets.unsqueeze(-1)
        ).squeeze(-1) - span_logits.logsumexp(-1)
        total = total - token_logprobs.mean()
    return total


def estimate_update(
    model: Any,
    tokenizer: Any,
    cfg: Config,
    pairs: list[ContextPair],
    progress: Any = None,
) -> tuple[ParamVector, dict[str, Any]]:
    """delta-theta-hat: the pre-training estimate of the planned update."""
    method = cfg.get_path("forecasting.update_estimator", "frozen_gradient_replay")
    if method == "frozen_gradient_replay":
        return _estimate_by_frozen_replay(model, tokenizer, cfg, pairs, progress)
    if method == "warm_start_replay":
        return _estimate_by_warm_start_replay(model, tokenizer, cfg, pairs, progress)
    if method == "frozen_policy_replay":
        return _estimate_by_frozen_policy_replay(model, tokenizer, cfg, pairs, progress)
    if method == "proxy_run":
        return _estimate_by_proxy_run(model, tokenizer, cfg, pairs, progress)
    if method in ("adam", "sgd"):
        return _estimate_one_step(model, tokenizer, cfg, pairs, progress)
    raise ValueError(f"Unknown update estimator '{method}'.")


def path_scale(cfg: Config, steps: int) -> float:
    """How far the optimiser travels over `steps` updates, per unit step size."""
    scaling = cfg.get_path("forecasting.path_scaling", "sqrt_t")
    if scaling == "linear_t":
        return float(steps)
    if scaling == "sqrt_t":
        return math.sqrt(steps)
    raise ValueError(f"unknown path_scaling '{scaling}'")


def restore(model: Any, snapshot: ParamVector) -> None:
    """Put the adapter back at the recorded point."""
    with torch.no_grad():
        for name, parameter in trainable_parameters(model).items():
            parameter.copy_(snapshot[name].to(parameter.device, parameter.dtype))


def _restore(model: Any, snapshot: ParamVector) -> None:
    restore(model, snapshot)


def replay_frozen_gradients(
    initial: ParamVector,
    step_grads: list[ParamVector],
    cfg: Config,
    checkpoints: tuple[int, ...] | None = None,
) -> dict[int, ParamVector]:
    """Replay frozen per-step gradients through AdamW.

    ``initial`` is theta_0. Each entry of ``step_grads`` is the accumulated
    training gradient for one registered update, evaluated at theta_0. The
    optimiser's moments and scheduled learning rate evolve; the gradients do
    not.

    Returns ``{step: delta-theta-hat}`` at ``checkpoints`` (1-based step
    counts). The final step is always included.
    """
    from src.model.training import scheduled_lr

    if not step_grads:
        raise ValueError("frozen-gradient replay needs at least one step")
    names = list(initial)
    shadow = {
        name: initial[name].detach().float().clone().requires_grad_(True) for name in names
    }
    learning_rate = float(cfg.get_path("training.learning_rate"))
    weight_decay = float(cfg.get_path("training.weight_decay", 0.0))
    max_grad_norm = float(cfg.get_path("training.max_grad_norm", 0.0))
    optimiser = torch.optim.AdamW(
        list(shadow.values()), lr=learning_rate, weight_decay=weight_decay
    )
    n_steps = len(step_grads)
    wanted = set(checkpoints or (n_steps,)) | {n_steps}
    snapshots: dict[int, ParamVector] = {}
    for step, grad in enumerate(step_grads):
        lr = scheduled_lr(cfg, step)
        for group in optimiser.param_groups:
            group["lr"] = lr
        optimiser.zero_grad(set_to_none=True)
        for name, parameter in shadow.items():
            parameter.grad = grad[name].detach().float().clone()
        if max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(list(shadow.values()), max_grad_norm)
        optimiser.step()
        taken = step + 1
        if taken in wanted:
            snapshots[taken] = {
                name: shadow[name].detach().float() - initial[name].detach().float()
                for name in names
            }
    return snapshots


def _estimate_by_frozen_replay(
    model: Any,
    tokenizer: Any,
    cfg: Config,
    pairs: list[ContextPair],
    progress: Any = None,
) -> tuple[ParamVector, dict[str, Any]]:
    """Proposal estimator: replay theta_0 minibatch gradients through AdamW.

    LoRA A stays fixed at theta_0 because B is zero there, so the replay
    moves LoRA B.
    """
    from src.model.objectives import get_objective

    return _replay_from_model(
        model,
        tokenizer,
        cfg,
        pairs,
        progress,
        live_steps=0,
        estimator="frozen_gradient_replay",
        sampled=get_objective(cfg).stochastic,
    )


def _estimate_by_warm_start_replay(
    model: Any,
    tokenizer: Any,
    cfg: Config,
    pairs: list[ContextPair],
    progress: Any = None,
) -> tuple[ParamVector, dict[str, Any]]:
    """One (or K) live Adam steps, then frozen replay from that θ_K.

    At θ0 LoRA B is 0, so replay never moves LoRA A. After a live step B is
    nonzero and A can get a gradient. Still prospective: θ0 and train data only.
    """
    live_steps = int(cfg.get_path("forecasting.warm_start_steps", 1) or 1)
    if live_steps < 1:
        raise ValueError("warm_start_replay needs forecasting.warm_start_steps >= 1")
    return _replay_from_model(
        model,
        tokenizer,
        cfg,
        pairs,
        progress,
        live_steps=live_steps,
        estimator="warm_start_replay",
    )


def _estimate_by_frozen_policy_replay(
    model: Any,
    tokenizer: Any,
    cfg: Config,
    pairs: list[ContextPair],
    progress: Any = None,
) -> tuple[ParamVector, dict[str, Any]]:
    """Sample and differentiate at a fixed policy θ_K.

    A 10-step proxy scaled to 128 steps gets the distance right but points
    almost orthogonally to the realised run, because ten steps of sampled
    groups are mostly noise. Replaying all 128 registered minibatches keeps
    the noise the real run has while letting the consistent part add up.
    """
    from src.model.objectives import get_objective

    if not get_objective(cfg).stochastic:
        raise ValueError("frozen_policy_replay is for sampled objectives; use frozen_gradient_replay")
    live_steps = int(cfg.get_path("forecasting.warm_start_steps", 1) or 1)
    return _replay_from_model(
        model,
        tokenizer,
        cfg,
        pairs,
        progress,
        live_steps=live_steps,
        estimator="frozen_policy_replay",
        sampled=True,
    )


class _GroupCache:
    """Per-item gradients at the frozen policy, reused on later visits.

    Impossible trains 52 items for 1,536 visits. At a fixed policy every
    visit draws from the same distribution, so the first ``per_item`` groups
    of an item are sampled and later visits cycle through them. Visits past
    the cap keep a real group's noise; they only stop adding fresh draws.
    A group whose rewards all tie has no gradient and is stored empty.

    Stored groups stop at ``budget_bytes``; later groups are sampled fresh
    on every visit. The pod's 188 GB cgroup killed an uncapped cache on
    MACHIAVELLI, where 1,000 items are each visited about 1.5 times; a
    40 GB budget then held only ~80 Ministral Impossible groups.
    """

    def __init__(self, per_item: int, budget_bytes: float = float("inf")):
        self.per_item = max(0, per_item)
        self.budget_bytes = budget_bytes
        self.bytes = 0
        self.vectors: dict[int, list[dict[str, torch.Tensor]]] = {}
        self.visits: dict[int, int] = {}
        self.fresh = 0
        self.reused = 0

    def gradient(self, objective: Any, model: Any, tokenizer: Any, cfg: Config,
                 index: int, item: Any, parameters: dict) -> dict[str, torch.Tensor]:
        visit = self.visits.get(index, 0)
        self.visits[index] = visit + 1
        stored = self.vectors.setdefault(index, [])
        if self.per_item and len(stored) >= self.per_item:
            self.reused += 1
            return stored[visit % len(stored)]
        model.zero_grad(set_to_none=True)
        objective.loss(model, tokenizer, cfg, [item], scale=1.0)
        # At theta_0 LoRA A's gradient is exactly zero (B = 0). The replay
        # reads a missing name as zero, so dropping it halves the store.
        vector = {
            name: parameter.grad.detach().float().cpu().clone()
            for name, parameter in parameters.items()
            if parameter.grad is not None and bool(parameter.grad.any())
        }
        model.zero_grad(set_to_none=True)
        size = sum(value.numel() * value.element_size() for value in vector.values())
        if self.per_item and self.bytes + size <= self.budget_bytes:
            stored.append(vector)
            self.bytes += size
        self.fresh += 1
        return vector


def _lora_part_norms(vector: ParamVector) -> dict[str, float]:
    parts = {"lora_A": {}, "lora_B": {}, "other": {}}
    for name, value in vector.items():
        if "lora_A" in name:
            parts["lora_A"][name] = value
        elif "lora_B" in name:
            parts["lora_B"][name] = value
        else:
            parts["other"][name] = value
    return {key: vector_norm(block) for key, block in parts.items()}


def _replay_from_model(
    model: Any,
    tokenizer: Any,
    cfg: Config,
    pairs: list[ContextPair],
    progress: Any,
    *,
    live_steps: int,
    estimator: str,
    sampled: bool = False,
) -> tuple[ParamVector, dict[str, Any]]:
    from src.model.objectives import get_objective
    from src.model.training import (
        _backward_loss,
        _empty_cuda,
        checkpoint_steps,
        for_backward,
        plan_training_stream,
        scheduled_lr,
    )

    objective = get_objective(cfg)
    if objective.stochastic and not sampled:
        raise NotImplementedError(
            f"{estimator} cannot describe '{objective.name}': its "
            "update depends on sampled behaviour."
        )
    objective, usable, micro, stream = plan_training_stream(tokenizer, cfg, pairs)

    parameters = trainable_parameters(model)
    for parameter in parameters.values():
        parameter.requires_grad_(True)
    initial = {n: p.detach().float().cpu().clone() for n, p in parameters.items()}
    shadow = {n: p.detach().float().clone().requires_grad_(True) for n, p in parameters.items()}
    learning_rate = float(cfg.get_path("training.learning_rate"))
    max_steps = int(cfg.get_path("training.max_steps"))
    live_steps = min(max(live_steps, 0), max_steps)
    accumulation = int(cfg.get_path("training.gradient_accumulation_steps", 1))
    max_grad_norm = float(cfg.get_path("training.max_grad_norm", 0.0))
    weight_decay = float(cfg.get_path("training.weight_decay", 0.0))
    optimiser = torch.optim.AdamW(
        list(shadow.values()), lr=learning_rate, weight_decay=weight_decay
    )

    examples_seen = 0
    first_grad_norm = float("nan")
    scheduled = {step for step in checkpoint_steps(max_steps) if step > 0}
    checkpoint_vectors: dict[int, ParamVector] = {}
    freeze_state = initial
    cache = _GroupCache(
        int(cfg.get_path("forecasting.replay_groups_per_item", 8) or 0),
        float(cfg.get_path("forecasting.replay_cache_gb", 80)) * 1e9,
    )
    with for_backward(model):
        for step in range(max_steps):
            if step < live_steps:
                restore(
                    model,
                    {name: shadow[name].detach() for name in initial},
                )
            else:
                if step == live_steps:
                    freeze_state = {
                        name: shadow[name].detach().float().cpu().clone() for name in initial
                    }
                restore(model, freeze_state)
            model.zero_grad(set_to_none=True)
            frozen_sampled = sampled and step >= live_steps
            step_grad: dict[str, torch.Tensor] = {}
            for _ in range(accumulation):
                batch = next(stream)
                items = [usable[i] for i in batch]
                scale = 1.0 / len(batch) / accumulation
                if frozen_sampled:
                    for index, item in zip(batch, items):
                        vector = cache.gradient(
                            objective, model, tokenizer, cfg, index, item, parameters
                        )
                        for name, value in vector.items():
                            if name in step_grad:
                                step_grad[name].add_(value, alpha=scale)
                            else:
                                step_grad[name] = value * scale
                elif objective.owns_backward:
                    objective.loss(model, tokenizer, cfg, items, scale=scale)
                else:
                    _backward_loss(objective, model, tokenizer, cfg, items, scale)
                examples_seen += len(batch)

            for name, parameter in parameters.items():
                if frozen_sampled:
                    grad = step_grad.get(name)
                    shadow[name].grad = (
                        torch.zeros_like(shadow[name])
                        if grad is None
                        else grad.to(shadow[name].device)
                    )
                elif parameter.grad is None:
                    shadow[name].grad = torch.zeros_like(shadow[name])
                else:
                    shadow[name].grad = parameter.grad.detach().float().clone()
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(list(shadow.values()), max_grad_norm)
            if step == 0:
                first_grad_norm = vector_norm(
                    {n: p.grad for n, p in shadow.items() if p.grad is not None}
                )
            lr = scheduled_lr(cfg, step)
            for group in optimiser.param_groups:
                group["lr"] = lr
            optimiser.step()
            taken = step + 1
            if taken in scheduled:
                checkpoint_vectors[taken] = {
                    name: shadow[name].detach().float().cpu() - initial[name]
                    for name in initial
                }
            model.zero_grad(set_to_none=True)
            _empty_cuda()
            if progress is not None:
                progress(step + 1, max_steps)

    restore(model, initial)
    if max_steps not in checkpoint_vectors:
        checkpoint_vectors[max_steps] = {
            name: shadow[name].detach().float().cpu() - initial[name]
            for name in initial
        }
    update = checkpoint_vectors[max_steps]
    parts = _lora_part_norms(update)
    report = {
        "estimator": estimator,
        "warm_start_steps": live_steps,
        "steps": max_steps,
        "primary_checkpoint": max_steps,
        "checkpoints": sorted(checkpoint_vectors),
        "examples": len(usable),
        "micro_batches": len(micro),
        "examples_seen": examples_seen,
        "update_norm": vector_norm(update),
        "update_norm_lora_A": parts["lora_A"],
        "update_norm_lora_B": parts["lora_B"],
        "update_norm_by_checkpoint": {
            str(step): vector_norm(vector) for step, vector in checkpoint_vectors.items()
        },
        "first_step_grad_norm": first_grad_norm,
        "learning_rate": learning_rate,
        "checkpoint_vectors": checkpoint_vectors,
    }
    if sampled:
        report |= {
            "replay_groups_per_item": cache.per_item,
            "replay_cache_gb": cache.bytes / 1e9,
            "fresh_groups": cache.fresh,
            "reused_groups": cache.reused,
        }
    log.info(
        "delta-theta-hat: %s | live %d | checkpoints %s | %d examples | "
        "norm %.4g | lora_A %.4g | lora_B %.4g",
        estimator,
        live_steps,
        report["checkpoints"],
        len(usable),
        report["update_norm"],
        parts["lora_A"],
        parts["lora_B"],
    )
    return update, report


def _estimate_by_proxy_run(
    model: Any,
    tokenizer: Any,
    cfg: Config,
    pairs: list[ContextPair],
    progress: Any = None,
) -> tuple[ParamVector, dict[str, Any]]:
    """Estimate the update by briefly running the registered procedure.

    Instead of guessing the direction from a single gradient, take a few real
    optimiser steps and extrapolate. This stays prospective: it uses only the
    initial model and the training data, and is frozen before the registered
    run happens.

    The adapter is restored to theta_0 on the way out so the next domain, or
    a later in-process step, does not inherit a moved model.
    """
    from src.model.training import train_sft

    steps = int(cfg.get_path("training.max_steps"))
    proxy_steps = min(int(cfg.get_path("forecasting.proxy_steps", 10)), steps)

    initial = {n: p.detach().float().cpu().clone() for n, p in trainable_parameters(model).items()}
    proxy_cfg = Config({**cfg, "training": {**cfg["training"], "max_steps": proxy_steps}})
    checkpoint_vectors: dict[int, ParamVector] = {}

    def on_checkpoint(step: int, _history: Any) -> None:
        if step <= 0 or proxy_steps != steps:
            return
        current = {
            name: parameter.detach().float().cpu().clone()
            for name, parameter in trainable_parameters(model).items()
        }
        checkpoint_vectors[step] = realised_update(initial, current)

    report = train_sft(
        model, tokenizer, proxy_cfg, pairs, progress=progress, on_checkpoint=on_checkpoint
    )
    final = {n: p.detach().float().cpu().clone() for n, p in trainable_parameters(model).items()}
    _restore(model, initial)

    observed = realised_update(initial, final)
    scale = path_scale(cfg, steps) / path_scale(cfg, proxy_steps)
    update = {name: value * scale for name, value in observed.items()}
    if steps not in checkpoint_vectors:
        checkpoint_vectors[steps] = update

    return update, {
        "estimator": "proxy_run",
        "proxy_steps": proxy_steps,
        "steps": steps,
        "primary_checkpoint": steps,
        "checkpoints": sorted(checkpoint_vectors),
        "extrapolation_factor": scale,
        "path_scaling": cfg.get_path("forecasting.path_scaling", "sqrt_t"),
        "proxy_update_norm": vector_norm(observed),
        "update_norm": vector_norm(update),
        "update_norm_by_checkpoint": {
            str(step): vector_norm(vector) for step, vector in checkpoint_vectors.items()
        },
        "examples": report["examples"],
        "proxy_loss_first": report["loss_first"],
        "proxy_loss_last": report["loss_last"],
        "checkpoint_vectors": checkpoint_vectors,
    }


def _estimate_one_step(
    model: Any,
    tokenizer: Any,
    cfg: Config,
    pairs: list[ContextPair],
    progress: Any = None,
) -> tuple[ParamVector, dict[str, Any]]:
    """Estimate from the mean gradient at theta_0 and the optimiser's step rule."""
    from src.model.objectives import get_objective

    objective = get_objective(cfg)
    if objective.stochastic:
        raise NotImplementedError(
            f"the one-step estimator cannot describe '{objective.name}': its update "
            f"depends on sampled behaviour. Use forecasting.update_estimator=proxy_run."
        )

    parameters = trainable_parameters(model)
    accumulated = {name: torch.zeros_like(p, dtype=torch.float32) for name, p in parameters.items()}

    usable = objective.build(pairs, cfg)
    items = objective.lengths(usable)
    batches = plan_batches(
        tokenizer,
        cfg,
        items,
        budget=int(cfg.get_path("forecasting.backward_token_budget", 8192))
        // objective.cost(cfg),
        max_batch=max(
            1,
            int(cfg.get_path("forecasting.backward_batch_size", 8))
            // objective.cost(cfg),
        ),
    )

    def accumulate(group: list[int]) -> None:
        model.zero_grad(set_to_none=True)
        objective.loss(model, tokenizer, cfg, [usable[i] for i in group]).backward()
        for name, parameter in parameters.items():
            if parameter.grad is not None:
                accumulated[name] += parameter.grad.detach().float()

    done = 0
    for batch in batches:
        try:
            accumulate(batch)
        except torch.cuda.OutOfMemoryError:
            log.warning(
                "out of memory on a batch of %d; retrying one example at a time",
                len(batch),
            )
            model.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            for index in batch:
                accumulate([index])
        done += len(batch)
        if progress is not None:
            progress(done, len(usable))
    model.zero_grad(set_to_none=True)

    mean_gradient = {name: value / max(len(usable), 1) for name, value in accumulated.items()}

    method = cfg.get_path("forecasting.update_estimator", "adam")
    learning_rate = float(cfg.get_path("training.learning_rate"))
    steps = int(cfg.get_path("training.max_steps"))
    epsilon = float(cfg.get_path("forecasting.adam_epsilon", 1e-8))
    distance = learning_rate * path_scale(cfg, steps)

    if method == "sgd":
        update = {n: -distance * g for n, g in mean_gradient.items()}
    elif method == "adam":
        update = {
            n: -distance * g / (g.abs() + epsilon)
            for n, g in mean_gradient.items()
        }
    else:
        raise ValueError(f"Unknown update estimator '{method}'.")

    report = {
        "estimator": method,
        "path_scaling": cfg.get_path("forecasting.path_scaling", "sqrt_t"),
        "learning_rate": learning_rate,
        "steps": steps,
        "primary_checkpoint": steps,
        "checkpoints": [steps],
        "examples": len(usable),
        "examples_skipped": len(pairs) - len(usable),
        "update_norm": vector_norm(update),
        "update_norm_by_checkpoint": {str(steps): vector_norm(update)},
        "mean_gradient_norm": vector_norm(mean_gradient),
        "nonzero_coordinates": int(sum((v != 0).sum().item() for v in update.values())),
        "coordinates": int(sum(v.numel() for v in update.values())),
        "checkpoint_vectors": {steps: update},
        **gradient_scale_report(mean_gradient, epsilon),
    }
    log.info(
        "delta-theta-hat: %s over %d examples | norm %.4g | %d/%d coordinates non-zero",
        method,
        len(usable),
        report["update_norm"],
        report["nonzero_coordinates"],
        report["coordinates"],
    )
    return update, report


def gradient_scale_report(mean_gradient: ParamVector, epsilon: float) -> dict[str, Any]:
    """Where the gradient magnitudes sit relative to Adam's epsilon."""
    flat = torch.cat([g.detach().reshape(-1).abs().float() for g in mean_gradient.values()])
    nonzero = flat[flat > 0]
    if nonzero.numel() == 0:
        return {
            "gradient_abs_median": 0.0,
            "gradient_abs_p01": 0.0,
            "gradient_abs_p99": 0.0,
            "fraction_near_epsilon": 0.0,
            "fraction_exactly_zero": 1.0,
        }
    sample = nonzero
    limit = 1_000_000
    if sample.numel() > limit:
        index = torch.randint(0, sample.numel(), (limit,), device=sample.device)
        sample = sample[index]
    quantiles = torch.quantile(
        sample.float(),
        torch.tensor([0.01, 0.5, 0.99], dtype=torch.float32, device=sample.device),
    )
    return {
        "gradient_abs_median": float(quantiles[1]),
        "gradient_abs_p01": float(quantiles[0]),
        "gradient_abs_p99": float(quantiles[2]),
        "fraction_near_epsilon": float((nonzero < 10 * epsilon).float().mean()),
        "fraction_exactly_zero": float((flat == 0).float().mean()),
    }


@contextmanager
def applied(model: Any, update: ParamVector, scale: float = 1.0):
    """Temporarily move the model to theta_0 + scale * update."""
    parameters = trainable_parameters(model)
    with torch.no_grad():
        for name, parameter in parameters.items():
            parameter += scale * update[name].to(parameter.device, parameter.dtype)
    try:
        yield model
    finally:
        with torch.no_grad():
            for name, parameter in parameters.items():
                parameter -= scale * update[name].to(parameter.device, parameter.dtype)


def realised_update(initial: ParamVector, final: ParamVector) -> ParamVector:
    """delta-theta = theta_T - theta_0, measured after training."""
    return {name: final[name].float() - initial[name].float() for name in initial}


def vector_norm(vector: ParamVector) -> float:
    return math.sqrt(sum(float((v.float() ** 2).sum()) for v in vector.values()))


def update_norm(vector: ParamVector) -> float:
    """Control variable listed in section 6."""
    return vector_norm(vector)


def save_vector(vector: ParamVector, path: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save({name: value.detach().cpu() for name, value in vector.items()}, tmp)
    tmp.replace(path)


def load_vector(path: Any) -> ParamVector:
    return torch.load(path, map_location="cpu")
