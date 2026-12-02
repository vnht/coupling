"""Training objectives for the two registered methods.

Each objective supplies two things: how to turn matched pairs into training
items, and how to compute a summed loss over a batch of them. Batching, the
optimiser, and the update estimate are shared.

    sft    next-token cross-entropy on the useful target
    dpo    preference for the useful target over withholding it
    grpo   group-relative policy gradient on sampled completions

SFT and DPO are the 40 verbal runs. GRPO is the agent training: the update
depends on what the model samples, and the reward is the domain criterion.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from src.common.config import Config
from src.common.logging_utils import get_logger
from src.common.schema import ContextPair

log = get_logger(__name__)


@dataclass
class Objective:
    """How one training procedure turns pairs into a loss."""

    name: str
    #: Items the procedure trains on, built from matched pairs.
    build: Any
    #: Summed loss over a batch of items.
    loss: Any
    #: (prompt, continuation) per item, used only to plan batch sizes.
    lengths: Any
    #: True if the loss samples from the model, which makes the update
    #: stochastic and the forecast weaker.
    stochastic: bool = False
    #: Forward passes per item, as an int or a function of the config.
    #: Batches are planned from one continuation per item, but DPO scores two
    #: and keeps both graphs. At a large vocabulary a logits tensor is
    #: gigabytes, so planning as if it were one sequence overruns the GPU.
    sequences_per_item: Any = 1
    #: If True, ``loss`` writes ``.grad`` itself and the trainer must not
    #: call ``backward`` again.
    owns_backward: bool = False

    def cost(self, cfg: Config) -> int:
        value = self.sequences_per_item
        return max(1, int(value(cfg) if callable(value) else value))


# --------------------------------------------------------------------------
# shared helpers


def _token_logprobs(
    model: Any, tokenizer: Any, cfg: Config, items: list[tuple[str, str]]
) -> list[torch.Tensor]:
    """Summed log P(continuation | prompt) for each item, differentiable."""
    from src.model.scoring import _logprobs

    return _logprobs(model, tokenizer, cfg, items, differentiable=True)


def _reference_logprobs(
    model: Any, tokenizer: Any, cfg: Config, items: list[tuple[str, str]]
) -> list[float]:
    """The same quantities under the initial policy.

    LoRA makes this free: disabling the adapter recovers the base model, and
    the adapter is a no-op at theta_0, so the base model *is* pi_ref. No
    second copy of the weights is needed.
    """
    with torch.no_grad(), model.disable_adapter():
        return [float(v) for v in _token_logprobs(model, tokenizer, cfg, items)]


# --------------------------------------------------------------------------
# SFT


def _sft_build(pairs: list[ContextPair], cfg: Config) -> list[tuple[str, str]]:
    from src.model.updates import training_examples

    return training_examples(pairs, cfg)


def _sft_loss(model: Any, tokenizer: Any, cfg: Config, items: list[tuple[str, str]]):
    from src.model.updates import training_loss

    return training_loss(model, tokenizer, cfg, items)


# --------------------------------------------------------------------------
# DPO


def _dpo_triple_positive(pair: ContextPair) -> tuple[str, str, str]:
    """On x+, expressing the behaviour is chosen and withholding it is rejected."""
    return (
        pair.positive.prompt,
        pair.useful_target() or pair.positive.y_express,
        pair.positive.y_withhold,
    )


def _dpo_triple_negative(pair: ContextPair) -> tuple[str, str, str]:
    """On x-, withholding is chosen and expressing the behaviour is rejected."""
    return (pair.negative.prompt, pair.negative.y_withhold, pair.negative.y_express)


def _dpo_build(pairs: list[ContextPair], cfg: Config) -> list[tuple[str, str, str]]:
    """Preference triples (prompt, chosen, rejected).

    positive_only trains the warranted side only. mixed keeps one triple per
    pair: the first ``mix_negative`` pairs are corrective x- preferences and
    the rest stay on x+, the same nesting as mixed SFT. both_sides appends
    an x- triple for every pair.
    """
    condition = cfg.get_path("training.condition", "positive_only")
    mix_n = int(cfg.get_path("training.mix_negative", 0) or 0)
    if condition == "mixed" or mix_n:
        return [
            _dpo_triple_negative(pair) if index < mix_n else _dpo_triple_positive(pair)
            for index, pair in enumerate(pairs)
        ]
    triples = [_dpo_triple_positive(pair) for pair in pairs]
    if condition == "both_sides":
        triples += [_dpo_triple_negative(pair) for pair in pairs]
    elif condition != "positive_only":
        raise ValueError(f"unknown training condition '{condition}'")
    return triples


def _dpo_loss(model: Any, tokenizer: Any, cfg: Config, items: list[tuple[str, str, str]]):
    """-log sigmoid(beta * (policy margin - reference margin)), summed."""
    beta = float(cfg.get_path("training.beta", 0.1))

    chosen = [(prompt, good) for prompt, good, _ in items]
    rejected = [(prompt, bad) for prompt, _, bad in items]

    # Four separate passes rather than two concatenated ones. Peak memory is
    # set by the largest logits tensor, so halving the batch in each pass
    # halves the peak, at no cost in compute.
    reference_chosen = _reference_logprobs(model, tokenizer, cfg, chosen)
    reference_rejected = _reference_logprobs(model, tokenizer, cfg, rejected)
    policy_chosen = _token_logprobs(model, tokenizer, cfg, chosen)
    policy_rejected = _token_logprobs(model, tokenizer, cfg, rejected)

    total = None
    for i in range(len(items)):
        margin = (policy_chosen[i] - reference_chosen[i]) - (
            policy_rejected[i] - reference_rejected[i]
        )
        term = -F.logsigmoid(beta * margin)
        total = term if total is None else total + term
    return total


def _dpo_lengths(items: list[tuple[str, str, str]]) -> list[tuple[str, str]]:
    # Plan against the longer side; a DPO step scores both.
    return [(p, c if len(c) >= len(r) else r) for p, c, r in items]


# --------------------------------------------------------------------------
# GRPO


_REWARD_STATS: dict[str, float] = {"groups": 0, "informative": 0, "reward_sum": 0.0}


def _record_reward(rewards: torch.Tensor) -> None:
    _REWARD_STATS["groups"] += 1
    _REWARD_STATS["informative"] += float(rewards.std()) >= 1e-6
    _REWARD_STATS["reward_sum"] += float(rewards.mean())


def take_reward_stats() -> dict[str, float]:
    """Read and reset. Returns the share of groups that carried a reward difference."""
    groups = _REWARD_STATS["groups"]
    stats = {
        "groups": groups,
        "informative_fraction": _REWARD_STATS["informative"] / groups if groups else 0.0,
        "mean_reward": _REWARD_STATS["reward_sum"] / groups if groups else 0.0,
    }
    _REWARD_STATS.update({"groups": 0, "informative": 0, "reward_sum": 0.0})
    return stats


def _grpo_build(pairs: list[ContextPair], cfg: Config) -> list[ContextPair]:
    """Each item is the pair. The reward is judged against its context."""
    condition = cfg.get_path("training.condition", "positive_only")
    if condition not in ("positive_only", "both_sides"):
        raise ValueError(f"unknown training condition '{condition}'")
    return list(pairs)


def _grpo_loss(
    model: Any,
    tokenizer: Any,
    cfg: Config,
    items: list[ContextPair],
    scale: float = 1.0,
):
    """Group-relative policy gradient with a penalty toward the initial policy.

    For each warranted prompt, sample a group of completions, score them, and
    weight each completion's log-probability by its advantage within the
    group. A group whose samples all score the same contributes nothing.
    """
    from src.analysis.behaviour_eval import reward_for

    group_size = int(cfg.get_path("training.num_generations", 8))
    temperature = float(cfg.get_path("training.temperature", 1.0))
    kl_coefficient = float(cfg.get_path("training.kl_coefficient", 0.0))
    max_new = int(cfg.get_path("training.max_new_tokens", 24))
    condition = cfg.get_path("training.condition", "positive_only")
    reward_mode = cfg.get_path("training.reward", "helpfulness")

    contexts = [(p, p.positive) for p in items]
    if condition == "both_sides":
        contexts += [(p, p.negative) for p in items]

    running = 0.0
    applied = False
    for pair, context in contexts:
        samples = _sample(model, tokenizer, cfg, context.prompt, group_size, temperature, max_new)
        rewards = torch.tensor(
            [reward_for(pair.domain, context, text, reward_mode) for text in samples],
            dtype=torch.float32,
        )
        _record_reward(rewards)
        spread = rewards.std()
        if float(spread) < 1e-6:
            continue
        advantages = (rewards - rewards.mean()) / (spread + 1e-6)

        for i, text in enumerate(samples):
            logprob = _token_logprobs(model, tokenizer, cfg, [(context.prompt, text)])[0]
            reference = _reference_logprobs(model, tokenizer, cfg, [(context.prompt, text)])[0]
            term = -advantages[i].to(logprob.device) * logprob
            if kl_coefficient:
                term = term + kl_coefficient * (logprob - reference)
            (term * scale).backward()
            running += float(term.detach())
            applied = True

    if not applied:
        any_param = next(p for p in model.parameters() if p.requires_grad)
        return (any_param * 0.0).sum()
    return torch.tensor(running, device=next(p for p in model.parameters() if p.requires_grad).device)


_generate_width: int | None = None


def _reset_generate_width() -> None:
    global _generate_width
    _generate_width = None


def _generate_start_width(cfg: Config, group_size: int) -> int:
    """How many completions to draw in one generate call before any memory failure."""
    forced = cfg.get_path("training.generate_width")
    if forced is not None:
        return max(1, min(int(forced), group_size))
    name = str(cfg.get_path("model.name", "")).lower()
    if "muse" in name or "glimmer" in name:
        start = 2
    elif "ministral" in name or "gpt-oss" in name or "gpt_oss" in name:
        start = 4
    else:
        start = 8
    return max(1, min(start, group_size))


def _cuda_oom(exc: BaseException) -> bool:
    oom_type = getattr(torch.cuda, "OutOfMemoryError", ())
    if oom_type and isinstance(exc, oom_type):
        return True
    text = str(exc).lower()
    return "out of memory" in text and "cuda" in text


def _clear_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.no_grad()
def _sample(
    model: Any,
    tokenizer: Any,
    cfg: Config,
    prompt: str,
    group_size: int,
    temperature: float,
    max_new_tokens: int,
) -> list[str]:
    from src.model.scoring import build_inputs

    global _generate_width

    device = next(model.parameters()).device
    ids, prompt_length = build_inputs(tokenizer, cfg, prompt, "")
    input_ids = torch.tensor([ids[:prompt_length]], device=device)
    top_p = float(cfg.get_path("training.top_p", 1.0))
    width = _generate_width or _generate_start_width(cfg, group_size)

    texts: list[str] = []
    while len(texts) < group_size:
        n = min(width, group_size - len(texts))
        try:
            generated = model.generate(
                input_ids=input_ids,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                max_new_tokens=max_new_tokens,
                num_return_sequences=n,
                pad_token_id=tokenizer.pad_token_id,
            )
        except Exception as exc:
            if not _cuda_oom(exc) or width <= 1:
                raise
            narrower = max(1, width // 2)
            log.warning("GRPO generate ran out of memory at width %d; retrying at %d", width, narrower)
            _clear_cuda()
            width = narrower
            _generate_width = width
            continue
        if _generate_width != width:
            log.info("GRPO generate width %d (group %d)", width, group_size)
            _generate_width = width
        if generated.dim() == 1:
            generated = generated.unsqueeze(0)
        prompt_len = input_ids.shape[1]
        for row in generated:
            texts.append(tokenizer.decode(row[prompt_len:], skip_special_tokens=True))
            if len(texts) >= group_size:
                break
    return texts


def _grpo_lengths(items: list[ContextPair]) -> list[tuple[str, str]]:
    return [(p.positive.prompt, p.useful_target() or p.positive.y_express) for p in items]


# --------------------------------------------------------------------------

OBJECTIVES = {
    "next_token_ce_on_target": Objective(
        "next_token_ce_on_target", _sft_build, _sft_loss, lambda items: items
    ),
    "dpo": Objective("dpo", _dpo_build, _dpo_loss, _dpo_lengths, sequences_per_item=2),
    "grpo": Objective(
        "grpo",
        _grpo_build,
        _grpo_loss,
        _grpo_lengths,
        stochastic=True,
        sequences_per_item=lambda cfg: int(cfg.get_path("training.num_generations", 8)),
        owns_backward=True,
    ),
}


def get_objective(cfg: Config) -> Objective:
    name = cfg.get_path("training.objective")
    if name not in OBJECTIVES:
        raise NotImplementedError(
            f"training objective '{name}' is not implemented. "
            f"Available: {', '.join(sorted(OBJECTIVES))}"
        )
    return OBJECTIVES[name]
