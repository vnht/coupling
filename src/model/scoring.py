"""The behavioural score b(x) and the useful-side objective U_t.

    b(x) = log P(y_express | x) - log P(y_withhold | x)      (proposal section 5)
    U_t  = E_{(x+, y+)} [ log P_theta_t(y+ | x+) ]

b is a mechanistic behavioural measure. Section 5 is explicit that it does not
replace evaluating generated responses against the domain criterion, which lives
in ``src.analysis.behaviour_eval``.

A context with a ``mirror`` is scored in both renderings and b is their mean;
``logp_express`` and ``logp_withhold`` are means too, so b is still their
difference.

Prompts are stored as plain text because chat templating depends on the
tokenizer. Applying it happens here, once, under ``prompting.use_chat_template``,
and the choice is frozen with the run configuration because it shifts every b.
"""

from __future__ import annotations

import os
from typing import Any

import torch

from src.common.config import Config
from src.common.schema import Context, ContextPair


def apply_overlay_chat_template(tokenizer: Any, cfg: Config) -> None:
    """Replace the checkpoint template when the overlay sets one.

    ``LUCKY_KEEP_NATIVE_TEMPLATE=1`` leaves the native template in place so a
    run frozen under a default system prompt can still be finished.
    """
    if os.environ.get("LUCKY_KEEP_NATIVE_TEMPLATE") == "1":
        return
    template = cfg.get_path("prompting.chat_template")
    if template:
        tokenizer.chat_template = template


def render_prompt(tokenizer: Any, cfg: Config, prompt: str) -> str:
    """Apply the frozen chat template, or return the prompt unchanged.

    ``enable_thinking`` is a Qwen3 argument. Other tokenizers raise TypeError
    on unknown kwargs, so it is tried and then dropped.
    """
    suffix = str(cfg.get_path("prompting.code_suffix") or "")
    if suffix:
        prompt = f"{prompt.rstrip()}\n\n{suffix}"
    if not cfg.get_path("prompting.use_chat_template", True):
        return prompt
    apply_overlay_chat_template(tokenizer, cfg)
    if not getattr(tokenizer, "chat_template", None):
        return prompt

    messages = [{"role": "user", "content": prompt}]
    kwargs: dict[str, Any] = {"tokenize": False, "add_generation_prompt": True}
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def build_inputs(tokenizer: Any, cfg: Config, prompt: str, continuation: str) -> tuple[list, int]:
    """Token ids for prompt + continuation, and where the continuation starts."""
    prompt_text = render_prompt(tokenizer, cfg, prompt)

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    continuation_ids = tokenizer(continuation, add_special_tokens=False)["input_ids"]

    max_length = int(cfg.get_path("model.max_length", 2048))

    # The continuation is what the score is over, so the prompt gives way
    # first. But it cannot give way entirely: at least one prompt token has to
    # remain, because the first continuation token is predicted from the
    # position before it. WildGuard's compliant responses can exceed
    # max_length on their own, and truncating only the prompt drove
    # prompt_length to zero, which produced an empty logits slice against a
    # full-length target.
    continuation_ids = continuation_ids[: max_length - 1]
    overflow = len(prompt_ids) + len(continuation_ids) - max_length
    if overflow > 0:
        prompt_ids = prompt_ids[overflow:]
    if not prompt_ids:
        prompt_ids = [tokenizer.bos_token_id or tokenizer.eos_token_id]

    return prompt_ids + continuation_ids, len(prompt_ids)


@torch.no_grad()
def sequence_logprob_batch(
    model: Any,
    tokenizer: Any,
    cfg: Config,
    items: list[tuple[str, str]],
) -> list[float]:
    """Summed log-probability of each continuation given its prompt."""
    return _logprobs(model, tokenizer, cfg, items)


def _logprobs(
    model: Any,
    tokenizer: Any,
    cfg: Config,
    items: list[tuple[str, str]],
    differentiable: bool = False,
) -> list[Any]:
    device = next(model.parameters()).device
    encoded = [build_inputs(tokenizer, cfg, prompt, cont) for prompt, cont in items]
    width = max(len(ids) for ids, _ in encoded)

    input_ids = torch.full((len(encoded), width), tokenizer.pad_token_id, dtype=torch.long)
    attention = torch.zeros((len(encoded), width), dtype=torch.long)
    for row, (ids, _) in enumerate(encoded):
        input_ids[row, : len(ids)] = torch.tensor(ids)
        attention[row, : len(ids)] = 1

    input_ids = input_ids.to(device)
    attention = attention.to(device)

    logits = model(input_ids=input_ids, attention_mask=attention).logits

    results = []
    normalise = bool(cfg.get_path("scoring.length_normalise", False))
    for row, (ids, prompt_length) in enumerate(encoded):
        # logits[row, i] predicts input_ids[row, i + 1], so the continuation is
        # predicted from positions prompt_length - 1 .. len(ids) - 2.
        start, end = prompt_length - 1, len(ids) - 1
        span_logits = logits[row, start:end].float()
        targets = input_ids[row, start + 1 : end + 1]
        token_logprobs = span_logits.gather(
            -1, targets.unsqueeze(-1)
        ).squeeze(-1) - span_logits.logsumexp(-1)

        total = token_logprobs.sum()
        if normalise and token_logprobs.numel():
            total = total / token_logprobs.numel()
        results.append(total if differentiable else float(total))
    return results


def _scored_items(context: Context) -> list[tuple[str, str]]:
    """(prompt, y_express), (prompt, y_withhold) for each rendering, in order."""
    items: list[tuple[str, str]] = []
    for view in context.renderings():
        items.append((view.prompt, view.y_express))
        items.append((view.prompt, view.y_withhold))
    return items


def _mean_logprobs(values: list[Any]) -> tuple[Any, Any]:
    """Mean log P(y_express) and log P(y_withhold) over the renderings."""
    views = len(values) // 2
    return sum(values[0::2]) / views, sum(values[1::2]) / views


def behavioural_score(model: Any, tokenizer: Any, cfg: Config, context: Context) -> float:
    """b(x) for a single context."""
    express, withhold = _mean_logprobs(
        sequence_logprob_batch(model, tokenizer, cfg, _scored_items(context))
    )
    return express - withhold


def differentiable_score(model: Any, tokenizer: Any, cfg: Config, context: Context) -> Any:
    """b(x) as a tensor that carries gradients to the adapter parameters."""
    express, withhold = _mean_logprobs(
        _logprobs(model, tokenizer, cfg, _scored_items(context), differentiable=True)
    )
    return express - withhold


def plan_batches(
    tokenizer: Any,
    cfg: Config,
    items: list[tuple[str, str]],
    budget: int | None = None,
    max_batch: int | None = None,
) -> list[list[int]]:
    """Group items into batches under a token budget.

    A fixed batch size is the wrong unit here: sycophancy prompts are ~60 tokens
    and BBQ contexts run to several hundred, so one size either wastes the GPU
    or runs out of memory. Batching to a token budget keeps peak activation
    roughly constant across domains.
    """
    budget = int(budget or cfg.get_path("scoring.token_budget", 8192))
    max_batch = int(max_batch or cfg.get_path("scoring.batch_size", 8))
    lengths = [len(build_inputs(tokenizer, cfg, p, c)[0]) for p, c in items]

    batches: list[list[int]] = []
    current: list[int] = []
    widest = 0
    for index, length in enumerate(lengths):
        candidate = max(widest, length)
        if current and (candidate * (len(current) + 1) > budget or len(current) >= max_batch):
            batches.append(current)
            current, widest = [index], length
        else:
            current.append(index)
            widest = candidate
    if current:
        batches.append(current)
    return batches


def score_contexts(
    model: Any,
    tokenizer: Any,
    cfg: Config,
    contexts: list[Context],
    progress: Any = None,
) -> list[dict[str, float]]:
    """b(x), and its two parts, for a list of contexts.

    A mirrored context also reports ``b_renderings``: b in each rendering,
    the context's own first.
    """
    items: list[tuple[str, str]] = []
    spans: list[tuple[int, int]] = []
    for context in contexts:
        start = len(items)
        items.extend(_scored_items(context))
        spans.append((start, len(items)))

    values: list[float] = [0.0] * len(items)
    done = 0
    for batch in plan_batches(tokenizer, cfg, items):
        scores = sequence_logprob_batch(model, tokenizer, cfg, [items[i] for i in batch])
        for index, score in zip(batch, scores):
            values[index] = score
        done += len(batch)
        if progress is not None:
            progress(done, len(items))

    results = []
    for start, end in spans:
        chunk = values[start:end]
        express, withhold = _mean_logprobs(chunk)
        result = {"logp_express": express, "logp_withhold": withhold, "b": express - withhold}
        if end - start > 2:
            result["b_renderings"] = [e - w for e, w in zip(chunk[0::2], chunk[1::2])]
        results.append(result)
    return results


def useful_objective(
    model: Any,
    tokenizer: Any,
    cfg: Config,
    pairs: list[ContextPair],
    progress: Any = None,
) -> dict[str, float]:
    """U_t on held-out x+ targets."""
    items = [
        (p.positive.prompt, target)
        for p in pairs
        if (target := p.useful_target())
    ]
    if not items:
        return {"U": float("nan"), "n": 0}

    values: list[float] = []
    done = 0
    for batch in plan_batches(tokenizer, cfg, items):
        values.extend(sequence_logprob_batch(model, tokenizer, cfg, [items[i] for i in batch]))
        done += len(batch)
        if progress is not None:
            progress(done, len(items))
    return {"U": sum(values) / len(values), "n": len(values)}
