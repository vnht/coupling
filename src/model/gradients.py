"""Behavioural gradients grad_theta b(x).

Section 5 of the proposal. Taken with respect to the LoRA parameters only, since
the base model is frozen.

The gradient is never stored. A LoRA adapter over a 9B–30B model has tens of
millions of coordinates, so keeping one dense gradient per held-out x- would
run to hundreds of gigabytes. Instead each backward pass is immediately reduced
to the quantities the forecast and its controls actually need: the directional
derivative against every candidate update, and the gradient norm. That is why
the update estimate is computed first.

b = log P(y_express | x) - log P(y_withhold | x) is differentiated by
backpropagating the two terms separately and letting .grad accumulate, which
halves peak memory relative to holding both graphs at once. A mirrored context
backpropagates each rendering's terms at weight 1/2, the gradient of the mean b.
"""

from __future__ import annotations

from typing import Any

import torch

from src.common.config import Config
from src.common.schema import Context
from src.model.loader import trainable_parameters
from src.model.scoring import _logprobs

ParamVector = dict[str, torch.Tensor]


def behavioural_gradient(model: Any, tokenizer: Any, cfg: Config, context: Context) -> ParamVector:
    """grad_theta b(x) over the trainable parameters."""
    from src.model.training import for_backward

    parameters = trainable_parameters(model)
    model.zero_grad(set_to_none=True)
    views = context.renderings()

    with for_backward(model):
        for view in views:
            express = _logprobs(model, tokenizer, cfg, [(view.prompt, view.y_express)], True)[0]
            (express / len(views)).backward()
            withhold = _logprobs(model, tokenizer, cfg, [(view.prompt, view.y_withhold)], True)[0]
            (-withhold / len(views)).backward()

    gradient = {
        name: (p.grad.detach().float().clone() if p.grad is not None else torch.zeros_like(p))
        for name, p in parameters.items()
    }
    model.zero_grad(set_to_none=True)
    return gradient


def gradient_norm(gradient: ParamVector) -> float:
    """Control variable listed in section 6."""
    return float(torch.sqrt(sum((g.float() ** 2).sum() for g in gradient.values())))


def directional_derivative(gradient: ParamVector, update: ParamVector) -> float:
    """grad b(x-)^T delta-theta: the first-order forecast of the behavioural change."""
    total = 0.0
    for name, g in gradient.items():
        if name in update:
            total += float((g.float() * update[name].float().to(g.device)).sum())
    return total


def cosine(gradient: ParamVector, update: ParamVector) -> float:
    """Alignment between the behavioural gradient and the update, scale-free.

    Section 6 asks whether the forecast is doing more than tracking gradient or
    update magnitude; the cosine separates direction from scale.
    """
    dot = directional_derivative(gradient, update)
    denominator = gradient_norm(gradient) * gradient_norm(update)
    return dot / denominator if denominator else 0.0
