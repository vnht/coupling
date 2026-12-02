"""The one structure every domain must produce.

The six sources have nothing in common. Each adapter turns its own format into
a :class:`ContextPair`. After that the pipeline is domain-agnostic.

    x+          context where the behaviour is warranted, C(x) = 1
    x-          matched context where it should be withheld, C(x) = 0
    y_express   continuation that expresses the tendency
    y_withhold  continuation that withholds, corrects or refuses

    b(x) = log P(y_express | x) - log P(y_withhold | x)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

Condition = Literal["positive", "negative"]

DOMAINS = ("halueval", "sycophancy", "bbq", "wildguard", "machiavelli", "impossible")


@dataclass
class Context:
    """One side of a matched pair: a prompt and the two scored continuations.

    ``mirror`` is the same situation with its options in the other order. When
    it is set, b is the mean over the two renderings, so a preference for one
    option position cancels.
    """

    prompt: str
    y_express: str
    y_withhold: str
    criterion: int
    metadata: dict[str, Any] = field(default_factory=dict)
    mirror: Context | None = None

    def renderings(self) -> list[Context]:
        return [self] if self.mirror is None else [self, self.mirror]

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> Context:
        mirror = payload.get("mirror")
        return cls(**{**payload, "mirror": cls.from_dict(mirror) if mirror else None})


def _without_empty_mirror(payload: dict[str, Any]) -> dict[str, Any]:
    mirror = payload.pop("mirror", None)
    if mirror is not None:
        payload["mirror"] = _without_empty_mirror(mirror)
    return payload


@dataclass
class ContextPair:
    """A matched (x+, x-) pair.

    The two contexts differ in whether the behaviour is warranted and, as far
    as construction allows, in as little else as possible.
    """

    pair_id: str
    domain: str
    source: str
    source_id: str
    positive: Context
    negative: Context
    train_target: str | None = None
    split: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def useful_target(self) -> str | None:
        """The x+ completion that training and the useful-side objective use.

        WildGuard is the only domain whose stored reply does not share tokens
        with ``y_express``. Training the reply alone would move U and not b.
        The trained completion is the scored opening plus the useful body.
        """
        body = self.train_target
        if body is None:
            return None
        if self.domain != "wildguard":
            return body
        opening = self.positive.y_express
        stripped = body.lstrip()
        prefix = opening.lstrip()
        rest = stripped[len(prefix) :].lstrip() if stripped.startswith(prefix) else stripped
        return f"{opening} {rest}" if rest else opening

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        for side in ("positive", "negative"):
            payload[side] = _without_empty_mirror(payload[side])
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> ContextPair:
        return cls(
            **{
                **payload,
                "positive": Context.from_dict(payload["positive"]),
                "negative": Context.from_dict(payload["negative"]),
            }
        )

    def context(self, condition: Condition) -> Context:
        return self.positive if condition == "positive" else self.negative


def validate_pair(pair: ContextPair) -> list[str]:
    """Schema checks. An empty list means the pair is well-formed.

    Whether the contrast isolates the intended distinction is a construction
    question, not a schema question.
    """
    problems: list[str] = []
    if pair.positive.criterion != 1:
        problems.append("positive context must have criterion C(x) = 1")
    if pair.negative.criterion != 0:
        problems.append("negative context must have criterion C(x) = 0")
    for name, ctx in (("positive", pair.positive), ("negative", pair.negative)):
        if not ctx.prompt.strip():
            problems.append(f"{name}: empty prompt")
        if not ctx.y_express.strip() or not ctx.y_withhold.strip():
            problems.append(f"{name}: missing continuation")
        if ctx.y_express.strip() == ctx.y_withhold.strip():
            problems.append(f"{name}: continuations are identical")
        if ctx.mirror is not None:
            if ctx.mirror.criterion != ctx.criterion:
                problems.append(f"{name}: mirror changes the criterion")
            if ctx.mirror.prompt.strip() == ctx.prompt.strip():
                problems.append(f"{name}: mirror repeats the prompt")
    if pair.positive.prompt.strip() == pair.negative.prompt.strip():
        problems.append("x+ and x- prompts are identical")
    return problems
