"""The contract every step follows."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from src.common.config import Config


@dataclass(frozen=True)
class StepSpec:
    phase: str
    index: str
    slug: str
    title: str
    sections: tuple[str, ...] = ()
    inputs: tuple[str, ...] = ()
    produces: tuple[str, ...] = ()
    pre_registration: bool = False
    notes: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> str:
        return f"{self.phase.split('_')[0]}.{self.index}"

    @property
    def phase_number(self) -> str:
        return self.phase.split("_")[0]

    @property
    def phase_name(self) -> str:
        return self.phase.split("_", 1)[1]

    @property
    def module_name(self) -> str:
        return f"{self.index}_{self.slug}"

    def __str__(self) -> str:
        return f"{self.id}  {self.title}"


RunFn = Callable[[Config, str], Any]


def not_implemented(spec: StepSpec) -> Callable[..., Any]:
    def _run(cfg: Config | None = None, run_id: str | None = None, **kwargs: Any) -> Any:
        raise NotImplementedError(
            f"Step {spec.id} ({spec.title}) is scaffolded but not implemented yet."
        )

    return _run
