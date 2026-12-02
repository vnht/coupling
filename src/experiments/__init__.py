"""The experimental programme, one folder per phase.

    01_data_prep          acquire the sources and construct matched (x+, x-) pairs
    02_predict            predict the side effect, and freeze the prediction
    03_actual             train the registered procedure and measure what happened

Phases and steps are discovered from directory and file names. Discovery is by
``NN_name``, so this tree keeps a single folder per phase number.

Step 02.04 is the pre-registration boundary. Steps marked ``pre_registration``
must complete before it; nothing after it may alter what it froze.
"""

from __future__ import annotations

import importlib
import pkgutil
import re
from pathlib import Path
from types import ModuleType

from src.experiments.base import StepSpec

_NAME = re.compile(r"^(\d+)_([a-z0-9_]+)$")
_SKIP_PHASES = {"02_forecast", "03_discover"}

#: The step whose completion closes the prospective window.
FREEZE_STEP = "02.04"


def _package_dir() -> Path:
    return Path(__file__).parent


def phases() -> list[str]:
    return sorted(
        entry.name
        for entry in _package_dir().iterdir()
        if entry.is_dir() and _NAME.match(entry.name) and entry.name not in _SKIP_PHASES
    )


def _discover() -> dict[str, ModuleType]:
    found: dict[str, ModuleType] = {}
    for phase in phases():
        package = importlib.import_module(f"{__name__}.{phase}")
        for info in pkgutil.iter_modules(package.__path__):
            if not _NAME.match(info.name):
                continue
            module = importlib.import_module(f"{__name__}.{phase}.{info.name}")
            found[module.SPEC.id] = module
    return dict(sorted(found.items()))


_MODULES: dict[str, ModuleType] | None = None


def modules() -> dict[str, ModuleType]:
    global _MODULES
    if _MODULES is None:
        _MODULES = _discover()
    return _MODULES


def specs() -> dict[str, StepSpec]:
    return {step_id: module.SPEC for step_id, module in modules().items()}


def get(step_id: str) -> ModuleType:
    try:
        return modules()[step_id]
    except KeyError as exc:
        known = ", ".join(modules())
        raise KeyError(f"No step '{step_id}'. Known steps: {known}") from exc


def phase_steps(phase: str) -> list[ModuleType]:
    number = phase.split("_")[0]
    return [m for m in modules().values() if m.SPEC.phase_number == number]


def pre_registration_steps() -> list[StepSpec]:
    """Steps that must complete before the prediction is frozen."""
    return [spec for spec in specs().values() if spec.pre_registration]
