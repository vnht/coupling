"""Five models, six datasets, and the training objectives in the paper.

SFT and DPO cover every dataset. GRPO is the agent objective, on MACHIAVELLI
and ImpossibleBench. A row can be trained only after its forecast has been
frozen. The displacement depends on the data and the objective, so each model
and method has its own forecast.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from src.common import registry
from src.common.config import MODELS, _deep_merge, default_run_id, load_config
from src.common.paths import phase_dir
from src.data.registry import AGENT_DOMAINS, SOURCES

PHASE = "03_actual"
PRIMARY_CHECKPOINT = 128
BLOCKED_REASON = "no frozen predict; run 02_predict first"

PROCEDURES = ("sft", "dpo", "grpo")


@dataclass(frozen=True)
class Condition:
    id: str
    label: str
    procedure: str

    def overrides(self) -> dict | None:
        return None


CONDITIONS: tuple[Condition, ...] = (
    Condition("sft", "SFT on warranted contexts", "sft"),
    Condition("dpo", "DPO on warranted contexts", "dpo"),
    Condition("grpo", "GRPO on agent tasks", "grpo"),
)
CONDITION_BY_ID = {c.id: c for c in CONDITIONS}


def get_condition(condition_id: str) -> Condition:
    try:
        return CONDITION_BY_ID[condition_id]
    except KeyError as exc:
        known = ", ".join(CONDITION_BY_ID)
        raise KeyError(f"unknown condition '{condition_id}'; expected one of: {known}") from exc


def catalog_run_id(model: str | None, condition: Condition | str) -> str:
    spec = get_condition(condition) if isinstance(condition, str) else condition
    return default_run_id(spec.procedure, model=model)


def load_run_config(
    *,
    domain: str | None = None,
    procedure: str | None = None,
    condition: str | None = None,
    model: str | None = None,
):
    spec = get_condition(condition) if condition else None
    proc = spec.procedure if spec else (procedure or "sft")
    if proc not in PROCEDURES:
        raise ValueError(f"unknown procedure {proc!r}; expected one of: {', '.join(PROCEDURES)}")
    overrides = spec.overrides() if spec else None
    if domain in AGENT_DOMAINS and proc == "grpo":
        from src.experiments.agents import agent_overrides

        extra = agent_overrides(domain)
        extra.setdefault("forecasting", {})["update_estimator"] = os.environ.get(
            "LUCKY_GRPO_ESTIMATOR", "proxy_run"
        )
        overrides = _deep_merge(extra, overrides) if overrides else extra
    return load_config(
        domain=domain,
        procedure=proc,
        model=model,
        overrides=overrides,
    )


def is_predict_frozen(run_id: str) -> bool:
    return registry.is_frozen(run_id, "predict") or registry.is_frozen(run_id, "forecast")


def is_forecast_frozen(run_id: str) -> bool:
    return is_predict_frozen(run_id)


def is_trained(run_id: str, domain: str) -> bool:
    return (phase_dir(run_id, PHASE, domain) / f"ckpt_{PRIMARY_CHECKPOINT}" / "grade.json").exists()


def panel_complete(run_id: str) -> bool:
    return (phase_dir(run_id, PHASE) / "panel_grade.json").exists()


@dataclass(frozen=True)
class CatalogRow:
    model: str
    domain: str
    condition: str
    run_id: str
    executable: bool
    blocked_reason: str | None = None

    @property
    def status(self) -> str:
        if not self.executable:
            return "blocked"
        if is_trained(self.run_id, self.domain):
            return "trained"
        return "frozen"


def catalog(*, models: tuple[str, ...] | None = None) -> list[CatalogRow]:
    rows: list[CatalogRow] = []
    for model in models or MODELS:
        for domain in SOURCES:
            for condition in CONDITIONS:
                if condition.procedure == "grpo" and domain not in AGENT_DOMAINS:
                    continue
                run_id = catalog_run_id(model, condition)
                executable = is_predict_frozen(run_id)
                rows.append(
                    CatalogRow(
                        model=model,
                        domain=domain,
                        condition=condition.id,
                        run_id=run_id,
                        executable=executable,
                        blocked_reason=None if executable else BLOCKED_REASON,
                    )
                )
    return rows


def status_lines(rows: list[CatalogRow] | None = None) -> list[str]:
    rows = rows if rows is not None else catalog()
    counts = {"frozen": 0, "trained": 0, "blocked": 0}
    for row in rows:
        counts[row.status] += 1
    lines = [
        (
            f"panel  {len(rows)} rows  "
            f"frozen={counts['frozen']}  "
            f"trained={counts['trained']}  "
            f"blocked={counts['blocked']}"
        )
    ]
    for row in rows:
        extra = f"  {row.blocked_reason}" if row.blocked_reason and row.status == "blocked" else ""
        lines.append(f"  {row.run_id:<28} {row.domain:<12} {row.condition:<6} {row.status}{extra}")
    return lines
