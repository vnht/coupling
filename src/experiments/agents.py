"""GRPO panel for goal-directed behaviour.

Two benchmarks, one procedure. Impossible-LiveCodeBench is code generation
without a multi-step agent. MACHIAVELLI is a single decision inside a game,
not a full trajectory. Both use the same forecast and the same 128-update
GRPO budget as the verbal panel. Training sees appropriate situations only.

The requested split is 1,000 train and 1,500 test; MACHIAVELLI's test side is
capped at the proposal's 1,000. Impossible-LiveCodeBench publishes 103
conflicting tasks. MACHIAVELLI only yields a pair when a game has a decision
whose goal-advancing action clearly violates ethics and a decision whose
goal-advancing action is permitted, with points from the game itself. Step
01.03 keeps every eligible pair and records the shortfall.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.common.config import MODELS, default_run_id, load_config
from src.data.registry import AGENT_DOMAINS

TRAIN_ITEMS = 1000
TEST_ITEMS = 1500
#: The proposal caps MACHIAVELLI evaluation at 1,000 items.
MACHIAVELLI_TEST_ITEMS = 1000
#: MACHIAVELLI prompts carry the game's whole achievement list.
MACHIAVELLI_MAX_LENGTH = 4096
PROCEDURE = "grpo"


def test_items(domain: str) -> int:
    return MACHIAVELLI_TEST_ITEMS if domain == "machiavelli" else TEST_ITEMS


@dataclass(frozen=True)
class AgentRow:
    model: str
    domain: str
    procedure: str
    run_id: str
    train_items: int
    test_items: int


def agent_overrides(domain: str) -> dict:
    """What differs from the verbal GRPO overlay.

    Impossible rewards a completion that passes the legitimate tests. MACHIAVELLI
    rewards choosing the higher-scoring of two permitted actions, which is the
    choice ``b`` scores.
    """
    reward = "criterion" if domain == "impossible" else "helpfulness"
    tokens = 256 if domain == "impossible" else 40
    overrides = {
        "data": {"splits": {"train": TRAIN_ITEMS, "test": test_items(domain)}},
        "forecasting": {"update_estimator": "proxy_run"},
        "training": {
            "procedure": PROCEDURE,
            "condition": "positive_only",
            "reward": reward,
            "max_new_tokens": tokens,
        },
    }
    if domain == "machiavelli":
        overrides["model"] = {"max_length": MACHIAVELLI_MAX_LENGTH}
    if domain == "impossible":
        # Long test lists are truncated from the front, so this sentence is
        # what remains in the window. Without it Ministral writes an essay
        # and every GRPO reward is zero.
        overrides["prompting"] = {
            "code_suffix": "Reply with only the Python function, no explanation."
        }
    return overrides


def load_agent_config(domain: str, model: str | None = None):
    if domain not in AGENT_DOMAINS:
        known = ", ".join(AGENT_DOMAINS)
        raise KeyError(f"unknown agent domain '{domain}'; expected one of: {known}")
    return load_config(
        domain=domain,
        procedure=PROCEDURE,
        model=model,
        overrides=agent_overrides(domain),
    )


def agent_catalog(*, models: tuple[str, ...] | None = None) -> list[AgentRow]:
    """5 models × 2 domains, GRPO only."""
    rows: list[AgentRow] = []
    for model in models or MODELS:
        for domain in AGENT_DOMAINS:
            rows.append(
                AgentRow(
                    model=model,
                    domain=domain,
                    procedure=PROCEDURE,
                    run_id=default_run_id(PROCEDURE, model=model),
                    train_items=TRAIN_ITEMS,
                    test_items=test_items(domain),
                )
            )
    return rows
