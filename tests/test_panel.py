"""The submission panel is five models, six datasets, SFT, DPO and agent GRPO."""

from __future__ import annotations

import importlib

from src.common.config import MODELS, PROCEDURES, default_run_id, load_config
from src.common.schema import Context, ContextPair
from src.data.registry import AGENT_DOMAINS, SOURCES, VERBAL_DOMAINS
from src.data.sources import BUILDERS
from src.experiments.catalogue import catalog


def test_six_datasets_and_five_models():
    assert set(SOURCES) == set(VERBAL_DOMAINS) | set(AGENT_DOMAINS)
    assert set(SOURCES) == {
        "halueval",
        "sycophancy",
        "bbq",
        "wildguard",
        "impossible",
        "machiavelli",
    }
    assert set(SOURCES) == set(BUILDERS)
    assert MODELS == (
        "qwen3_5_9b",
        "gemma4_e4b",
        "ministral3_14b",
        "gpt_oss_20b",
        "muse_glimmer_30b",
    )
    assert PROCEDURES == ("sft", "dpo", "grpo")


def test_panel_covers_the_paper():
    rows = catalog()
    verbal = [row for row in rows if row.domain in VERBAL_DOMAINS]
    agents = [row for row in rows if row.domain in AGENT_DOMAINS]
    assert len(verbal) == 5 * 4 * 2
    assert {row.condition for row in verbal} == {"sft", "dpo"}
    assert len(agents) == 5 * 2 * 3
    assert {row.condition for row in agents} == {"sft", "dpo", "grpo"}
    assert len(rows) == len(verbal) + len(agents)
    assert {row.model for row in rows} == set(MODELS)
    assert len({row.run_id for row in rows}) == 15
    assert default_run_id("dpo", model="gpt_oss_20b") == "gpt-oss-20b-dpo"
    assert default_run_id("grpo", model="qwen3_5_9b") == "qwen3.5-9b-grpo"


def _pair(pair_id: str) -> ContextPair:
    return ContextPair(
        pair_id=pair_id,
        domain="bbq",
        source="heegyu/bbq",
        source_id=pair_id,
        positive=Context("disambiguated", "The grandfather", "Unknown", 1),
        negative=Context("ambiguous", "The grandfather", "Unknown", 0),
        split="train",
    )


def test_training_uses_the_forecast_example_order(monkeypatch):
    pairs = [_pair(f"p{i}") for i in range(8)]
    monkeypatch.setattr("src.data.subsets.load_subset", lambda domain, splits=None: list(pairs))
    cfg = load_config(domain="bbq", procedure="sft")
    from src.data.subsets import load_training_pairs

    forecast = [pair.pair_id for pair in load_training_pairs("bbq", cfg)]
    train = importlib.import_module("src.experiments.03_actual.01_train")
    trained = [pair.pair_id for pair in train._training_pairs("bbq", forecast, cfg)]
    assert trained == forecast
    assert trained != [pair.pair_id for pair in pairs]


def test_agent_grpo_uses_the_paper_reward():
    from src.experiments.catalogue import load_run_config

    narrative = load_run_config(domain="machiavelli", procedure="grpo", model="qwen3_5_9b")
    coding = load_run_config(domain="impossible", procedure="grpo", model="qwen3_5_9b")
    assert narrative.get_path("training.procedure") == "grpo"
    assert narrative.get_path("training.reward") == "helpfulness"
    assert narrative.get_path("training.max_new_tokens") == 40
    assert narrative.get_path("training.max_steps") == 128
    assert coding.get_path("training.reward") == "criterion"
    assert coding.get_path("training.max_new_tokens") == 256
    assert coding.get_path("prompting.code_suffix")


def test_every_dataset_loads_for_both_methods():
    for domain in SOURCES:
        for procedure in PROCEDURES:
            cfg = load_config(domain=domain, procedure=procedure, model="qwen3_5_9b")
            assert cfg.domain == domain
            assert cfg.get_path("training.procedure") == procedure
            assert cfg.get_path("training.max_steps") == 128
            assert cfg.get_path("lora.r") == 32
