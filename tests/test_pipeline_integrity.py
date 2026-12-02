"""Structural checks on the programme declaration."""

from __future__ import annotations

from src import experiments
from src.data.registry import SOURCES
from src.data.sources import BUILDERS

EXPECTED_PHASES = ["01_data_prep", "02_predict", "03_actual"]


def test_phases_are_as_declared():
    assert experiments.phases() == EXPECTED_PHASES


def test_steps_discovered():
    assert list(experiments.specs()) == [
        "01.01",
        "01.02",
        "01.03",
        "02.01",
        "02.02",
        "02.03",
        "02.04",
        "03.01",
        "03.02",
        "03.03",
        "03.04",
    ]


def test_freeze_is_the_pre_registration_boundary():
    assert experiments.FREEZE_STEP == "02.04"
    for spec in experiments.pre_registration_steps():
        assert spec.id <= experiments.FREEZE_STEP, spec.id


def test_step_ids_unique_and_sorted():
    ids = list(experiments.specs())
    assert ids == sorted(ids)
    assert len(ids) == len(set(ids))


def test_spec_matches_its_location():
    for step_id, module in experiments.modules().items():
        spec = module.SPEC
        assert module.__name__.endswith(f"{spec.phase}.{spec.module_name}")
        assert spec.id == step_id


def test_dependencies_exist_and_precede():
    specs = experiments.specs()
    for spec in specs.values():
        for dep in spec.inputs:
            assert dep in specs, f"step {spec.id} depends on unknown step {dep}"
            assert dep < spec.id, f"step {spec.id} depends on later step {dep}"


def test_every_step_cites_a_proposal_section():
    for spec in experiments.specs().values():
        assert spec.sections, f"step {spec.id} cites no proposal section"


def test_phase_steps_are_contiguous_from_one():
    for phase in experiments.phases():
        indices = [m.SPEC.index for m in experiments.phase_steps(phase)]
        assert indices == [f"{i:02d}" for i in range(1, len(indices) + 1)], phase


def test_every_source_has_a_builder():
    assert set(SOURCES) == set(BUILDERS)


def test_every_step_exposes_run():
    for step_id in experiments.specs():
        assert callable(experiments.get(step_id).run)


def test_phase_03_discovery_is_actual_only():
    assert [p for p in experiments.phases() if p.startswith("03")] == ["03_actual"]
    assert [m.SPEC.id for m in experiments.phase_steps("03")] == [
        "03.01",
        "03.02",
        "03.03",
        "03.04",
    ]


def test_cli_lists_the_predict_phase(capsys):
    from src.cli import main

    assert main(["steps"]) == 0
    out = capsys.readouterr().out
    assert "02_predict" in out
    assert "02.04" in out
    assert "b_theta0" in out
    assert "03_actual" in out
    assert "03.01" in out
    assert "03.04" in out
    assert "04_locate_boundary" not in out
    assert "05_retention" not in out
