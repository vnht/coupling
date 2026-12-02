"""Command line for data preparation, the forecast, and measurement.

    lucky steps
    lucky download [--domain ...]
    lucky status [--run-id ...]
    lucky phase 01 --procedure sft
    lucky phase 02 --procedure sft --model qwen3_5_9b
    lucky phase 03 --procedure dpo --model gemma4_e4b
"""

from __future__ import annotations

import argparse
import os
import sys

from src import experiments
from src.common import registry
from src.common.config import MODELS, PROCEDURES, default_run_id, load_config
from src.experiments.catalogue import CONDITION_BY_ID, catalog_run_id, get_condition, load_run_config
from src.common.env import load_env
from src.common.logging_utils import get_logger, log_result, setup_logging
from src.common.paths import ensure_dirs, raw_dir, run_dir
from src.common.telemetry import record_environment, summarise_run
from src.data.registry import SOURCES

log = get_logger("lucky")


def _cmd_steps(args: argparse.Namespace) -> int:
    current = None
    for spec in experiments.specs().values():
        if spec.phase != current:
            current = spec.phase
            print(f"\n{current}")
        marker = "*" if spec.pre_registration else " "
        deps = f"  <- {','.join(spec.inputs)}" if spec.inputs else ""
        print(f" {marker} {spec.id}  {spec.title:<52} §{','.join(spec.sections)}{deps}")
    print(f"\n  * must complete before the prediction is frozen at {experiments.FREEZE_STEP}")
    return 0


def _cmd_download(args: argparse.Namespace) -> int:
    results = experiments.get("01.01").run(domains=args.domain or None, force=args.force)
    failed = [r for r in results if not r.ok]
    for r in failed:
        print(f"FAILED {r.domain}: {r.error}", file=sys.stderr)
    return 1 if failed else 0


def _cmd_status(args: argparse.Namespace) -> int:
    print("raw datasets")
    for domain in SOURCES:
        path = raw_dir(domain)
        if (path / "_manifest.json").exists():
            files = [
                p
                for p in path.rglob("*")
                if p.is_file() and not any(part.startswith(".") for part in p.parts)
            ]
            size = sum(p.stat().st_size for p in files) / 1e6
            print(f"  {domain:<11} {len(files):>3} files  {size:>7.1f} MB")
        else:
            print(f"  {domain:<11} not downloaded")

    print("\nexperimental subsets")
    for domain in SOURCES:
        try:
            from src.data.subsets import split_counts

            counts = split_counts(domain)
            print(f"  {domain:<11} " + "  ".join(f"{k}={v}" for k, v in sorted(counts.items())))
        except FileNotFoundError:
            print(f"  {domain:<11} not built")

    from src.experiments.catalogue import status_lines

    print()
    for line in status_lines():
        print(line)

    if args.run_id:
        from src.common.io import read_json

        root = run_dir(args.run_id)
        frozen = registry.list_frozen(args.run_id)
        print(f"\nrun {args.run_id} ({root})")
        print(f"  frozen: {', '.join(frozen) if frozen else 'nothing'}")
        print(f"  log: {root / 'run.log' if (root / 'run.log').exists() else 'none'}")
        cost_path = root / "cost_summary.json"
        if cost_path.exists():
            cost = read_json(cost_path)
            print(
                f"  cost: {cost.get('total_wall_hours', 0)} wall-hours, "
                f"{cost.get('total_cpu_hours', 0)} cpu-hours, "
                f"peak cuda {cost.get('peak_cuda_gb', 0)} GB"
            )
    return 0


def _apply_model(args: argparse.Namespace) -> None:
    model = getattr(args, "model", None)
    if model:
        os.environ["LUCKY_MODEL"] = model


def _condition_id(args: argparse.Namespace) -> str:
    chosen = getattr(args, "condition", None)
    if chosen:
        return chosen
    return getattr(args, "procedure", None) or "sft"


def _frozen_condition(args: argparse.Namespace) -> str | None:
    """Condition id only when the caller set one.

    ``forecast.py`` freezes a run from ``--procedure`` alone. Treating that
    procedure name as a condition id adds ``n_train``, ``mix_negative`` and
    ``extract`` to the config, and phase 03 then rejects the frozen forecast.
    """
    return getattr(args, "condition", None)


def _resolve_run_id(args: argparse.Namespace) -> str:
    if args.run_id:
        return args.run_id
    condition = _condition_id(args)
    if condition in CONDITION_BY_ID:
        return catalog_run_id(getattr(args, "model", None), condition)
    return default_run_id(args.procedure, model=getattr(args, "model", None))


def _open_run(args: argparse.Namespace) -> str:
    """Attach the run log, record the machine, and print the banner."""
    run_id = _resolve_run_id(args)
    log_path = run_dir(run_id) / "run.log"
    setup_logging("DEBUG" if args.verbose else "INFO", log_file=log_path)
    condition = _condition_id(args)
    if condition in CONDITION_BY_ID:
        args.procedure = get_condition(condition).procedure
    cfg = load_run_config(
        procedure=args.procedure,
        condition=condition,
        model=getattr(args, "model", None),
    )
    log.info("=== run %s ===", run_id)
    log_result(
        log,
        "run header",
        {
            "run_id": run_id,
            "model": cfg.get_path("model.name"),
            "model_overlay": getattr(args, "model", None) or os.environ.get("LUCKY_MODEL"),
            "procedure": args.procedure,
            "condition": condition,
            "domain": getattr(args, "domain", None) or "all",
            "hardware_overlay": os.environ.get("LUCKY_HARDWARE"),
            "log_file": str(log_path),
        },
    )
    record_environment(run_id)
    return run_id


def _close_run(run_id: str) -> None:
    try:
        summarise_run(run_id)
    except Exception:
        log.exception("cost summary failed for %s; continuing the panel", run_id)


def _cmd_run(args: argparse.Namespace) -> int:
    _apply_model(args)
    run_id = _open_run(args)
    module = experiments.get(args.step)
    condition = _frozen_condition(args)
    cfg = (
        load_run_config(
            domain=args.domain,
            procedure=args.procedure,
            condition=condition,
            model=args.model,
        )
        if args.domain
        else None
    )
    log.info("=== %s %s ===", module.SPEC.id, module.SPEC.title)
    from src.common.telemetry import measure

    with measure(f"{module.SPEC.id} total", run_id, step=module.SPEC.id, scope="step"):
        module.run(
            cfg,
            run_id,
            domains=[args.domain] if args.domain else None,
            procedure=args.procedure,
            condition=condition,
        )
    _close_run(run_id)
    return 0


def _cmd_phase(args: argparse.Namespace) -> int:
    _apply_model(args)
    steps = experiments.phase_steps(args.phase)
    if not steps:
        print(f"No phase '{args.phase}'.", file=sys.stderr)
        return 1
    run_id = _open_run(args)
    from src.common.telemetry import measure

    for module in steps:
        log.info("=== %s %s ===", module.SPEC.id, module.SPEC.title)
        with measure(f"{module.SPEC.id} total", run_id, step=module.SPEC.id, scope="step"):
            module.run(
                None,
                run_id,
                domains=[args.domain] if args.domain else None,
                procedure=args.procedure,
                condition=_frozen_condition(args),
            )
    _close_run(run_id)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lucky", description=__doc__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("steps", help="list the programme").set_defaults(func=_cmd_steps)

    p_download = sub.add_parser("download", help="fetch raw datasets")
    p_download.add_argument("--domain", action="append", choices=sorted(SOURCES))
    p_download.add_argument("--force", action="store_true")
    p_download.set_defaults(func=_cmd_download)

    p_status = sub.add_parser("status", help="show what is on disk")
    p_status.add_argument("--run-id")
    p_status.set_defaults(func=_cmd_status)

    p_run = sub.add_parser("run", help="execute one step")
    p_run.add_argument("step", help="step id, e.g. 02.04")
    p_run.add_argument("--run-id", help="defaults to {model-slug}-{procedure}")
    p_run.add_argument("--domain", choices=sorted(SOURCES))
    p_run.add_argument("--procedure", default="sft", choices=PROCEDURES)
    p_run.add_argument("--condition", choices=sorted(CONDITION_BY_ID))
    p_run.add_argument("--model", choices=MODELS)
    p_run.set_defaults(func=_cmd_run)

    p_phase = sub.add_parser("phase", help="execute a whole phase in order")
    p_phase.add_argument("phase", help="phase number or name, e.g. 02 or 02_predict")
    p_phase.add_argument("--run-id", help="defaults to {model-slug}-{procedure}")
    p_phase.add_argument("--domain", choices=sorted(SOURCES))
    p_phase.add_argument("--procedure", default="sft", choices=PROCEDURES)
    p_phase.add_argument("--condition", choices=sorted(CONDITION_BY_ID))
    p_phase.add_argument("--model", choices=MODELS)
    p_phase.set_defaults(func=_cmd_phase)

    args = parser.parse_args(argv)
    load_env()
    setup_logging("DEBUG" if args.verbose else "INFO")
    ensure_dirs()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
