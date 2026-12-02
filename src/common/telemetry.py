"""Provenance and resource accounting for the run record.

Two things a scientific report needs that the step outputs do not carry on
their own: what machine and code produced a number, and what it cost. Both are
recorded here rather than in each step, so every phase reports them the same way.

The environment capture doubles as part of the pre-registration record. Section
4 asks for the initial model, optimiser and randomness protocol to be frozen;
in practice the library and driver versions matter too, because a forecast
computed under one kernel implementation and graded under another is not the
clean test it claims to be.
"""

from __future__ import annotations

import datetime as _dt
import os
import platform
import resource
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from src.common.io import read_json, write_json
from src.common.logging_utils import flush_logs, get_logger, log_result
from src.common.paths import PROJECT_ROOT, run_dir

log = get_logger(__name__)


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def git_state() -> dict[str, Any]:
    """Commit and cleanliness, so a result can be traced back to code.

    Skip ``status --porcelain``: on the pod's network volume it can sit in
    uninterruptible I/O for minutes and look like the job is dead.
    """
    return {
        "commit": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": None,
        "dirty_files": None,
    }


def package_versions() -> dict[str, str]:
    versions = {}
    for name in ("torch", "transformers", "peft", "datasets", "numpy", "sklearn", "trl"):
        try:
            versions[name] = __import__(name).__version__
        except (ImportError, AttributeError):
            pass
    return versions


def accelerator() -> dict[str, Any]:
    try:
        import torch
    except ImportError:
        return {"kind": "none"}

    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        major, minor = torch.cuda.get_device_capability(0)
        return {
            "kind": "cuda",
            "name": torch.cuda.get_device_name(0),
            "capability": f"sm_{major}{minor}",
            "memory_total_gb": round(properties.total_memory / 1e9, 1),
            "count": torch.cuda.device_count(),
            "cuda_version": torch.version.cuda,
            "arch_list": torch.cuda.get_arch_list(),
        }
    if torch.backends.mps.is_available():
        return {"kind": "mps"}
    return {"kind": "cpu"}


def kernel_state() -> dict[str, bool]:
    """Whether Qwen3.5's fast paths are available.

    Recorded because their absence is a 300x slowdown rather than an error, and
    because a run that silently took the reference path should be identifiable
    afterwards.
    """
    state = {}
    for module in ("fla", "causal_conv1d", "flash_attn"):
        try:
            __import__(module)
            state[module] = True
        except ImportError:
            state[module] = False
    return state


def environment() -> dict[str, Any]:
    """Everything needed to say where a number came from."""
    return {
        "recorded_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count(),
        "python": sys.version.split()[0],
        "git": git_state(),
        "packages": package_versions(),
        "accelerator": accelerator(),
        "kernels": kernel_state(),
        "hardware_overlay": os.environ.get("LUCKY_HARDWARE"),
        "model_overlay": os.environ.get("LUCKY_MODEL"),
    }


def _peak_rss_gb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is bytes on macOS and kilobytes on Linux.
    return usage / 1e9 if sys.platform == "darwin" else usage / 1e6


def _cuda_memory() -> dict[str, float | None]:
    try:
        import torch

        if torch.cuda.is_available():
            return {
                "cuda_allocated_gb": round(torch.cuda.memory_allocated() / 1e9, 2),
                "cuda_reserved_gb": round(torch.cuda.memory_reserved() / 1e9, 2),
                "peak_cuda_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            }
    except ImportError:
        pass
    return {"cuda_allocated_gb": None, "cuda_reserved_gb": None, "peak_cuda_gb": None}


def resource_snapshot() -> dict[str, Any]:
    """Current host and accelerator use, for attaching to a result record."""
    return {"peak_rss_gb": round(_peak_rss_gb(), 2), **_cuda_memory()}


_RESOURCE_KEYS = (
    "wall_seconds",
    "cpu_seconds",
    "cpu_fraction",
    "peak_rss_gb",
    "peak_cuda_gb",
    "cuda_allocated_gb",
    "cuda_reserved_gb",
    "seconds_per_item",
    "items_per_second",
    "finished_at",
)


def resources_from(record: dict[str, Any]) -> dict[str, Any]:
    """The cost fields from a ``measure`` record, for writing into a result."""
    return {key: record[key] for key in _RESOURCE_KEYS if key in record}


def _reset_cuda_peak() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


@contextmanager
def measure(name: str, run_id: str | None = None, **context: Any):
    """Time a block and record wall clock, CPU time and peak memory.

    CPU time alongside wall clock is what distinguishes a slow kernel from a
    stalled process: a GPU-bound step burns wall clock without CPU, while the
    reference-PyTorch fallback burns both.
    """
    _reset_cuda_peak()
    started = time.time()
    cpu_started = time.process_time()
    record: dict[str, Any] = {"name": name, **context}
    try:
        yield record
    finally:
        wall = time.time() - started
        cpu = time.process_time() - cpu_started
        record.update(
            {
                "wall_seconds": round(wall, 2),
                "cpu_seconds": round(cpu, 2),
                "cpu_fraction": round(cpu / wall, 3) if wall > 0 else None,
                "peak_rss_gb": round(_peak_rss_gb(), 2),
                **_cuda_memory(),
                "finished_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
            }
        )
        items = record.get("items")
        if items:
            record["seconds_per_item"] = round(wall / items, 4)
            record["items_per_second"] = round(items / wall, 3) if wall else None

        extras = []
        if items:
            extras.append(f"{record['seconds_per_item']:.3f}s/item")
        extras.append(f"rss {record['peak_rss_gb']} GB")
        if record.get("peak_cuda_gb") is not None:
            extras.append(
                f"cuda peak {record['peak_cuda_gb']} GB "
                f"(now {record['cuda_allocated_gb']} alloc / {record['cuda_reserved_gb']} reserved)"
            )
        log.info(
            "%s: %.1fs wall, %.1fs cpu (%.2f)%s",
            name,
            wall,
            cpu,
            record["cpu_fraction"] or 0.0,
            (", " + ", ".join(extras)) if extras else "",
        )
        flush_logs()
        if run_id:
            append_metric(run_id, record)


def append_metric(run_id: str, record: dict[str, Any]) -> None:
    """Append one timing record to the run's metrics log."""
    path = run_dir(run_id) / "metrics.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    import json

    with path.open("a") as handle:
        handle.write(json.dumps(record, default=str) + "\n")


def record_environment(run_id: str) -> dict[str, Any]:
    """Write the environment once per run, warning about a dirty tree."""
    log.info("recording environment for %s", run_id)
    flush_logs()
    payload = environment()
    log.info("environment recorded for %s", run_id)
    flush_logs()
    path = run_dir(run_id) / "environment.json"
    if path.exists():
        existing = read_json(path)
        if existing.get("git", {}).get("commit") != payload["git"]["commit"]:
            log.warning(
                "run '%s' was started at commit %s but is now at %s",
                run_id,
                str(existing.get("git", {}).get("commit"))[:8],
                str(payload["git"]["commit"])[:8],
            )
        return existing
    write_json(path, payload)

    gpu = payload["accelerator"]
    log_result(
        log,
        "environment",
        {
            "host": payload["host"],
            "platform": payload["platform"],
            "python": payload["python"],
            "accelerator": gpu.get("name", gpu["kind"]),
            "accelerator_kind": gpu.get("kind"),
            "memory_total_gb": gpu.get("memory_total_gb"),
            "cuda_version": gpu.get("cuda_version"),
            "torch": payload["packages"].get("torch"),
            "transformers": payload["packages"].get("transformers"),
            "peft": payload["packages"].get("peft"),
            "commit": (str(payload["git"]["commit"])[:12] if payload["git"]["commit"] else None),
            "branch": payload["git"].get("branch"),
            "dirty_files": payload["git"].get("dirty_files"),
            "hardware_overlay": payload.get("hardware_overlay"),
            "model_overlay": payload.get("model_overlay"),
            "kernels": payload.get("kernels"),
        },
    )
    if payload["git"]["dirty"]:
        log.warning(
            "working tree has %d uncommitted change(s); the recorded commit does "
            "not fully describe this run",
            payload["git"]["dirty_files"],
        )
    if gpu["kind"] == "cuda" and not payload["kernels"]["fla"]:
        log.warning(
            "flash-linear-attention is missing on a CUDA host; Qwen3.5 will take "
            "the reference path and this run will be far slower than it should be"
        )
    return payload


def summarise_run(run_id: str) -> dict[str, Any]:
    """Roll the metrics log up into per-step and total cost."""
    path = run_dir(run_id) / "metrics.jsonl"
    if not path.exists():
        return {}
    import json

    records = []
    for line in path.read_text().splitlines():
        line = line.strip().strip("\x00")
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            log.warning("skipping corrupt metrics line in %s: %r", path, line[:80])
    total_wall = sum(r.get("wall_seconds", 0) for r in records)
    total_cpu = sum(r.get("cpu_seconds", 0) for r in records)
    summary = {
        "run_id": run_id,
        "records": len(records),
        "total_wall_hours": round(total_wall / 3600, 3),
        "total_cpu_hours": round(total_cpu / 3600, 3),
        "peak_cuda_gb": max((r.get("peak_cuda_gb") or 0) for r in records) if records else 0,
        "by_step": {},
    }
    for record in records:
        key = record.get("step") or record.get("name")
        entry = summary["by_step"].setdefault(key, {"wall_seconds": 0.0, "items": 0})
        entry["wall_seconds"] = round(entry["wall_seconds"] + record.get("wall_seconds", 0), 2)
        entry["items"] += record.get("items") or 0
    write_json(run_dir(run_id) / "cost_summary.json", summary)
    log_result(log, f"cost summary for {run_id}", summary)
    return summary


def path_for(run_id: str, name: str) -> Path:
    return run_dir(run_id) / name
