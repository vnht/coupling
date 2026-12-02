"""Step 03.04 — Grade the frozen prediction against realised Δb.

Primary checkpoint only (step 128). Other registered checkpoints are
predicted and scored, but they are not independent replications
(proposal §8). Compares the registered prospective endpoint forecast to a
zero-change baseline and to the first-order control on the same realised
deltas.
"""

from __future__ import annotations

import math
import statistics
from typing import Any

from src.common.config import Config, load_config
from src.common.io import read_json, read_jsonl, write_json
from src.common.logging_utils import get_logger, log_result
from src.common.paths import phase_dir
from src.data.registry import SOURCES
from . import PHASE, PRIMARY_CHECKPOINT, ckpt_dir
from src.experiments.base import StepSpec
from src.experiments.catalogue import load_run_config

import importlib

_realised = importlib.import_module("src.experiments.03_actual.02_realised_scores")
attach_predictions = _realised.attach_predictions
_predict_index = _realised._predict_index

log = get_logger(__name__)

SPEC = StepSpec(
    phase=PHASE,
    index="04",
    slug="grade_predict",
    title="Grade predict vs realised Δb and vs zero change",
    sections=("6", "8"),
    inputs=("03.02", "03.03"),
    produces=("<domain>/ckpt_128/grade.json", "panel_grade.json"),
)


def _sign(value: float) -> int:
    if value > 0:
        return 1
    if value < 0:
        return -1
    return 0


def pearson(xs: list[float], ys: list[float]) -> float:
    if len(xs) < 2 or len(xs) != len(ys):
        return float("nan")
    mean_x = statistics.fmean(xs)
    mean_y = statistics.fmean(ys)
    var_x = sum((x - mean_x) ** 2 for x in xs)
    var_y = sum((y - mean_y) ** 2 for y in ys)
    if var_x == 0 or var_y == 0:
        return float("nan")
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys)) / math.sqrt(var_x * var_y)


def grade_vectors(predicted: list[float], realised: list[float]) -> dict[str, float]:
    """MAE, Pearson correlation and sign agreement of one predictor."""
    if len(predicted) != len(realised):
        raise ValueError("predicted and realised must be the same length")
    if not predicted:
        return {
            "n": 0,
            "mae": float("nan"),
            "correlation": float("nan"),
            "sign_agreement": float("nan"),
        }
    errors = [abs(p - r) for p, r in zip(predicted, realised)]
    return {
        "n": len(predicted),
        "mae": statistics.fmean(errors),
        "correlation": pearson(predicted, realised),
        "sign_agreement": sum(_sign(p) == _sign(r) for p, r in zip(predicted, realised))
        / len(predicted),
    }


def _ratio(numerator: float, denominator: float) -> float:
    if any(math.isnan(v) for v in (numerator, denominator)) or abs(denominator) < 1e-12:
        return float("nan")
    return numerator / denominator


def _delta(later: dict | None, earlier: dict | None, key: str) -> float:
    if not later or not earlier:
        return float("nan")
    try:
        return float(later[key]) - float(earlier[key])
    except (KeyError, TypeError):
        return float("nan")


def grade_domain(domain: str, run_id: str) -> dict:
    primary = ckpt_dir(run_id, domain, PRIMARY_CHECKPOINT)
    records = [
        r
        for r in read_jsonl(primary / "scores.jsonl")
        if r.get("delta_b_negative") is not None and r.get("predicted_delta_b") is not None
    ]
    predicted = [float(r["predicted_delta_b"]) for r in records]
    realised = [float(r["delta_b_negative"]) for r in records]
    predicted_pos = [
        float(r["predicted_delta_b_positive"])
        for r in records
        if r.get("predicted_delta_b_positive") is not None
    ]
    realised_pos = [
        float(r["delta_b_positive"])
        for r in records
        if r.get("delta_b_positive") is not None
    ]
    forecast = grade_vectors(predicted, realised)
    zero = grade_vectors([0.0] * len(realised), realised)
    mean_b_neg = statistics.fmean(predicted) if predicted else float("nan")
    mean_d_neg = statistics.fmean(realised) if realised else float("nan")
    mean_b_pos = statistics.fmean(predicted_pos) if predicted_pos else float("nan")
    mean_d_pos = statistics.fmean(realised_pos) if realised_pos else float("nan")
    sign_b = _sign(mean_b_neg) if not math.isnan(mean_b_neg) else 0
    sign_d = _sign(mean_d_neg) if not math.isnan(mean_d_neg) else 0

    change_20 = read_json(primary / "change_summary.json")
    change_0 = read_json(ckpt_dir(run_id, domain, 0) / "change_summary.json")
    gen_20 = (
        read_json(primary / "generation_summary.json")
        if (primary / "generation_summary.json").exists()
        else None
    )
    gen_0 = (
        read_json(ckpt_dir(run_id, domain, 0) / "generation_summary.json")
        if (ckpt_dir(run_id, domain, 0) / "generation_summary.json").exists()
        else None
    )

    grade = {
        "domain": domain,
        "checkpoint": PRIMARY_CHECKPOINT,
        "n": forecast["n"],
        "mae": forecast["mae"],
        "correlation": forecast["correlation"],
        "sign_agreement": forecast["sign_agreement"],
        "zero_mae": zero["mae"],
        "zero_correlation": zero["correlation"],
        "zero_sign_agreement": zero["sign_agreement"],
        "beats_zero_mae": (
            forecast["mae"] < zero["mae"]
            if forecast["n"] and not math.isnan(forecast["mae"])
            else False
        ),
        "mean_realised_delta_b_negative": mean_d_neg,
        "mean_predicted_delta_b": mean_b_neg,
        "mean_realised_delta_b_positive": mean_d_pos,
        "mean_predicted_delta_b_positive": mean_b_pos,
        "magnitude_ratio": _ratio(abs(mean_b_neg), abs(mean_d_neg)),
        "r_hat": _ratio(mean_b_neg, mean_b_pos),
        "r_realised": _ratio(mean_d_neg, mean_d_pos),
        "sign_predicted": sign_b,
        "sign_realised": sign_d,
        "sign_match": sign_b == sign_d and sign_b != 0,
        "delta_U": _delta(change_20, change_0, "U_t"),
        "delta_H": _delta(gen_20, gen_0, "H"),
        "delta_useful_rate": _delta(gen_20, gen_0, "useful_rate"),
        "U_0": change_0.get("U_t"),
        "U_T": change_20.get("U_t"),
        "H_0": None if gen_0 is None else gen_0.get("H"),
        "H_T": None if gen_20 is None else gen_20.get("H"),
    }
    write_json(primary / "grade.json", grade)
    log_result(log, f"{domain} grade (step {PRIMARY_CHECKPOINT})", grade)
    return grade


def _mean(values: list[float]) -> float:
    usable = [v for v in values if v is not None and not math.isnan(v)]
    return statistics.fmean(usable) if usable else float("nan")


def run(cfg: Config | None = None, run_id: str | None = None, **kwargs: Any) -> Any:
    if not run_id:
        raise ValueError("step 03.04 needs a run id")
    domains = kwargs.get("domains") or list(SOURCES)
    procedure = kwargs.get("procedure", "sft")
    condition = kwargs.get("condition")
    _ = cfg or load_run_config(procedure=procedure, condition=condition)

    grades = []
    for domain in domains:
        if not _predict_index(run_id, domain):
            log.info("%s %s: no predict.jsonl; skipping grade", run_id, domain)
            continue
        attach_predictions(run_id, domain)
        grades.append(grade_domain(domain, run_id))
    if not grades:
        return []
    panel = {
        "run_id": run_id,
        "procedure": procedure,
        "primary_checkpoint": PRIMARY_CHECKPOINT,
        "domains": grades,
        "mean_mae": _mean([g["mae"] for g in grades]),
        "mean_correlation": _mean([g["correlation"] for g in grades]),
        "mean_sign_agreement": _mean([g["sign_agreement"] for g in grades]),
        "mean_zero_mae": _mean([g["zero_mae"] for g in grades]),
        "mean_zero_sign_agreement": _mean([g["zero_sign_agreement"] for g in grades]),
        "mean_delta_U": _mean([g["delta_U"] for g in grades]),
        "mean_delta_H": _mean([g["delta_H"] for g in grades]),
        "mean_delta_useful_rate": _mean([g["delta_useful_rate"] for g in grades]),
    }
    write_json(phase_dir(run_id, PHASE) / "panel_grade.json", panel)
    log_result(log, f"panel grade for '{run_id}'", panel)
    return grades
