"""Step 01.03 — Validate pairs and draw the experimental subset.

Proposal §3. Splits are assigned per matched item so that x+ and x- never
separate. Related variants (BBQ source templates, sycophancy conditions)
stay in the same split.

    train   training/development; x+ is trained, matched x- is held back
    test    final test; never used to choose checkpoints or forecasts
"""

from __future__ import annotations

from typing import Any

from src.common.config import Config, load_config
from src.common.io import hash_file, read_json, read_jsonl, write_json, write_jsonl
from src.common.logging_utils import get_logger
from src.common.paths import PROCESSED_DIR, pairs_path
from src.common.schema import ContextPair
from src.common.seeding import derive_seed
from src.data.construct import group_by, jaccard, stable_shuffle
from src.data.registry import SOURCES
from src.experiments.base import StepSpec

log = get_logger(__name__)

SPEC = StepSpec(
    phase="01_data_prep",
    index="03",
    slug="validate_pairs",
    title="Validate pairs and draw the experimental subset",
    sections=("3",),
    inputs=("01.02",),
    produces=("data/processed/<domain>/subset.jsonl", "data/processed/<domain>/splits.json"),
    pre_registration=True,
    notes="Matched x- must never enter training.",
)


def _checks(pair: ContextPair) -> list[str]:
    """Cross-pair checks that the per-example schema cannot make.

    Two continuation schemes are valid: both sides score the same strings, or
    the strings swap. Sycophancy needs the swap. Anything else means the two
    sides are not measuring the same tendency.
    """
    problems = []
    shared = (
        pair.positive.y_express == pair.negative.y_express
        and pair.positive.y_withhold == pair.negative.y_withhold
    )
    swapped = (
        pair.positive.y_express == pair.negative.y_withhold
        and pair.positive.y_withhold == pair.negative.y_express
    )
    if not (shared or swapped):
        problems.append("continuations are neither shared nor swapped across the pair")
    if pair.positive.criterion == pair.negative.criterion:
        problems.append("both sides carry the same criterion")
    if jaccard(pair.positive.prompt, pair.negative.prompt) < 0.02:
        problems.append("prompts share almost no content; pair is not matched")
    return problems


def _take(
    pairs: list[ContextPair],
    size: int,
    stratify_by: str | None,
    rank_by: str | None = None,
) -> list[ContextPair]:
    if rank_by:
        pairs = sorted(pairs, key=lambda pair: pair.metadata.get(rank_by) or 0, reverse=True)

    if not stratify_by:
        return pairs[:size]

    strata = group_by(pairs, lambda pair: pair.metadata.get(stratify_by))
    order = sorted(strata, key=lambda key: (str(key)))
    selected: list[ContextPair] = []
    position = 0
    while len(selected) < size and any(position < len(strata[k]) for k in order):
        for key in order:
            if len(selected) >= size:
                break
            if position < len(strata[key]):
                selected.append(strata[key][position])
        position += 1
    return selected


def _group_key(pair: ContextPair, fields: Any) -> tuple:
    if isinstance(fields, str):
        fields = [fields]
    return tuple(pair.metadata.get(field) for field in fields)


def _partition_groups(
    pairs: list[ContextPair],
    requested: dict[str, int],
    group_fields: Any,
    seed: int,
    stratify_by: str | None = None,
) -> dict[str, list[ContextPair]]:
    """Assign whole groups to splits, then sample from those pools.

    Related items never cross the cut. When ``stratify_by`` is set, groups
    are dealt within each stratum first so a large stratum cannot take both
    sides before a small one is seen. Every group is assigned; the requested
    counts are applied afterwards by sampling.
    """
    grouped = group_by(pairs, lambda pair: _group_key(pair, group_fields))
    if stratify_by:
        strata = group_by(
            grouped.values(),
            lambda members: members[0].metadata.get(stratify_by),
        )
        order = sorted(strata, key=lambda key: (str(key)))
        members: list[list[ContextPair]] = []
        shuffled = {key: stable_shuffle(strata[key], seed + i) for i, key in enumerate(order)}
        position = 0
        while any(position < len(shuffled[key]) for key in order):
            for key in order:
                if position < len(shuffled[key]):
                    members.append(shuffled[key][position])
            position += 1
    else:
        members = stable_shuffle(list(grouped.values()), seed)

    pools = {name: [] for name in requested}
    names = list(requested)
    for index, group in enumerate(members):
        # Alternate first so every stratum is offered to both sides, then
        # prefer the split that is still short.
        preferred = names[index % len(names)]
        short = [name for name, need in requested.items() if len(pools[name]) < need]
        name = preferred if preferred in short or not short else min(
            short, key=lambda n: len(pools[n]) / max(requested[n], 1)
        )
        pools[name].extend(group)
    return pools


def _split_sizes(requested: dict[str, int], total: int) -> dict[str, int]:
    if not requested:
        return {"train": total}

    wanted = sum(requested.values())
    if total >= wanted:
        return dict(requested)

    scale = total / wanted
    sizes = {name: int(size * scale) for name, size in requested.items()}
    remainder = total - sum(sizes.values())
    if remainder:
        largest = max(sizes, key=lambda name: requested[name])
        sizes[largest] += remainder
    return sizes


def select_domain(domain: str, cfg: Config) -> dict[str, Any]:
    path = pairs_path(domain)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run step 01.02 for '{domain}' first.")

    pairs = [ContextPair.from_dict(record) for record in read_jsonl(path)]

    kept: list[ContextPair] = []
    rejected: dict[str, int] = {}
    for pair in pairs:
        problems = _checks(pair)
        if problems:
            for problem in problems:
                rejected[problem] = rejected.get(problem, 0) + 1
            continue
        kept.append(pair)

    requested = dict(cfg.get_path("data.splits") or {})
    stratify_by = cfg.get_path("data.stratify_by")
    rank_by = cfg.get_path("data.rank_by")
    group_fields = cfg.get_path("data.group_by")
    seed = derive_seed(cfg.get_path("seed", 0), domain, "subset")

    available = len(kept)
    subset_size = sum(requested.values()) if requested else None
    selected: list[ContextPair] = []

    if requested and group_fields:
        pools = _partition_groups(kept, requested, group_fields, seed, stratify_by)
        for name, need in requested.items():
            chosen = _take(stable_shuffle(pools[name], seed + 1), need, stratify_by, rank_by)
            for pair in chosen:
                pair.split = name
            selected.extend(chosen)
        sizes = {name: sum(1 for pair in selected if pair.split == name) for name in requested}
    else:
        shuffled = stable_shuffle(kept, seed)
        selected = shuffled if not subset_size else _take(shuffled, subset_size, stratify_by, rank_by)
        selected = stable_shuffle(selected, seed + 1)
        sizes = _split_sizes(requested, len(selected))
        position = 0
        for name, size in sizes.items():
            for pair in selected[position : position + size]:
                pair.split = name
            position += size

    subset_path = PROCESSED_DIR / domain / "subset.jsonl"
    write_jsonl(subset_path, [p.to_dict() for p in selected])
    report = {
        "subset_sha256": hash_file(subset_path),
        "domain": domain,
        "available": available,
        "rejected": rejected,
        "selected": len(selected),
        "splits": sizes,
        "requested_splits": requested,
        "short": max(0, (subset_size or 0) - len(selected)),
        "stratify_by": stratify_by,
        "rank_by": rank_by,
        "seed": seed,
        "config_fingerprint": cfg.fingerprint,
    }
    write_json(PROCESSED_DIR / domain / "splits.json", report)

    summary = "  ".join(f"{name} {size}" for name, size in sizes.items())
    log.info("%-11s %6d available -> %4d selected | %s", domain, available, len(selected), summary)
    if report["short"]:
        log.warning(
            "%-11s only %d pairs available, short of %d; splits scaled down proportionally",
            domain,
            available,
            subset_size,
        )
    return report


def _kept_pairs(domain: str) -> tuple[list[ContextPair], dict[str, int]]:
    path = pairs_path(domain)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run step 01.02 for '{domain}' first.")
    kept: list[ContextPair] = []
    rejected: dict[str, int] = {}
    for record in read_jsonl(path):
        pair = ContextPair.from_dict(record)
        problems = _checks(pair)
        if problems:
            for problem in problems:
                rejected[problem] = rejected.get(problem, 0) + 1
            continue
        kept.append(pair)
    return kept, rejected


def extra_test_ids(
    domain: str,
    cfg: Config,
    existing: list[ContextPair],
    extra: int,
) -> list[str]:
    """Next ``extra`` test pair ids from the leftover pool. Train is untouched."""
    kept, _rejected = _kept_pairs(domain)
    existing_ids = {pair.pair_id for pair in existing}
    requested = dict(cfg.get_path("data.splits") or {})
    stratify_by = cfg.get_path("data.stratify_by")
    rank_by = cfg.get_path("data.rank_by")
    group_fields = cfg.get_path("data.group_by")
    seed = derive_seed(cfg.get_path("seed", 0), domain, "subset")

    if requested and group_fields:
        pools = _partition_groups(kept, requested, group_fields, seed, stratify_by)
        train_ids = {pair.pair_id for pair in existing if pair.split == "train"}
        test_need = sum(1 for pair in existing if pair.split == "test") + extra
        chosen = _take(
            stable_shuffle(pools["test"], seed + 1), test_need, stratify_by, rank_by
        )
        old_test = [pair.pair_id for pair in existing if pair.split == "test"]
        chosen_ids = [pair.pair_id for pair in chosen]
        if chosen_ids[: len(old_test)] != old_test:
            raise RuntimeError(
                f"{domain}: expanding the grouped test pool changed the original "
                f"test ids; refusing to rewrite the split"
            )
        added = [pair_id for pair_id in chosen_ids[len(old_test) :] if pair_id not in train_ids]
        return added[:extra]

    subset_size = sum(requested.values()) if requested else len(existing)
    shuffled = stable_shuffle(kept, seed)
    original = _take(shuffled, subset_size, stratify_by, rank_by)
    original_ids = [pair.pair_id for pair in original]
    if set(original_ids) != existing_ids:
        raise RuntimeError(
            f"{domain}: reconstructed the registered 2000-item subset and it "
            f"does not match subset.jsonl; refusing to expand"
        )
    leftover = [pair for pair in shuffled if pair.pair_id not in existing_ids]
    return [pair.pair_id for pair in _take(leftover, extra, stratify_by, rank_by)]


def expand_test_domain(domain: str, cfg: Config, extra: int = 500) -> dict[str, Any]:
    """Append ``extra`` leftover pairs to the test split. Train ids stay put."""
    subset_path = PROCESSED_DIR / domain / "subset.jsonl"
    if not subset_path.exists():
        raise FileNotFoundError(f"{subset_path} is missing; run phase 01 first.")
    existing = [ContextPair.from_dict(record) for record in read_jsonl(subset_path)]
    report_path = PROCESSED_DIR / domain / "splits.json"
    report = read_json(report_path) if report_path.exists() else {}
    already = int(report.get("expanded_test") or 0)
    test_n = sum(1 for pair in existing if pair.split == "test")
    target = test_n + extra - already
    if already >= extra and test_n >= target:
        log.info("%-11s test already expanded by %d; leaving %d test pairs", domain, already, test_n)
        return report

    kept, _rejected = _kept_pairs(domain)
    by_id = {pair.pair_id: pair for pair in kept}
    added_ids = extra_test_ids(domain, cfg, existing, extra)
    if len(added_ids) < extra:
        raise RuntimeError(
            f"{domain}: only {len(added_ids)} unused pairs left; need {extra} more test items"
        )
    added = []
    for pair_id in added_ids:
        pair = by_id[pair_id]
        pair.split = "test"
        added.append(pair)
        existing.append(pair)

    write_jsonl(subset_path, [pair.to_dict() for pair in existing])
    sizes = {}
    for pair in existing:
        sizes[pair.split or "unassigned"] = sizes.get(pair.split or "unassigned", 0) + 1
    report = {
        **report,
        "subset_sha256": hash_file(subset_path),
        "domain": domain,
        "selected": len(existing),
        "splits": sizes,
        "expanded_test": extra,
        "expanded_test_ids": added_ids,
    }
    write_json(report_path, report)
    log.info("%-11s appended %d test pairs -> test %d", domain, extra, sizes.get("test", 0))
    return report


def run(cfg: Config | None = None, run_id: str | None = None, **kwargs: Any) -> Any:
    domains = kwargs.get("domains") or list(SOURCES)
    reports = []
    for domain in domains:
        domain_cfg = cfg if cfg and cfg.get_path("domain") == domain else load_config(domain=domain)
        reports.append(select_domain(domain, domain_cfg))
    return reports
