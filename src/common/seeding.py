"""Randomness protocol. Every stochastic choice routes through here."""

from __future__ import annotations

import hashlib
import os
import random


def derive_seed(base_seed: int, *tags: str) -> int:
    """Independent sub-seed from a base seed and string tags."""
    payload = "|".join([str(base_seed), *tags]).encode()
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:4], "big")


def seed_everything(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        if deterministic:
            os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
            torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
