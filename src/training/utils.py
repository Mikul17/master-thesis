from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device(preferred: str = "auto") -> torch.device:
    if preferred == "cpu":
        return torch.device("cpu")
    if preferred == "cuda" or (preferred == "auto" and torch.cuda.is_available()):
        return torch.device("cuda")
    return torch.device("cpu")


def resolve_run_dir(run_name: str) -> Path:
    """Output dir under Hydra's runtime cwd (or cwd if Hydra not active)."""
    from hydra.core.hydra_config import HydraConfig

    try:
        base = Path(HydraConfig.get().runtime.output_dir)
    except Exception:
        base = Path.cwd() / "outputs" / run_name
    base.mkdir(parents=True, exist_ok=True)
    return base


class RunningMean:
    def __init__(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += float(value) * n
        self.count += n

    @property
    def value(self) -> float:
        return self.sum / self.count if self.count else 0.0

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0
