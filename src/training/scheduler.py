from __future__ import annotations

import torch
from omegaconf import DictConfig


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: DictConfig
) -> torch.optim.lr_scheduler.LRScheduler | None:
    name = cfg.get("name", "cosine").lower()
    if name in {"none", "off"}:
        return None
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=int(cfg.t_max),
            eta_min=float(cfg.get("eta_min", 0.0)),
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer,
            step_size=int(cfg.step_size),
            gamma=float(cfg.get("gamma", 0.1)),
        )
    raise ValueError(f"Unknown scheduler: {name}")
