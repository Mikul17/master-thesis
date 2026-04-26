from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig
from torch.utils.data import DataLoader

from src.data.dataset import list_cases, split_cases
from src.data.monai_transforms import get_val_transforms
from src.data.slice_dataset import BratsDataset


def build_loaders(cfg: DictConfig) -> tuple[DataLoader, DataLoader]:
    cases = list_cases(cfg.data.root)
    if getattr(cfg.data, "limit_cases", None):
        cases = cases[: int(cfg.data.limit_cases)]

    splits = split_cases(
        cases,
        val_frac=cfg.data.val_frac,
        test_frac=cfg.data.test_frac,
        seed=cfg.seed,
    )

    transforms_3d = get_val_transforms()
    cache_dir = Path(cfg.data.cache_dir) if cfg.data.get("cache_dir") else None
    mode = str(cfg.data.get("mode", "2d"))

    train_ds = BratsDataset(
        splits.train,
        transforms_3d=transforms_3d,
        mode=mode,
        cache_dir=cache_dir,
        cache_key="train",
        augment=cfg.training.augment,
    )
    val_ds = BratsDataset(
        splits.val,
        transforms_3d=transforms_3d,
        mode=mode,
        cache_dir=cache_dir,
        cache_key="val",
        augment=False,
    )

    num_workers = int(cfg.training.num_workers)
    persistent = num_workers > 0

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        persistent_workers=persistent,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persistent,
    )
    return train_loader, val_loader
