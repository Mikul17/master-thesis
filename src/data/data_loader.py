from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig
from torch.utils.data import DataLoader

from src.data.cases import list_cases
from src.data.consts import Case, CaseSplit
from src.data.model.dataset import BratsDataset
from src.data.model.dataset_2d import BratsDataset2D
from src.data.model.dataset_3d import BratsDataset3D
from src.data.model.dataset_25d import BratsDataset25D
from src.data.monai_transforms import get_val_transforms
from src.data.split_manifest import load_or_create_split


def load_data_split(cfg: DictConfig) -> CaseSplit:
    cases = list_cases(cfg.data.root)
    seed = int(cfg.seed)
    val_frac = float(cfg.data.val_frac)
    test_frac = float(cfg.data.test_frac)
    split_name = f"brats_2023_gli_{seed}"

    if (val_frac, test_frac) != (0.15, 0.15):
        split_name += f"-val-{val_frac}-test-{test_frac}"

    if cfg.data.get("limit_cases"):
        limit = int(cfg.data.limit_cases)
        cases = cases[:limit]
        split_name += f"-limit-{limit}"

    return load_or_create_split(
        cases,
        Path("configs/splits") / f"{split_name}.json",
        val_frac=val_frac,
        test_frac=test_frac,
        seed=seed,
    )


def _build_loader(cfg: DictConfig, cases: list[Case], subset: str) -> DataLoader:
    cache_dir = Path(cfg.data.cache_dir) if cfg.data.get("cache_dir") else None
    is_train = subset == "train"
    augment = is_train and cfg.training.augment
    mode = cfg.data.get("mode", "2d")
    transforms_3d = get_val_transforms()

    dataset: BratsDataset
    if mode == "2d":
        dataset = BratsDataset2D(
            cases=cases,
            transforms_3d=transforms_3d,
            cache_dir=cache_dir,
            cache_key=subset,
            augment=augment,
            empty_frac=float(cfg.data.get("empty_frac", 0.0)),
            sampling_seed=int(cfg.seed),
        )
    elif mode == "2.5d":
        dataset = BratsDataset25D(
            cases=cases,
            transforms_3d=transforms_3d,
            cache_dir=cache_dir,
            cache_key=subset,
            augment=augment,
            context_slices=cfg.data.context_slices,
            empty_frac=float(cfg.data.empty_frac),
            sampling_seed=int(cfg.seed),
        )
    elif mode == "3d":
        dataset = BratsDataset3D(
            cases,
            transforms_3d=transforms_3d,
            cache_dir=cache_dir,
            cache_key=subset,
            augment=augment,
            patch_size=cfg.data.get("patch_size") if is_train else None,
            patch_stride=cfg.data.get("patch_stride") if is_train else None,
            empty_frac=float(cfg.data.get("empty_frac", 0.0)),
            sampling_seed=int(cfg.seed),
        )
    else:
        raise ValueError(f"mode must be '2d', '2.5d' or '3d', got {mode!r}")

    num_workers = int(cfg.training.num_workers)

    return DataLoader(
        dataset,
        batch_size=cfg.training.batch_size,
        shuffle=is_train,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=is_train and mode != "3d",
        persistent_workers=num_workers > 0,
    )


def build_loaders(cfg: DictConfig, splits: CaseSplit | None = None) -> tuple[DataLoader, DataLoader]:
    if splits is None:
        splits = load_data_split(cfg)

    return (
        _build_loader(cfg, splits.train, "train"),
        _build_loader(cfg, splits.val, "val"),
    )


def build_test_loader(cfg: DictConfig, splits: CaseSplit) -> DataLoader:
    return _build_loader(cfg, splits.test, "test")
