from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from hashlib import sha256
from pathlib import Path
from typing import ClassVar

import torch
from filelock import FileLock
from torch.utils.data import Dataset

from src.data.consts import Case, DataMode
from src.data.labels import LABEL_SCHEMA


class BratsDataset(Dataset[dict[str, torch.Tensor]], ABC):
    """Share BraTS preprocessing, cache setup, and training augmentation."""

    mode: ClassVar[DataMode]

    def __init__(
        self,
        cases: list[Case],
        transforms_3d: Callable[[dict], dict],
        cache_dir: Path | str | None = None,
        cache_key: str = "default",
        augment: bool = False,
        aug_flip_prob: float = 0.5,
        aug_intensity_prob: float = 0.5,
        aug_intensity_scale: float = 0.1,
        aug_intensity_shift: float = 0.1,
        *,
        cache_variant: str = "",
    ) -> None:
        if cache_dir is None:
            raise ValueError("cache_dir is required")
        self.cases = cases
        self.transforms_3d = transforms_3d
        self.cache_key = cache_key
        self.augment = augment
        self.aug_flip_prob = aug_flip_prob
        self.aug_intensity_prob = aug_intensity_prob
        self.aug_intensity_scale = aug_intensity_scale
        self.aug_intensity_shift = aug_intensity_shift
        sources = [
            [
                case["case_id"],
                *(str(path.absolute()) for path in case["image"]),
                str(case["label"].absolute()),
            ]
            for case in cases
        ]
        case_digest = sha256(json.dumps(sources).encode("utf-8")).hexdigest()
        self.cache_dir = Path(cache_dir) / LABEL_SCHEMA / case_digest / cache_variant
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        with FileLock(self.cache_dir / ".lock"):
            self._build_cache()

    @abstractmethod
    def _build_cache(self) -> None:
        """Prepare the cache for the dataset's sample format."""

    @abstractmethod
    def _read_sample(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Read an image and label from the cache."""

    @abstractmethod
    def __len__(self) -> int:
        """Return the number of available samples."""

    def _load_case(self, case: Case) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.transforms_3d({"image": case["image"], "label": case["label"]})
        image = torch.as_tensor(sample["image"]).as_subclass(torch.Tensor).contiguous()
        label = torch.as_tensor(sample["label"]).as_subclass(torch.Tensor).contiguous()
        return image, label

    def _augment(self, image: torch.Tensor, label: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if torch.rand(()) < self.aug_flip_prob:
            image = torch.flip(image, dims=[-1])
            label = torch.flip(label, dims=[-1])
        if torch.rand(()) < self.aug_flip_prob:
            image = torch.flip(image, dims=[-2])
            label = torch.flip(label, dims=[-2])
        if torch.rand(()) < self.aug_intensity_prob:
            scale = 1.0 + (torch.rand(()) * 2 - 1) * self.aug_intensity_scale
            image = image * scale
        if torch.rand(()) < self.aug_intensity_prob:
            shift = (torch.rand(()) * 2 - 1) * self.aug_intensity_shift
            image = image + shift
        return image, label

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        image, label = self._read_sample(idx)
        image, label = image.float(), label.float()
        if self.augment:
            image, label = self._augment(image, label)
        return {"image": image, "label": label, "index": torch.tensor(idx, dtype=torch.int64)}
