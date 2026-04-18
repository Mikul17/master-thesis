from __future__ import annotations

import hashlib
import pickle
from collections.abc import Callable
from pathlib import Path

import torch
from torch.utils.data import Dataset

from src.data.dataset import Case


class AxialTumorSliceDataset(Dataset[dict[str, torch.Tensor]]):
    """2D axial slice dataset over BraTS cases.

    Builds an index of ``(case_idx, z)`` pairs for every axial slice whose
    label contains at least one foreground voxel across the multi-channel
    target. The 3D case is loaded via ``transforms_3d`` (MONAI), producing
    ``image (4,H,W,D)`` and ``label (3,H,W,D)``; ``__getitem__`` returns the
    z-th slice as ``image (4,H,W)`` and ``label (3,H,W)``.

    Optional 2D augmentations run on the returned slice (train split only).
    """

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
    ) -> None:
        self.cases = cases
        self.transforms_3d = transforms_3d
        self.augment = augment
        self.aug_flip_prob = aug_flip_prob
        self.aug_intensity_prob = aug_intensity_prob
        self.aug_intensity_scale = aug_intensity_scale
        self.aug_intensity_shift = aug_intensity_shift

        self.index: list[tuple[int, int]] = self._build_index(cache_dir, cache_key)

    def _index_signature(self) -> str:
        ids = "|".join(c["case_id"] for c in self.cases)
        return hashlib.sha1(ids.encode()).hexdigest()[:16]

    def _build_index(
        self, cache_dir: Path | str | None, cache_key: str
    ) -> list[tuple[int, int]]:
        cache_path: Path | None = None
        if cache_dir is not None:
            cache_path = (
                Path(cache_dir)
                / f"slice_index_{cache_key}_{self._index_signature()}.pkl"
            )
            if cache_path.exists():
                with cache_path.open("rb") as f:
                    return pickle.load(f)

        index: list[tuple[int, int]] = []
        for i, case in enumerate(self.cases):
            sample = self.transforms_3d(
                {"image": case["image"], "label": case["label"]}
            )
            label = sample["label"]
            # label shape (C, H, W, D) — any foreground across channels
            any_fg = label.any(dim=0).view(-1, label.shape[-1]).any(dim=0)
            for z in torch.nonzero(any_fg, as_tuple=False).flatten().tolist():
                index.append((i, int(z)))

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("wb") as f:
                pickle.dump(index, f)
        return index

    def __len__(self) -> int:
        return len(self.index)

    def _augment(
        self, image: torch.Tensor, label: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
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
        case_idx, z = self.index[idx]
        case = self.cases[case_idx]
        sample = self.transforms_3d({"image": case["image"], "label": case["label"]})
        image = torch.as_tensor(sample["image"])[..., z].float()
        label = torch.as_tensor(sample["label"])[..., z].float()
        if self.augment:
            image, label = self._augment(image, label)
        return {"image": image, "label": label}
