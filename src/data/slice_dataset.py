from __future__ import annotations

import hashlib
import pickle
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from src.data.dataset import Case

Mode = Literal["2d", "3d"]


class BratsDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(
        self,
        cases: list[Case],
        transforms_3d: Callable[[dict], dict],
        mode: Mode = "2d",
        cache_dir: Path | str | None = None,
        cache_key: str = "default",
        augment: bool = False,
        aug_flip_prob: float = 0.5,
        aug_intensity_prob: float = 0.5,
        aug_intensity_scale: float = 0.1,
        aug_intensity_shift: float = 0.1,
    ) -> None:
        if mode not in ("2d", "3d"):
            raise ValueError(f"mode must be '2d' or '3d', got {mode!r}")
        self.cases = cases
        self.transforms_3d = transforms_3d
        self.mode: Mode = mode
        self.augment = augment
        self.aug_flip_prob = aug_flip_prob
        self.aug_intensity_prob = aug_intensity_prob
        self.aug_intensity_scale = aug_intensity_scale
        self.aug_intensity_shift = aug_intensity_shift

        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.volume_paths: list[Path] | None = None
        if self.cache_dir is not None:
            self.volume_paths = self._prepare_volume_cache(cache_key)

        if self.mode == "2d":
            self.index: list[tuple[int, int]] = self._build_slice_index(cache_key)
        else:
            self.index = [(i, -1) for i in range(len(self.cases))]

    # ---------- caching ----------

    def _signature(self) -> str:
        ids = "|".join(c["case_id"] for c in self.cases)
        return hashlib.sha1(ids.encode()).hexdigest()[:16]

    def _prepare_volume_cache(self, cache_key: str) -> list[Path]:
        assert self.cache_dir is not None
        vol_dir = self.cache_dir / "volumes"
        vol_dir.mkdir(parents=True, exist_ok=True)

        paths: list[Path] = []
        missing: list[tuple[int, Path]] = []
        for i, case in enumerate(self.cases):
            p = vol_dir / f"{case['case_id']}.pt"
            paths.append(p)
            if not p.exists():
                missing.append((i, p))

        if missing:
            for i, p in tqdm(
                missing, desc=f"caching volumes [{cache_key}]", unit="case"
            ):
                case = self.cases[i]
                sample = self.transforms_3d(
                    {"image": case["image"], "label": case["label"]}
                )
                image = (
                    torch.as_tensor(sample["image"])
                    .as_subclass(torch.Tensor)
                    .to(torch.float16)
                    .contiguous()
                    .clone()
                )
                label = (
                    torch.as_tensor(sample["label"])
                    .as_subclass(torch.Tensor)
                    .to(torch.uint8)
                    .contiguous()
                    .clone()
                )
                tmp = p.with_suffix(p.suffix + ".tmp")
                torch.save({"image": image, "label": label}, tmp)
                tmp.replace(p)
        return paths

    def _build_slice_index(self, cache_key: str) -> list[tuple[int, int]]:
        cache_path: Path | None = None
        if self.cache_dir is not None:
            cache_path = (
                self.cache_dir / f"slice_index_{cache_key}_{self._signature()}.pkl"
            )
            if cache_path.exists():
                with cache_path.open("rb") as f:
                    return pickle.load(f)

        index: list[tuple[int, int]] = []
        for i in tqdm(
            range(len(self.cases)), desc=f"indexing slices [{cache_key}]", unit="case"
        ):
            _, label = self._load_volume(i)
            # label shape (C, H, W, D) — any foreground across channels
            any_fg = label.any(dim=0).view(-1, label.shape[-1]).any(dim=0)
            for z in torch.nonzero(any_fg, as_tuple=False).flatten().tolist():
                index.append((i, int(z)))

        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            with cache_path.open("wb") as f:
                pickle.dump(index, f)
        return index

    def _load_volume(self, case_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self.volume_paths is not None:
            try:
                d = torch.load(
                    self.volume_paths[case_idx], weights_only=True, mmap=True
                )
            except (TypeError, RuntimeError):
                d = torch.load(self.volume_paths[case_idx], weights_only=True)
            return d["image"], d["label"]

        case = self.cases[case_idx]
        sample = self.transforms_3d({"image": case["image"], "label": case["label"]})
        return torch.as_tensor(sample["image"]), torch.as_tensor(sample["label"])

    # ---------- augmentation ----------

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

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        case_idx, z = self.index[idx]
        image, label = self._load_volume(case_idx)

        if self.mode == "2d":
            image = image[..., z].float()
            label = label[..., z].float()
        else:
            image = image.float()
            label = label.float()

        if self.augment:
            image, label = self._augment(image, label)
        return {"image": image, "label": label}
