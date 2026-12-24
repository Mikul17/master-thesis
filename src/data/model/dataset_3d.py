from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from hashlib import sha256
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import torch
from torch.nn import functional as F
from tqdm.auto import tqdm

from src.data.consts import Case, DataMode
from src.data.model.dataset import BratsDataset
from src.data.patch_sampling import (
    PATCH_SAMPLING_VERSION,
    PatchCandidate,
    ensure_patch_index,
    patch_grid_settings,
    patch_region,
)
from src.data.volume_cache import ensure_volume, read_volume

log = logging.getLogger(__name__)


class BratsDataset3D(BratsDataset):
    """Use a seeded tumour/empty patch grid for training and whole scans for evaluation."""

    mode: ClassVar[DataMode] = "3d"

    def __init__(
        self,
        cases: list[Case],
        transforms_3d: Callable[[dict[str, Any]], dict[str, Any]],
        cache_dir: Path | str | None = None,
        cache_key: str = "default",
        augment: bool = False,
        aug_flip_prob: float = 0.5,
        aug_intensity_prob: float = 0.5,
        aug_intensity_scale: float = 0.1,
        aug_intensity_shift: float = 0.1,
        *,
        patch_size: Sequence[int] | None = None,
        patch_stride: Sequence[int] | None = None,
        empty_frac: float = 0.3,
        sampling_seed: int = 42,
        cache_variant: str = "",
    ) -> None:
        self.patch_size, self.patch_stride = patch_grid_settings(patch_size, patch_stride) if patch_size is not None else (None, None)
        if not 0 <= empty_frac < 1:
            raise ValueError("empty_frac must be at least 0 and less than 1")
        self.empty_frac = empty_frac
        self.sampling_seed = sampling_seed
        self.patches: list[tuple[int, PatchCandidate]] = []
        self.patch_sampling: dict[str, Any] = {}
        super().__init__(
            cases,
            transforms_3d,
            cache_dir,
            cache_key,
            augment,
            aug_flip_prob,
            aug_intensity_prob,
            aug_intensity_scale,
            aug_intensity_shift,
            cache_variant=cache_variant,
        )

    def __len__(self) -> int:
        return len(self.patches) if self.patch_size is not None else len(self.cases)

    def _build_cache(self) -> None:
        self.volume_paths = [
            ensure_volume(self.cache_root, case, self.transforms_3d)
            for case in tqdm(self.cases, desc=f"indexing volumes [{self.cache_key}]", unit="case")
        ]
        if self.patch_size is not None:
            self._select_patches()

    def _select_patches(self) -> None:
        assert self.patch_size is not None and self.patch_stride is not None
        foreground: list[tuple[int, PatchCandidate]] = []
        empty: list[tuple[int, PatchCandidate]] = []
        for i, path in enumerate(tqdm(self.volume_paths, desc=f"indexing training patches [{self.cache_key}]", unit="case")):
            for candidate in ensure_patch_index(path, self.patch_size, self.patch_stride):
                (foreground if candidate.wt_voxels else empty).append((i, candidate))
        if not foreground:
            raise ValueError(f"No tumour-containing 3D training patches in {self.cache_key}")

        # Same policy as 2D/2.5D: keep all positive candidates, then select
        # enough supported tumour-free candidates (without replacement).
        target = max(1, round(len(foreground) * self.empty_frac / (1 - self.empty_frac))) if self.empty_frac else 0
        n_empty = min(target, len(empty))
        rng = np.random.default_rng(self.sampling_seed)
        sampled = [empty[i] for i in rng.choice(len(empty), size=n_empty, replace=False)]
        self.patches = sorted([*foreground, *sampled], key=lambda item: (item[0], item[1].start))
        actual = n_empty / len(self.patches)
        self.patch_sampling = {
            "version": PATCH_SAMPLING_VERSION,
            "patch_size": list(self.patch_size),
            "patch_stride": list(self.patch_stride),
            "empty_frac": self.empty_frac,
            "sampling_seed": self.sampling_seed,
            "foreground_count": len(foreground),
            "empty_count": n_empty,
            "empty_candidates": len(empty),
            "actual_empty_frac": actual,
            "index_digest": sha256(json.dumps([(i, c.start, c.wt_voxels) for i, c in self.patches]).encode()).hexdigest(),
        }
        log.info(
            "3D training patches: %d total, %d foreground, %d empty (%.2f%%, target %.2f%%), %d empty candidates",
            len(self.patches),
            len(foreground),
            n_empty,
            actual * 100,
            self.empty_frac * 100,
            len(empty),
        )
        if n_empty < target:
            log.warning("Not enough supported empty 3D patches to reach the requested fraction: %d/%d", n_empty, target)

    def largest_tumor_index(self) -> int:
        if self.patch_size is not None:
            return max(range(len(self)), key=lambda index: self.patches[index][1].wt_voxels)
        return max(range(len(self)), key=lambda index: int(read_volume(self.volume_paths[index])["wt_area"].sum()))

    def _read_sample(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        case_idx = self.patches[idx][0] if self.patch_size is not None else idx
        d = read_volume(self.volume_paths[case_idx])
        image, label = d["image"].movedim(0, -1), d["label"].movedim(0, -1)
        if self.patch_size is not None:
            region = patch_region(self.patches[idx][1].start, self.patch_size)
            image, label = image[region], label[region]
            padding = [n for size, width in zip(reversed(image.shape[1:]), reversed(self.patch_size), strict=True) for n in (0, width - size)]
            if any(padding):
                image, label = F.pad(image, padding), F.pad(label, padding)
        return image, label
