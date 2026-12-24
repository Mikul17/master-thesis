from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, ClassVar

import torch
from tqdm.auto import tqdm

from src.data.consts import Case, DataMode
from src.data.model.dataset_2d import BratsDataset2D
from src.data.volume_cache import ensure_volume, read_volume


class BratsDataset25D(BratsDataset2D):
    """Stack adjacent axial slices from one scan and segment the target slice."""

    mode: ClassVar[DataMode] = "2.5d"

    def __init__(
        self,
        cases: list[Case],
        transforms_3d: Callable[[dict[str, Any]], dict[str, Any]],
        cache_dir: Path | None,
        cache_key: str,
        augment: bool,
        *,
        context_slices: int,
        empty_frac: float,
        sampling_seed: int,
    ) -> None:
        if not isinstance(context_slices, int) or context_slices < 1:
            raise ValueError("context_slices must be a positive integer")
        self.context_slices = context_slices
        super().__init__(cases, transforms_3d, cache_dir, cache_key, augment, empty_frac=empty_frac, sampling_seed=sampling_seed)

    def _build_cache(self) -> None:
        # Slice-major storage makes a window a contiguous read. Its size does
        # not depend on the number of neighbours chosen for this experiment.
        self.paths = []
        areas = []
        selected = []
        empty_candidates: list[tuple[int, int]] = []
        for i, case in enumerate(tqdm(self.cases, desc=f"indexing axial volumes [{self.cache_key}]")):
            path = ensure_volume(self.cache_root, case, self.transforms_3d)
            self.paths.append(path)
            volume = read_volume(path)
            area = volume["wt_area"]
            areas.append(area.tolist())
            selected.append(torch.where(area > 0)[0].tolist())
            if self.empty_frac:
                empty_candidates.extend((i, z) for z in torch.where(volume["support"] & (area == 0))[0].tolist())
        centers = self._sample_empty_slices(selected, empty_candidates)
        self.indices = [(i, z) for i, slices in enumerate(centers) for z in slices]
        self.n_slices = len(self.indices)
        if not self.indices:
            raise ValueError(f"No usable axial slices in {self.cache_key}")
        sizes = (areas[i][z] for i, z in self.indices)
        self.largest_index = max(enumerate(sizes), key=lambda item: item[1])[0]

    def largest_tumor_index(self) -> int:
        return self.largest_index

    def _read_sample(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        i, z = self.indices[idx]
        volume = read_volume(self.paths[i])
        # The target is at index K//2, including for even K. Replicate edge slices.
        indices = torch.arange(self.context_slices) + z - self.context_slices // 2
        indices.clamp_(0, volume["image"].shape[0] - 1)
        return volume["image"][indices].flatten(0, 1), volume["label"][z]
