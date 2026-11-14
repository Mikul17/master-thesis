from __future__ import annotations

from pathlib import Path
from typing import ClassVar

import torch
from tqdm.auto import tqdm

from src.data.consts import DataMode
from src.data.model.dataset import BratsDataset


class BratsDataset3D(BratsDataset):
    """Cache one image and mask volume per case."""

    mode: ClassVar[DataMode] = "3d"

    def __len__(self) -> int:
        return len(self.cases)

    def _build_cache(self) -> None:
        vol_dir = self.cache_dir / "volumes"
        vol_dir.mkdir(parents=True, exist_ok=True)
        self.volume_paths: list[Path] = []
        missing: list[tuple[int, Path]] = []
        for i, case in enumerate(self.cases):
            p = vol_dir / f"{case['case_id']}.pt"
            self.volume_paths.append(p)
            if not p.exists():
                missing.append((i, p))

        for i, p in tqdm(missing, desc=f"caching volumes [{self.cache_key}]", unit="case"):
            image, label = self._load_case(self.cases[i])
            image = image.to(torch.float16).clone()
            label = label.to(torch.uint8).clone()
            tmp = p.with_suffix(p.suffix + ".tmp")
            torch.save({"image": image, "label": label}, tmp)
            tmp.replace(p)

    def _read_sample(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        try:
            d = torch.load(self.volume_paths[idx], weights_only=True, mmap=True)
        except (TypeError, RuntimeError):
            d = torch.load(self.volume_paths[idx], weights_only=True)
        return d["image"], d["label"]
