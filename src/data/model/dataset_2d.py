from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from itertools import chain
from pathlib import Path
from typing import ClassVar

import numpy as np
import torch
from numpy.typing import NDArray
from tqdm.auto import tqdm

from src.data.consts import Case, DataMode
from src.data.model.dataset import BratsDataset


class BratsDataset2D(BratsDataset):
    """Cache axial slices containing tumor and a seeded sample of tumor-free slices."""

    mode: ClassVar[DataMode] = "2d"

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
        empty_frac: float = 0.0,
        sampling_seed: int = 42,
    ) -> None:
        if not 0 <= empty_frac < 1:
            raise ValueError("empty_frac must be at least 0 and less than 1")
        self.empty_frac = empty_frac
        self.sampling_seed = sampling_seed
        cache_variant = f"empty-{empty_frac}-seed-{sampling_seed}" if empty_frac else ""
        super().__init__(
            cases,
            transforms_3d,
            cache_dir=cache_dir,
            cache_key=cache_key,
            augment=augment,
            aug_flip_prob=aug_flip_prob,
            aug_intensity_prob=aug_intensity_prob,
            aug_intensity_scale=aug_intensity_scale,
            aug_intensity_shift=aug_intensity_shift,
            cache_variant=cache_variant,
        )

    def __len__(self) -> int:
        return self.n_slices

    def _read_sample(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        image = torch.from_numpy(np.array(self.images[idx]))
        label = torch.from_numpy(np.array(self.labels[idx]))
        return image, label

    def largest_tumor_index(self) -> int:
        if not len(self):
            raise ValueError("Cannot select a tumor preview from an empty dataset")
        largest_index, largest_area = 0, -1
        for start in range(0, len(self), 128):
            areas = np.count_nonzero(self.labels[start : start + 128, 0], axis=(1, 2))
            offset = int(areas.argmax())
            if areas[offset] > largest_area:
                largest_index = start + offset
                largest_area = int(areas[offset])
        return largest_index

    def _augment(self, image: torch.Tensor, label: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        image, label = super()._augment(image, label)
        if torch.rand(()) < 0.5:
            noise_std = torch.empty((), device=image.device).uniform_(0.01, 0.05)
            image = image + noise_std * torch.randn_like(image)
        return image, label

    def _slice_paths(self) -> tuple[Path, Path, Path]:
        base = self.cache_dir / f"slices_{self.cache_key}"
        return (
            base.with_suffix(".images.npy"),
            base.with_suffix(".labels.npy"),
            base.with_suffix(".meta.json"),
        )

    def _select_slices(self) -> list[list[int]]:
        selected: list[list[int]] = []
        empty_candidates: list[tuple[int, int]] = []

        for index, case in enumerate(tqdm(self.cases, desc=f"indexing slices [{self.cache_key}]", unit="case")):
            image, label = self._load_case(case)
            foreground = label.flatten(0, -2).any(dim=0).bool()
            selected.append(torch.where(foreground)[0].tolist())
            if self.empty_frac:
                image_support = image.flatten(0, -2).any(dim=0)
                empty_candidates.extend((index, z) for z in torch.where(image_support & ~foreground)[0].tolist())

        return self._sample_empty_slices(selected, empty_candidates)

    def _sample_empty_slices(self, selected: list[list[int]], empty_candidates: list[tuple[int, int]]) -> list[list[int]]:
        if empty_candidates:
            n_foreground = sum(map(len, selected))
            n_empty = len(empty_candidates)
            if n_foreground:
                target = round(n_foreground * self.empty_frac / (1 - self.empty_frac))
                n_empty = min(n_empty, max(1, target))
            rng = np.random.default_rng(self.sampling_seed)
            for candidate in rng.choice(len(empty_candidates), size=n_empty, replace=False):
                case_index, z = empty_candidates[candidate]
                selected[case_index].append(z)
            for indices in selected:
                indices.sort()
        return selected

    def _iter_slice_batches(self, selected: list[list[int]]) -> Iterator[tuple[NDArray[np.float16], NDArray[np.uint8]]]:
        pairs = zip(self.cases, selected, strict=True)
        for case, indices in tqdm(
            pairs,
            total=len(self.cases),
            desc=f"caching slices [{self.cache_key}]",
            unit="case",
        ):
            if not indices:
                continue
            image, label = self._load_case(case)
            yield (
                image.permute(3, 0, 1, 2)[indices].to(torch.float16).cpu().numpy(),
                label.permute(3, 0, 1, 2)[indices].to(torch.uint8).cpu().numpy(),
            )

    def _build_cache(self) -> None:
        img_path, lab_path, meta_path = self._slice_paths()

        if img_path.exists() and lab_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            self._open_slice_memmap(meta)
            return

        selected = self._select_slices()
        n_slices = sum(map(len, selected))
        if not n_slices:
            raise RuntimeError(f"no usable slices found in the {self.cache_key} subset")

        batches = self._iter_slice_batches(selected)
        first_images, first_labels = next(batches)
        meta = {
            "n": n_slices,
            "image_shape": list(first_images.shape[1:]),
            "label_shape": list(first_labels.shape[1:]),
            "image_dtype": "float16",
            "label_dtype": "uint8",
        }

        img_tmp = img_path.with_suffix(img_path.suffix + ".tmp")
        lab_tmp = lab_path.with_suffix(lab_path.suffix + ".tmp")
        meta_tmp = meta_path.with_suffix(meta_path.suffix + ".tmp")
        images = np.lib.format.open_memmap(
            img_tmp,
            mode="w+",
            dtype=first_images.dtype,
            shape=(n_slices, *first_images.shape[1:]),
        )
        labels = np.lib.format.open_memmap(
            lab_tmp,
            mode="w+",
            dtype=first_labels.dtype,
            shape=(n_slices, *first_labels.shape[1:]),
        )
        start = 0
        for batch_images, batch_labels in chain([(first_images, first_labels)], batches):
            if batch_images.shape[1:] != first_images.shape[1:] or batch_labels.shape[1:] != first_labels.shape[1:]:
                raise ValueError("BraTS cases have inconsistent slice shapes")
            end = start + len(batch_images)
            images[start:end] = batch_images
            labels[start:end] = batch_labels
            start = end
        images.flush()
        labels.flush()
        del images, labels
        meta_tmp.write_text(json.dumps(meta))
        img_tmp.replace(img_path)
        lab_tmp.replace(lab_path)
        meta_tmp.replace(meta_path)

        self._open_slice_memmap(meta)

    def _open_slice_memmap(self, meta: dict) -> None:
        img_path, lab_path, _ = self._slice_paths()
        self.images = np.load(img_path, mmap_mode="r")
        self.labels = np.load(lab_path, mmap_mode="r")
        self.n_slices = int(meta["n"])
