from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from hashlib import sha256
from itertools import chain
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock
from numpy.typing import NDArray
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from src.data.consts import Case, DataMode
from src.data.labels import LABEL_SCHEMA


class BratsDataset(Dataset[dict[str, torch.Tensor]]):
    """Unified BraTS dataset for 2D-slice and 3D-volume training.

    2D mode: builds two flat memmaps per split (images float16, labels uint8)
    containing foreground slices and a seeded sample of tumor-free slices.

    3D mode: caches each case as a per-case .pt file (mmapped on read).
    """

    def __init__(
        self,
        cases: list[Case],
        transforms_3d: Callable[[dict], dict],
        mode: DataMode = "2d",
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
        if mode not in ("2d", "3d"):
            raise ValueError(f"mode must be '2d' or '3d', got {mode!r}")
        if cache_dir is None:
            raise ValueError("cache_dir is required")
        if not 0 <= empty_frac < 1:
            raise ValueError("empty_frac must be at least 0 and less than 1")
        self.cases = cases
        self.transforms_3d = transforms_3d
        self.mode: DataMode = mode
        self.cache_key = cache_key
        self.augment = augment
        self.aug_flip_prob = aug_flip_prob
        self.aug_intensity_prob = aug_intensity_prob
        self.aug_intensity_scale = aug_intensity_scale
        self.aug_intensity_shift = aug_intensity_shift
        self.empty_frac = empty_frac if mode == "2d" else 0.0
        self.sampling_seed = sampling_seed
        sources = [
            [
                case["case_id"],
                *(str(path.absolute()) for path in case["image"]),
                str(case["label"].absolute()),
            ]
            for case in cases
        ]
        case_digest = sha256(json.dumps(sources).encode("utf-8")).hexdigest()
        self.cache_dir = Path(cache_dir) / LABEL_SCHEMA / case_digest
        if self.empty_frac:
            self.cache_dir /= f"empty-{self.empty_frac}-seed-{self.sampling_seed}"
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        with FileLock(self.cache_dir / ".lock"):
            if self.mode == "2d":
                self._build_slice_memmap()
            else:
                self._build_volume_cache()

    def _load_case(self, case: Case) -> tuple[torch.Tensor, torch.Tensor]:
        sample = self.transforms_3d({"image": case["image"], "label": case["label"]})
        image = torch.as_tensor(sample["image"]).as_subclass(torch.Tensor).contiguous()
        label = torch.as_tensor(sample["label"]).as_subclass(torch.Tensor).contiguous()
        return image, label

    # ---------- 2D: flat memmaps of selected slices ----------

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

    def _build_slice_memmap(self) -> None:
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
        # np.load with mmap_mode='r' returns a memmapped ndarray.
        self.images = np.load(img_path, mmap_mode="r")
        self.labels = np.load(lab_path, mmap_mode="r")
        self.n_slices = int(meta["n"])

    # ---------- 3D: per-case .pt files ----------

    def _build_volume_cache(self) -> None:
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

    def _load_volume(self, case_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        try:
            d = torch.load(self.volume_paths[case_idx], weights_only=True, mmap=True)
        except (TypeError, RuntimeError):
            d = torch.load(self.volume_paths[case_idx], weights_only=True)
        return d["image"], d["label"]

    # ---------- augmentation ----------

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
        if self.mode == "2d" and torch.rand(()) < 0.5:
            noise_std = torch.empty((), device=image.device).uniform_(0.01, 0.05)
            image = image + noise_std * torch.randn_like(image)
        return image, label

    # ---------- Dataset interface ----------

    def __len__(self) -> int:
        return self.n_slices if self.mode == "2d" else len(self.cases)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        if self.mode == "2d":
            image = torch.from_numpy(np.array(self.images[idx])).float()
            label = torch.from_numpy(np.array(self.labels[idx])).float()
        else:
            img_t, lab_t = self._load_volume(idx)
            image = img_t.float()
            label = lab_t.float()

        if self.augment:
            image, label = self._augment(image, label)
        return {"image": image, "label": label}
