from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Literal

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from src.data.dataset import Case

Mode = Literal["2d", "3d"]


class BratsDataset(Dataset[dict[str, torch.Tensor]]):
    """Unified BraTS dataset for 2D-slice and 3D-volume training.

    2D mode: builds two flat memmaps per split (images float16, labels uint8)
    containing only foreground slices, so __getitem__ is a near-zero-cost
    indexed read into a memmap — no per-item file open or pickle parsing.

    3D mode: caches each case as a per-case .pt file (mmapped on read).
    """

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
        if cache_dir is None:
            raise ValueError("cache_dir is required")
        self.cases = cases
        self.transforms_3d = transforms_3d
        self.mode: Mode = mode
        self.cache_key = cache_key
        self.augment = augment
        self.aug_flip_prob = aug_flip_prob
        self.aug_intensity_prob = aug_intensity_prob
        self.aug_intensity_scale = aug_intensity_scale
        self.aug_intensity_shift = aug_intensity_shift
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        if self.mode == "2d":
            self._build_slice_memmap()
        else:
            self._build_volume_cache()

    # ---------- 2D: flat memmap of foreground slices ----------

    def _slice_paths(self) -> tuple[Path, Path, Path]:
        base = self.cache_dir / f"slices_{self.cache_key}"
        return (
            base.with_suffix(".images.npy"),
            base.with_suffix(".labels.npy"),
            base.with_suffix(".meta.json"),
        )

    def _build_slice_memmap(self) -> None:
        img_path, lab_path, meta_path = self._slice_paths()

        if img_path.exists() and lab_path.exists() and meta_path.exists():
            meta = json.loads(meta_path.read_text())
            self._open_slice_memmap(meta)
            return

        # First pass: run transforms on every case, collect foreground slices,
        # write directly into growing files via concatenation in temp lists.
        all_images: list[np.ndarray] = []
        all_labels: list[np.ndarray] = []
        for case in tqdm(
            self.cases, desc=f"caching slices [{self.cache_key}]", unit="case"
        ):
            sample = self.transforms_3d(
                {"image": case["image"], "label": case["label"]}
            )
            image = (
                torch.as_tensor(sample["image"]).as_subclass(torch.Tensor).contiguous()
            )
            label = (
                torch.as_tensor(sample["label"]).as_subclass(torch.Tensor).contiguous()
            )
            # shapes: image (C_in, H, W, D), label (C_out, H, W, D)
            any_fg = label.any(dim=0).view(-1, label.shape[-1]).any(dim=0)
            fg_z = torch.nonzero(any_fg, as_tuple=False).flatten().tolist()
            if not fg_z:
                continue
            # Move D to front, slice, cast
            img_slices = image.permute(3, 0, 1, 2)[fg_z].to(torch.float16).cpu().numpy()
            lab_slices = label.permute(3, 0, 1, 2)[fg_z].to(torch.uint8).cpu().numpy()
            all_images.append(img_slices)
            all_labels.append(lab_slices)

        if not all_images:
            raise RuntimeError("no foreground slices found in any case")

        images = np.concatenate(all_images, axis=0)
        labels = np.concatenate(all_labels, axis=0)
        meta = {
            "n": int(images.shape[0]),
            "image_shape": list(images.shape[1:]),  # (C, H, W)
            "label_shape": list(labels.shape[1:]),
            "image_dtype": "float16",
            "label_dtype": "uint8",
        }

        img_tmp = img_path.with_suffix(img_path.suffix + ".tmp")
        lab_tmp = lab_path.with_suffix(lab_path.suffix + ".tmp")
        with open(img_tmp, "wb") as f:
            np.save(f, images)
        with open(lab_tmp, "wb") as f:
            np.save(f, labels)
        img_tmp.replace(img_path)
        lab_tmp.replace(lab_path)
        meta_path.write_text(json.dumps(meta))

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

        for i, p in tqdm(
            missing, desc=f"caching volumes [{self.cache_key}]", unit="case"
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

    def _load_volume(self, case_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        try:
            d = torch.load(self.volume_paths[case_idx], weights_only=True, mmap=True)
        except (TypeError, RuntimeError):
            d = torch.load(self.volume_paths[case_idx], weights_only=True)
        return d["image"], d["label"]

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
