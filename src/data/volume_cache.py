"""One deterministic, axial-major volume per scan, shared by 2.5D and 3D."""

from __future__ import annotations

import json
import multiprocessing
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import torch
from filelock import FileLock
from tqdm.auto import tqdm

from src.data.consts import Case
from src.data.labels import LABEL_SCHEMA

# Bump this when deterministic preprocessing or the on-disk layout changes.
CACHE_VERSION = "shared-axial-v1"


def volume_cache_path(cache_root: Path, case: Case) -> Path:
    sources = []
    for path in [*case["image"], case["label"]]:
        try:
            stat = path.stat()
            signature = (stat.st_size, stat.st_mtime_ns)
        except FileNotFoundError:
            # Also permits synthetic cases with custom transforms in tests.
            signature = None
        sources.append((str(path.resolve()), signature))
    digest = sha256(json.dumps([case["case_id"], sources]).encode()).hexdigest()
    return cache_root / LABEL_SCHEMA / CACHE_VERSION / f"{digest}.pt"


def load_normalized_case(case: Case, transforms: Callable[[dict], dict]) -> tuple[torch.Tensor, torch.Tensor]:
    sample = transforms({"image": case["image"], "label": case["label"]})
    image = torch.as_tensor(sample["image"]).as_subclass(torch.Tensor).contiguous()
    label = torch.as_tensor(sample["label"]).as_subclass(torch.Tensor).contiguous()
    return image, label


def ensure_volume(cache_root: Path, case: Case, transforms: Callable[[dict], dict]) -> Path:
    path = volume_cache_path(cache_root, case)
    if path.is_file():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    # The per-case lock, not the split/seed lock, prevents duplicate writes.
    # A killed job leaves only a temporary file; the next writer replaces it.
    with FileLock(str(path) + ".lock"):
        if not path.is_file():
            image, label = load_normalized_case(case, transforms)
            record = {
                "image": image.movedim(-1, 0).half().contiguous(),
                "label": label.movedim(-1, 0).byte().contiguous(),
                "wt_area": label[0].sum(dim=(0, 1)),
                "support": image.flatten(0, -2).any(dim=0),
            }
            tmp = path.with_suffix(".tmp")
            try:
                torch.save(record, tmp)
                tmp.replace(path)
            finally:
                tmp.unlink(missing_ok=True)
    return path


def read_volume(path: Path) -> dict[str, torch.Tensor]:
    return torch.load(path, weights_only=True, mmap=True)


_worker_transforms: Callable[[dict], dict] | None = None


def _prepare_case(task: tuple[Path, Case, Sequence[int] | None, Sequence[int] | None]) -> int:
    from src.data.monai_transforms import get_val_transforms
    from src.data.patch_sampling import ensure_patch_index

    global _worker_transforms
    if _worker_transforms is None:
        torch.set_num_threads(1)
        _worker_transforms = get_val_transforms()
    cache_root, case, patch_size, patch_stride = task
    path = ensure_volume(cache_root, case, _worker_transforms)
    if patch_size is not None:
        ensure_patch_index(path, patch_size, patch_stride)
    return path.stat().st_size


def prepare_volumes(
    cache_root: Path,
    cases: list[Case],
    workers: int = 1,
    *,
    patch_size: Sequence[int] | None = None,
    patch_stride: Sequence[int] | None = None,
) -> int:
    if not cases or workers < 1:
        raise ValueError("Nonempty cases and positive worker count required")
    if patch_size is not None:
        from src.data.patch_sampling import patch_grid_settings

        patch_size, patch_stride = patch_grid_settings(patch_size, patch_stride)
    elif patch_stride is not None:
        raise ValueError("patch_stride requires patch_size")
    tasks = [(cache_root, case, patch_size, patch_stride) for case in cases]
    if workers == 1:
        return sum(tqdm(map(_prepare_case, tasks), total=len(tasks), desc="Preparing shared volumes", unit="case"))
    with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn")) as pool:
        return sum(tqdm(pool.map(_prepare_case, tasks), total=len(tasks), desc="Preparing shared volumes", unit="case"))
