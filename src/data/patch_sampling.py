"""Deterministic 3D patch grids and reusable, per-scan foreground indices."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import torch
from filelock import FileLock

from src.data.volume_cache import read_volume

PATCH_SAMPLING_VERSION = "grid-v1"
Spatial3D = tuple[int, int, int]


@dataclass(frozen=True)
class PatchCandidate:
    start: Spatial3D
    wt_voxels: int


def _positive_triple(values: Sequence[int], name: str) -> Spatial3D:
    if len(values) != 3 or any(not isinstance(n, int) or n < 1 for n in values):
        raise ValueError(f"{name} must contain three positive integers")
    return values[0], values[1], values[2]


def patch_grid_settings(patch_size: Sequence[int], patch_stride: Sequence[int] | None = None) -> tuple[Spatial3D, Spatial3D]:
    size = _positive_triple(patch_size, "patch_size")
    stride = _positive_triple(patch_stride, "patch_stride") if patch_stride is not None else size
    if any(step > width for step, width in zip(stride, size, strict=True)):
        raise ValueError("patch_stride must not exceed patch_size; the grid must cover the whole volume")
    return size, stride


def axis_starts(length: int, width: int, stride: int) -> list[int]:
    """Cover both boundaries, even when the last patch overlaps its neighbour."""
    end = max(0, length - width)
    starts = list(range(0, end + 1, stride))
    if starts[-1] != end:
        starts.append(end)
    return starts


def patch_region(start: Spatial3D, size: Spatial3D) -> tuple[slice, ...]:
    return (slice(None), *(slice(origin, origin + width) for origin, width in zip(start, size, strict=True)))


def _classify_grid(volume_path: Path, size: Spatial3D, stride: Spatial3D) -> list[PatchCandidate]:
    volume = read_volume(volume_path)
    image = volume["image"].movedim(0, -1)
    label = volume["label"].movedim(0, -1)
    axes = [axis_starts(n, width, step) for n, width, step in zip(image.shape[1:], size, stride, strict=True)]
    candidates = []
    for start in product(*axes):
        region = patch_region(start, size)
        # WT is the union of all three BraTS tumour regions.
        area = int(torch.count_nonzero(label[region][0]))
        # As in 2D, never select an empty target from all-zero MRI background.
        if area or bool(image[region].any()):
            candidates.append(PatchCandidate(start, area))
    return candidates


def ensure_patch_index(volume_path: Path, patch_size: Sequence[int], patch_stride: Sequence[int] | None = None) -> list[PatchCandidate]:
    """Classify a grid once for all seeds/architectures, without storing patch tensors."""
    size, stride = patch_grid_settings(patch_size, patch_stride)
    key = "-".join(map(str, (*size, *stride)))
    folder = volume_path.parent / f"patch-indices-{PATCH_SAMPLING_VERSION}"
    folder.mkdir(exist_ok=True)
    path = folder / f"{volume_path.stem}-{key}.json"
    if not path.is_file():
        with FileLock(str(path) + ".lock"):
            if not path.is_file():
                candidates = _classify_grid(volume_path, size, stride)
                tmp = path.with_suffix(".tmp")
                try:
                    tmp.write_text(json.dumps([[list(item.start), item.wt_voxels] for item in candidates]), encoding="utf-8")
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
    return [PatchCandidate(tuple(start), int(area)) for start, area in json.loads(path.read_text(encoding="utf-8"))]
