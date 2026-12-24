"""Precompute the deterministic BraTS cache in a CPU allocation."""

from __future__ import annotations

import argparse
import math
import os
import shutil
from pathlib import Path

import nibabel as nib

from src.data.cases import list_cases
from src.data.consts import Case
from src.data.volume_cache import prepare_volumes, volume_cache_path


def check_workspace_budget(workspace: Path, cache_dir: Path, cases: list[Case], budget_gb: float, reserve_gb: float) -> None:
    workspace = workspace.resolve()
    if not cache_dir.resolve().is_relative_to(workspace):
        raise ValueError("Cache directory must be within the checked workspace")
    size = 0
    for folder, _, files in os.walk(workspace):
        for name in files:
            path = Path(folder) / name
            try:
                if not path.is_symlink():
                    size += path.stat().st_size
            except FileNotFoundError:
                continue
    extra = 0
    for case in cases:
        if not volume_cache_path(cache_dir, case).is_file():
            # float16 images, uint8 WT/TC/ET masks, metadata and archive overhead.
            extra += math.prod(nib.load(str(case["label"])).shape) * (2 * len(case["image"]) + 3) + 65536
    reserved = reserve_gb * 1e9
    print(f"Workspace: {size / 1e9:.2f} GB; additional cache: ~{extra / 1e9:.2f} GB; result reserve: {reserve_gb:.1f} GB")
    if size + extra + reserved > budget_gb * 1e9:
        raise SystemExit("Estimated workspace budget exceeded; inspect usage before launching GPU jobs")
    if shutil.disk_usage(workspace).free < extra + reserved:
        raise SystemExit("Insufficient free filesystem space for cache and result reserve")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--expected-cases", type=int, default=1251)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--patch-size", nargs=3, type=int, metavar=("H", "W", "D"))
    parser.add_argument("--patch-stride", nargs=3, type=int, metavar=("H", "W", "D"))
    parser.add_argument("--workspace", type=Path)
    parser.add_argument("--budget-gb", type=float, default=300)
    parser.add_argument("--reserve-gb", type=float, default=40)
    args = parser.parse_args()
    cases = list_cases(args.data_root)
    if len(cases) != args.expected_cases:
        raise SystemExit(f"Expected {args.expected_cases} complete scans; found {len(cases)}")
    if args.limit is not None:
        cases = cases[: args.limit]
    if args.workspace is not None:
        check_workspace_budget(args.workspace, args.cache_dir, cases, args.budget_gb, args.reserve_gb)
    size = prepare_volumes(args.cache_dir, cases, args.workers, patch_size=args.patch_size, patch_stride=args.patch_stride)
    print(f"Shared cache ready: {len(cases)} scans, {size / 1e9:.2f} GB.")
    if args.patch_size is not None:
        print(f"3D patch indices ready: size={args.patch_size}, stride={args.patch_stride or args.patch_size}.")


if __name__ == "__main__":
    main()
