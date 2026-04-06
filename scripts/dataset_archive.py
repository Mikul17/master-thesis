from __future__ import annotations

import argparse
import tarfile
from pathlib import Path

from tqdm.auto import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PACK_INPUT_DIR = (
    PROJECT_ROOT / "data" / "raw" / "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
)
PACK_OUTPUT_DIR = PROJECT_ROOT / "data" / "drive_upload"
UNPACK_INPUT_DIR = PROJECT_ROOT / "data" / "compressed"
UNPACK_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw"
BATCH_SIZE = 200


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pack or unpack BraTS dataset archives"
    )
    mode_group = parser.add_mutually_exclusive_group(required=True)
    mode_group.add_argument(
        "--pack", action="store_true", help="Pack case directories into tar archives"
    )
    mode_group.add_argument(
        "--unpack", action="store_true", help="Unpack tar archives into a directory"
    )
    parser.add_argument(
        "--input",
        dest="input_path",
        type=Path,
        help="Input directory; default depends on mode",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Output directory; default depends on mode",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE,
        help="Cases per archive when using --pack",
    )
    return parser.parse_args()


def get_case_dirs(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.iterdir() if path.is_dir())


def get_tar_files(input_dir: Path) -> list[Path]:
    return sorted(
        path
        for path in input_dir.iterdir()
        if path.is_file() and path.name.endswith(".tar")
    )


def create_archive(
    archive_path: Path, case_dirs: list[Path], root_dir_name: str
) -> None:
    with tarfile.open(archive_path, "w") as tar:
        for case_dir in tqdm(
            case_dirs, desc=archive_path.stem, unit="case", leave=False
        ):
            arcname = f"{root_dir_name}/{case_dir.name}"
            tar.add(str(case_dir), arcname=arcname)


def pack_archives(input_dir: Path, output_dir: Path, batch_size: int) -> None:
    case_dirs = get_case_dirs(input_dir)
    n_cases = len(case_dirs)
    n_batches = (n_cases + batch_size - 1) // batch_size

    print(f"Dataset: {input_dir}")
    print(f"Found {n_cases} cases -> {n_batches} archives of up to {batch_size} cases")
    print(f"Output: {output_dir}\n")

    for i in tqdm(range(n_batches), desc="Archives", unit="archive"):
        start = i * batch_size
        end = min(start + batch_size, n_cases)
        batch_cases = case_dirs[start:end]
        archive_path = output_dir / f"brats_batch_{i + 1:03d}.tar"
        create_archive(archive_path, batch_cases, input_dir.name)

    total_size_bytes = sum(file.stat().st_size for file in output_dir.glob("*.tar"))
    total_size_gb = total_size_bytes / (1024**3)
    print(f"\nDone! {n_batches} archives in {output_dir}")
    print(f"Total size: {total_size_gb:.1f} GB")


def unpack_archives(input_dir: Path, output_dir: Path) -> None:
    tar_files = get_tar_files(input_dir)
    n_tars = len(tar_files)

    tqdm.write(f"Found {n_tars} tar files")
    for tar_path in tqdm(tar_files, desc="Archives", unit="archive"):
        tqdm.write(f"Unpacking {tar_path}")
        with tarfile.open(tar_path) as tar:
            tar.extractall(output_dir)

    print(f"Unpacked {n_tars} tar files")


def main() -> None:
    args = parse_args()

    if args.pack:
        input_dir = args.input_path or PACK_INPUT_DIR
        output_dir = args.output or PACK_OUTPUT_DIR
        output_dir.mkdir(parents=True, exist_ok=True)
        pack_archives(input_dir, output_dir, args.batch_size)
        return

    input_dir = args.input_path or UNPACK_INPUT_DIR
    output_dir = args.output or UNPACK_OUTPUT_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    unpack_archives(input_dir, output_dir)


if __name__ == "__main__":
    main()
