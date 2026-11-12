from __future__ import annotations

import logging
import os
import subprocess
import tarfile
from pathlib import Path

# ---------- configuration -----------------------
REPO_OWNER = "Mikul17"
REPO_NAME = "master-thesis"
REPO_URL = f"https://github.com/{REPO_OWNER}/{REPO_NAME}.git"
PACKAGES = ["monai", "nibabel", "simpleitk", "einops", "hydra-core", "omegaconf"]
DRIVE_DATASET_PATH = "MyDrive/datasets/BraTS2023"
BRATS_DIR_NAME = "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
# ------------------------------------------------

logger = logging.Logger(__name__)


def _get_clone_url() -> str:
    token: str | None = None

    try:
        from google.colab import userdata  # type: ignore[import-untyped]

        token = userdata.get("GITHUB_TOKEN")
    except (ImportError, userdata.SecretNotFoundError):  # type: ignore[union-attr]
        logger.error("Could not find valid github token to fetch repository")
        pass

    if token is None:
        token = os.environ.get("GITHUB_TOKEN")
        logger.info("Fetching github token from colab secrets")

    if token:
        logger.info("Found valid github token proceeding to fetch repository")
        return f"https://{token}@github.com/{REPO_OWNER}/{REPO_NAME}.git"

    logger.error("Could not find valid github token to fetch repository")
    return REPO_URL


def setup(
    repo_dir: Path = Path("/content/Master-thesis"),
    mount_drive: bool = True,
    *,
    in_colab: bool = True,
    sync_repo: bool = True,
) -> tuple[Path, Path]:
    """Prepare the notebook environment and return the project and data paths."""
    project_root = repo_dir.resolve()
    data_root = project_root / "data" / "raw" / BRATS_DIR_NAME
    if in_colab:
        _setup_colab(project_root, data_root, mount_drive=mount_drive, sync_repo=sync_repo)
    else:
        os.chdir(project_root)

    if not data_root.is_dir():
        raise FileNotFoundError(f"Dataset not found at {data_root}")

    print(f"PROJECT_ROOT: {project_root}")
    print(f"DATA_ROOT:    {data_root}")
    return project_root, data_root


def _setup_colab(repo_dir: Path, data_root: Path, *, mount_drive: bool, sync_repo: bool) -> None:
    from tqdm.auto import tqdm

    with tqdm(total=4, desc="Colab setup", unit="step") as steps:
        if mount_drive:
            steps.set_postfix_str("mounting Google Drive...")
            from google.colab import drive  # type: ignore[import-untyped]

            drive.mount("/content/drive")
        steps.update(1)

        steps.set_postfix_str("preparing the repository...")
        _prepare_repository(repo_dir, sync_repo=sync_repo)
        os.chdir(repo_dir)
        steps.update(1)

        steps.set_postfix_str(f"pip install ({len(PACKAGES)} packages)...")
        subprocess.run(["pip", "install", "-q", *PACKAGES], check=True)
        steps.update(1)

        steps.set_postfix_str("setting up dataset...")
        _prepare_dataset(data_root)
        if data_root.is_dir():
            n_cases = sum(case_dir.is_dir() for case_dir in data_root.iterdir())
            steps.set_postfix_str(f"done! ({n_cases} cases ready)")
        steps.update(1)


def _prepare_repository(repo_dir: Path, *, sync_repo: bool) -> None:
    if not repo_dir.exists():
        clone_url = _get_clone_url()
        subprocess.run(["git", "clone", clone_url, str(repo_dir)], check=True)
    elif sync_repo:
        subprocess.run(["git", "-C", str(repo_dir), "pull"], check=True)


def _prepare_dataset(data_root: Path) -> None:
    drive_data = Path("/content/drive") / DRIVE_DATASET_PATH
    if data_root.exists() or not drive_data.is_dir():
        return

    data_root.parent.mkdir(parents=True, exist_ok=True)
    tar_files = sorted(drive_data.glob("brats_batch_*.tar"))
    if tar_files:
        _extract_tar_archives(tar_files, data_root.parent)
        return

    raw_dir = drive_data / BRATS_DIR_NAME
    data_root.symlink_to(raw_dir if raw_dir.is_dir() else drive_data, target_is_directory=True)


def _extract_tar_archives(tar_files: list[Path], extract_to: Path) -> None:
    from tqdm.auto import tqdm

    for tar_path in tqdm(tar_files, desc="  Extracting archives", unit="archive", leave=False):
        with tarfile.open(tar_path, "r") as tar:
            tar.extractall(path=str(extract_to))  # noqa: S202
