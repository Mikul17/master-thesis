from __future__ import annotations

import os
import subprocess
import tarfile
from pathlib import Path

# ---------- configuration -----------------------
REPO_OWNER = "Mikul17"
REPO_NAME = "master-thesis"
REPO_URL = f"https://github.com/{REPO_OWNER}/{REPO_NAME}.git"
BRANCH = "feature/unet-model"
PACKAGES = ["monai", "nibabel", "simpleitk", "einops", "hydra-core", "omegaconf"]
DRIVE_DATASET_PATH = "MyDrive/datasets/BraTS2023"
BRATS_DIR_NAME = "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
# ------------------------------------------------


def _get_clone_url() -> str:
    token: str | None = None

    try:
        from google.colab import userdata  # type: ignore[import-untyped]

        token = userdata.get("GITHUB_TOKEN")
    except (ImportError, userdata.SecretNotFoundError):  # type: ignore[union-attr]
        pass

    if token is None:
        token = os.environ.get("GITHUB_TOKEN")

    if token:
        return f"https://{token}@github.com/{REPO_OWNER}/{REPO_NAME}.git"

    print(
        "WARNING: No GITHUB_TOKEN found — clone will fail for private repos.\n"
        "Add it as a Colab Secret:\n"
        "  1. GitHub > Settings > Developer settings > Personal access tokens > Fine-grained tokens\n"
        "  2. Generate token with 'Contents: Read' permission for this repo\n"
        "  3. Colab > left sidebar > Secrets (key icon) > add GITHUB_TOKEN = <your token>\n"
        "  4. Toggle 'Notebook access' ON\n"
    )
    return REPO_URL


def setup(
    repo_dir: Path = Path("/content/Master-thesis"),
    mount_drive: bool = True,
) -> None:
    from tqdm.auto import tqdm

    steps = tqdm(total=4, desc="Colab setup", unit="step")

    steps.set_postfix_str("mounting Google Drive...")
    if mount_drive:
        from google.colab import drive  # type: ignore[import-untyped]

        drive.mount("/content/drive")
    steps.update(1)

    if not repo_dir.exists():
        steps.set_postfix_str(f"cloning {REPO_OWNER}/{REPO_NAME}...")
        clone_url = _get_clone_url()
        subprocess.run(
            ["git", "clone", "-b", BRANCH, clone_url, str(repo_dir)], check=True
        )
    else:
        steps.set_postfix_str("pulling latest changes...")
        subprocess.run(["git", "-C", str(repo_dir), "fetch"], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "checkout", BRANCH], check=True)
        subprocess.run(["git", "-C", str(repo_dir), "pull"], check=True)
    os.chdir(repo_dir)
    steps.update(1)

    steps.set_postfix_str(f"pip install ({len(PACKAGES)} packages)...")
    subprocess.run(["pip", "install", "-q", *PACKAGES], check=True)
    steps.update(1)

    steps.set_postfix_str("setting up dataset...")
    drive_data = Path("/content/drive") / DRIVE_DATASET_PATH
    local_data = repo_dir / "data" / "raw" / BRATS_DIR_NAME
    local_data.parent.mkdir(parents=True, exist_ok=True)

    if drive_data.exists():
        tar_files = sorted(drive_data.glob("brats_batch_*.tar"))
        raw_dir = drive_data / BRATS_DIR_NAME

        if tar_files and not local_data.exists():
            # Tar archives from dataset_archive.py — extract to local disk (faster than Drive I/O)
            steps.set_postfix_str(
                f"extracting {len(tar_files)} archives to local disk..."
            )
            _extract_tar_archives(tar_files, local_data.parent)
        elif raw_dir.exists() and not local_data.exists():
            # Raw folder on Drive — symlink
            local_data.symlink_to(raw_dir)
        elif not raw_dir.exists() and not tar_files and not local_data.exists():
            # Dataset placed directly in BraTS2023/ folder
            local_data.symlink_to(drive_data)

        if local_data.exists():
            n_cases = len([d for d in local_data.iterdir() if d.is_dir()])
            steps.set_postfix_str(f"done! ({n_cases} cases ready)")
        else:
            steps.set_postfix_str("WARNING: could not set up dataset!")
    else:
        steps.set_postfix_str("WARNING: dataset not found on Drive!")
        print(
            f"\nDataset not found at {drive_data}\n"
            "Upload tar archives (from scripts/dataset_archive.py) or raw data to:\n"
            f"  Google Drive > {DRIVE_DATASET_PATH}/"
        )
    steps.update(1)


def _extract_tar_archives(tar_files: list[Path], extract_to: Path) -> None:
    """Extract batch tar archives with tqdm progress."""
    from tqdm.auto import tqdm

    for tar_path in tqdm(
        tar_files, desc="  Extracting archives", unit="archive", leave=False
    ):
        with tarfile.open(tar_path, "r") as tar:
            tar.extractall(path=str(extract_to))  # noqa: S202
