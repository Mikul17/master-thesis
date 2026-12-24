from __future__ import annotations

import base64
import json
import logging
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

# ---------- configuration -----------------------
REPO_OWNER = "Mikul17"
REPO_NAME = "master-thesis"
REPO_URL = f"https://github.com/{REPO_OWNER}/{REPO_NAME}.git"
PACKAGES = [
    "monai",
    "nibabel",
    "simpleitk",
    "einops",
    "hydra-core",
    "omegaconf",
    "tensorboard",
    "scikit-learn",
    "filelock",
    "tqdm",
    "matplotlib",
    "tzdata",
]
DRIVE_DATASET_PATH = "MyDrive/datasets/BraTS2023"
BRATS_DIR_NAME = "ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData"
# ------------------------------------------------

logger = logging.getLogger(__name__)


def _get_github_token() -> str | None:
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        return token
    try:
        from google.colab import userdata  # type: ignore[import-untyped]

        return userdata.get("GITHUB_TOKEN")
    except Exception:
        # Secrets may be unavailable outside a notebook or access may be denied.
        return None


def _get_clone_url() -> str:
    token = _get_github_token()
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

    token = _get_github_token()
    if token:
        os.environ["GITHUB_TOKEN"] = token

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
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PACKAGES], check=True)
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


def _github_request(method: str, endpoint: str, token: str, payload: dict[str, Any] | None = None) -> dict[str, Any] | list[dict[str, Any]]:
    request = Request(
        f"https://api.github.com/repos/{REPO_OWNER}/{REPO_NAME}/{endpoint}",
        data=json.dumps(payload).encode("utf-8") if payload is not None else None,
        method=method,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "Content-Type": "application/json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "master-thesis-results",
        },
    )
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def _publication_files(directory: Path) -> list[Path]:
    """Allow only generated report artifacts, never arbitrary files/checkpoints."""
    allowed = {"README.md", "run.json", "config.yaml", "metrics.csv", "test_metrics.json"}
    files = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path.is_symlink():
            continue
        relative = path.relative_to(directory)
        if (
            relative.as_posix() in allowed
            or (relative.parts[0] in {"validation", "test"} and path.suffix == ".png")
            or (relative.parts[0] == "tb" and path.name.startswith("events.out.tfevents."))
        ):
            if not path.resolve().is_relative_to(directory.resolve()):
                raise ValueError("Report contains a file outside its directory")
            files.append(path)
    sizes = [path.stat().st_size for path in files]
    if any(size > 90 * 1024**2 for size in sizes) or sum(sizes) > 100 * 1024**2:
        raise ValueError(
            "Report exceeds the publication limit (90 MiB per file / 100 MiB total). Reduce reporting.max_images or publish manually."
        )
    return files


def publish_results(directory: Path, *, base: str = "main") -> str | None:
    from src.training.results import safe_name

    directory = directory.resolve()
    if not (directory / "test_metrics.json").is_file():
        raise ValueError("A completed test report is required before publishing")
    metadata = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    statistics = json.loads((directory / "test_metrics.json").read_text(encoding="utf-8"))
    files = _publication_files(directory)
    token = _get_github_token()
    if not token:
        logger.warning(
            "Result PR skipped: set GITHUB_TOKEN (Contents and Pull requests: write), or add the Colab secret. Report: %s", directory
        )
        return None
    model = safe_name(metadata["model"])
    started = datetime.fromisoformat(metadata["started_at"])
    title = f"test/{model}_{started:%Y-%m-%d}_{started:%H:%M}"
    branch = f"test/{model}_{started:%Y-%m-%d}_{started:%H-%M}_{safe_name(metadata['run_id']).rsplit('_', 1)[-1]}"
    query = urlencode({"state": "all", "head": f"{REPO_OWNER}:{branch}", "base": base})
    existing = _github_request("GET", f"pulls?{query}", token)
    if existing:
        url = str(existing[0]["html_url"])
        logger.info("Results already published: %s", url)
        return url

    # Authentication is in the child process environment, not URLs, argv or files.
    authorization = base64.b64encode(f"x-access-token:{token}".encode()).decode()
    environment = os.environ.copy()
    environment.update(
        {
            "GIT_TERMINAL_PROMPT": "0",
            "GIT_CONFIG_COUNT": "1",
            "GIT_CONFIG_KEY_0": "http.https://github.com/.extraheader",
            "GIT_CONFIG_VALUE_0": f"AUTHORIZATION: basic {authorization}",
        }
    )

    def git(arguments: list[str], cwd: Path) -> str:
        result = subprocess.run(["git", *arguments], cwd=cwd, env=environment, text=True, capture_output=True, timeout=300)
        if result.returncode:
            detail = result.stderr[-1500:].replace(token, "[redacted]").replace(authorization, "[redacted]")
            raise RuntimeError(f"Git {arguments[0]} failed: {detail}")
        return result.stdout.strip()

    with tempfile.TemporaryDirectory(prefix="brats-results-pr-") as temporary:
        root = Path(temporary)
        git(["clone", "--depth", "1", "--branch", base, REPO_URL, "checkout"], root)
        checkout = root / "checkout"
        remote_branch = git(["ls-remote", "--heads", "origin", f"refs/heads/{branch}"], checkout)
        if remote_branch:
            # Recover if an earlier attempt pushed successfully but PR creation failed.
            git(["fetch", "--depth", "1", "origin", branch], checkout)
            git(["checkout", "-b", branch, "FETCH_HEAD"], checkout)
        else:
            git(["checkout", "-b", branch], checkout)
        destination = Path("results") / "runs" / model / safe_name(metadata["run_id"])
        for source in files:
            target = checkout / destination / source.relative_to(directory)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        git(["add", "-f", "--", destination.as_posix()], checkout)
        if git(["diff", "--cached", "--name-only"], checkout):
            git(["-c", "user.name=BraTS results", "-c", "user.email=results@users.noreply.github.com", "commit", "-m", title], checkout)
        git(["push", "origin", f"HEAD:refs/heads/{branch}"], checkout)

    body = (
        f"Results for **{model}**, started {metadata['started_at']}.\n\n"
        f"Training source commit: `{metadata.get('source_commit')}`; modified tracked files: `{metadata.get('source_dirty')}`.\n\n"
        f"Selected checkpoint: `{statistics.get('checkpoint')}`, epoch {statistics.get('epoch')}.\n\n"
        f"Test loss: {statistics.get('loss')}; mean Dice: {statistics.get('dice_mean')}.\n\n"
        f"Report: `{destination.as_posix()}` (PNG overlays, CSV/JSON and TensorBoard events).\n\n"
        "View with `tensorboard --logdir results/runs`. Checkpoints and raw datasets are not included."
    )
    response = _github_request("POST", "pulls", token, {"title": title, "head": branch, "base": base, "body": body})
    url = str(response["html_url"])
    logger.info("Results PR: %s", url)
    return url
