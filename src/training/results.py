from __future__ import annotations

import csv
import json
import math
import os
import platform
import re
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4
from zoneinfo import ZoneInfo

import numpy as np
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from omegaconf import DictConfig, OmegaConf
from torch.utils.tensorboard import SummaryWriter

from src.data.consts import Modalities
from src.data.labels import CHANNEL_NAMES, LABEL_SCHEMA

PROJECT_ROOT = Path(__file__).resolve().parents[2]
METRIC_FIELDS = (
    "split",
    "epoch",
    "global_step",
    "loss",
    "lr",
    "dice_mean",
    "dice_WT",
    "dice_TC",
    "dice_ET",
    "empty_masks",
    "empty_mask_false_positives",
    "empty_mask_fp_rate",
    "checkpoint",
)


def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "-", value).strip("-") or "model"


def _write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _finite(value: object) -> object:
    return None if isinstance(value, float) and not math.isfinite(value) else value


class ResultsWriter:
    def __init__(self, run_dir: Path, cfg: DictConfig, model_name: str) -> None:
        self.run_dir = run_dir.resolve()
        settings = cfg.get("reporting", {})
        self.max_images = int(settings.get("max_images", 4))
        self.sample_image_channel = int(settings.get("sample_image_channel", 1))
        if self.max_images < 0 or self.sample_image_channel not in range(len(Modalities)):
            raise ValueError("reporting.max_images must be >= 0 and reporting.sample_image_channel must be in [0, 3]")

        self.snapshot = self.run_dir / "results"
        self.in_place = bool(settings.get("in_place", False))
        previous = self.snapshot / "run.json"

        if previous.is_file() and not bool(cfg.training.get("resume", True)):
            raise FileExistsError("This run directory already contains results. Choose a new hydra.run.dir or enable training.resume.")

        if previous.is_file() and bool(cfg.training.get("resume", True)):
            self.metadata = json.loads(previous.read_text(encoding="utf-8"))
            if self.metadata["model"] != safe_name(model_name):
                raise ValueError("Saved results belong to a different model")
        else:
            started = datetime.now(ZoneInfo(str(settings.get("timezone", "Europe/Warsaw"))))
            try:
                commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
                dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=PROJECT_ROOT, text=True))
            except (OSError, subprocess.CalledProcessError):
                commit = None
                dirty = None
            self.metadata = {
                "model": safe_name(model_name),
                "run_name": str(cfg.run_name),
                "run_id": f"{started:%Y-%m-%d_%H-%M-%S}_{uuid4().hex[:8]}",
                "started_at": started.isoformat(),
                "source_commit": commit,
                "source_dirty": dirty,
                "label_schema": LABEL_SCHEMA,
            }
        root = Path(str(settings.get("root", "results/runs"))).expanduser()
        if not root.is_absolute():
            root = PROJECT_ROOT / root
        self.directory = (
            self.snapshot if self.in_place else root.resolve() / safe_name(self.metadata["model"]) / safe_name(self.metadata["run_id"])
        )

        if not self.in_place and (
            self.directory == self.snapshot or self.snapshot in self.directory.parents or self.directory in self.snapshot.parents
        ):
            raise ValueError("reporting.root must be separate from the run directory's results snapshot")

        self.directory.mkdir(parents=True, exist_ok=True)

        if not self.in_place and previous.is_file() and bool(cfg.training.get("resume", True)):
            shutil.copytree(self.snapshot, self.directory, dirs_exist_ok=True)
        _write_json(self.directory / "run.json", self.metadata)
        OmegaConf.save(cfg, self.directory / "config.yaml", resolve=True)
        self.sync(None)

    def record_runtime(self, device: torch.device, *, amp_enabled: bool, start_epoch: int, precision: str | None = None) -> None:
        runtime = {
            "recorded_at": datetime.now(UTC).isoformat(),
            "start_epoch": start_epoch,
            "environment": "colab" if "COLAB_RELEASE_TAG" in os.environ else "slurm" if "SLURM_JOB_ID" in os.environ else "other",
            "colab_release_tag": os.environ.get("COLAB_RELEASE_TAG"),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
            "os": platform.platform(),
            "python_version": platform.python_version(),
            "pytorch_version": str(torch.__version__),
            "pytorch_cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "device": str(device),
            "amp_enabled": amp_enabled,
            "precision": precision,
            "cpu": {
                "processor": platform.processor() or platform.machine(),
                "logical_cores": os.cpu_count(),
            },
            "gpu": None,
        }
        if device.type == "cuda":
            properties = torch.cuda.get_device_properties(device)
            runtime["gpu"] = {
                "name": properties.name,
                "total_memory_bytes": properties.total_memory,
                "compute_capability": f"{properties.major}.{properties.minor}",
            }
        self.metadata.setdefault("runtime_history", []).append(runtime)
        _write_json(self.directory / "run.json", self.metadata)
        _write_json(self.snapshot / "run.json", self.metadata)

    def metrics(self, split: str, epoch: int, step: int, values: dict[str, Any]) -> None:
        row = {"split": split, "epoch": epoch, "global_step": step, **{key: _finite(value) for key, value in values.items()}}
        path = self.directory / "metrics.csv"
        rows = []
        if path.exists():
            with path.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))

        rows = [old for old in rows if not (old["split"] == split and (split == "test" or old["epoch"] == str(epoch)))]
        rows.append(row)
        temporary = path.with_suffix(".csv.tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=METRIC_FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        temporary.replace(path)
        if split == "test":
            _write_json(self.directory / "test_metrics.json", row)

    def overlays(
        self,
        images: torch.Tensor,
        targets: torch.Tensor,
        logits: torch.Tensor,
        *,
        split: str,
        epoch: int,
        start_index: int,
        tb: SummaryWriter | None,
        sample_indices: list[int] | None = None,
        largest_tumor_index: int | None = None,
    ) -> int:
        count = min(len(images), self.max_images - start_index)
        if count <= 0:
            return 0

        if images.ndim not in (4, 5) or targets.shape[1] != 3:
            raise ValueError("Mask overlays require axial images or volumes with three WT/TC/ET target channels")

        folder = self.directory / split / f"epoch_{epoch:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        colors = np.array([[0.1, 0.85, 0.2], [1.0, 0.65, 0.05], [1.0, 0.15, 0.15]])
        for offset in range(count):
            index = sample_indices[offset] if sample_indices is not None else start_index + offset
            sample_name = f"case_{index:04d}" if sample_indices is not None else f"sample_{index:04d}"
            center = (images.shape[1] // len(Modalities)) // 2
            background = images[offset, center * len(Modalities) + self.sample_image_channel]
            mask, scores = targets[offset], logits[offset]
            if images.ndim == 5:
                areas = mask[0].sum(dim=(0, 1))
                z = int(areas.argmax()) if areas.any() else background.shape[-1] // 2
                background, mask, scores = background[..., z], mask[..., z], scores[..., z]
            image = background.detach().float().cpu().numpy().T
            target = mask.detach().cpu().numpy().astype(bool).transpose(0, 2, 1)
            prediction = (scores.detach().float().sigmoid() > 0.5).cpu().numpy().transpose(0, 2, 1)
            finite = image[np.isfinite(image)]
            low, high = np.percentile(finite, [1, 99]) if finite.size else (0, 1)
            if high <= low:
                high = low + 1
            figure = Figure(figsize=(10, 4), dpi=110)
            canvas = FigureCanvasAgg(figure)
            axes = figure.subplots(1, 3)
            for axis, title, masks in zip(
                axes, (Modalities[self.sample_image_channel], "Ground truth", "Prediction"), (None, target, prediction), strict=True
            ):
                axis.imshow(image, cmap="gray", vmin=low, vmax=high, origin="lower")
                if masks is not None:
                    overlay = np.zeros((*image.shape, 4))
                    for channel, color in enumerate(colors):
                        overlay[masks[channel], :3] = color
                        overlay[masks[channel], 3] = 0.45
                    axis.imshow(overlay, origin="lower")
                axis.set_title(f"{title} (empty)" if masks is not None and not masks.any() else title)
                axis.set_axis_off()
            selection = " | largest WT mask" if index == largest_tumor_index else ""
            figure.suptitle(f"{split} | epoch {epoch} | {sample_name}{selection} | threshold 0.5")
            figure.legend(
                handles=[Patch(color=color, label=name) for color, name in zip(colors, CHANNEL_NAMES, strict=True)], loc="lower center", ncol=3
            )
            figure.subplots_adjust(left=0.02, right=0.98, bottom=0.14, top=0.83, wspace=0.03)
            canvas.draw()
            figure.savefig(folder / f"{sample_name}.png")
            if tb is not None:
                rgb = np.asarray(canvas.buffer_rgba())[..., :3].copy()
                tb.add_image(f"{split}/{sample_name}", rgb, epoch, dataformats="HWC")
            figure.clear()
        return count

    def sync(self, tb: SummaryWriter | None) -> None:
        if tb is not None:
            tb.flush()
        if self.in_place:
            return
        source = self.run_dir / "tb"
        if source.is_dir():
            shutil.copytree(source, self.directory / "tb", dirs_exist_ok=True)
        shutil.copytree(self.directory, self.snapshot, dirs_exist_ok=True)
