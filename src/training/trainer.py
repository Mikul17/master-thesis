from __future__ import annotations

import logging
import math
import random
from pathlib import Path

import torch
from monai.inferers import sliding_window_inference
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.data.labels import CHANNEL_NAMES, LABEL_SCHEMA
from src.data.model.dataset import BratsDataset
from src.data.model.dataset_2d import BratsDataset2D
from src.data.model.dataset_3d import BratsDataset3D
from src.models.unetplusplus2d import UNetPlusPlus2D
from src.training.loss import primary_logits, supervised_loss
from src.training.results import ResultsWriter
from src.training.utils import RunningMean, get_device, resolve_run_dir

log = logging.getLogger(__name__)


def dice_per_channel(
    logits: torch.Tensor,
    target: torch.Tensor,
    threshold: float = 0.5,
) -> torch.Tensor:
    """Per-channel Dice, with NaN when both the target and prediction are empty."""
    pred = (torch.sigmoid(logits) > threshold).float()
    dims = (0,) + tuple(range(2, pred.ndim))  # reduce over batch + spatial
    intersection = (pred * target).sum(dim=dims)
    cardinality = pred.sum(dim=dims) + target.sum(dim=dims)
    return 2.0 * intersection / cardinality


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        loaders: tuple[DataLoader, DataLoader],
        loss_fn: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        cfg: DictConfig,
    ) -> None:
        self.cfg = cfg
        self.device = get_device(cfg.get("device", "auto"))
        self.model = model.to(self.device)
        self.train_loader, self.val_loader = loaders
        datasets = {
            name: loader.dataset for name, loader in zip(("train", "val"), loaders, strict=True) if isinstance(loader.dataset, BratsDataset)
        }
        self.data_split = {name: [case["case_id"] for case in dataset.cases] for name, dataset in datasets.items()}
        self.slice_sampling = {
            name: (dataset.empty_frac, dataset.sampling_seed)
            for name, dataset in datasets.items()
            if isinstance(dataset, BratsDataset2D) and dataset.empty_frac
        }
        self.patch_sampling = {
            name: dataset.patch_sampling for name, dataset in datasets.items() if isinstance(dataset, BratsDataset3D) and dataset.patch_sampling
        }
        if self.patch_sampling:
            log.info("3D patch sampling: %s", self.patch_sampling)
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler

        self.epochs = int(cfg.training.epochs)
        self.val_every = int(cfg.training.get("val_every", 1))
        self.save_every = int(cfg.training.get("save_every", 1))
        self.use_amp = bool(cfg.training.get("amp", True)) and self.device.type == "cuda"
        self.amp_dtype = torch.float16
        self.is_unetplusplus = isinstance(model, UNetPlusPlus2D)
        if (self.is_unetplusplus or cfg.data.mode != "2d") and self.use_amp:
            self.use_amp = torch.cuda.is_bf16_supported(including_emulation=False)
            self.amp_dtype = torch.bfloat16
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp and self.amp_dtype == torch.float16)

        self.run_dir: Path = resolve_run_dir(cfg.run_name)
        (self.run_dir / "ckpts").mkdir(parents=True, exist_ok=True)
        target = str(cfg.get("model", {}).get("_target_", type(model).__name__))
        model_name = target.split(".")[-2] if "." in target else target.lower()
        if cfg.data.mode != "2d":
            model_name = model_name.removesuffix("2d") + cfg.data.mode.replace(".", "")
        self.results = ResultsWriter(self.run_dir, cfg, model_name)
        if self.patch_sampling:
            self.results.metadata["patch_sampling"] = self.patch_sampling
        log.info("result reports: %s", self.results.directory)
        self.validation_indices: list[int] = []
        self.largest_validation_index: int | None = None
        validation_dataset = self.val_loader.dataset
        preview_count = min(self.results.max_images, len(validation_dataset))
        if preview_count:
            if isinstance(validation_dataset, BratsDataset2D | BratsDataset3D):
                self.largest_validation_index = validation_dataset.largest_tumor_index()
            else:
                self.largest_validation_index = max(
                    range(len(validation_dataset)),
                    key=lambda index: int(validation_dataset[index]["label"][0].count_nonzero()),
                )
            candidates = [index for index in range(len(validation_dataset)) if index != self.largest_validation_index]
            random_indices = random.Random(int(cfg.seed)).sample(candidates, k=preview_count - 1)
            self.validation_indices = sorted([self.largest_validation_index, *random_indices])
            log.info(
                "validation preview indices: %s (largest WT mask: %d)",
                self.validation_indices,
                self.largest_validation_index,
            )

        self.tb: SummaryWriter | None = None
        if cfg.training.logging.get("tb", True):
            tb_path = self.results.directory / "tb" if self.results.in_place else self.run_dir / "tb"
            self.tb = SummaryWriter(log_dir=str(tb_path))

        self.wandb = None
        if cfg.training.logging.get("wandb", False):
            import wandb

            wandb.init(
                project=cfg.training.logging.get("wandb_project", "brats-2d"),
                name=cfg.run_name,
                config=OmegaConf.to_container(cfg, resolve=True),
            )
            self.wandb = wandb

        self.best_metric = -1.0
        self.global_step = 0
        self.start_epoch = 1
        if bool(cfg.training.get("resume", True)):
            self._maybe_resume()
        self.results.record_runtime(
            self.device,
            amp_enabled=self.use_amp,
            start_epoch=self.start_epoch,
            precision=str(self.amp_dtype if self.use_amp else torch.float32),
        )

    def _maybe_resume(self) -> None:
        ckpt_path = self.run_dir / "ckpts" / "last.pt"
        if not ckpt_path.exists():
            ckpt_path = ckpt_path.with_name("best.pt")
            if not ckpt_path.exists():
                return
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        old_data = ckpt.get("cfg", {}).get("data", {})
        if old_data.get("mode", "2d") != self.cfg.data.mode or old_data.get("context_slices", 1) != self.cfg.data.get("context_slices", 1):
            raise ValueError(f"Checkpoint {ckpt_path} uses a different input mode or slice context")
        if ckpt.get("label_schema") != LABEL_SCHEMA:
            raise ValueError(f"Checkpoint {ckpt_path} has an incompatible BraTS label schema. " "Start training in a fresh output directory.")
        if ckpt.get("data_split", {}) != self.data_split:
            raise ValueError(f"Checkpoint {ckpt_path} has a different BraTS data split. " "Start training in a fresh output directory.")
        if ckpt.get("slice_sampling", {}) != self.slice_sampling:
            raise ValueError(
                f"Checkpoint {ckpt_path} has different empty-slice sampling settings. " "Start training in a fresh output directory."
            )
        if ckpt.get("patch_sampling", {}) != self.patch_sampling:
            raise ValueError(
                f"Checkpoint {ckpt_path} has a different 3D patch grid or sampling policy. Start training in a fresh output directory."
            )
        self.model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer"])
        self._check_training_state()
        if "scheduler" in ckpt and self.scheduler is not None and ckpt["scheduler"]:
            self.scheduler.load_state_dict(ckpt["scheduler"])
            if ckpt_path.name == "best.pt":
                self.scheduler.step()
        if self.scaler.is_enabled() and ckpt.get("scaler"):
            if ckpt["scaler"]["scale"] < torch.finfo(torch.float32).tiny:
                raise FloatingPointError(f"Invalid gradient scale in {ckpt_path}")
            self.scaler.load_state_dict(ckpt["scaler"])
        self.global_step = int(ckpt.get("global_step", 0))
        self.best_metric = float(ckpt.get("best_metric", -1.0))
        self.start_epoch = int(ckpt.get("epoch", 0)) + 1
        log.info(
            "resumed from %s at epoch %d (best_metric=%.4f)",
            ckpt_path,
            self.start_epoch,
            self.best_metric,
        )

    def fit(self) -> None:
        log.info(
            "Training setup: device=%s, AMP=%s, batch_size=%s, train_batches=%d, validation_batches=%d, epochs=%d",
            self.device,
            self.use_amp,
            self.train_loader.batch_size,
            len(self.train_loader),
            len(self.val_loader),
            self.epochs,
        )
        for epoch in range(self.start_epoch, self.epochs + 1):
            train_loss = self._train_epoch(epoch)
            log.info("epoch %d train_loss=%.4f", epoch, train_loss)

            if epoch % self.val_every == 0:
                val_loss, dice = self._validate(epoch)
                mean_dice = float(dice.nanmean())
                log.info(
                    "epoch %d val_loss=%.4f dice_mean=%.4f (%s)",
                    epoch,
                    val_loss,
                    mean_dice,
                    ", ".join(f"{n}={d:.3f}" for n, d in zip(CHANNEL_NAMES, dice.tolist(), strict=True)),
                )
                if mean_dice > self.best_metric:
                    self.best_metric = mean_dice
                    self._save_ckpt("best.pt", epoch, mean_dice)

            if self.scheduler is not None:
                self.scheduler.step()

            if epoch % self.save_every == 0 or epoch == self.epochs:
                self._save_ckpt("last.pt", epoch, self.best_metric)
            self.results.sync(self.tb)

        self._save_ckpt("last.pt", self.epochs, self.best_metric)
        self.results.sync(self.tb)

    def _train_epoch(self, epoch: int) -> float:
        self.model.train()
        meter = RunningMean()
        pbar = tqdm(self.train_loader, desc=f"Train {epoch}/{self.epochs}", unit="batch")
        for batch in pbar:
            image = batch["image"].to(self.device, non_blocking=True)
            label = batch["label"].to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                outputs = self.model(image)
                loss = supervised_loss(self.loss_fn, outputs, label)

            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Nonfinite train loss at epoch {epoch}, step {self.global_step + 1}, indices {batch.get('index')}")
            self.scaler.scale(loss).backward()
            if self.is_unetplusplus:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=12.0, error_if_nonfinite=True)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scaler.is_enabled() and self.scaler.get_scale() < torch.finfo(torch.float32).tiny:
                raise FloatingPointError(f"Exhausted FP16 gradient scale at epoch {epoch}, step {self.global_step + 1}")

            meter.update(loss_value, image.size(0))
            self.global_step += 1
            if self.tb is not None:
                self.tb.add_scalar("train/loss_step", loss_value, self.global_step)
            pbar.set_postfix(loss=f"{meter.value:.4f}", refresh=False)

        if self.tb is not None:
            self.tb.add_scalar("train/loss_epoch", meter.value, epoch)
            self.tb.add_scalar("train/lr", self.optimizer.param_groups[0]["lr"], epoch)
        self.results.metrics("train", epoch, self.global_step, {"loss": meter.value, "lr": self.optimizer.param_groups[0]["lr"]})
        return meter.value

    def test(self, test_loader: DataLoader) -> None:
        checkpoint_path = self.run_dir / "ckpts" / "best.pt"
        checkpoint_name = "final_weights"
        checkpoint_epoch = self.epochs
        if self.best_metric >= 0 and checkpoint_path.is_file():
            checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(checkpoint["model"])
            checkpoint_name = "best.pt"
            checkpoint_epoch = int(checkpoint["epoch"])
            log.info(
                "testing the best validation checkpoint from epoch %d",
                checkpoint["epoch"],
            )
        else:
            log.info("testing the final model weights")

        loss, dice, empty_masks, empty_false_positives = self._evaluate(test_loader, "test", report_split="test", epoch=checkpoint_epoch)
        false_positive_rate = empty_false_positives / empty_masks if empty_masks else float("nan")
        log.info(
            "test_loss=%.4f test_dice_mean=%.4f (%s) " "empty_masks=%d empty_mask_false_positives=%d empty_mask_fp_rate=%.4f",
            loss,
            float(dice.nanmean()),
            ", ".join(f"{n}={d:.3f}" for n, d in zip(CHANNEL_NAMES, dice.tolist(), strict=True)),
            empty_masks,
            empty_false_positives,
            false_positive_rate,
        )
        statistics = {
            "loss": loss,
            "dice_mean": float(dice.nanmean()),
            **{f"dice_{name}": value for name, value in zip(CHANNEL_NAMES, dice.tolist(), strict=True)},
            "empty_masks": empty_masks,
            "empty_mask_false_positives": empty_false_positives,
            "empty_mask_fp_rate": false_positive_rate,
        }
        self.results.metrics("test", checkpoint_epoch, self.global_step, {**statistics, "checkpoint": checkpoint_name})
        if self.tb is not None:
            for name, value in statistics.items():
                self.tb.add_scalar(f"test/{name}", value, checkpoint_epoch)
        if self.wandb is not None:
            self.wandb.log({f"test/{name}": value for name, value in statistics.items()})
        self.results.sync(self.tb)

    def _primary_prediction(self, image: torch.Tensor) -> torch.Tensor:
        return primary_logits(self.model(image))

    @torch.no_grad()
    def _evaluate(
        self,
        loader: DataLoader,
        description: str,
        *,
        report_split: str | None = None,
        epoch: int = 0,
    ) -> tuple[float, torch.Tensor, int, int]:
        self.model.eval()
        loss_meter = RunningMean()
        dice_sum = torch.zeros(len(CHANNEL_NAMES))
        dice_counts = torch.zeros(len(CHANNEL_NAMES), dtype=torch.int64)
        empty_counts = torch.zeros(2, dtype=torch.int64, device=self.device)
        sample_index = 0
        for batch in tqdm(loader, desc=description, unit="batch"):
            image = batch["image"].to(self.device, non_blocking=True)
            label = batch["label"].to(self.device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=self.amp_dtype, enabled=self.use_amp):
                patch = self.cfg.data.get("patch_size")
                if self.cfg.data.mode == "3d" and patch is not None:
                    logits = sliding_window_inference(image, tuple(patch), 1, self._primary_prediction, overlap=0.25)
                else:
                    logits = self._primary_prediction(image)
                loss = self.loss_fn(logits, label)
            loss_value = loss.item()
            if not math.isfinite(loss_value):
                raise FloatingPointError(f"Nonfinite {description} loss at epoch {epoch}, indices {batch.get('index')}")
            loss_meter.update(loss_value, image.size(0))
            logits = logits.float()
            if report_split == "validation":
                indices = batch["index"].tolist()
                offsets = [offset for offset, index in enumerate(indices) if index in self.validation_indices]
                if offsets:
                    self.results.overlays(
                        image[offsets],
                        label[offsets],
                        logits[offsets],
                        split=report_split,
                        epoch=epoch,
                        start_index=0,
                        tb=self.tb,
                        sample_indices=[indices[offset] for offset in offsets],
                        largest_tumor_index=self.largest_validation_index,
                    )
            elif report_split is not None and sample_index < self.results.max_images:
                sample_index += self.results.overlays(
                    image, label, logits, split=report_split, epoch=epoch, start_index=sample_index, tb=self.tb
                )
            batch_dice = dice_per_channel(logits, label).cpu()
            dice_sum += batch_dice.nan_to_num(nan=0.0)
            dice_counts += ~batch_dice.isnan()
            empty_masks = ~label.flatten(1).any(dim=1)
            has_prediction = logits.flatten(1).amax(dim=1).sigmoid() > 0.5
            empty_counts[0] += empty_masks.sum()
            empty_counts[1] += (empty_masks & has_prediction).sum()
        dice = dice_sum / dice_counts
        empty_masks_count, empty_false_positives = empty_counts.tolist()
        return loss_meter.value, dice, empty_masks_count, empty_false_positives

    def _validate(self, epoch: int) -> tuple[float, torch.Tensor]:
        loss, dice, _, _ = self._evaluate(self.val_loader, f"Validation {epoch}/{self.epochs}", report_split="validation", epoch=epoch)
        mean_dice = float(dice.nanmean())
        self.results.metrics(
            "validation",
            epoch,
            self.global_step,
            {"loss": loss, "dice_mean": mean_dice, **{f"dice_{name}": value for name, value in zip(CHANNEL_NAMES, dice.tolist(), strict=True)}},
        )

        if self.tb is not None:
            self.tb.add_scalar("val/loss", loss, epoch)
            for n, d in zip(CHANNEL_NAMES, dice.tolist(), strict=True):
                self.tb.add_scalar(f"val/dice_{n}", d, epoch)
            self.tb.add_scalar("val/dice_mean", mean_dice, epoch)
        if self.wandb is not None:
            self.wandb.log(
                {
                    "epoch": epoch,
                    "val/loss": loss,
                    "val/dice_mean": mean_dice,
                    **{f"val/dice_{n}": d for n, d in zip(CHANNEL_NAMES, dice.tolist(), strict=True)},
                }
            )
        return loss, dice

    def close(self) -> None:
        if self.tb is not None:
            self.tb.close()
            self.tb = None
        if self.wandb is not None:
            self.wandb.finish()
            self.wandb = None
        self.results.sync(None)

    def _check_training_state(self) -> None:
        for name, tensor in self.model.state_dict().items():
            if tensor.is_floating_point() and not torch.isfinite(tensor).all():
                raise FloatingPointError(f"Nonfinite model tensor: {name}")
        for state in self.optimizer.state.values():
            for name, value in state.items():
                if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                    raise FloatingPointError(f"Nonfinite optimizer tensor: {name}")

    def _save_ckpt(self, name: str, epoch: int, metric: float) -> None:
        self._check_training_state()
        path = self.run_dir / "ckpts" / name
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(
            {
                "epoch": epoch,
                "metric": metric,
                "best_metric": self.best_metric,
                "global_step": self.global_step,
                "label_schema": LABEL_SCHEMA,
                "data_split": self.data_split,
                "slice_sampling": self.slice_sampling,
                "patch_sampling": self.patch_sampling,
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": (self.scheduler.state_dict() if self.scheduler is not None else None),
                "scaler": self.scaler.state_dict() if self.scaler.is_enabled() else None,
                "cfg": OmegaConf.to_container(self.cfg, resolve=True),
            },
            tmp,
        )
        tmp.replace(path)
        log.info("saved checkpoint %s (metric=%.4f)", path, metric)
