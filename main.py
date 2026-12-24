from __future__ import annotations

import logging
import os

import hydra
from omegaconf import DictConfig

from src.data.data_loader import build_loaders, build_test_loader, load_data_split
from src.training.optimizer import build_optimizer
from src.training.scheduler import build_scheduler
from src.training.trainer import Trainer
from src.training.utils import get_device, set_seed

log = logging.getLogger(__name__)


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    if cfg.data.mode == "2.5d":
        context = cfg.data.get("context_slices")
        if type(context) is not int or context < 1 or context % 2 == 0:
            raise ValueError("2.5D context_slices must be a positive odd integer (including the target slice).")
    log.info("Starting run %s (model=%s)", cfg.run_name, cfg.model._target_)
    set_seed(cfg.seed)
    model = hydra.utils.instantiate(cfg.model).to(get_device(cfg.get("device", "auto")))
    expected_dims = 3 if cfg.data.mode == "3d" else 2
    expected_context = cfg.data.get("context_slices") if cfg.data.mode == "2.5d" else 1
    if model.spatial_dims != expected_dims or cfg.model.get("context_slices", 1) != expected_context:
        raise ValueError("Select the matching model preset (for example model=unet25d or model=unet3d) and let it set data.mode.")
    log.info("Loading the BraTS case split from %s", cfg.data.root)
    splits = load_data_split(cfg)
    log.info("Preparing train and validation loaders (including slice cache)")
    loaders = build_loaders(cfg, splits)
    loss_fn = hydra.utils.instantiate(cfg.training.loss)
    optimizer = build_optimizer(model, cfg.training.optimizer)
    scheduler = build_scheduler(optimizer, cfg.training.scheduler)
    trainer = Trainer(model, loaders, loss_fn, optimizer, scheduler, cfg)
    try:
        trainer.fit()
        log.info("Preparing the test loader (including slice cache)")
        trainer.test(build_test_loader(cfg, splits))
    finally:
        trainer.close()
    if "COLAB_RELEASE_TAG" in os.environ and cfg.get("reporting", {}).get("publish_pr", True):
        from src.utils.colab import publish_results

        try:
            publish_results(trainer.results.directory, base=str(cfg.get("reporting", {}).get("github_base", "main")))
        except Exception as error:
            log.warning("Training/test completed, but result publication failed: %s. Results remain saved locally/Drive.", error)


if __name__ == "__main__":
    main()
