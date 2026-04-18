from __future__ import annotations

import hydra
from omegaconf import DictConfig

from src.data.datamodule import build_loaders
from src.training.optimizer import build_optimizer
from src.training.scheduler import build_scheduler
from src.training.trainer import Trainer
from src.training.utils import set_seed


@hydra.main(config_path="configs", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    set_seed(cfg.seed)
    model = hydra.utils.instantiate(cfg.model)
    loaders = build_loaders(cfg)
    loss_fn = hydra.utils.instantiate(cfg.training.loss)
    optimizer = build_optimizer(model, cfg.training.optimizer)
    scheduler = build_scheduler(optimizer, cfg.training.scheduler)
    Trainer(model, loaders, loss_fn, optimizer, scheduler, cfg).fit()


if __name__ == "__main__":
    main()
