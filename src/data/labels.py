from __future__ import annotations

import torch

LABEL_SCHEMA = "brats2023-regions-v1"
_REGION_LABELS = (
    ("WT", (1, 2, 3)),
    ("TC", (1, 3)),
    ("ET", (3,)),
)
CHANNEL_NAMES = tuple(name for name, _ in _REGION_LABELS)


def to_brats_regions(label: torch.Tensor) -> torch.Tensor:
    mask = label.squeeze(0)
    return torch.stack([torch.isin(mask, mask.new_tensor(ids)) for _, ids in _REGION_LABELS])
