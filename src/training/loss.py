from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class DiceBCELoss(nn.Module):
    """Combined soft-Dice + BCE-with-logits for multi-label segmentation.

    Dice is computed per-channel then averaged.
    """

    def __init__(
        self,
        weight_dice: float = 1.0,
        weight_bce: float = 1.0,
        smooth: float = 1.0,
    ) -> None:
        super().__init__()
        self.weight_dice = weight_dice
        self.weight_bce = weight_bce
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target)

        probs = torch.sigmoid(logits)
        dims = tuple(range(2, probs.ndim))  # spatial dims
        intersection = (probs * target).sum(dim=dims)
        cardinality = probs.sum(dim=dims) + target.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1.0 - dice.mean()

        return self.weight_bce * bce + self.weight_dice * dice_loss
