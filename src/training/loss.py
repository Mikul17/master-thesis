from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def primary_logits(outputs: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor]) -> torch.Tensor:
    if isinstance(outputs, torch.Tensor):
        return outputs

    if not outputs:
        raise ValueError("model outputs must not be empty")

    return outputs[0]


def supervised_loss(
    loss_fn: nn.Module,
    outputs: torch.Tensor | tuple[torch.Tensor, ...] | list[torch.Tensor],
    target: torch.Tensor,
) -> torch.Tensor:
    if isinstance(outputs, torch.Tensor):
        return loss_fn(outputs, target)

    if not outputs:
        raise ValueError("model outputs must not be empty")

    if any(output.shape != target.shape for output in outputs):
        raise ValueError("all deep-supervision outputs must match the target shape")

    return torch.stack([loss_fn(output, target) for output in outputs]).mean()


class DiceBCELoss(nn.Module):
    """
    Combined Dice Loss with Binary Cross Entropy

    Let p = sigmoid(logits) and y = target.

    Dice = (2 * sum(p * y) + smooth) / (sum(p) + sum(y) + smooth)
    BCE = -mean(y * log(p) + (1 - y) * log(1 - p))
    Loss = weight_bce * BCE + weight_dice * (1 - mean(Dice))

    Each Dice sum runs over the spatial dimensions of one sample and channel.
    The final Dice mean runs over samples and channels. BCE averages all elements.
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
        if logits.dtype in (torch.float16, torch.bfloat16):
            logits = logits.float()
        if target.dtype in (torch.float16, torch.bfloat16):
            target = target.float()
        bce = F.binary_cross_entropy_with_logits(logits, target)

        probs = torch.sigmoid(logits)
        dims = tuple(range(2, probs.ndim))  # spatial dims
        intersection = (probs * target).sum(dim=dims)
        cardinality = probs.sum(dim=dims) + target.sum(dim=dims)
        dice = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)
        dice_loss = 1.0 - dice.mean()

        return self.weight_bce * bce + self.weight_dice * dice_loss
