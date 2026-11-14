from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from src.models.layers.unetplusplus_layers import UNetPlusPlusConv, UNetPlusPlusUp

# Architecture reference (independent 2D adaptation, not vendored code):
# Repository: https://github.com/MrGiovanni/UNetPlusPlus
# Commit: e9153d4243e7bb67880c380ce803b176c81476f1
# Files: pytorch/nnunet/network_architecture/generic_UNetPlusPlus.py and
#        pytorch/nnunet/training/network_training/nnUNetPlusPlusTrainerV2.py
# Framework: PyTorch. Reference files carry Apache-2.0 headers; the repository
# root LICENSE separately states ASU academic/non-commercial research terms.
# Variant: nested dense UNet++, convolutional down/up-sampling, two convolutions
# per node, InstanceNorm + LeakyReLU(0.01), He initialization, no dropout.
# Generalize the reference's five-stage forward to configurable depth. Defaults
# use depth=4, base=32, uncapped widths and 4->3 channels to match our baselines.
# Deep supervision: one 1x1 head per top-row decoder node, deepest output first.
# Train with mean Dice+BCE across ALL heads; evaluate the deepest head only.
# Unlike the reference loss file's commented-out accumulation, all heads learn.
# Return logits for overlapping WT/TC/ET regions; sigmoid belongs to loss/metrics.
# Pad/crop non-divisible 2D inputs outside the network. No nnU-Net/3D dependency.


class UNetPlusPlus2D(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        base_channels: int = 32,
        depth: int = 4,
        deep_supervision: bool = True,
        normalization: str = "instance",
        max_channels: int | None = None,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")
        if min(in_channels, out_channels, base_channels) < 1:
            raise ValueError("channel counts must be >= 1")
        if max_channels is not None and max_channels < base_channels:
            raise ValueError("max_channels must be >= base_channels")

        self.in_channels = in_channels
        self.depth = depth
        self.deep_supervision = deep_supervision
        self.normalization = normalization
        self.min_size = 2**depth
        channels = [base_channels * (2**i) for i in range(depth + 1)]
        if max_channels is not None:
            channels = [min(width, max_channels) for width in channels]
        self.in_conv = UNetPlusPlusConv(in_channels, channels[0], normalization=normalization)
        self.downs = nn.ModuleList(
            [UNetPlusPlusConv(channels[i], channels[i + 1], stride=2, normalization=normalization) for i in range(depth)]
        )

        self.nested_ups = nn.ModuleDict(
            {
                f"x_{i}_{j}": UNetPlusPlusUp(channels[i + 1], channels[i], j, normalization=normalization)
                for j in range(1, depth + 1)
                for i in range(depth - j + 1)
            }
        )
        self.seg_heads = nn.ModuleList([nn.Conv2d(channels[0], out_channels, kernel_size=1, bias=False) for _ in range(depth)])
        self.apply(self._initialize_weights)

    @staticmethod
    def _initialize_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d | nn.ConvTranspose2d):
            nn.init.kaiming_normal_(module.weight, a=1e-2)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"expected input shape (N, {self.in_channels}, H, W)")
        if min(x.shape[2:]) < self.min_size:
            raise ValueError(f"input spatial dimensions must be >= {self.min_size}")

        height, width = x.shape[2:]
        pad_h, pad_w = -height % self.min_size, -width % self.min_size

        if self.normalization == "instance" and ((height + pad_h) // self.min_size) * ((width + pad_w) // self.min_size) <= 1:
            raise ValueError("InstanceNorm requires more than one spatial element at the bottleneck")

        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        nodes = {(0, 0): self.in_conv(x)}
        for i, down in enumerate(self.downs, start=1):
            nodes[i, 0] = down(nodes[i - 1, 0])

        for j in range(1, self.depth + 1):
            for i in range(self.depth - j + 1):
                dense_skip = torch.cat([nodes[i, k] for k in range(j)], dim=1)
                nodes[i, j] = self.nested_ups[f"x_{i}_{j}"](nodes[i + 1, j - 1], dense_skip)

        if self.deep_supervision:
            return tuple(self.seg_heads[j - 1](nodes[0, j])[..., :height, :width] for j in reversed(range(1, self.depth + 1)))
        return self.seg_heads[-1](nodes[0, self.depth])[..., :height, :width]
