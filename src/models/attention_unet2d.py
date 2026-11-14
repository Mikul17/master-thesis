from __future__ import annotations

import torch
from torch import nn

from src.models.layers.attention_gate import AttentionGate
from src.models.layers.double_conv_layer import DoubleConv
from src.models.layers.unet_down_layer import DownLayers
from src.models.layers.unet_up_layer import UpLayers


class AttentionUNet2D(nn.Module):
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        base_channels: int = 32,
        depth: int = 4,
        bilinear: bool = True,
    ) -> None:
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1")
        if min(in_channels, out_channels, base_channels) < 1:
            raise ValueError("channel counts must be >= 1")

        self.in_channels = in_channels
        self.min_size = 2**depth
        channels = [base_channels * (2**i) for i in range(depth + 1)]
        self.in_conv = DoubleConv(in_channels, base_channels)
        self.downs = nn.ModuleList([DownLayers(channels[i], channels[i + 1]) for i in range(depth)])
        self.attention_gates = nn.ModuleList(
            [AttentionGate(channels[i + 1], channels[i], max(1, channels[i] // 2)) for i in reversed(range(depth))]
        )
        self.ups = nn.ModuleList([UpLayers(channels[i + 1], channels[i], channels[i], bilinear=bilinear) for i in reversed(range(depth))])
        self.out_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.in_channels:
            raise ValueError(f"expected input shape (N, {self.in_channels}, H, W)")
        if min(x.shape[2:]) < self.min_size:
            raise ValueError(f"input spatial dimensions must be >= {self.min_size}")

        skips = [self.in_conv(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))
        x = skips[-1]
        for i, (attention, up) in enumerate(zip(self.attention_gates, self.ups, strict=True)):
            skip = attention(x, skips[-2 - i])
            x = up(x, skip)
        return self.out_conv(x)
