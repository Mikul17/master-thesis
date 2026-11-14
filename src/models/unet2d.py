from __future__ import annotations

import torch
from torch import nn

from src.models.layers.double_conv_layer import DoubleConv
from src.models.layers.unet_down_layer import DownLayers
from src.models.layers.unet_up_layer import UpLayers


class UNet2D(nn.Module):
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

        self.in_conv = DoubleConv(in_channels, base_channels)

        channels = [base_channels * (2**i) for i in range(depth + 1)]
        self.downs = nn.ModuleList([DownLayers(channels[i], channels[i + 1]) for i in range(depth)])
        self.ups = nn.ModuleList([UpLayers(channels[i + 1], channels[i], channels[i], bilinear=bilinear) for i in reversed(range(depth))])
        self.out_conv = nn.Conv2d(base_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [self.in_conv(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))
        x = skips[-1]
        for i, up in enumerate(self.ups):
            x = up(x, skips[-2 - i])
        return self.out_conv(x)
