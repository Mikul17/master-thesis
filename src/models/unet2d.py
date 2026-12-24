from __future__ import annotations

import torch
from torch import nn

from src.models.layers.double_conv_layer import DoubleConv
from src.models.layers.unet_down_layer import DownLayers
from src.models.layers.unet_up_layer import UpLayers


class UNet2D(nn.Module):
    spatial_dims = 2

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        base_channels: int = 32,
        depth: int = 4,
        bilinear: bool = True,
        context_slices: int = 1,
    ) -> None:
        super().__init__()
        if type(context_slices) is not int or context_slices < 1:
            raise ValueError("context_slices must be a positive integer")
        in_channels *= context_slices
        dims = self.spatial_dims
        conv = nn.Conv3d if dims == 3 else nn.Conv2d
        if depth < 1:
            raise ValueError("depth must be >= 1")

        self.in_conv = DoubleConv(in_channels, base_channels, dims)

        channels = [base_channels * (2**i) for i in range(depth + 1)]
        self.downs = nn.ModuleList([DownLayers(channels[i], channels[i + 1], dims) for i in range(depth)])
        self.ups = nn.ModuleList(
            [UpLayers(channels[i + 1], channels[i], channels[i], bilinear=bilinear, spatial_dims=dims) for i in reversed(range(depth))]
        )
        self.out_conv = conv(base_channels, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = [self.in_conv(x)]
        for down in self.downs:
            skips.append(down(skips[-1]))
        x = skips[-1]
        for i, up in enumerate(self.ups):
            x = up(x, skips[-2 - i])
        return self.out_conv(x)


class UNet3D(UNet2D):
    spatial_dims = 3
