import torch
from torch import nn

from src.models.layers.double_conv_layer import DoubleConv


class DownLayers(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, spatial_dims: int = 2) -> None:
        super().__init__()
        self.pool = nn.MaxPool3d(2) if spatial_dims == 3 else nn.MaxPool2d(2)
        self.conv = DoubleConv(in_channels, out_channels, spatial_dims)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))
