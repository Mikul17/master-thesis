import torch
from torch import nn
from torch.nn import functional as F

from src.models.layers.double_conv_layer import DoubleConv


class UpLayers(nn.Module):
    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        bilinear: bool = True,
        spatial_dims: int = 2,
    ) -> None:
        super().__init__()
        self.up: nn.Module
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="trilinear" if spatial_dims == 3 else "bilinear", align_corners=False)
            up_out = in_channels
        else:
            transpose = nn.ConvTranspose3d if spatial_dims == 3 else nn.ConvTranspose2d
            self.up = transpose(in_channels, in_channels // 2, kernel_size=2, stride=2)
            up_out = in_channels // 2
        self.conv = DoubleConv(up_out + skip_channels, out_channels, spatial_dims)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Pad if spatial dims differ by 1 (odd input sizes).
        padding: list[int] = []
        for target, actual in zip(reversed(skip.shape[2:]), reversed(x.shape[2:]), strict=True):
            diff = target - actual
            padding.extend((diff // 2, diff - diff // 2))
        if any(padding):
            x = F.pad(x, padding)
        return self.conv(torch.cat([skip, x], dim=1))
