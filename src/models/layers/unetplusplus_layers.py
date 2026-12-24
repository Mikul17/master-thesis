import torch
from torch import nn


class UNetPlusPlusConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1, normalization: str = "instance", spatial_dims: int = 2) -> None:
        super().__init__()
        norm: type[nn.Module]
        if normalization == "instance":
            norm = nn.InstanceNorm3d if spatial_dims == 3 else nn.InstanceNorm2d
        elif normalization == "batch":
            norm = nn.BatchNorm3d if spatial_dims == 3 else nn.BatchNorm2d
        else:
            raise ValueError("normalization must be 'instance' or 'batch'")
        conv = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        self.block = nn.Sequential(
            conv(in_channels, out_channels, 3, stride=stride, padding=1, bias=True),
            norm(out_channels, eps=1e-5, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
            conv(out_channels, out_channels, 3, padding=1, bias=True),
            norm(out_channels, eps=1e-5, affine=True),
            nn.LeakyReLU(negative_slope=1e-2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UNetPlusPlusUp(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, skip_count: int, normalization: str = "instance", spatial_dims: int = 2) -> None:
        super().__init__()
        transpose = nn.ConvTranspose3d if spatial_dims == 3 else nn.ConvTranspose2d
        self.up = transpose(in_channels, out_channels, kernel_size=2, stride=2, bias=False)
        self.conv = UNetPlusPlusConv((skip_count + 1) * out_channels, out_channels, normalization=normalization, spatial_dims=spatial_dims)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        return self.conv(torch.cat([skip, self.up(x)], dim=1))
