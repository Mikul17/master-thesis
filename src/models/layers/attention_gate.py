import torch
from torch import nn
from torch.nn import functional as F


class AttentionGate(nn.Module):
    def __init__(self, gate_channels: int, skip_channels: int, inter_channels: int, spatial_dims: int = 2) -> None:
        super().__init__()
        conv = nn.Conv3d if spatial_dims == 3 else nn.Conv2d
        self.interpolation = "trilinear" if spatial_dims == 3 else "bilinear"
        self.skip_projection = conv(skip_channels, inter_channels, kernel_size=2, stride=2, bias=False)
        self.gate_projection = conv(gate_channels, inter_channels, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.psi = conv(inter_channels, 1, kernel_size=1)

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        skip_features = self.skip_projection(skip)
        gate_features = self.gate_projection(gate)
        if gate_features.shape[2:] != skip_features.shape[2:]:
            gate_features = F.interpolate(gate_features, size=skip_features.shape[2:], mode=self.interpolation, align_corners=False)
        coefficients = torch.sigmoid(self.psi(self.relu(skip_features + gate_features)))
        coefficients = F.interpolate(coefficients, size=skip.shape[2:], mode=self.interpolation, align_corners=False)
        return skip * coefficients
