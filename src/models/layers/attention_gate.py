import torch
from torch import nn
from torch.nn import functional as F


class AttentionGate(nn.Module):
    def __init__(self, gate_channels: int, skip_channels: int, inter_channels: int) -> None:
        super().__init__()
        self.skip_projection = nn.Conv2d(skip_channels, inter_channels, kernel_size=2, stride=2, bias=False)
        self.gate_projection = nn.Conv2d(gate_channels, inter_channels, kernel_size=1)
        self.relu = nn.ReLU(inplace=True)
        self.psi = nn.Conv2d(inter_channels, 1, kernel_size=1)

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        skip_features = self.skip_projection(skip)
        gate_features = self.gate_projection(gate)
        if gate_features.shape[2:] != skip_features.shape[2:]:
            gate_features = F.interpolate(gate_features, size=skip_features.shape[2:], mode="bilinear", align_corners=False)
        coefficients = torch.sigmoid(self.psi(self.relu(skip_features + gate_features)))
        coefficients = F.interpolate(coefficients, size=skip.shape[2:], mode="bilinear", align_corners=False)
        return skip * coefficients
