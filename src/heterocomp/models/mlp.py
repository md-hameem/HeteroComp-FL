"""MLP 46 -> 128 -> 64 -> 15 (<= 25k params) for Edge-IIoTset (Spec v3.0 Section 7.3)."""

from __future__ import annotations

import torch
from torch import nn


class EdgeIIoTMLP(nn.Module):
    """Compact 3-layer MLP matching Spec v3.0 Edge-IIoTset 46 real features (15,247 params)."""

    def __init__(self, in_features: int = 46, num_classes: int = 15) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_features, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)
