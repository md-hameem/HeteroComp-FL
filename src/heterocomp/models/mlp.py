"""MLP architectures (<= 25k params) for Edge-IIoTset and UCI-HAR."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import nn


class UCIHarMLP(nn.Module):
    """Compact 3-layer Linear+ReLU MLP for UCI-HAR 561 tabular features (19,238 params)."""

    def __init__(
        self,
        in_features: int = 561,
        num_classes: int = 6,
        hidden_dims: Sequence[int] = (32, 32),
    ) -> None:
        super().__init__()
        dims = [int(in_features), *[int(h) for h in hidden_dims]]
        layers: list[nn.Module] = []
        for in_d, out_d in zip(dims[:-1], dims[1:], strict=True):
            layers.append(nn.Linear(in_d, out_d))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Linear(dims[-1], int(num_classes)))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim > 2:
            x = x.reshape(x.shape[0], -1)
        return self.net(x)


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
