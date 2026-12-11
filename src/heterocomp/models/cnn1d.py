"""2-block 1D-CNN (<= 25k params) for UCI-HAR and WISDM-P (Spec v3.0 Section 7.3)."""

from __future__ import annotations

import torch
from torch import nn


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class CNN1DTwoBlock(nn.Module):
    """Lightweight 2-block GroupNorm 1D-CNN keeping total parameters <= 25,000."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )
        # Combining avg + max pooling preserves DC posture and oscillatory bursts at 0 extra params
        self.avg_pool = nn.AdaptiveAvgPool1d(2)
        self.max_pool = nn.AdaptiveMaxPool1d(2)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 4, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        feat = self.features(x)
        pooled = torch.cat([self.avg_pool(feat), self.max_pool(feat)], dim=1)
        return self.classifier(pooled)
