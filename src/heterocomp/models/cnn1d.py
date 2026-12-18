"""Compact depthwise-separable 1D-CNN for WISDM-W and legacy 2-block CNN (<= 25k params)."""

from __future__ import annotations

import torch
from torch import nn


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class DSCNN1D(nn.Module):
    """Compact strided depthwise-separable 1D-CNN for WISDM-W (8 ch x 200, 18 classes; 11,218 params)."""

    def __init__(self, in_channels: int = 8, num_classes: int = 18) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1: 200 -> 100
            nn.Conv1d(
                in_channels, in_channels, kernel_size=7, stride=2, padding=3, groups=in_channels
            ),
            nn.Conv1d(in_channels, 16, kernel_size=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(inplace=True),
            # Block 2: 100 -> 50
            nn.Conv1d(16, 16, kernel_size=5, stride=2, padding=2, groups=16),
            nn.Conv1d(16, 32, kernel_size=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
            # Block 3: 50 -> 25
            nn.Conv1d(32, 32, kernel_size=5, stride=2, padding=2, groups=32),
            nn.Conv1d(32, 48, kernel_size=1),
            nn.GroupNorm(4, 48),
            nn.ReLU(inplace=True),
        )
        in_classifier_dim = 48 * 2 + 2 * in_channels  # GAP(48) + GMP(48) + ch_std + ch_peak
        self.classifier = nn.Sequential(
            nn.Linear(in_classifier_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        ch_std = torch.sqrt(x.var(dim=-1, unbiased=False) + 1e-6)
        ch_peak = x.abs().amax(dim=-1)
        feat = self.features(x)
        gap = feat.mean(dim=-1)
        gmp = feat.amax(dim=-1)
        pooled = torch.cat([gap, gmp, ch_std, ch_peak], dim=1)
        return self.classifier(pooled)


class CNN1DTwoBlock(nn.Module):
    """Legacy 2-block GroupNorm 1D-CNN (retained only for historical diagnostic scripts)."""

    def __init__(
        self,
        in_channels: int,
        num_classes: int,
        include_mean_stat: bool = True,
    ) -> None:
        super().__init__()
        self.include_mean_stat = bool(include_mean_stat)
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
        # Avg + max pooling over GroupNorm features + physical stats ([ch_mean], ch_std, ch_peak)
        self.avg_pool = nn.AdaptiveAvgPool1d(2)
        self.max_pool = nn.AdaptiveMaxPool1d(2)
        n_stat_terms = 3 if self.include_mean_stat else 2
        in_classifier_dim = 64 * 4 + n_stat_terms * in_channels
        self.classifier = nn.Sequential(
            nn.Linear(in_classifier_dim, 44),
            nn.ReLU(inplace=True),
            nn.Linear(44, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        ch_std = torch.sqrt(x.var(dim=-1, unbiased=False) + 1e-6)
        ch_peak = x.abs().amax(dim=-1)
        feat = self.features(x)
        parts = [
            self.avg_pool(feat).flatten(1),
            self.max_pool(feat).flatten(1),
        ]
        if self.include_mean_stat:
            parts.append(x.mean(dim=-1))
        parts.extend([ch_std, ch_peak])
        pooled = torch.cat(parts, dim=1)
        return self.classifier(pooled)
