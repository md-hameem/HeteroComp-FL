"""2-block 1D-CNN (<= 25k params) for UCI-HAR and WISDM-P (Spec v3.0 Section 7.3)."""

from __future__ import annotations

import torch
from torch import nn


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class CNN1DTwoBlock(nn.Module):
    """Lightweight 2-block GroupNorm 1D-CNN with physical amplitude stats (<= 25,000 params)."""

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
