"""Track 3 (Models): <= 25,000-parameter architectures for UCI-HAR, WISDM-W, and Edge-IIoTset."""

from __future__ import annotations

from collections.abc import Sequence

from torch import nn

from heterocomp.models.cnn1d import DSCNN1D, CNN1DTwoBlock, count_parameters
from heterocomp.models.mlp import EdgeIIoTMLP, UCIHarMLP

__all__ = [
    "CNN1DTwoBlock",
    "DSCNN1D",
    "EdgeIIoTMLP",
    "UCIHarMLP",
    "build_model",
    "count_parameters",
]


def build_model(
    dataset_name: str,
    *,
    uci_har_hidden_dims: Sequence[int] = (32, 32),
) -> nn.Module:
    """Instantiate the ESP32-S3-feasible <= 25k-parameter model for a target dataset."""
    model: nn.Module
    if dataset_name == "uci_har":
        model = UCIHarMLP(in_features=561, num_classes=6, hidden_dims=uci_har_hidden_dims)
    elif dataset_name == "wisdm":
        model = DSCNN1D(in_channels=8, num_classes=18)
    elif dataset_name == "edge_iiot":
        model = EdgeIIoTMLP(in_features=46, num_classes=15)
    else:
        raise ValueError(f"Unknown dataset_name: {dataset_name!r}")

    n_params = count_parameters(model)
    if n_params > 25000:
        raise ValueError(f"Model for {dataset_name} has {n_params} params (> 25,000 limit)")
    return model
