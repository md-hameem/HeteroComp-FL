"""Track 3 (Models): <= 25,000-parameter architectures for UCI-HAR, WISDM-P, and Edge-IIoTset."""

from torch import nn

from heterocomp.models.cnn1d import CNN1DTwoBlock, count_parameters
from heterocomp.models.mlp import EdgeIIoTMLP

__all__ = ["CNN1DTwoBlock", "EdgeIIoTMLP", "build_model", "count_parameters"]


def build_model(dataset_name: str) -> nn.Module:
    """Instantiate the Spec v3.0 <= 25k-parameter model for a target dataset."""
    model: nn.Module
    if dataset_name == "uci_har":
        model = CNN1DTwoBlock(in_channels=1, num_classes=6, include_mean_stat=True)
    elif dataset_name == "wisdm":
        model = CNN1DTwoBlock(in_channels=8, num_classes=18, include_mean_stat=False)
    elif dataset_name == "edge_iiot":
        model = EdgeIIoTMLP(in_features=46, num_classes=15)
    else:
        raise ValueError(f"Unknown dataset_name: {dataset_name!r}")

    n_params = count_parameters(model)
    if n_params > 25000:
        raise ValueError(f"Model for {dataset_name} has {n_params} params (> 25,000 limit)")
    return model
