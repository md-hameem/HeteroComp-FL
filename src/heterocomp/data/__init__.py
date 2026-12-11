"""Track 3 (Data): Leakage-free dataset loading, splitting, and Track A/B partitioning."""

from heterocomp.data.loaders import (
    DatasetBundle,
    build_track_clients,
    load_dataset_bundle,
    resolve_dataset_dir,
)
from heterocomp.data.splits import dirichlet_partition, inspect_edge_iiot_ordering

__all__ = [
    "DatasetBundle",
    "build_track_clients",
    "dirichlet_partition",
    "inspect_edge_iiot_ordering",
    "load_dataset_bundle",
    "resolve_dataset_dir",
]
