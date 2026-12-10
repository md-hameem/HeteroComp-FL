"""Leakage-free subject splits, Edge-IIoTset column check, and Track B Dirichlet partitioner."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def inspect_edge_iiot_ordering(columns: Sequence[str], labels: Sequence[str | int]) -> dict[str, object]:
    """Check whether Edge-IIoTset CSV has timestamps or is sorted by Attack_type (Spec v3.0 Sec 3)."""
    has_timestamp = "frame.time" in columns
    transitions = sum(1 for a, b in zip(labels, labels[1:], strict=False) if a != b)
    n_unique = len(set(labels))
    is_sorted_by_label = len(labels) > n_unique and transitions <= max(1, n_unique - 1)
    recommended_split = (
        "temporal_session_chunks" if has_timestamp and not is_sorted_by_label else "stratified_session_chunks"
    )
    return {
        "has_frame_time": has_timestamp,
        "label_transitions": transitions,
        "is_sorted_by_label": is_sorted_by_label,
        "recommended_split": recommended_split,
    }


def dirichlet_partition(
    labels: np.ndarray,
    num_clients: int,
    alpha: float,
    seed: int,
    min_samples_per_client: int = 1,
) -> list[np.ndarray]:
    """Partition held-in training indices into `num_clients` Dirichlet(alpha) shards."""
    rng = np.random.default_rng(seed)
    classes = np.unique(labels)

    for _ in range(100):
        client_bins: list[list[int]] = [[] for _ in range(num_clients)]
        for cls in classes:
            cls_idx = np.where(labels == cls)[0]
            rng.shuffle(cls_idx)
            probs = rng.dirichlet(np.full(num_clients, alpha))
            counts = rng.multinomial(len(cls_idx), probs)
            offset = 0
            for cid, cnt in enumerate(counts):
                if cnt > 0:
                    client_bins[cid].extend(cls_idx[offset : offset + cnt].tolist())
                    offset += cnt

        if all(len(b) >= min_samples_per_client for b in client_bins):
            return [np.array(sorted(b), dtype=np.int64) for b in client_bins]

    raise RuntimeError(
        f"Failed to satisfy min_samples_per_client={min_samples_per_client} for alpha={alpha}"
    )
