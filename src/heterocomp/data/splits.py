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
    if len(labels) < num_clients * min_samples_per_client:
        raise ValueError(
            f"Cannot allocate {min_samples_per_client} samples to {num_clients} clients "
            f"with only {len(labels)} total samples"
        )

    rng = np.random.default_rng(seed)
    classes = np.unique(labels)
    best_bins: list[list[int]] | None = None
    best_deficits = num_clients + 1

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

        deficits = sum(1 for b in client_bins if len(b) < min_samples_per_client)
        if deficits == 0:
            return [np.array(sorted(b), dtype=np.int64) for b in client_bins]
        if deficits < best_deficits:
            best_deficits = deficits
            best_bins = client_bins

    # Rebalance only empty/under-minimum clients from the richest donors (e.g. alpha=0.1, N=100, C=6)
    assert best_bins is not None
    for cid in range(num_clients):
        while len(best_bins[cid]) < min_samples_per_client:
            donor = max(range(num_clients), key=lambda k: len(best_bins[k]))
            if len(best_bins[donor]) <= min_samples_per_client:
                raise RuntimeError(
                    f"Failed to satisfy min_samples_per_client={min_samples_per_client} for alpha={alpha}"
                )
            best_bins[cid].append(best_bins[donor].pop())

    return [np.array(sorted(b), dtype=np.int64) for b in best_bins]
