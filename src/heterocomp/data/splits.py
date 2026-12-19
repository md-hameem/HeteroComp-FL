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


def rc_non_iid_partition(
    labels: np.ndarray,
    tier_names: Sequence[str],
    alpha: float,
    seed: int,
    tier1_name: str = "tier1_esp32s3",
    tier1_skew_power: float = 3.0,
    min_samples_per_client: int = 1,
) -> list[np.ndarray]:
    """Partition training indices so Tier-1 clients hold skewed minority/rare-class shards.

    Classes are ranked by global training count (rarest first). The rarer half of
    classes receives ``alpha * tier1_skew_power`` Dirichlet concentration on Tier-1
    clients and ``alpha / tier1_skew_power`` on non-Tier-1 clients (reversed for
    the more frequent half), inducing resource-correlated label skew while
    preserving ``alpha`` within-tier heterogeneity.
    """
    num_clients = len(tier_names)
    if num_clients <= 0:
        raise ValueError("tier_names must be non-empty")
    if len(labels) < num_clients * min_samples_per_client:
        raise ValueError(
            f"Cannot allocate {min_samples_per_client} samples to {num_clients} clients "
            f"with only {len(labels)} total samples"
        )
    if tier1_skew_power <= 0.0:
        raise ValueError(f"tier1_skew_power must be > 0, got {tier1_skew_power}")

    rng = np.random.default_rng(seed)
    classes, counts_per_cls = np.unique(labels, return_counts=True)
    order = sorted(range(len(classes)), key=lambda idx: (int(counts_per_cls[idx]), int(classes[idx])))
    n_rare = max(1, len(order) // 2)
    tier1_favored = {int(classes[idx]) for idx in order[:n_rare]}

    is_tier1 = np.array([name == tier1_name for name in tier_names], dtype=bool)
    has_mixed_tiers = bool(is_tier1.any() and (~is_tier1).any())

    def _conc_for_class(cls_val: int) -> np.ndarray:
        if not has_mixed_tiers or len(classes) <= 1:
            return np.full(num_clients, float(alpha), dtype=np.float64)
        favored_t1 = cls_val in tier1_favored
        conc = np.empty(num_clients, dtype=np.float64)
        if favored_t1:
            conc[is_tier1] = float(alpha) * float(tier1_skew_power)
            conc[~is_tier1] = float(alpha) / float(tier1_skew_power)
        else:
            conc[is_tier1] = float(alpha) / float(tier1_skew_power)
            conc[~is_tier1] = float(alpha) * float(tier1_skew_power)
        return np.maximum(conc, 1e-4)

    best_bins: list[list[int]] | None = None
    best_deficits = num_clients + 1

    for _ in range(100):
        client_bins: list[list[int]] = [[] for _ in range(num_clients)]
        for cls in classes:
            cls_idx = np.where(labels == cls)[0]
            rng.shuffle(cls_idx)
            probs = rng.dirichlet(_conc_for_class(int(cls)))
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

    assert best_bins is not None
    for cid in range(num_clients):
        while len(best_bins[cid]) < min_samples_per_client:
            same_tier = [k for k in range(num_clients) if is_tier1[k] == is_tier1[cid]]
            pool = same_tier if same_tier else list(range(num_clients))
            donor = max(pool, key=lambda k: len(best_bins[k]))
            if len(best_bins[donor]) <= min_samples_per_client:
                donor = max(range(num_clients), key=lambda k: len(best_bins[k]))
            if len(best_bins[donor]) <= min_samples_per_client:
                raise RuntimeError(
                    f"Failed to satisfy min_samples_per_client={min_samples_per_client} for alpha={alpha}"
                )
            best_bins[cid].append(best_bins[donor].pop())

    return [np.array(sorted(b), dtype=np.int64) for b in best_bins]
