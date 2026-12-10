"""Exact wire-bit accounting and list-vs-bitmask crossover (Spec v3.0 Sections 3 & 5.1-5.2)."""

from __future__ import annotations

import math

HEADER_BITS = 48 * 8  # 384 bits
SCALE_BITS = 32
GUARD_BITS = 32
NO_UPDATE_WIRE_BITS = HEADER_BITS + 1  # 385 bits


def index_bit_width(d: int) -> int:
    """Bit width per coordinate index: ceil(log2(d))."""
    if d <= 1:
        return 1
    return math.ceil(math.log2(d))


def payload_index_bits(k: int, b: int, d: int) -> int:
    """N_i^idx(k, b) = min(k * w_idx, d) + k * b."""
    if k <= 0:
        return 0
    w_idx = index_bit_width(d)
    return min(k * w_idx, d) + k * b


def total_wire_bits(k: int, b: int, d: int, guard_triggered: bool = False) -> int:
    """Total transmitted bits including header, scale A_i, and optional scalar guard."""
    return (
        payload_index_bits(k, b, d)
        + HEADER_BITS
        + SCALE_BITS
        + (GUARD_BITS if guard_triggered else 0)
    )


def max_feasible_k(b_max: int, b: int, d: int) -> int:
    """Exact maximum feasible Top-k coordinates for bit width b under payload budget B_i^max."""
    if b_max <= 0 or d <= 0 or b <= 0:
        return 0

    w_idx = index_bit_width(d)
    k_list = min(d // w_idx, b_max // (w_idx + b))
    if b_max > d:
        k_mask = min(d, (b_max - d) // b)
    else:
        k_mask = 0
    return max(k_list, k_mask)
