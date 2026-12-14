"""Exact wire-bit accounting, bitmask crossover, and lossless Golomb-Rice index codec."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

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
    k_mask = min(d, (b_max - d) // b) if b_max > d else 0
    return max(k_list, k_mask)


def golomb_rice_param_p(k: int, d: int) -> int:
    """Optimal Golomb-Rice power p such that m = 2^floor(log2(0.69 * d / k))."""
    if k <= 0 or d <= 0:
        return 0
    ratio = max(1.0, (0.69 * float(d)) / float(k))
    return max(0, int(math.floor(math.log2(ratio))))


def _normalize_sorted_indices(sorted_idx: np.ndarray | Sequence[int], d: int) -> np.ndarray:
    arr = np.asarray(sorted_idx, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        return arr
    if arr.size > 1 and bool(np.any(arr[1:] <= arr[:-1])):
        arr = np.unique(arr)
    if arr[0] < 0 or arr[-1] >= d:
        raise ValueError(f"Indices out of range [0, {d}): min={arr[0]}, max={arr[-1]}")
    return arr


def _index_deltas(sorted_arr: np.ndarray) -> np.ndarray:
    deltas = np.empty_like(sorted_arr, dtype=np.int64)
    deltas[0] = sorted_arr[0]
    if sorted_arr.size > 1:
        deltas[1:] = sorted_arr[1:] - sorted_arr[:-1] - 1
    return deltas


def golomb_rice_index_bits(sorted_idx: np.ndarray | Sequence[int], d: int) -> int:
    """Exact Golomb-Rice bit count for sorted gap deltas with m = 2^floor(log2(0.69 * d / k))."""
    arr = _normalize_sorted_indices(sorted_idx, d)
    k = int(arr.size)
    if k <= 0 or k >= d:
        return 0
    p = golomb_rice_param_p(k, d)
    deltas = _index_deltas(arr)
    quotients = deltas >> p
    return int(np.sum(quotients) + k * (p + 1))


def golomb_rice_encode_indices(sorted_idx: np.ndarray | Sequence[int], d: int) -> tuple[bytes, int]:
    """Losslessly pack sorted coordinate indices into a Golomb-Rice bitstream (bytes, n_bits)."""
    arr = _normalize_sorted_indices(sorted_idx, d)
    k = int(arr.size)
    if k <= 0 or k >= d:
        return b"", 0
    p = golomb_rice_param_p(k, d)
    mask = (1 << p) - 1
    deltas = _index_deltas(arr)

    buf = bytearray()
    cur_byte = 0
    cur_bits = 0
    total_bits = 0

    def _push_bit(bit: int) -> None:
        nonlocal cur_byte, cur_bits, total_bits
        cur_byte = (cur_byte << 1) | (bit & 1)
        cur_bits += 1
        total_bits += 1
        if cur_bits == 8:
            buf.append(cur_byte)
            cur_byte = 0
            cur_bits = 0

    for delta_val in deltas.tolist():
        q = delta_val >> p
        r = delta_val & mask
        for _ in range(q):
            _push_bit(1)
        _push_bit(0)
        for shift in range(p - 1, -1, -1):
            _push_bit((r >> shift) & 1)

    if cur_bits > 0:
        buf.append(cur_byte << (8 - cur_bits))
    return bytes(buf), total_bits


def golomb_rice_decode_indices(payload: bytes, k: int, d: int) -> np.ndarray:
    """Decode exact ascending coordinate indices from a Golomb-Rice bitstream."""
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    if k >= d:
        return np.arange(d, dtype=np.int64)
    p = golomb_rice_param_p(k, d)
    total_avail_bits = len(payload) * 8
    bit_pos = 0

    def _pop_bit() -> int:
        nonlocal bit_pos
        if bit_pos >= total_avail_bits:
            raise ValueError("Truncated Golomb-Rice bitstream")
        b = (payload[bit_pos >> 3] >> (7 - (bit_pos & 7))) & 1
        bit_pos += 1
        return b

    out = np.empty(k, dtype=np.int64)
    prev = -1
    for j in range(k):
        q = 0
        while _pop_bit() == 1:
            q += 1
        r = 0
        for _ in range(p):
            r = (r << 1) | _pop_bit()
        delta_val = (q << p) | r
        idx_val = delta_val if j == 0 else prev + 1 + delta_val
        out[j] = idx_val
        prev = idx_val
    return out


def actual_sparse_wire_bits(
    sorted_idx: np.ndarray | Sequence[int],
    b: int,
    d: int,
    guard_triggered: bool = False,
    extra_scale_bits: int = 0,
    precomputed_gr_bits: int | None = None,
) -> int:
    """Exact total wire bits for sparse indices using min(golomb_bits, d_bitmask) + values + headers."""
    k = len(sorted_idx)
    if k <= 0:
        return NO_UPDATE_WIRE_BITS
    if k >= d:
        idx_bits = 0
    else:
        gr_bits = (
            precomputed_gr_bits
            if precomputed_gr_bits is not None
            else golomb_rice_index_bits(sorted_idx, d)
        )
        idx_bits = min(gr_bits, d)
    return (
        idx_bits
        + k * b
        + HEADER_BITS
        + SCALE_BITS
        + extra_scale_bits
        + (GUARD_BITS if guard_triggered else 0)
    )


def dense_wire_bits(
    b: int,
    d: int,
    guard_triggered: bool = False,
    extra_scale_bits: int = 0,
) -> int:
    """Exact total wire bits for dense d-coordinate quantization + header + scales + guard."""
    return (
        d * b
        + HEADER_BITS
        + SCALE_BITS
        + extra_scale_bits
        + (GUARD_BITS if guard_triggered else 0)
    )
