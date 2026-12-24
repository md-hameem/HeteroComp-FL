"""Quantizers: mid-tread uniform (4/8-bit), Dual-Init 1-step Lloyd-Max (2-bit), & 1-bit sign."""

from __future__ import annotations

import math

import numpy as np
import torch


def uniform_quantize_sparse(
    values: torch.Tensor,
    bit_width: int,
    clip_percentile: float = 99.9,
    precomputed_clip_a: float | torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    """Zero-centered symmetric mid-tread quantization with exact 0.0 level and O(d) clipping."""
    if bit_width < 2:
        raise ValueError(f"bit_width must be >= 2, got {bit_width}")
    if values.numel() == 0:
        return values.clone(), 0.0

    if precomputed_clip_a is not None:
        clip_a = (
            float(precomputed_clip_a.item())
            if isinstance(precomputed_clip_a, torch.Tensor)
            else float(precomputed_clip_a)
        )
    else:
        flat_abs = values.abs().reshape(-1).float()
        n = flat_abs.numel()
        if clip_percentile >= 100.0:
            clip_a = float(flat_abs.max().item())
        elif clip_percentile <= 0.0:
            clip_a = float(flat_abs.min().item())
        else:
            k_pos = max(1, min(n, int(math.ceil((clip_percentile / 100.0) * n))))
            clip_a = float(torch.kthvalue(flat_abs, k_pos).values.item())

    if clip_a <= 1e-12:
        return torch.zeros_like(values), 0.0

    # Zero-centered mid-tread symmetric levels: {-half_levels, ..., 0, ..., +half_levels}
    half_levels = float((1 << (bit_width - 1)) - 1)
    step = clip_a / half_levels
    clipped = torch.clamp(values, -clip_a, clip_a)
    q_int = torch.round(clipped / step)
    dequant = q_int * step
    return dequant, clip_a


def _lloyd_max_1step_pair(
    abs_vals: np.ndarray,
    c1_init: float,
    c2_init: float,
) -> tuple[float, float, np.ndarray, float]:
    if c1_init > c2_init:
        c1_init, c2_init = c2_init, c1_init
    thresh0 = 0.5 * (c1_init + c2_init)
    m1 = abs_vals <= thresh0
    m2 = ~m1
    c1 = float(abs_vals[m1].mean()) if bool(m1.any()) else c1_init
    c2 = float(abs_vals[m2].mean()) if bool(m2.any()) else c2_init
    if c1 > c2:
        c1, c2 = c2, c1
    thresh1 = 0.5 * (c1 + c2)
    q_mag = np.where(abs_vals <= thresh1, c1, c2).astype(np.float32, copy=False)
    diff = abs_vals - q_mag
    err = float(np.dot(diff, diff))
    return c1, c2, q_mag, err


def dual_init_2bit_quantize_np(
    values: np.ndarray,
) -> tuple[np.ndarray, float, float]:
    """Symmetric zero-deadzone-free Dual-Init 1-step Lloyd-Max 2-bit quantizer ({-c2,-c1,+c1,+c2}).

    Uses ``M = max(|v|)`` directly (never percentile-clipped) so heavy-tailed single spikes
    satisfy Proposition 1 contraction guarantees.
    """
    vals = np.asarray(values, dtype=np.float32)
    if vals.size == 0:
        return vals.copy(), 0.0, 0.0
    abs_vals = np.abs(vals)
    max_a = float(abs_vals.max())
    if max_a <= 1e-12:
        return np.zeros_like(vals, dtype=np.float32), 0.0, 0.0

    # Init A: uniform max-magnitude span; Init B: mean/std heavy-tail split
    mean_a = float(abs_vals.mean())
    std_a = float(abs_vals.std())
    cand_a = _lloyd_max_1step_pair(abs_vals, 0.25 * max_a, 0.75 * max_a)
    cand_b = _lloyd_max_1step_pair(
        abs_vals,
        max(1e-12, 0.5 * mean_a),
        min(max_a, mean_a + 1.5 * std_a),
    )
    c1, c2, q_mag, _ = cand_a if cand_a[3] <= cand_b[3] else cand_b
    q_out = np.where(vals >= 0.0, q_mag, -q_mag).astype(np.float32, copy=False)
    return q_out, float(c1), float(c2)


def clipped_symmetric_2bit_quantize_np(
    values: np.ndarray,
    clip_percentile: float = 99.9,
    clip_threshold: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """99.9%-quantile clipped Dual-Init 2-bit quantizer (Proposition 1 control).

    Mirrors :func:`dual_init_2bit_quantize_np` but clips magnitudes symmetrically
    before fitting the two-level magnitude codebook, replacing the unclipped
    ``M = max(|v|)`` range used by the canonical controller.

    - If ``clip_threshold`` is provided (e.g., the full-vector 99.9% quantile computed
      over ``|r_np|`` by :class:`UnifiedRDController`), magnitudes are clipped at
      ``clip_threshold``.
    - Otherwise, uses linear-interpolated ``np.quantile(|values|, clip_percentile/100)``
      so clipping remains strictly active even on sparse Top-k subsets with ``k <= 1000``
      (fixing the prior ``ceil(0.999 * k) == k`` silent no-op bug).
    """
    vals = np.asarray(values, dtype=np.float32)
    if vals.size == 0:
        return vals.copy(), 0.0, 0.0
    abs_vals = np.abs(vals)
    if clip_threshold is not None:
        clip_a = float(clip_threshold)
    elif clip_percentile >= 100.0 or vals.size == 1:
        clip_a = float(abs_vals.max())
    else:
        clip_a = float(np.quantile(abs_vals.astype(np.float64), clip_percentile / 100.0))
    if clip_a <= 1e-12:
        return np.zeros_like(vals, dtype=np.float32), 0.0, 0.0
    clipped = np.clip(vals, -clip_a, clip_a)
    return dual_init_2bit_quantize_np(clipped)


def scaled_sign_1bit_quantize_np(values: np.ndarray) -> tuple[np.ndarray, float]:
    """L2-optimal 1-bit scaled-sign quantizer (1 bit/coord + 32-bit L1 scale)."""
    vals = np.asarray(values, dtype=np.float32)
    if vals.size == 0:
        return vals.copy(), 0.0
    mu = float(np.mean(np.abs(vals)))
    if mu <= 1e-12:
        return np.zeros_like(vals, dtype=np.float32), 0.0
    q_out = np.where(vals >= 0.0, np.float32(mu), np.float32(-mu)).astype(np.float32, copy=False)
    return q_out, mu


def quantize_model_symmetric_int8(src_model: torch.nn.Module, dst_model: torch.nn.Module) -> None:
    """Copy per-tensor symmetric 8-bit mid-tread quantized weights from ``src_model`` into ``dst_model``."""
    with torch.no_grad():
        for sp, dp in zip(src_model.parameters(), dst_model.parameters(), strict=True):
            q_tensor, _ = uniform_quantize_sparse(
                sp.detach(),
                bit_width=8,
                clip_percentile=100.0,
            )
            dp.copy_(q_tensor)
