"""Joint (k_i, b_i) exact-empirical-MSE selector with contractive error feedback (Spec v3.0)."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import torch

from heterocomp.compression.wire_bits import NO_UPDATE_WIRE_BITS, max_feasible_k, total_wire_bits
from heterocomp.types import CompressionResult, NoUpdateReason


def _quantize_numpy(vals: np.ndarray, bit_width: int, clip_a: float) -> np.ndarray:
    levels = float((1 << bit_width) - 1)
    inv_2a = 1.0 / (2.0 * clip_a)
    clipped = np.clip(vals, -clip_a, clip_a)
    q_int = np.rint((clipped + clip_a) * inv_2a * levels)
    return (q_int / levels) * (2.0 * clip_a) - clip_a


class JointCompressionController:
    """Device-local joint Top-k + bit-width compressor with contractive error feedback."""

    def __init__(
        self,
        bit_set: Sequence[int] = (2, 4, 8),
        delta_min: float = 0.05,
        sufficient_contraction_delta: float | None = 0.90,
        clipping_percentile: float = 99.9,
        staleness_decay: float = 0.9,
        residual_norm_cap_multiplier: float = 5.0,
        eps: float = 1e-12,
    ) -> None:
        self.bit_set = tuple(sorted(int(b) for b in bit_set))
        self.delta_min = float(delta_min)
        self.sufficient_contraction_delta = (
            float(sufficient_contraction_delta)
            if sufficient_contraction_delta is not None
            else None
        )
        self.clipping_percentile = float(clipping_percentile)
        self.staleness_decay = float(staleness_decay)
        self.residual_norm_cap_multiplier = float(residual_norm_cap_multiplier)
        self.eps = float(eps)

    def compress(
        self,
        gradient: torch.Tensor,
        residual: torch.Tensor,
        b_max: int,
        infeasible_reason: NoUpdateReason | None = None,
    ) -> tuple[CompressionResult, torch.Tensor]:
        """Select (k_i, b_i) minimizing distortion/wire-bits using O(d) Top-k selection."""
        t0 = time.perf_counter()
        dev = residual.device
        g_np = gradient.detach().reshape(-1).cpu().numpy().astype(np.float32, copy=False)
        e_np = residual.detach().reshape(-1).cpu().numpy().astype(np.float32, copy=False)
        d = g_np.size

        if infeasible_reason is not None or b_max <= 0:
            next_e = self._cap_residual_np(self.staleness_decay * e_np, g_np)
            ms = (time.perf_counter() - t0) * 1000.0
            return (
                CompressionResult(
                    valid_update=False,
                    k=0,
                    bit_width=None,
                    wire_bits=NO_UPDATE_WIRE_BITS,
                    compressed_delta=None,
                    reason_code=infeasible_reason or NoUpdateReason.DEADLINE_EXCEEDED,
                    host_controller_time_ms=ms,
                ),
                torch.from_numpy(next_e).to(dev).reshape_as(residual),
            )

        r_np = g_np + e_np
        r_norm_sq = float(np.dot(r_np, r_np))
        if r_norm_sq <= self.eps:
            next_e = self._cap_residual_np(self.staleness_decay * e_np, g_np)
            ms = (time.perf_counter() - t0) * 1000.0
            return (
                CompressionResult(
                    valid_update=False,
                    k=0,
                    bit_width=None,
                    wire_bits=NO_UPDATE_WIRE_BITS,
                    compressed_delta=None,
                    reason_code=NoUpdateReason.ZERO_RESIDUAL,
                    host_controller_time_ms=ms,
                ),
                torch.from_numpy(next_e).to(dev).reshape_as(residual),
            )

        k_caps = {b: max_feasible_k(b_max, b, d) for b in self.bit_set}
        k_top = max(k_caps.values())
        if k_top <= 0:
            next_e = self._cap_residual_np(self.staleness_decay * e_np, g_np)
            ms = (time.perf_counter() - t0) * 1000.0
            return (
                CompressionResult(
                    valid_update=False,
                    k=0,
                    bit_width=None,
                    wire_bits=NO_UPDATE_WIRE_BITS,
                    compressed_delta=None,
                    reason_code=NoUpdateReason.DEADLINE_EXCEEDED,
                    host_controller_time_ms=ms,
                ),
                torch.from_numpy(next_e).to(dev).reshape_as(residual),
            )

        # O(d) argpartition when k_top < d; skip sorting completely when all k_b == d
        t_sort0 = time.perf_counter()
        abs_r = np.abs(r_np)
        all_dense = all(k_caps[b] == d for b in self.bit_set)
        if all_dense:
            top_indices = np.arange(d, dtype=np.int64)
            top_vals = r_np
            top_abs = abs_r
        else:
            if k_top < d:
                part_idx = np.argpartition(abs_r, -k_top)[-k_top:]
                order = np.argsort(abs_r[part_idx])[::-1]
                top_indices = part_idx[order]
            else:
                top_indices = np.argsort(abs_r)[::-1]
            top_vals = r_np[top_indices]
            top_abs = abs_r[top_indices]
        topk_ms = (time.perf_counter() - t_sort0) * 1000.0

        max_allowed_mse = (1.0 - self.delta_min) * r_norm_sq
        suff_mse = (
            (1.0 - self.sufficient_contraction_delta) * r_norm_sq
            if self.sufficient_contraction_delta is not None
            else None
        )
        tail_frac = max(0.0, 1.0 - self.clipping_percentile / 100.0)
        sq_prefix = None if all_dense else np.cumsum(top_vals.astype(np.float64) ** 2)

        best: tuple[float, int, int, np.ndarray, np.ndarray, float, float | None, bool] | None = None
        suff_best: (
            tuple[int, float, int, int, np.ndarray, np.ndarray, float, float | None, bool] | None
        ) = None

        for b in self.bit_set:
            k_b = k_caps[b]
            if k_b <= 0:
                continue
            idx_b = top_indices if k_b == d else top_indices[:k_b]
            vals_b = top_vals if k_b == d else top_vals[:k_b]

            if all_dense:
                nth = max(1, int(tail_frac * k_b))
                clip_a = float(np.partition(top_abs, -nth)[-nth])
                trunc_mse = 0.0
            else:
                clip_idx = min(k_b - 1, int(tail_frac * k_b))
                clip_a = float(top_abs[clip_idx])
                assert sq_prefix is not None
                trunc_mse = max(0.0, r_norm_sq - float(sq_prefix[k_b - 1]))

            if clip_a <= 1e-12:
                q_vals = np.zeros_like(vals_b)
                clip_a = 0.0
            else:
                q_vals = _quantize_numpy(vals_b, b, clip_a)

            diff_b = vals_b - q_vals
            mse = trunc_mse + float(np.dot(diff_b, diff_b))
            alpha_guard: float | None = None
            guard_triggered = False

            if mse > max_allowed_mse:
                denom = float(np.dot(q_vals, q_vals)) + self.eps
                raw_alpha = float(np.dot(vals_b, q_vals)) / denom
                alpha_guard = max(0.0, min(1.0, raw_alpha))
                q_vals = np.float32(alpha_guard) * q_vals
                diff_b = vals_b - q_vals
                mse = trunc_mse + float(np.dot(diff_b, diff_b))
                guard_triggered = True

            if mse <= max_allowed_mse:
                w_bits = total_wire_bits(k_b, b, d, guard_triggered=guard_triggered)
                if suff_mse is not None and mse <= suff_mse and (
                    suff_best is None
                    or w_bits < suff_best[0]
                    or (w_bits == suff_best[0] and mse < suff_best[1])
                ):
                    suff_best = (
                        w_bits,
                        mse,
                        k_b,
                        b,
                        idx_b,
                        q_vals,
                        clip_a,
                        alpha_guard,
                        guard_triggered,
                    )
                if best is None or mse < best[0]:
                    best = (mse, k_b, b, idx_b, q_vals, clip_a, alpha_guard, guard_triggered)

        chosen = suff_best[1:] if suff_best is not None else best
        if chosen is None:
            next_e = self._cap_residual_np(self.staleness_decay * e_np, g_np)
            ms = (time.perf_counter() - t0) * 1000.0
            return (
                CompressionResult(
                    valid_update=False,
                    k=0,
                    bit_width=None,
                    wire_bits=NO_UPDATE_WIRE_BITS,
                    compressed_delta=None,
                    reason_code=NoUpdateReason.CONTRACTION_INFEASIBLE,
                    host_controller_time_ms=ms,
                    host_topk_time_ms=topk_ms,
                ),
                torch.from_numpy(next_e).to(dev).reshape_as(residual),
            )

        best_mse, best_k, best_b, best_idx, best_q, clip_a, alpha_guard, guard_triggered = chosen
        best_cand = np.zeros(d, dtype=np.float32)
        best_cand[best_idx] = best_q
        next_e = self._cap_residual_np(r_np - best_cand, g_np)
        ms = (time.perf_counter() - t0) * 1000.0
        return (
            CompressionResult(
                valid_update=True,
                k=best_k,
                bit_width=best_b,
                wire_bits=total_wire_bits(best_k, best_b, d, guard_triggered=guard_triggered),
                compressed_delta=torch.from_numpy(best_cand).to(dev).reshape_as(gradient),
                scale_a=clip_a,
                alpha_guard=alpha_guard,
                guard_triggered=guard_triggered,
                empirical_mse=best_mse,
                host_controller_time_ms=ms,
                host_topk_time_ms=topk_ms,
            ),
            torch.from_numpy(next_e).to(dev).reshape_as(residual),
        )

    def _cap_residual_np(self, next_e: np.ndarray, flat_g: np.ndarray) -> np.ndarray:
        g_norm = float(np.linalg.norm(flat_g))
        if g_norm <= self.eps:
            return next_e.astype(np.float32, copy=False)
        cap = self.residual_norm_cap_multiplier * g_norm
        e_norm = float(np.linalg.norm(next_e))
        if e_norm > cap:
            return (next_e * (cap / (e_norm + self.eps))).astype(np.float32, copy=False)
        return next_e.astype(np.float32, copy=False)
