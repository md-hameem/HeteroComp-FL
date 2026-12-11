"""Joint (k_i, b_i) exact-empirical-MSE selector with contractive error feedback (Spec v3.0)."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import torch

from heterocomp.compression.wire_bits import NO_UPDATE_WIRE_BITS, max_feasible_k, total_wire_bits
from heterocomp.types import CompressionResult, NoUpdateReason


def _quantize_numpy(vals: np.ndarray, bit_width: int, clip_a: float) -> np.ndarray:
    """Zero-centered symmetric mid-tread quantization keeping exact 0.0 at integer code 0."""
    if bit_width < 2:
        raise ValueError(f"bit_width must be >= 2, got {bit_width}")
    half_levels = float((1 << (bit_width - 1)) - 1)
    step = clip_a / half_levels
    clipped = np.clip(vals, -clip_a, clip_a)
    q_int = np.rint(clipped / step)
    return (q_int * step).astype(np.float32, copy=False)


class JointCompressionController:
    """Device-local joint Top-k + bit-width compressor with contractive error feedback."""

    def __init__(
        self,
        bit_set: Sequence[int] = (2, 4, 8),
        delta_min: float = 0.05,
        sufficient_contraction_delta: float | None = 0.85,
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

        # Fast two-stage joint (k_i, b_i) Pareto search keeping latency < 1.0 ms
        t_sort0 = time.perf_counter()
        abs_r = np.abs(r_np)
        max_allowed_mse = (1.0 - self.delta_min) * r_norm_sq
        suff_mse = (
            (1.0 - self.sufficient_contraction_delta) * r_norm_sq
            if self.sufficient_contraction_delta is not None
            else None
        )
        tail_frac = max(0.0, 1.0 - self.clipping_percentile / 100.0)
        b_min = self.bit_set[0]

        best: tuple[float, int, int, np.ndarray, np.ndarray, float, float | None, bool] | None = None
        suff_best: (
            tuple[int, float, int, int, np.ndarray, np.ndarray, float, float | None, bool] | None
        ) = None

        def _eval_candidate_k(
            k_cand: int,
            idx_k: np.ndarray,
            vals_k: np.ndarray,
            abs_k: np.ndarray,
            trunc_mse: float,
            pre_clip_a: float | None = None,
        ) -> None:
            nonlocal best, suff_best
            if trunc_mse > max_allowed_mse:
                return
            if pre_clip_a is not None:
                clip_a = pre_clip_a
            else:
                nth = max(1, int(tail_frac * k_cand))
                clip_a = float(np.partition(abs_k, -nth)[-nth])

            for b in self.bit_set:
                if k_cand > k_caps[b]:
                    continue
                if clip_a <= 1e-12:
                    q_vals = np.zeros_like(vals_k)
                    eff_clip_a = 0.0
                else:
                    q_vals = _quantize_numpy(vals_k, b, clip_a)
                    eff_clip_a = clip_a

                diff_k = vals_k - q_vals
                mse = trunc_mse + float(np.dot(diff_k, diff_k))
                alpha_guard: float | None = None
                guard_triggered = False

                if mse > max_allowed_mse:
                    denom = float(np.dot(q_vals, q_vals)) + self.eps
                    raw_alpha = float(np.dot(vals_k, q_vals)) / denom
                    alpha_guard = max(0.0, min(1.0, raw_alpha))
                    q_vals = np.float32(alpha_guard) * q_vals
                    diff_k = vals_k - q_vals
                    mse = trunc_mse + float(np.dot(diff_k, diff_k))
                    guard_triggered = True

                if mse <= max_allowed_mse:
                    w_bits = total_wire_bits(k_cand, b, d, guard_triggered=guard_triggered)
                    if (
                        suff_mse is not None
                        and mse <= suff_mse
                        and (
                            suff_best is None
                            or w_bits < suff_best[0]
                            or (w_bits == suff_best[0] and mse < suff_best[1])
                        )
                    ):
                        suff_best = (
                            w_bits,
                            mse,
                            k_cand,
                            b,
                            idx_k,
                            q_vals,
                            eff_clip_a,
                            alpha_guard,
                            guard_triggered,
                        )
                    if best is None or mse < best[0]:
                        best = (
                            mse,
                            k_cand,
                            b,
                            idx_k,
                            q_vals,
                            eff_clip_a,
                            alpha_guard,
                            guard_triggered,
                        )

        topk_ms = 0.0
        if self.sufficient_contraction_delta is not None:
            sparse_cands = sorted(
                {
                    min(k_top, max(1, int(f * d)))
                    for f in (0.05, 0.10, 0.25)
                    if min(k_top, max(1, int(f * d))) > 0
                }
            )
            k_stage1 = sparse_cands[-1]
            if k_stage1 < d:
                part_idx = np.argpartition(abs_r, -k_stage1)[-k_stage1:]
                order = np.argsort(abs_r[part_idx])[::-1]
                s1_idx = part_idx[order]
            else:
                s1_idx = np.argsort(abs_r)[::-1]
            s1_vals = r_np[s1_idx]
            s1_abs = abs_r[s1_idx]
            topk_ms += (time.perf_counter() - t_sort0) * 1000.0
            s1_sq_prefix = np.cumsum(s1_vals.astype(np.float64) ** 2)

            for k_cand in sparse_cands:
                if suff_best is not None and total_wire_bits(k_cand, b_min, d) > suff_best[0]:
                    break
                clip_i = min(k_cand - 1, int(tail_frac * k_cand))
                trunc_e = 0.0 if k_cand == d else max(0.0, r_norm_sq - float(s1_sq_prefix[k_cand - 1]))
                _eval_candidate_k(
                    k_cand,
                    s1_idx[:k_cand],
                    s1_vals[:k_cand],
                    s1_abs[:k_cand],
                    trunc_e,
                    pre_clip_a=float(s1_abs[clip_i]),
                )

            tail_cands = sorted(
                {k for k in (min(k_top, max(1, int(0.50 * d))), *(k_caps[b] for b in self.bit_set)) if k > k_stage1}
            )
            for k_cand in tail_cands:
                if suff_best is not None and total_wire_bits(k_cand, b_min, d) > suff_best[0]:
                    break
                if k_cand == d:
                    _eval_candidate_k(d, np.arange(d, dtype=np.int64), r_np, abs_r, 0.0)
                else:
                    t_p0 = time.perf_counter()
                    idx_k = np.argpartition(abs_r, -k_cand)[-k_cand:]
                    topk_ms += (time.perf_counter() - t_p0) * 1000.0
                    vals_k = r_np[idx_k]
                    kept_sq = float(np.dot(vals_k, vals_k))
                    _eval_candidate_k(k_cand, idx_k, vals_k, abs_r[idx_k], max(0.0, r_norm_sq - kept_sq))
        else:
            dense_cands = sorted({k_caps[b] for b in self.bit_set if k_caps[b] > 0})
            for k_cand in dense_cands:
                if k_cand == d:
                    _eval_candidate_k(d, np.arange(d, dtype=np.int64), r_np, abs_r, 0.0)
                else:
                    t_p0 = time.perf_counter()
                    idx_k = np.argpartition(abs_r, -k_cand)[-k_cand:]
                    topk_ms += (time.perf_counter() - t_p0) * 1000.0
                    vals_k = r_np[idx_k]
                    kept_sq = float(np.dot(vals_k, vals_k))
                    _eval_candidate_k(k_cand, idx_k, vals_k, abs_r[idx_k], max(0.0, r_norm_sq - kept_sq))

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
