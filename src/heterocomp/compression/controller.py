"""Joint (k_i, b_i) exact-empirical-MSE selector with contractive error feedback (Spec v3.0 Section 5.2-5.3)."""

from __future__ import annotations

import time
from collections.abc import Sequence

import torch

from heterocomp.compression.quantizer import uniform_quantize_sparse
from heterocomp.compression.wire_bits import NO_UPDATE_WIRE_BITS, max_feasible_k, total_wire_bits
from heterocomp.types import CompressionResult, NoUpdateReason


class JointCompressionController:
    """Device-local joint Top-k + bit-width compressor with contractive error feedback."""

    def __init__(
        self,
        bit_set: Sequence[int] = (2, 4, 8),
        delta_min: float = 0.05,
        clipping_percentile: float = 99.9,
        staleness_decay: float = 0.9,
        residual_norm_cap_multiplier: float = 5.0,
        eps: float = 1e-12,
    ) -> None:
        self.bit_set = tuple(int(b) for b in bit_set)
        self.delta_min = float(delta_min)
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
        """Select (k_i, b_i) minimizing exact empirical MSE and return updated residual."""
        t0 = time.perf_counter()
        flat_g = gradient.detach().reshape(-1)
        flat_e = residual.detach().reshape(-1)
        d = flat_g.numel()

        if infeasible_reason is not None or b_max <= 0:
            next_e = self._cap_residual(self.staleness_decay * flat_e, flat_g)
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
                next_e.reshape_as(residual),
            )

        r = flat_g + flat_e
        r_norm_sq = float(torch.dot(r, r).item())
        if r_norm_sq <= self.eps:
            next_e = self._cap_residual(self.staleness_decay * flat_e, flat_g)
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
                next_e.reshape_as(residual),
            )

        k_caps = {b: max_feasible_k(b_max, b, d) for b in self.bit_set}
        k_top = max(k_caps.values())
        if k_top <= 0:
            next_e = self._cap_residual(self.staleness_decay * flat_e, flat_g)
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
                next_e.reshape_as(residual),
            )

        # Single descending Top-k sort (Spec v3.0 Section 5.2 step 3)
        t_sort0 = time.perf_counter()
        _, top_indices = torch.topk(r.abs(), k=k_top, largest=True, sorted=True)
        topk_ms = (time.perf_counter() - t_sort0) * 1000.0

        best: tuple[float, int, int, torch.Tensor, float, float | None, bool] | None = None
        max_allowed_mse = (1.0 - self.delta_min) * r_norm_sq

        for b in self.bit_set:
            k_b = k_caps[b]
            if k_b <= 0:
                continue
            idx_b = top_indices[:k_b]
            q_vals, clip_a = uniform_quantize_sparse(r[idx_b], b, self.clipping_percentile)

            candidate = torch.zeros_like(r)
            candidate[idx_b] = q_vals
            diff = r - candidate
            mse = float(torch.dot(diff, diff).item())
            alpha_guard: float | None = None
            guard_triggered = False

            if mse > max_allowed_mse:
                denom = float(torch.dot(candidate, candidate).item()) + self.eps
                raw_alpha = float(torch.dot(r, candidate).item()) / denom
                alpha_guard = max(0.0, min(1.0, raw_alpha))
                candidate = alpha_guard * candidate
                diff = r - candidate
                mse = float(torch.dot(diff, diff).item())
                guard_triggered = True

            if mse <= max_allowed_mse and (best is None or mse < best[0]):
                best = (mse, k_b, b, candidate, clip_a, alpha_guard, guard_triggered)

        if best is None:
            next_e = self._cap_residual(self.staleness_decay * flat_e, flat_g)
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
                next_e.reshape_as(residual),
            )

        best_mse, best_k, best_b, best_cand, clip_a, alpha_guard, guard_triggered = best
        next_e = self._cap_residual(r - best_cand, flat_g)
        ms = (time.perf_counter() - t0) * 1000.0
        return (
            CompressionResult(
                valid_update=True,
                k=best_k,
                bit_width=best_b,
                wire_bits=total_wire_bits(best_k, best_b, d, guard_triggered=guard_triggered),
                compressed_delta=best_cand.reshape_as(gradient),
                scale_a=clip_a,
                alpha_guard=alpha_guard,
                guard_triggered=guard_triggered,
                empirical_mse=best_mse,
                host_controller_time_ms=ms,
                host_topk_time_ms=topk_ms,
            ),
            next_e.reshape_as(residual),
        )

    def _cap_residual(self, next_e: torch.Tensor, flat_g: torch.Tensor) -> torch.Tensor:
        g_norm = float(torch.linalg.norm(flat_g).item())
        if g_norm <= self.eps:
            return next_e
        cap = self.residual_norm_cap_multiplier * g_norm
        e_norm = float(torch.linalg.norm(next_e).item())
        if e_norm > cap:
            return next_e * (cap / (e_norm + self.eps))
        return next_e
