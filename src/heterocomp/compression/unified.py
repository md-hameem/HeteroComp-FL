"""Unified Dense+Sparse RD controller & Golomb-Rice bake-off compressors (Spec v3.2 / F1, F7, F14)."""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np
import torch

from heterocomp.compression.quantizer import (
    clipped_symmetric_2bit_quantize_np,
    dual_init_2bit_quantize_np,
    scaled_sign_1bit_quantize_np,
)
from heterocomp.compression.wire_bits import (
    GUARD_BITS,
    HEADER_BITS,
    NO_UPDATE_WIRE_BITS,
    SCALE_BITS,
    actual_sparse_wire_bits,
    dense_wire_bits,
    golomb_rice_index_bits,
    total_wire_bits,
)
from heterocomp.types import CompressionResult, NoUpdateReason

_BAKEOFF_SPARSE_RATIOS: tuple[float, ...] = (0.02, 0.05, 0.10, 0.25)

BAKEOFF_METHODS: tuple[str, ...] = (
    "dense_sign_ef",
    "dense_2bit_ef",
    "sparse_02_8b_ef",
    "stc_golomb_ef",
    "stc_capped_gr_02",
    "stc_capped_gr_02_screened",
    "stc_capped_gr",
    "stc_capped_gr_10",
    "stc_best_val",
    "topk4_capped_gr",
    "topk2_capped_gr",
    "topk2_capped_gr_05",
    "anycost_rate_map",
    "unified_rd_controller",
)


def _deterministic_topk_desc_idx(abs_vals: np.ndarray, k: int) -> np.ndarray:
    """Select Top-k indices ordered deterministically by (|v| descending, index ascending)."""
    d = int(abs_vals.size)
    k_clamped = max(0, min(d, int(k)))
    if k_clamped == 0:
        return np.empty(0, dtype=np.int64)
    if k_clamped >= d:
        idx = np.arange(d, dtype=np.int64)
        return idx[np.lexsort((idx, -abs_vals))]
    tau = float(np.partition(abs_vals, -k_clamped)[-k_clamped])
    gt_idx = np.flatnonzero(abs_vals > tau)
    need_eq = k_clamped - int(gt_idx.size)
    if need_eq > 0:
        eq_idx = np.flatnonzero(abs_vals == tau)[:need_eq]
        cand = np.concatenate((gt_idx, eq_idx))
    else:
        cand = gt_idx[:k_clamped]
    return cand[np.lexsort((cand, -abs_vals[cand]))]


def _mid_tread_quantize_np(vals: np.ndarray, bit_width: int, clip_percentile: float = 99.9) -> tuple[np.ndarray, float]:
    abs_v = np.abs(vals)
    if vals.size == 0 or float(abs_v.max()) <= 1e-12:
        return np.zeros_like(vals, dtype=np.float32), 0.0
    if clip_percentile < 100.0 and vals.size > 1:
        nth = max(1, int((1.0 - clip_percentile / 100.0) * vals.size))
        clip_a = float(np.partition(abs_v, -nth)[-nth])
    else:
        clip_a = float(abs_v.max())
    if clip_a <= 1e-12:
        return np.zeros_like(vals, dtype=np.float32), 0.0
    half_levels = float((1 << (bit_width - 1)) - 1)
    step = clip_a / half_levels
    clipped = np.clip(vals, -clip_a, clip_a)
    q_int = np.rint(clipped / step)
    return (q_int * step).astype(np.float32, copy=False), clip_a


def _no_update_result(
    e_np: np.ndarray,
    dev: torch.device,
    residual_template: torch.Tensor,
    reason: NoUpdateReason,
    staleness_decay: float,
    t0: float,
    topk_ms: float = 0.0,
) -> tuple[CompressionResult, torch.Tensor]:
    next_e = (staleness_decay * e_np).astype(np.float32, copy=False)
    ms = (time.perf_counter() - t0) * 1000.0
    return (
        CompressionResult(
            valid_update=False,
            k=0,
            bit_width=None,
            wire_bits=NO_UPDATE_WIRE_BITS,
            compressed_delta=None,
            reason_code=reason,
            arm_name="no_update",
            realized_delta=None,
            host_controller_time_ms=ms,
            host_topk_time_ms=topk_ms,
        ),
        torch.from_numpy(next_e).to(dev).reshape_as(residual_template),
    )


def _quantize_sparse_subset(
    vals: np.ndarray,
    bit_width: int,
    clip_percentile: float = 99.9,
    clipped_2bit: bool = False,
    clip_threshold: float | None = None,
) -> tuple[np.ndarray, float, float | None]:
    """Quantize selected coordinates and return ``(q_vals, scale_a, scale_b)``.

    ``b=1`` uses a signed mean scale in ``scale_a``; ``b=2`` Dual-Init exposes both
    centroids as ``(c1, c2) = (scale_a, scale_b)``; ``b=4/8`` uses symmetric mid-tread
    clipping with ``clip_a`` in ``scale_a`` (the 8-bit path remains an explicit
    legacy baseline fixture, not part of the controller menu).
    """
    if bit_width == 1:
        q_vals, mu = scaled_sign_1bit_quantize_np(vals)
        return q_vals, mu, None
    if bit_width == 2:
        if clipped_2bit:
            q_vals, c1, c2 = clipped_symmetric_2bit_quantize_np(
                vals,
                clip_percentile=clip_percentile,
                clip_threshold=clip_threshold,
            )
        else:
            q_vals, c1, c2 = dual_init_2bit_quantize_np(vals)
        return q_vals, c1, c2
    q_vals, clip_a = _mid_tread_quantize_np(vals, bit_width=bit_width, clip_percentile=clip_percentile)
    return q_vals, clip_a, None


def _max_feasible_k_golomb(
    desc_idx: np.ndarray,
    d: int,
    bit_width: int,
    total_bit_budget: int,
    extra_scale_bits: int,
) -> tuple[int, int]:
    """Find largest prefix k <= len(desc_idx) fitting exact Golomb-Rice/bitmask budget."""
    fixed_hdr = HEADER_BITS + SCALE_BITS + extra_scale_bits
    if total_bit_budget <= fixed_hdr:
        return 0, fixed_hdr
    k_ub = min(len(desc_idx), (total_bit_budget - fixed_hdr) // max(1, bit_width))
    if k_ub <= 0:
        return 0, fixed_hdr

    def _bits_for(k_try: int) -> int:
        s_idx = np.sort(desc_idx[:k_try])
        return actual_sparse_wire_bits(
            s_idx, bit_width, d, guard_triggered=False, extra_scale_bits=extra_scale_bits
        )

    b_ub = _bits_for(k_ub)
    if b_ub <= total_bit_budget:
        return k_ub, b_ub

    lo, hi = 1, k_ub - 1
    best_k = 0
    best_bits = fixed_hdr
    while lo <= hi:
        mid = (lo + hi) // 2
        w_mid = _bits_for(mid)
        if w_mid <= total_bit_budget:
            best_k = mid
            best_bits = w_mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best_k, best_bits


class UnifiedRDController:
    """Online Unified Dense+Sparse RD controller using exact Golomb-Rice/bitmask bits."""

    def __init__(
        self,
        lambda_rd: float = 2.0,
        delta_min: float = 0.05,
        sparse_ratios: Sequence[float] = _BAKEOFF_SPARSE_RATIOS,
        sparse_bits: Sequence[int] = (1, 2, 4),
        clipping_percentile: float = 99.9,
        staleness_decay: float = 0.9,
        eps: float = 1e-12,
        clipped_2bit: bool = False,
    ) -> None:
        self.lambda_rd = float(lambda_rd)
        self.delta_min = float(delta_min)
        self.sparse_ratios = tuple(sorted(float(r) for r in sparse_ratios))
        self.sparse_bits = tuple(sorted(int(b) for b in sparse_bits))
        self.clipping_percentile = float(clipping_percentile)
        self.staleness_decay = float(staleness_decay)
        self.eps = float(eps)
        self.clipped_2bit = bool(clipped_2bit)

    def compress(
        self,
        gradient: torch.Tensor,
        residual: torch.Tensor,
        total_bit_budget: int,
        infeasible_reason: NoUpdateReason | None = None,
    ) -> tuple[CompressionResult, torch.Tensor]:
        """Select optimal dense or sparse arm minimizing rel_mse + lambda_rd * bits / (32d)."""
        t0 = time.perf_counter()
        dev = residual.device
        g_np = gradient.detach().reshape(-1).cpu().numpy().astype(np.float32, copy=False)
        e_np = residual.detach().reshape(-1).cpu().numpy().astype(np.float32, copy=False)
        d = g_np.size

        if total_bit_budget <= HEADER_BITS + SCALE_BITS + 1:
            reason = infeasible_reason or NoUpdateReason.DEADLINE_EXCEEDED
            return _no_update_result(e_np, dev, residual, reason, self.staleness_decay, t0)

        r_np = g_np + e_np
        r_norm_sq = float(np.dot(r_np, r_np))
        if r_norm_sq <= self.eps:
            return _no_update_result(
                e_np, dev, residual, NoUpdateReason.ZERO_RESIDUAL, self.staleness_decay, t0
            )

        denom_r = r_norm_sq + self.eps
        max_allowed_mse = (1.0 - self.delta_min) * denom_r
        norm_bits_denom = 32.0 * max(1, d)

        # (rd_cost, w_bits, mse, rel_delta, k, b, arm_name, full_vec_or_idx, vals_or_none, scale_a, scale_b, alpha_g, guard_trig)
        best: (
            tuple[
                float,
                int,
                float,
                float,
                int,
                int,
                str,
                np.ndarray,
                np.ndarray | None,
                float,
                float | None,
                float | None,
                bool,
            ]
            | None
        ) = None

        def _consider_arm(
            arm_name: str,
            k_cand: int,
            b_cand: int,
            base_w_bits: int,
            trunc_mse: float,
            target_vals: np.ndarray,
            q_vals: np.ndarray,
            scale_a: float,
            scale_b: float | None,
            idx_or_none: np.ndarray | None,
        ) -> None:
            nonlocal best
            if base_w_bits > total_bit_budget:
                return
            diff = q_vals - target_vals
            mse = trunc_mse + float(np.dot(diff, diff))
            w_bits = base_w_bits
            alpha_g: float | None = None
            guard_trig = False
            q_eff = q_vals

            if mse > max_allowed_mse:
                if base_w_bits + GUARD_BITS > total_bit_budget:
                    return
                q_denom = float(np.dot(q_vals, q_vals)) + self.eps
                raw_alpha = float(np.dot(target_vals, q_vals)) / q_denom
                alpha_g = max(0.0, min(1.0, raw_alpha))
                q_eff = (q_vals * np.float32(alpha_g)).astype(np.float32, copy=False)
                g_diff = q_eff - target_vals
                mse = trunc_mse + float(np.dot(g_diff, g_diff))
                if mse > max_allowed_mse:
                    return
                w_bits = base_w_bits + GUARD_BITS
                guard_trig = True

            rel_delta = 1.0 - (mse / denom_r)
            rd_cost = (mse / denom_r) + self.lambda_rd * (float(w_bits) / norm_bits_denom)
            if best is None or rd_cost < best[0] or (rd_cost == best[0] and w_bits < best[1]):
                best = (
                    rd_cost,
                    w_bits,
                    mse,
                    rel_delta,
                    k_cand,
                    b_cand,
                    arm_name,
                    idx_or_none if idx_or_none is not None else q_eff,
                    q_eff if idx_or_none is not None else None,
                    scale_a,
                    scale_b,
                    alpha_g,
                    guard_trig,
                )

        # 1. Dense 1-bit arm
        w_d1 = dense_wire_bits(1, d)
        if w_d1 <= total_bit_budget:
            q_d1, mu_d1 = scaled_sign_1bit_quantize_np(r_np)
            _consider_arm("dense_1b", d, 1, w_d1, 0.0, r_np, q_d1, mu_d1, None, None)

        # Full-vector 99.9% quantile threshold used when clipped_2bit=True so clipping is
        # genuinely active on sparse Top-k subsets (where k <= 1000).
        full_clip_thresh: float | None = None
        if self.clipped_2bit and self.clipping_percentile < 100.0 and d > 1:
            full_clip_thresh = float(
                np.quantile(np.abs(r_np).astype(np.float64), self.clipping_percentile / 100.0)
            )

        # 2. Dense 2-bit Dual-Init arm
        w_d2 = dense_wire_bits(2, d, extra_scale_bits=32)
        if w_d2 <= total_bit_budget:
            if self.clipped_2bit:
                q_d2, c1_d2, c2_d2 = clipped_symmetric_2bit_quantize_np(
                    r_np,
                    clip_percentile=self.clipping_percentile,
                    clip_threshold=full_clip_thresh,
                )
            else:
                q_d2, c1_d2, c2_d2 = dual_init_2bit_quantize_np(r_np)
            _consider_arm("dense_2b", d, 2, w_d2, 0.0, r_np, q_d2, c1_d2, c2_d2, None)

        # 3. Sparse arms across k/d in {0.02, 0.05, 0.10, 0.25} union {k_cap(b)} x b in {1, 2, 4, 8}
        t_top0 = time.perf_counter()
        abs_r = np.abs(r_np)
        base_k_list = sorted({max(1, min(d, int(round(ratio * d)))) for ratio in self.sparse_ratios})
        k_max_sparse = base_k_list[-1]
        desc_idx = _deterministic_topk_desc_idx(abs_r, k_max_sparse)
        topk_ms = (time.perf_counter() - t_top0) * 1000.0
        desc_vals_sq = np.cumsum(r_np[desc_idx].astype(np.float64) ** 2)

        # Include exact Golomb-Rice budget-capped k_cap(b) so deep fades adapt smoothly to k < 0.02d
        cand_pairs: dict[int, list[int]] = {k: list(self.sparse_bits) for k in base_k_list}
        for b_cand in self.sparse_bits:
            extra_bits = 32 if b_cand == 2 else 0
            k_cap_b, _ = _max_feasible_k_golomb(
                desc_idx,
                d=d,
                bit_width=b_cand,
                total_bit_budget=total_bit_budget,
                extra_scale_bits=extra_bits,
            )
            if k_cap_b > 0:
                bits_for_k = cand_pairs.setdefault(k_cap_b, [])
                if b_cand not in bits_for_k:
                    bits_for_k.append(b_cand)

        for k_cand in sorted(cand_pairs):
            trunc_mse = 0.0 if k_cand == d else max(0.0, r_norm_sq - float(desc_vals_sq[k_cand - 1]))
            if trunc_mse > max_allowed_mse:
                continue
            sorted_idx = np.sort(desc_idx[:k_cand])
            gr_bits = golomb_rice_index_bits(sorted_idx, d) if k_cand < d else 0
            vals_k = r_np[sorted_idx]
            for b_cand in sorted(cand_pairs[k_cand]):
                extra_bits = 32 if b_cand == 2 else 0
                w_sp = actual_sparse_wire_bits(
                    sorted_idx,
                    b_cand,
                    d,
                    guard_triggered=False,
                    extra_scale_bits=extra_bits,
                    precomputed_gr_bits=gr_bits,
                )
                if w_sp > total_bit_budget:
                    continue
                q_sp, scale_a, scale_b = _quantize_sparse_subset(
                    vals_k,
                    bit_width=b_cand,
                    clip_percentile=self.clipping_percentile,
                    clipped_2bit=self.clipped_2bit,
                    clip_threshold=full_clip_thresh,
                )
                _consider_arm(
                    f"sp_{b_cand}b",
                    k_cand,
                    b_cand,
                    w_sp,
                    trunc_mse,
                    vals_k,
                    q_sp,
                    scale_a,
                    scale_b,
                    sorted_idx,
                )

        if best is None:
            return _no_update_result(
                e_np,
                dev,
                residual,
                infeasible_reason or NoUpdateReason.CONTRACTION_INFEASIBLE,
                self.staleness_decay,
                t0,
                topk_ms=topk_ms,
            )

        (
            _,
            best_w,
            best_mse,
            best_rdelta,
            best_k,
            best_b,
            arm_name,
            buf_a,
            buf_b,
            scale_a,
            scale_b,
            alpha_g,
            g_trig,
        ) = best
        if buf_b is None:
            best_cand = buf_a
            selected_indices: np.ndarray | None = None
        else:
            best_cand = np.zeros(d, dtype=np.float32)
            selected_indices = buf_a
            best_cand[selected_indices] = buf_b

        # Exact error feedback WITHOUT active-round residual norm capping
        next_e = (r_np - best_cand).astype(np.float32, copy=False)
        ms = (time.perf_counter() - t0) * 1000.0
        return (
            CompressionResult(
                valid_update=True,
                k=best_k,
                bit_width=best_b,
                wire_bits=best_w,
                compressed_delta=torch.from_numpy(best_cand).to(dev).reshape_as(gradient),
                scale_a=scale_a,
                scale_b=scale_b,
                alpha_guard=alpha_g,
                guard_triggered=g_trig,
                empirical_mse=best_mse,
                realized_delta=best_rdelta,
                arm_name=arm_name,
                selected_indices=selected_indices,
                host_controller_time_ms=ms,
                host_topk_time_ms=topk_ms,
            ),
            torch.from_numpy(next_e).to(dev).reshape_as(residual),
        )


def compress_bakeoff_compressor(
    method: str,
    gradient: torch.Tensor,
    residual: torch.Tensor,
    total_bit_budget: int,
    infeasible_reason: NoUpdateReason | None = None,
    lambda_rd: float = 2.0,
    delta_min: float = 0.05,
    clipping_percentile: float = 99.9,
    staleness_decay: float = 0.9,
    sparse_bits: Sequence[int] = (1, 2, 4),
    sparse_ratios: Sequence[float] = _BAKEOFF_SPARSE_RATIOS,
    capped_ratio: float | None = None,
    capped_bit_width: int | None = None,
) -> tuple[CompressionResult, torch.Tensor]:
    """Dispatch all 8 Golomb-Rice / Dual-Init bake-off compressors on a shared budget contract.

    ``sparse_bits`` / ``sparse_ratios`` set the UnifiedRD menu (config ``compression.unified``);
    ``capped_ratio`` overrides the target k/d of ``stc_capped_gr`` (default 0.05) or
    ``topk{2,4}_capped_gr`` (default 0.25), e.g. for an STC k-sweep (config ``compression.capped_ratios``).
    """
    if method == "unified_rd_controller":
        ctrl = UnifiedRDController(
            lambda_rd=lambda_rd,
            delta_min=delta_min,
            sparse_ratios=sparse_ratios,
            sparse_bits=sparse_bits,
            clipping_percentile=clipping_percentile,
            staleness_decay=staleness_decay,
        )
        return ctrl.compress(
            gradient=gradient,
            residual=residual,
            total_bit_budget=total_bit_budget,
            infeasible_reason=infeasible_reason,
        )

    t0 = time.perf_counter()
    dev = residual.device
    g_np = gradient.detach().reshape(-1).cpu().numpy().astype(np.float32, copy=False)
    e_np = residual.detach().reshape(-1).cpu().numpy().astype(np.float32, copy=False)
    d = g_np.size
    r_np = g_np + e_np
    r_norm_sq = float(np.dot(r_np, r_np))
    denom_r = r_norm_sq + 1e-12

    if r_norm_sq <= 1e-12:
        return _no_update_result(e_np, dev, residual, NoUpdateReason.ZERO_RESIDUAL, staleness_decay, t0)

    def _finish_active(
        q_full: np.ndarray,
        k_val: int,
        b_val: int,
        w_bits: int,
        scale_a: float,
        arm_name: str,
        scale_b: float | None = None,
        selected_indices: np.ndarray | None = None,
        topk_ms: float = 0.0,
        alpha_guard: float | None = None,
        guard_triggered: bool = False,
    ) -> tuple[CompressionResult, torch.Tensor]:
        if w_bits > total_bit_budget:
            return _no_update_result(
                e_np,
                dev,
                residual,
                infeasible_reason or NoUpdateReason.DEADLINE_EXCEEDED,
                staleness_decay,
                t0,
                topk_ms=topk_ms,
            )
        diff = r_np - q_full
        mse = float(np.dot(diff, diff))
        r_delta = 1.0 - (mse / denom_r)
        next_e = diff.astype(np.float32, copy=False)
        ms = (time.perf_counter() - t0) * 1000.0
        return (
            CompressionResult(
                valid_update=True,
                k=k_val,
                bit_width=b_val,
                wire_bits=w_bits,
                compressed_delta=torch.from_numpy(q_full).to(dev).reshape_as(gradient),
                scale_a=scale_a,
                scale_b=scale_b,
                alpha_guard=alpha_guard,
                guard_triggered=guard_triggered,
                empirical_mse=mse,
                realized_delta=r_delta,
                arm_name=arm_name,
                selected_indices=selected_indices,
                host_controller_time_ms=ms,
                host_topk_time_ms=topk_ms,
            ),
            torch.from_numpy(next_e).to(dev).reshape_as(residual),
        )

    if method == "dense_sign_ef":
        w_bits = dense_wire_bits(1, d)
        q_full, mu = scaled_sign_1bit_quantize_np(r_np)
        return _finish_active(q_full, d, 1, w_bits, mu, "dense_1b")

    if method == "dense_2bit_ef":
        w_bits = dense_wire_bits(2, d, extra_scale_bits=32)
        q_full, c1, c2 = dual_init_2bit_quantize_np(r_np)
        return _finish_active(q_full, d, 2, w_bits, c1, "dense_2b", scale_b=c2)

    if method in ("sparse_02_8b_ef", "stc_golomb_ef"):
        # sparse_02_8b_ef is an explicit legacy 8-bit baseline fixture, retained for
        # bake-off comparability; the canonical controller menu is [1, 2, 4].
        ratio = 0.02 if method == "sparse_02_8b_ef" else 0.05
        b_val = 8 if method == "sparse_02_8b_ef" else 1
        k_val = max(1, min(d, int(round(ratio * d))))
        t_top0 = time.perf_counter()
        abs_r = np.abs(r_np)
        sorted_idx = np.sort(_deterministic_topk_desc_idx(abs_r, k_val))
        topk_ms = (time.perf_counter() - t_top0) * 1000.0
        w_bits = actual_sparse_wire_bits(sorted_idx, b_val, d)
        q_sub, scale_a, scale_b = _quantize_sparse_subset(
            r_np[sorted_idx], bit_width=b_val, clip_percentile=clipping_percentile
        )
        q_full = np.zeros(d, dtype=np.float32)
        q_full[sorted_idx] = q_sub
        arm = "sp_8b" if b_val == 8 else "stc_1b"
        return _finish_active(
            q_full,
            k_val,
            b_val,
            w_bits,
            scale_a,
            arm,
            scale_b=scale_b,
            selected_indices=sorted_idx,
            topk_ms=topk_ms,
        )

    if method in (
        "topk4_capped_gr",
        "topk2_capped_gr",
        "topk2_capped_gr_05",
        "stc_capped_gr_02",
        "stc_capped_gr_02_screened",
        "stc_capped_gr",
        "stc_capped_gr_10",
        "stc_best_val",
    ):
        if method == "stc_capped_gr_02_screened" and total_bit_budget <= HEADER_BITS + SCALE_BITS + 1:
            return _no_update_result(
                e_np,
                dev,
                residual,
                infeasible_reason or NoUpdateReason.DEADLINE_EXCEEDED,
                staleness_decay,
                t0,
            )
        if method == "topk4_capped_gr":
            b_val = 4
            ratio = 0.25
        elif method == "topk2_capped_gr":
            b_val = 2
            ratio = 0.25
        elif method == "topk2_capped_gr_05":
            b_val = 2
            ratio = 0.05
        elif method in ("stc_capped_gr_02", "stc_capped_gr_02_screened"):
            b_val = 1
            ratio = 0.02
        elif method == "stc_capped_gr_10":
            b_val = 1
            ratio = 0.10
        elif method == "stc_best_val":
            b_val = 1 if capped_bit_width is None else int(capped_bit_width)
            ratio = 0.05 if capped_ratio is None else float(capped_ratio)
            if b_val not in (1, 2, 4):
                raise ValueError(f"stc_best_val bit_width must be in {{1, 2, 4}}, got {b_val}")
        else:
            b_val = 1
            ratio = 0.05
        if capped_ratio is not None:
            if not 0.0 < capped_ratio <= 1.0:
                raise ValueError(f"capped_ratio must lie in (0, 1], got {capped_ratio}")
            ratio = float(capped_ratio)
        extra_bits = 32 if b_val == 2 else 0
        k_target = max(1, min(d, int(ratio * d)))
        t_top0 = time.perf_counter()
        abs_r = np.abs(r_np)
        desc_idx = _deterministic_topk_desc_idx(abs_r, k_target)
        topk_ms = (time.perf_counter() - t_top0) * 1000.0
        best_k, w_bits = _max_feasible_k_golomb(
            desc_idx, d=d, bit_width=b_val, total_bit_budget=total_bit_budget, extra_scale_bits=extra_bits
        )
        if best_k <= 0:
            return _no_update_result(
                e_np,
                dev,
                residual,
                infeasible_reason or NoUpdateReason.DEADLINE_EXCEEDED,
                staleness_decay,
                t0,
                topk_ms=topk_ms,
            )
        sorted_idx = np.sort(desc_idx[:best_k])
        q_sub, scale_a, scale_b = _quantize_sparse_subset(
            r_np[sorted_idx], bit_width=b_val, clip_percentile=clipping_percentile
        )
        q_full = np.zeros(d, dtype=np.float32)
        q_full[sorted_idx] = q_sub
        alpha_guard: float | None = None
        guard_triggered = False
        if method == "stc_capped_gr_02_screened":
            max_allowed_mse = (1.0 - delta_min) * denom_r
            mse = float(np.dot(r_np - q_full, r_np - q_full))
            if mse > max_allowed_mse:
                if w_bits + GUARD_BITS > total_bit_budget:
                    return _no_update_result(
                        e_np,
                        dev,
                        residual,
                        infeasible_reason or NoUpdateReason.CONTRACTION_INFEASIBLE,
                        staleness_decay,
                        t0,
                        topk_ms=topk_ms,
                    )
                q_sel = q_sub
                target_sel = r_np[sorted_idx]
                q_denom = float(np.dot(q_sel, q_sel)) + 1e-12
                if q_denom > 1e-12:
                    raw_alpha = float(np.dot(target_sel, q_sel)) / q_denom
                    alpha_guard = max(0.0, min(1.0, raw_alpha))
                    q_guard = q_full * np.float32(alpha_guard)
                    mse_guard = float(np.dot(r_np - q_guard, r_np - q_guard))
                    if mse_guard <= max_allowed_mse:
                        q_full = q_guard.astype(np.float32, copy=False)
                        w_bits += GUARD_BITS
                        guard_triggered = True
                    else:
                        return _no_update_result(
                            e_np,
                            dev,
                            residual,
                            infeasible_reason or NoUpdateReason.CONTRACTION_INFEASIBLE,
                            staleness_decay,
                            t0,
                            topk_ms=topk_ms,
                        )
                else:
                    return _no_update_result(
                        e_np,
                        dev,
                        residual,
                        infeasible_reason or NoUpdateReason.CONTRACTION_INFEASIBLE,
                        staleness_decay,
                        t0,
                        topk_ms=topk_ms,
                    )
        return _finish_active(
            q_full,
            best_k,
            b_val,
            w_bits,
            scale_a,
            f"sp_{b_val}b",
            scale_b=scale_b,
            selected_indices=sorted_idx,
            topk_ms=topk_ms,
            alpha_guard=alpha_guard,
            guard_triggered=guard_triggered,
        )

    if method == "anycost_rate_map":
        # Offline rate-to-level map: chooses compression level strictly from total_bit_budget
        ladder: list[tuple[str, int, int, int]] = [
            ("dense_2b", d, 2, 32),
            ("dense_1b", d, 1, 0),
            ("sp_4b", max(1, min(d, int(round(0.25 * d)))), 4, 0),
            ("sp_2b", max(1, min(d, int(round(0.25 * d)))), 2, 32),
            ("sp_4b", max(1, min(d, int(round(0.10 * d)))), 4, 0),
            ("sp_2b", max(1, min(d, int(round(0.10 * d)))), 2, 32),
            ("sp_4b", max(1, min(d, int(round(0.05 * d)))), 4, 0),
            ("sp_8b", max(1, min(d, int(round(0.02 * d)))), 8, 0),
            ("sp_2b", max(1, min(d, int(round(0.05 * d)))), 2, 32),
            ("sp_4b", max(1, min(d, int(round(0.02 * d)))), 4, 0),
            ("sp_2b", max(1, min(d, int(round(0.02 * d)))), 2, 32),
        ]
        chosen_arm: tuple[str, int, int, int] | None = None
        for arm_name, k_val, b_val, extra_bits in ladder:
            wc_bits = (
                dense_wire_bits(b_val, d, extra_scale_bits=extra_bits)
                if k_val >= d
                else (total_wire_bits(k_val, b_val, d) + extra_bits)
            )
            if wc_bits <= total_bit_budget:
                chosen_arm = (arm_name, k_val, b_val, extra_bits)
                break
        if chosen_arm is None:
            return _no_update_result(
                e_np,
                dev,
                residual,
                infeasible_reason or NoUpdateReason.DEADLINE_EXCEEDED,
                staleness_decay,
                t0,
            )
        arm_name, k_val, b_val, extra_bits = chosen_arm
        if k_val >= d:
            w_bits = dense_wire_bits(b_val, d, extra_scale_bits=extra_bits)
            q_full, scale_a, scale_b = _quantize_sparse_subset(
                r_np, bit_width=b_val, clip_percentile=clipping_percentile
            )
            return _finish_active(q_full, d, b_val, w_bits, scale_a, arm_name, scale_b=scale_b)
        t_top0 = time.perf_counter()
        abs_r = np.abs(r_np)
        sorted_idx = np.sort(_deterministic_topk_desc_idx(abs_r, k_val))
        topk_ms = (time.perf_counter() - t_top0) * 1000.0
        w_bits = actual_sparse_wire_bits(sorted_idx, b_val, d, extra_scale_bits=extra_bits)
        q_sub, scale_a, scale_b = _quantize_sparse_subset(
            r_np[sorted_idx], bit_width=b_val, clip_percentile=clipping_percentile
        )
        q_full = np.zeros(d, dtype=np.float32)
        q_full[sorted_idx] = q_sub
        return _finish_active(
            q_full,
            k_val,
            b_val,
            w_bits,
            scale_a,
            arm_name,
            scale_b=scale_b,
            selected_indices=sorted_idx,
            topk_ms=topk_ms,
        )

    raise ValueError(f"Unknown bake-off compressor: {method!r}")
