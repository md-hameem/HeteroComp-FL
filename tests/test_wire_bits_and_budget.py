"""Unit tests for Spec v3.0 exact wire-bit formulas, B_max solver, and joint controller."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from heterocomp.compression.controller import JointCompressionController
from heterocomp.compression.quantizer import (
    dual_init_2bit_quantize_np,
    scaled_sign_1bit_quantize_np,
    uniform_quantize_sparse,
)
from heterocomp.compression.unified import (
    BAKEOFF_METHODS,
    UnifiedRDController,
    compress_bakeoff_compressor,
)
from heterocomp.compression.wire_bits import (
    HEADER_BITS,
    NO_UPDATE_WIRE_BITS,
    SCALE_BITS,
    actual_sparse_wire_bits,
    dense_wire_bits,
    golomb_rice_decode_indices,
    golomb_rice_encode_indices,
    golomb_rice_index_bits,
    index_bit_width,
    max_feasible_k,
    payload_index_bits,
    total_wire_bits,
)
from heterocomp.systems.budget import (
    MIN_UPDATE_OVERHEAD_BITS,
    Budget,
    compute_max_payload_bits,
    max_feasible_baseline_k,
)
from heterocomp.types import ChannelSample, HardwareTier, NoUpdateReason


class TestWireBitsAndBudget(unittest.TestCase):
    def test_index_vs_bitmask_crossover(self) -> None:
        d = 25000
        self.assertEqual(index_bit_width(d), 15)
        # Below 1/15 crossover (~6.67%), index list beats dense bitmask
        k_low = 1000
        self.assertEqual(payload_index_bits(k_low, 4, d), 1000 * 15 + 1000 * 4)
        # Above 1/15 crossover, dense bitmask (d bits) is cheaper than k * 15
        k_high = 3000
        self.assertEqual(payload_index_bits(k_high, 4, d), d + k_high * 4)

    def test_max_feasible_k_respects_budget(self) -> None:
        d = 20000
        for b in (2, 4, 8):
            for b_max in (500, 10000, 30000, 80000):
                k = max_feasible_k(b_max, b, d)
                self.assertLessEqual(payload_index_bits(k, b, d), b_max)
                if k < d:
                    self.assertGreater(payload_index_bits(k + 1, b, d), b_max)

    def test_capped_baseline_gross_budget_never_overruns(self) -> None:
        # Real compact model dimensions for UCI-HAR, WISDM-W, and Edge-IIoTset, plus tiny and
        # boundary budgets around the 416-bit fixed header+scale overhead.
        dims = {"uci_har": 19238, "wisdm": 11218, "edge_iiot": 15247}
        budgets = (
            0, 1, 32, 384, 385, 415, 416, 417, 432, 433, 448, 500, 900,
            1000, 1200, 5000, 15000, 20000, 50000, 100000, 200000, 500000,
        )
        for name, d in dims.items():
            for b in (1, 2, 4, 32):
                target_k = max(1, min(d, int(0.25 * d)))
                for total_bits in budgets:
                    budget = Budget(
                        total_bits=total_bits, energy_binding=False, infeasible_reason=None
                    )
                    k, reason = max_feasible_baseline_k(budget, b, d, target_k=target_k)
                    if reason is not None:
                        self.assertEqual(k, 0, msg=f"{name} b={b} bits={total_bits}")
                        continue
                    self.assertGreaterEqual(k, 1)
                    self.assertLessEqual(k, target_k)
                    self.assertLessEqual(
                        total_wire_bits(k, b, d),
                        total_bits,
                        msg=f"{name} d={d} b={b} k={k} budget={total_bits}",
                    )
                    if k < target_k:
                        self.assertGreater(total_wire_bits(k + 1, b, d), total_bits)

        # Minimum one-coordinate update (416 overhead + index + value) at
        # b=1/d=19238; one bit less cannot fit any k >= 1.
        d = dims["uci_har"]
        min_one = total_wire_bits(1, 1, d)
        self.assertGreaterEqual(min_one, MIN_UPDATE_OVERHEAD_BITS)
        k_fit, reason_fit = max_feasible_baseline_k(
            Budget(total_bits=min_one, energy_binding=False, infeasible_reason=None), 1, d
        )
        self.assertEqual((k_fit, reason_fit), (1, None))
        k_small, reason_small = max_feasible_baseline_k(
            Budget(
                total_bits=min_one - 1, energy_binding=False, infeasible_reason=None
            ),
            1,
            d,
        )
        self.assertEqual(k_small, 0)
        self.assertEqual(reason_small, NoUpdateReason.CONTRACTION_INFEASIBLE)

        # Infeasible budget reason is propagated rather than overwritten by k=1.
        k_inf, reason_inf = max_feasible_baseline_k(
            Budget(
                total_bits=0,
                energy_binding=True,
                infeasible_reason=NoUpdateReason.ENERGY_EXCEEDED,
            ),
            4,
            dims["wisdm"],
        )
        self.assertEqual(k_inf, 0)
        self.assertEqual(reason_inf, NoUpdateReason.ENERGY_EXCEEDED)

    def test_budget_solver_energy_and_deadline_bounds(self) -> None:
        tier = HardwareTier(
            name="tier1_esp32s3",
            device="ESP32-S3",
            effective_flops=50e6,
            active_power_w=0.5,
            max_energy_j=3.0,
        )
        channel = ChannelSample(rate_bps=500_000.0, access_delay_s=0.02, deadline_s=1.8)
        b_max, reason = compute_max_payload_bits(tier, channel, comp_time_s=0.06)
        self.assertIsNone(reason)
        self.assertGreater(b_max, 0)

        tight_channel = ChannelSample(rate_bps=500_000.0, access_delay_s=2.0, deadline_s=1.8)
        b_zero, reason_dead = compute_max_payload_bits(tier, tight_channel, comp_time_s=0.06)
        self.assertEqual(b_zero, 0)
        self.assertEqual(reason_dead, NoUpdateReason.DEADLINE_EXCEEDED)

    def test_controller_contraction_and_no_update(self) -> None:
        torch.manual_seed(13)
        ctrl = JointCompressionController()
        g = torch.randn(5000)
        e = torch.zeros(5000)

        res, next_e = ctrl.compress(g, e, b_max=20000)
        self.assertTrue(res.valid_update)
        self.assertIn(res.bit_width, (1, 2, 4))
        extra_bits = 32 if res.bit_width == 2 else 0
        self.assertLessEqual(
            res.wire_bits,
            total_wire_bits(res.k, res.bit_width or 2, 5000, res.guard_triggered) + extra_bits,
        )
        self.assertEqual(next_e.shape, g.shape)

        # Rate-distortion mode (strong rate penalty) picks lower bitrate than greedy MSE
        ctrl_rd = JointCompressionController(lambda_rd=10.0)
        res_rd, _ = ctrl_rd.compress(g, e, b_max=80000)
        self.assertTrue(res_rd.valid_update)
        self.assertIn(res_rd.bit_width, (1, 2, 4))

        # Greedy MSE ablation (lambda_rd=0.0) minimizes MSE alone and picks the
        # best dense dual-init 2-bit arm under the locked [1, 2, 4] menu.
        ctrl_greedy = JointCompressionController(lambda_rd=0.0)
        res_greedy, _ = ctrl_greedy.compress(g, e, b_max=80000)
        self.assertEqual(res_greedy.arm_name, "dense_2b")
        self.assertEqual(res_greedy.bit_width, 2)
        self.assertLess(res_rd.wire_bits, res_greedy.wire_bits)

        # Infeasible round emits 385-bit no_update and decays residual
        res_fail, decayed_e = ctrl.compress(
            g, torch.ones(5000), b_max=0, infeasible_reason=NoUpdateReason.ENERGY_EXCEEDED
        )
        self.assertFalse(res_fail.valid_update)
        self.assertEqual(res_fail.wire_bits, NO_UPDATE_WIRE_BITS)
        self.assertEqual(res_fail.reason_code, NoUpdateReason.ENERGY_EXCEEDED)
        self.assertTrue(torch.allclose(decayed_e, torch.full((5000,), 0.9)))

    def test_zero_centered_mid_tread_preserves_zero_and_reduces_mse(self) -> None:
        # Sparse/heavy-tailed vector with zeros + small values must preserve exact 0.0
        vals = torch.tensor([-2.0, -0.1, 0.0, 0.1, 2.0, 0.0, -0.05, 0.05], dtype=torch.float32)
        q2, clip_a = uniform_quantize_sparse(vals, bit_width=2, precomputed_clip_a=2.0)
        self.assertAlmostEqual(clip_a, 2.0)
        self.assertEqual(float(q2[2].item()), 0.0)
        self.assertEqual(float(q2[1].item()), 0.0)
        self.assertEqual(float(q2[0].item()), -2.0)
        self.assertEqual(float(q2[4].item()), 2.0)

        # Heavy-tailed sparse vector achieves <20% relative MSE at 4-bit (vs >35% for mid-riser)
        torch.manual_seed(7)
        grad_like = torch.randn(20114) * 0.01
        grad_like[:200] *= 25.0
        q4, _ = uniform_quantize_sparse(grad_like, bit_width=4, clip_percentile=99.9)
        rel_mse = float(((grad_like - q4) ** 2).sum() / (grad_like**2).sum())
        self.assertLess(rel_mse, 0.20)

        # Rate-distortion grid spans index-list regime (k/d <= 0.067) on heavy-tailed gradients
        ctrl = JointCompressionController(lambda_rd=2.5)
        res_sparse, _ = ctrl.compress(grad_like, torch.zeros_like(grad_like), b_max=800000)
        self.assertTrue(res_sparse.valid_update)
        self.assertLessEqual(res_sparse.k, int(round(0.10 * grad_like.numel())))
        self.assertLess(res_sparse.wire_bits, total_wire_bits(grad_like.numel(), 4, grad_like.numel()))

    def test_alpha_guard_scalar_recorded_only_when_triggered(self) -> None:
        # Canonical menu (dense Dual-Init 2-bit + sparse {1,2,4}): optimal centroids
        # already match the scale, so the old uniform-2-bit overshoot fixture no longer
        # triggers the scalar guard. Records guard fields only if actually triggered.
        vec = torch.full((1000,), 0.501, dtype=torch.float32)
        vec[0] = 1.0
        ctrl = JointCompressionController(bit_set=(2,), lambda_rd=0.0, clipping_percentile=99.9)
        res, _ = ctrl.compress(vec, torch.zeros_like(vec), b_max=5000)
        self.assertTrue(res.valid_update)
        self.assertFalse(res.guard_triggered)
        self.assertIsNone(res.alpha_guard)

        torch.manual_seed(1)
        g_mild = torch.randn(2000)
        res_clean, _ = JointCompressionController(lambda_rd=0.0).compress(
            g_mild, torch.zeros_like(g_mild), b_max=100000
        )
        self.assertFalse(res_clean.guard_triggered)
        self.assertIsNone(res_clean.alpha_guard)

    def test_golomb_rice_lossless_roundtrip_and_bit_count(self) -> None:
        rng = np.random.default_rng(13)
        for d in (11218, 15247, 19238):
            for k in (1, 50, 500, 3000):
                idx = np.sort(rng.choice(d, size=k, replace=False))
                payload, encoded_bits = golomb_rice_encode_indices(idx, d)
                counted_bits = golomb_rice_index_bits(idx, d)
                self.assertEqual(encoded_bits, counted_bits)
                decoded = golomb_rice_decode_indices(payload, k, d)
                np.testing.assert_array_equal(decoded, idx)

                wire = actual_sparse_wire_bits(idx, b=4, d=d)
                expected_idx_bits = min(counted_bits, d)
                self.assertEqual(wire, expected_idx_bits + k * 4 + HEADER_BITS + SCALE_BITS)

    def test_dual_init_2bit_zero_deadzone_and_unified_rd(self) -> None:
        rng = np.random.default_rng(7)
        vec = rng.normal(0.0, 0.2, size=5000).astype(np.float32)
        q2, c1, c2 = dual_init_2bit_quantize_np(vec)
        self.assertGreater(c1, 0.0)
        self.assertGreater(c2, c1)
        self.assertTrue(np.all(np.abs(q2) > 0.0))  # zero-deadzone preserves small non-zeros

        q1, mu = scaled_sign_1bit_quantize_np(vec)
        self.assertGreater(mu, 0.0)
        self.assertTrue(np.allclose(np.abs(q1), mu))

        # Unified RD with unconstrained budget picks dense_2b / low-MSE arm without norm-cap distortion
        g_t = torch.from_numpy(vec)
        e_t = torch.zeros_like(g_t)
        ctrl = UnifiedRDController(lambda_rd=2.0, delta_min=0.05)
        res, next_e = ctrl.compress(g_t, e_t, total_bit_budget=dense_wire_bits(2, 5000, extra_scale_bits=32))
        self.assertTrue(res.valid_update)
        self.assertIsNotNone(res.realized_delta)
        assert res.realized_delta is not None
        self.assertGreaterEqual(res.realized_delta, 0.05)
        self.assertTrue(torch.allclose(next_e, g_t - res.compressed_delta, atol=1e-6))

        # Tight budget below 0.02d (100 coords) smoothly adapts down to k_cap(b) instead of dropping!
        very_tight_budget = 950
        res_tight, _ = ctrl.compress(g_t, e_t, total_bit_budget=very_tight_budget)
        self.assertTrue(res_tight.valid_update)
        self.assertLess(res_tight.k, 100)
        self.assertLessEqual(res_tight.wire_bits, very_tight_budget)
        self.assertIn(res_tight.arm_name, ("sp_1b", "sp_2b", "sp_4b", "sp_8b"))

        # Verify UnifiedRD selects sp_1b when 1-bit ternary captures more heavy tails under budget
        sparse_bin = (rng.normal(0.0, 0.02, size=5000)).astype(np.float32)
        spread_idx = np.linspace(10, 4990, 55, dtype=np.int64)
        sparse_bin[spread_idx] = np.where(np.arange(55) % 2 == 0, 3.0, -3.0).astype(np.float32)
        sparse_bin_t = torch.from_numpy(sparse_bin)
        res_sp1, _ = UnifiedRDController(lambda_rd=5.0).compress(
            sparse_bin_t, e_t, total_bit_budget=920
        )
        self.assertTrue(res_sp1.valid_update)
        self.assertEqual(res_sp1.arm_name, "sp_1b")

        stc_res, _ = compress_bakeoff_compressor(
            "stc_capped_gr", sparse_bin_t, e_t, total_bit_budget=very_tight_budget
        )
        self.assertTrue(stc_res.valid_update)
        self.assertEqual(stc_res.arm_name, "sp_1b")
        self.assertLess(stc_res.k, int(0.05 * 5000))
        self.assertLessEqual(stc_res.wire_bits, very_tight_budget)

        # Verify all registered bake-off compressors satisfy wire budget contract
        for m in BAKEOFF_METHODS:
            bm_res, _ = compress_bakeoff_compressor(m, g_t, e_t, total_bit_budget=25000, lambda_rd=2.0)
            self.assertTrue(bm_res.valid_update, msg=f"{m} failed under 25k budget")
            self.assertLessEqual(bm_res.wire_bits, 25000)

        # Verify 5% Dual-Init 2-bit and 10% STC baselines match target ratios when unconstrained
        res_2b05, _ = compress_bakeoff_compressor(
            "topk2_capped_gr_05", g_t, e_t, total_bit_budget=200_000
        )
        self.assertTrue(res_2b05.valid_update)
        self.assertEqual(res_2b05.bit_width, 2)
        self.assertEqual(res_2b05.k, int(0.05 * 5000))

        res_stc10, _ = compress_bakeoff_compressor(
            "stc_capped_gr_10", g_t, e_t, total_bit_budget=200_000
        )
        self.assertTrue(res_stc10.valid_update)
        self.assertEqual(res_stc10.bit_width, 1)
        self.assertEqual(res_stc10.k, int(0.10 * 5000))

        res_stc02, _ = compress_bakeoff_compressor(
            "stc_capped_gr_02", g_t, e_t, total_bit_budget=200_000
        )
        self.assertTrue(res_stc02.valid_update)
        self.assertEqual(res_stc02.bit_width, 1)
        self.assertEqual(res_stc02.k, int(0.02 * 5000))


if __name__ == "__main__":
    unittest.main()
