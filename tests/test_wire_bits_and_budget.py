"""Unit tests for Spec v3.0 exact wire-bit formulas, B_max solver, and joint controller."""

from __future__ import annotations

import unittest

import torch

from heterocomp.compression.controller import JointCompressionController
from heterocomp.compression.quantizer import uniform_quantize_sparse
from heterocomp.compression.wire_bits import (
    NO_UPDATE_WIRE_BITS,
    index_bit_width,
    max_feasible_k,
    payload_index_bits,
    total_wire_bits,
)
from heterocomp.systems.budget import compute_max_payload_bits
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
        self.assertIn(res.bit_width, (2, 4, 8))
        self.assertLessEqual(
            res.wire_bits,
            total_wire_bits(res.k, res.bit_width or 2, 5000, res.guard_triggered),
        )
        self.assertEqual(next_e.shape, g.shape)

        # Rate-distortion mode (lambda_rd=2.5) picks lower bitrate than greedy MSE (lambda_rd=0.0)
        ctrl_rd = JointCompressionController(lambda_rd=2.5)
        res_rd, _ = ctrl_rd.compress(g, e, b_max=80000)
        self.assertTrue(res_rd.valid_update)
        self.assertIn(res_rd.bit_width, (2, 4))

        # Greedy MSE ablation (lambda_rd=0.0) minimizes MSE alone and picks 8-bit when budget allows
        ctrl_greedy = JointCompressionController(lambda_rd=0.0)
        res_greedy, _ = ctrl_greedy.compress(g, e, b_max=80000)
        self.assertEqual(res_greedy.bit_width, 8)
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
        # At 2-bit (step = clip_a = 1.0), 0.501 rounds up to 1.0 -> unguarded rel_mse > 0.95
        # Guard scales q down by alpha_guard ~ 0.501 so rel_mse drops well below 0.95
        vec = torch.full((1000,), 0.501, dtype=torch.float32)
        vec[0] = 1.0
        ctrl = JointCompressionController(bit_set=(2,), lambda_rd=0.0, clipping_percentile=99.9)
        res, _ = ctrl.compress(vec, torch.zeros_like(vec), b_max=5000)
        self.assertTrue(res.valid_update)
        self.assertTrue(res.guard_triggered)
        self.assertIsNotNone(res.alpha_guard)
        assert res.alpha_guard is not None
        self.assertGreater(res.alpha_guard, 0.4)
        self.assertLess(res.alpha_guard, 0.6)

        # Mild Gaussian with 8-bit budget does not trigger guard -> alpha_guard is None
        torch.manual_seed(1)
        g_mild = torch.randn(2000)
        res_clean, _ = JointCompressionController(lambda_rd=0.0).compress(
            g_mild, torch.zeros_like(g_mild), b_max=100000
        )
        self.assertFalse(res_clean.guard_triggered)
        self.assertIsNone(res_clean.alpha_guard)


if __name__ == "__main__":
    unittest.main()
