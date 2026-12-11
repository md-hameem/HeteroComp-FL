"""Unit tests for Spec v3.0 exact wire-bit formulas, B_max solver, and joint controller."""

from __future__ import annotations

import unittest

import torch

from heterocomp.compression.controller import JointCompressionController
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

        # Sufficient contraction picks 4-bit over 8-bit when 4-bit achieves >=90% capture
        ctrl_suff = JointCompressionController(sufficient_contraction_delta=0.90)
        res_suff, _ = ctrl_suff.compress(g, e, b_max=80000)
        self.assertTrue(res_suff.valid_update)
        self.assertIn(res_suff.bit_width, (2, 4))

        # Greedy MSE mode (sufficient_contraction_delta=None) picks 8-bit when budget allows
        ctrl_greedy = JointCompressionController(sufficient_contraction_delta=None)
        res_greedy, _ = ctrl_greedy.compress(g, e, b_max=80000)
        self.assertEqual(res_greedy.bit_width, 8)
        self.assertLess(res_suff.wire_bits, res_greedy.wire_bits)

        # Infeasible round emits 385-bit no_update and decays residual
        res_fail, decayed_e = ctrl.compress(
            g, torch.ones(5000), b_max=0, infeasible_reason=NoUpdateReason.ENERGY_EXCEEDED
        )
        self.assertFalse(res_fail.valid_update)
        self.assertEqual(res_fail.wire_bits, NO_UPDATE_WIRE_BITS)
        self.assertEqual(res_fail.reason_code, NoUpdateReason.ENERGY_EXCEEDED)
        self.assertTrue(torch.allclose(decayed_e, torch.full((5000,), 0.9)))


if __name__ == "__main__":
    unittest.main()
