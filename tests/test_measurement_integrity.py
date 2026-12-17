"""Tests for the 15 Dec audit fixes: RNG streams, no-update rule, logging, config menu, hashes."""

from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from heterocomp.compression.unified import compress_bakeoff_compressor
from heterocomp.config import load_config, validate_spec_v3
from heterocomp.data.loaders import DatasetBundle
from heterocomp.eval.metrics import evaluate_target_censoring
from heterocomp.fl.runner import _next_baseline_residual, _true_channel_check, run_fl_experiment
from heterocomp.repro import RunRngs, protocol_sha256
from heterocomp.types import HardwareTier, NoUpdateReason

ROOT_DIR = Path(__file__).resolve().parents[1]


def _bundle() -> DatasetBundle:
    rng = np.random.default_rng(7)
    xs = [rng.normal(size=(30, 46)).astype(np.float32) for _ in range(10)]
    ys = [rng.integers(0, 15, size=(30,), dtype=np.int64) for _ in range(10)]
    return DatasetBundle(
        name="edge_iiot",
        train_clients_x=xs,
        train_clients_y=ys,
        val_x=rng.normal(size=(40, 46)).astype(np.float32),
        val_y=rng.integers(0, 15, size=(40,), dtype=np.int64),
        test_x=rng.normal(size=(10, 46)).astype(np.float32),
        test_y=rng.integers(0, 15, size=(10,), dtype=np.int64),
        num_classes=15,
        metric_name="macro_f1",
    )


def _cfg(rounds: int = 3, rng_streams: str = "split") -> dict:
    cfg = load_config(ROOT_DIR / "configs" / "base.yaml")
    cfg["federated"]["server_rounds"] = rounds
    cfg["federated"]["local_steps_S"] = 2
    cfg["federated"]["rng_streams"] = rng_streams
    return cfg


def _run(cfg: dict, tmp: str, method: str, err: float, backoff: float) -> tuple[dict, list[dict]]:
    run_dir = Path(tmp) / f"{method}_{err}_{backoff}_{cfg['federated']['rng_streams']}"
    summary = run_fl_experiment(
        cfg=copy.deepcopy(cfg),
        bundle=_bundle(),
        track="track_a",
        method=method,
        seed=13,
        run_dir=run_dir,
        radio_speed="100kbps_tight",
        lambda_rd=10.0,
        rate_est_error_frac=err,
        csi_backoff_factor=backoff,
        skip_test_eval=True,
    )
    rows = [json.loads(line) for line in (run_dir / "client_metrics.jsonl").open()]
    return summary, rows


def _draws(rows: list[dict]) -> list[tuple[int, int, float]]:
    return [(r["round_idx"], r["client_id"], r["true_rate_bps"]) for r in rows]


class TestRngStreams(unittest.TestCase):
    def test_split_streams_isolate_csi_noise(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg()
            _, oracle = _run(cfg, tmp, "unified_rd_controller", 0.0, 1.0)
            _, noisy = _run(cfg, tmp, "unified_rd_controller", 0.15, 0.85)
        # Same clients, same true channel in every client-round; only the estimate differs.
        self.assertEqual(_draws(oracle), _draws(noisy))
        self.assertNotEqual([r["est_rate_bps"] for r in oracle], [r["est_rate_bps"] for r in noisy])

    def test_legacy_stream_reproduces_the_old_confound(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg(rng_streams="legacy")
            _, oracle = _run(cfg, tmp, "unified_rd_controller", 0.0, 1.0)
            _, noisy = _run(cfg, tmp, "unified_rd_controller", 0.15, 0.85)
        self.assertNotEqual(_draws(oracle), _draws(noisy))

    def test_common_random_numbers_across_methods(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg()
            _, stc = _run(cfg, tmp, "stc_capped_gr", 0.0, 1.0)
            _, topk2 = _run(cfg, tmp, "topk2_capped_gr", 0.0, 1.0)
        self.assertEqual(_draws(stc), _draws(topk2))

    def test_legacy_mode_is_one_shared_generator(self) -> None:
        legacy = RunRngs(13, num_clients=3, mode="legacy")
        self.assertIs(legacy.selection, legacy.channel)
        self.assertIs(legacy.csi, legacy.batches(2))
        split = RunRngs(13, num_clients=3, mode="split")
        self.assertIsNot(split.selection, split.channel)
        self.assertIsNot(split.batches(0), split.batches(1))
        with self.assertRaises(ValueError):
            RunRngs(13, num_clients=3, mode="other")


class TestNoUpdateRule(unittest.TestCase):
    def test_true_channel_check(self) -> None:
        tier = HardwareTier(
            name="t", device="d", effective_flops=1e9, active_power_w=1.0, max_energy_j=2.0
        )
        ok = _true_channel_check(1000, 1e4, 0.05, 1.0, tier, sim_comp_s=0.1)
        late = _true_channel_check(20_000, 1e4, 0.05, 1.0, tier, sim_comp_s=0.1)
        hungry = _true_channel_check(1000, 1e4, 0.05, 1.0, tier, sim_comp_s=1.95)
        self.assertIsNone(ok)
        self.assertEqual(late, NoUpdateReason.DEADLINE_EXCEEDED)
        self.assertEqual(hungry, NoUpdateReason.ENERGY_EXCEEDED)

    def test_missed_baseline_update_stays_in_error_feedback(self) -> None:
        r = torch.tensor([1.0, -2.0, 3.0])
        q = torch.tensor([0.0, -2.0, 3.0])
        old = torch.tensor([0.5, 0.5, 0.5])
        sent = _next_baseline_residual(r, q, old, sent=True, update_ef=True, staleness_decay=0.9)
        missed = _next_baseline_residual(r, q, old, sent=False, update_ef=True, staleness_decay=0.9)
        no_ef = _next_baseline_residual(r, q, old, sent=True, update_ef=False, staleness_decay=0.9)
        self.assertTrue(torch.equal(sent, r - q))
        self.assertTrue(torch.allclose(missed, 0.9 * old))
        self.assertTrue(torch.equal(no_ef, torch.zeros(3)))


class TestLoggingAndTargets(unittest.TestCase):
    def test_single_last_round_crossing_is_visible(self) -> None:
        info = evaluate_target_censoring([0.55, 0.59, 0.605, 0.6103], [1, 2, 3, 4], 0.6080, 2)
        self.assertFalse(info["reached_target"])
        self.assertEqual(info["rounds_at_or_above_target"], 1)
        self.assertEqual(info["longest_streak_at_or_above_target"], 1)
        self.assertEqual(info["first_round_at_or_above_target"], 4)

    def test_reached_run_reports_full_history(self) -> None:
        info = evaluate_target_censoring([0.7, 0.8, 0.81, 0.6, 0.9], [1, 2, 3, 4, 5], 0.75, 2)
        self.assertTrue(info["reached_target"])
        self.assertEqual(info["round_to_target"], 3)
        self.assertEqual(info["rounds_at_or_above_target"], 3)
        self.assertEqual(info["longest_streak_at_or_above_target"], 2)

    def test_summary_has_rates_reasons_and_fingerprints(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _cfg()
            s_stc, _ = _run(cfg, tmp, "stc_capped_gr", 0.0, 1.0)
            s_fedavg, _ = _run(cfg, tmp, "fedavg", 0.0, 1.0)
            cfg2 = _cfg()
            cfg2["compression"]["delta_min"] = 0.1
            s_other, _ = _run(cfg2, tmp, "stc_capped_gr", 0.0, 1.0)
        self.assertEqual(s_stc["client_rounds"], 3 * 5)
        self.assertEqual(len(s_stc["protocol_sha256"]), 64)
        self.assertEqual(s_stc["protocol_sha256"], s_fedavg["protocol_sha256"])
        self.assertNotEqual(s_stc["run_config_sha256"], s_fedavg["run_config_sha256"])
        self.assertNotEqual(s_stc["protocol_sha256"], s_other["protocol_sha256"])
        self.assertEqual(s_stc["rng_streams"], "split")
        total = sum(s_fedavg["no_update_reason_counts"].values())
        self.assertAlmostEqual(s_fedavg["no_update_rate"], total / s_fedavg["client_rounds"])
        self.assertEqual(s_fedavg["no_update_rate"], s_fedavg["deadline_miss_rate"])

    def test_protocol_hash_ignores_paths(self) -> None:
        cfg = _cfg()
        moved = copy.deepcopy(cfg)
        moved["paths"]["run_root"] = "/somewhere/else"
        self.assertEqual(protocol_sha256(cfg), protocol_sha256(moved))


class TestConfigMenu(unittest.TestCase):
    def test_menu_and_ratios_validate(self) -> None:
        cfg = _cfg()
        cfg["compression"]["unified"]["sparse_bits"] = [1, 2, 4]
        validate_spec_v3(cfg)
        for bad in ([3], []):
            broken = copy.deepcopy(cfg)
            broken["compression"]["unified"]["sparse_bits"] = bad
            with self.assertRaises(ValueError):
                validate_spec_v3(broken)
        broken = copy.deepcopy(cfg)
        broken["compression"]["capped_ratios"]["stc_capped_gr"] = 1.5
        with self.assertRaises(ValueError):
            validate_spec_v3(broken)
        broken = copy.deepcopy(cfg)
        broken["federated"]["rng_streams"] = "shared"
        with self.assertRaises(ValueError):
            validate_spec_v3(broken)

    def test_menu_without_8_bit_never_picks_sp_8b(self) -> None:
        g = torch.from_numpy(
            np.random.default_rng(3).standard_t(df=3, size=5000).astype(np.float32)
        )
        z = torch.zeros_like(g)
        default_menu, _ = compress_bakeoff_compressor(
            "unified_rd_controller", g, z, 10**7, lambda_rd=2.0
        )
        self.assertNotEqual(default_menu.arm_name, "sp_8b")
        self.assertNotEqual(default_menu.bit_width, 8)
        self.assertIn(default_menu.bit_width, (1, 2, 4))
        # Explicit legacy 8-bit fixture remains selectable when passed deliberately.
        legacy_menu, _ = compress_bakeoff_compressor(
            "unified_rd_controller", g, z, 10**7, lambda_rd=2.0, sparse_bits=(1, 2, 4, 8)
        )
        self.assertEqual(legacy_menu.arm_name, "sp_8b")
        self.assertEqual(legacy_menu.bit_width, 8)
        legacy_baseline, _ = compress_bakeoff_compressor(
            "sparse_02_8b_ef", g, z, 10**7, lambda_rd=2.0
        )
        self.assertEqual(legacy_baseline.arm_name, "sp_8b")
        self.assertEqual(legacy_baseline.bit_width, 8)

    def test_stc_ratio_override(self) -> None:
        g = torch.from_numpy(np.random.default_rng(4).normal(size=10_000).astype(np.float32))
        res, _ = compress_bakeoff_compressor(
            "stc_capped_gr", g, torch.zeros_like(g), 10**7, capped_ratio=0.02
        )
        q = res.compressed_delta.numpy()
        self.assertEqual(int(np.count_nonzero(q)), 200)
        self.assertEqual(len(np.unique(q)), 3)


if __name__ == "__main__":
    unittest.main()
