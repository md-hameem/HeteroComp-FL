"""Contract tests verifying frozen Spec v3.0 config, baselines, and <= 25k model budgets."""

from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np
import torch
from torch import nn

from heterocomp.baselines import list_baselines
from heterocomp.config import load_config
from heterocomp.data.splits import dirichlet_partition, inspect_edge_iiot_ordering
from heterocomp.eval.metrics import evaluate_target_censoring, update_ema
from heterocomp.models import build_model, count_parameters

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestConfigAndContracts(unittest.TestCase):
    def test_base_config_loads_and_matches_spec_v3(self) -> None:
        cfg = load_config(REPO_ROOT / "configs" / "base.yaml")
        self.assertEqual(cfg["project"]["spec_version"], "v3.0")
        self.assertEqual(cfg["seeds"], [13, 29, 47, 71, 101])
        self.assertEqual(cfg["compression"]["bit_set"], [1, 2, 4])
        self.assertEqual(cfg["compression"]["unified"]["sparse_bits"], [1, 2, 4])
        self.assertAlmostEqual(cfg["models"]["uci_har"]["flops_per_sample_mflops"], 0.079)
        self.assertAlmostEqual(cfg["models"]["wisdm"]["flops_per_sample_mflops"], 0.581)
        self.assertAlmostEqual(cfg["models"]["edge_iiot"]["flops_per_sample_mflops"], 0.078)
        self.assertAlmostEqual(cfg["federated"]["dataset_lr"]["uci_har"], 0.02)
        self.assertAlmostEqual(cfg["compression"]["capped_ratios"]["stc_capped_gr_02"], 0.02)
        self.assertAlmostEqual(cfg["compression"]["capped_ratios"]["stc_capped_gr_10"], 0.10)
        self.assertAlmostEqual(cfg["compression"]["capped_ratios"]["topk2_capped_gr_05"], 0.05)
        self.assertEqual(cfg["compression"]["selection_mode"], "rate_distortion")
        self.assertAlmostEqual(cfg["compression"]["delta_min"], 0.05)
        self.assertAlmostEqual(cfg["compression"]["lambda_rd"], 2.5)
        self.assertEqual(cfg["datasets"]["wisdm"]["sensor"], "smartwatch_only")
        self.assertEqual(cfg["datasets"]["wisdm"]["channels"], 8)
        self.assertEqual(cfg["datasets"]["edge_iiot"]["num_features"], 46)
        self.assertEqual(cfg["datasets"]["edge_iiot"]["session_block_size"], 20000)
        self.assertIn("100kbps_tight", cfg["deadlines"]["tier1_esp32s3"])
        self.assertIn("500kbps_tight", cfg["deadlines"]["tier1_esp32s3"])
        for ds in ("uci_har", "wisdm", "edge_iiot"):
            self.assertIn(cfg["federated"]["dataset_lr"][ds], cfg["federated"]["lr_grid"])

    def test_step0_config_extends_base(self) -> None:
        cfg = load_config(REPO_ROOT / "configs" / "step0_sanity.yaml")
        self.assertEqual(cfg["federated"]["server_rounds"], 50)
        self.assertEqual(cfg["seeds"], [13])
        self.assertEqual(cfg["compression"]["bit_set"], [1, 2, 4])
        self.assertEqual(cfg["compression"]["unified"]["sparse_bits"], [1, 2, 4])
        self.assertAlmostEqual(cfg["models"]["uci_har"]["flops_per_sample_mflops"], 0.079)
        self.assertAlmostEqual(cfg["models"]["wisdm"]["flops_per_sample_mflops"], 0.581)
        self.assertAlmostEqual(cfg["models"]["edge_iiot"]["flops_per_sample_mflops"], 0.078)

    def test_compression_menu_validator_edges(self) -> None:
        from heterocomp.config import validate_spec_v3

        cfg = load_config(REPO_ROOT / "configs" / "base.yaml")
        validate_spec_v3(cfg)
        # Any non-empty duplicate-free subset of the [1, 2, 4] menu is valid.
        subset_cfg = load_config(REPO_ROOT / "configs" / "base.yaml")
        subset_cfg["compression"]["bit_set"] = [4, 1]
        subset_cfg["compression"]["unified"]["sparse_bits"] = [2]
        validate_spec_v3(subset_cfg)
        for field, bad in (
            ("bit_set", []),
            ("bit_set", [2, 2]),
            ("bit_set", [8]),
            ("bit_set", [3]),
            ("bit_set", "1,2,4"),
        ):
            broken = load_config(REPO_ROOT / "configs" / "base.yaml")
            broken["compression"][field] = bad
            with self.assertRaises(ValueError):
                validate_spec_v3(broken)
        for bad in ([], [1, 1], [8], [3]):
            broken = load_config(REPO_ROOT / "configs" / "base.yaml")
            broken["compression"]["unified"]["sparse_bits"] = bad
            with self.assertRaises(ValueError):
                validate_spec_v3(broken)

    def test_all_models_under_25k_params(self) -> None:
        cfg = load_config(REPO_ROOT / "configs" / "base.yaml")
        shapes = {"uci_har": (2, 561), "wisdm": (2, 8, 200), "edge_iiot": (2, 46)}
        num_classes = {"uci_har": 6, "wisdm": 18, "edge_iiot": 15}
        expected_params = {"uci_har": 19238, "wisdm": 11218, "edge_iiot": 15247}
        for ds in ("uci_har", "wisdm", "edge_iiot"):
            model = build_model(ds)
            self.assertLessEqual(count_parameters(model), 25000)
            self.assertEqual(count_parameters(model), expected_params[ds])
            out = model(torch.randn(*shapes[ds]))
            self.assertEqual(tuple(out.shape), (2, num_classes[ds]))
            # Every compact model fits Tier-1 ESP32-S3 (50 MFLOP/s, 0.5W, 480 samples/rd) inside 3.0 J
            mflops = float(cfg["models"][ds]["flops_per_sample_mflops"])
            energy_j = 0.5 * (480.0 * mflops / 50.0)
            self.assertLessEqual(energy_j, 3.0, msg=f"{ds} Tier-1 round energy {energy_j:.3f}J > 3.0J")
            if ds == "wisdm":
                self.assertEqual(model.classifier[0].in_features, 112)
                self.assertTrue(any(isinstance(m, nn.Conv1d) and m.groups > 1 for m in model.modules()))
                self.assertTrue(any(isinstance(m, nn.GroupNorm) for m in model.modules()))
            else:
                self.assertFalse(any(isinstance(m, nn.Conv1d) for m in model.modules()))
            # Zero-variance inputs must produce finite gradients across all compact models
            zero_in = torch.zeros(*shapes[ds], requires_grad=True)
            model(zero_in).sum().backward()
            self.assertIsNotNone(zero_in.grad)
            assert zero_in.grad is not None
            self.assertTrue(torch.isfinite(zero_in.grad).all())
        self.assertEqual(count_parameters(build_model("uci_har", uci_har_hidden_dims=(40, 32))), 23990)

    def test_ablation_configs_extend_base_validly(self) -> None:
        abl_dir = REPO_ROOT / "configs" / "ablations"
        expected = ("no_ef.yaml", "greedy_mse.yaml", "no_staleness_decay.yaml", "snr_threshold.yaml")
        for fname in expected:
            cfg = load_config(abl_dir / fname)
            self.assertEqual(cfg["project"]["spec_version"], "v3.0")
        self.assertTrue(load_config(abl_dir / "no_ef.yaml")["compression"]["disable_error_feedback"])
        self.assertAlmostEqual(
            load_config(abl_dir / "greedy_mse.yaml")["compression"]["lambda_rd"], 0.0
        )

    def test_all_baselines_registered(self) -> None:
        self.assertEqual(
            list_baselines(),
            [
                "fedavg",
                "fedprox",
                "scaffold",
                "topk",
                "qsgd",
                "fedsparq",
                "adamc",
                "topk4_fixed",
                "topk4_capped",
                "fl_cate",
                "fedadaptq",
            ],
        )

    def test_edge_iiot_sorted_detection(self) -> None:
        sorted_report = inspect_edge_iiot_ordering(
            columns=["f1", "Attack_type"],
            labels=["A", "A", "B", "B", "C", "C"],
        )
        self.assertFalse(sorted_report["has_frame_time"])
        self.assertTrue(sorted_report["is_sorted_by_label"])
        self.assertEqual(sorted_report["recommended_split"], "stratified_session_chunks")

    def test_dirichlet_alpha01_100_clients_non_empty(self) -> None:
        # Mimic UCI-HAR scale: 7,234 train samples across 6 classes, 100 clients, alpha=0.1
        labels = np.repeat(np.arange(6, dtype=np.int64), 1206)[:7234]
        shards = dirichlet_partition(
            labels=labels, num_clients=100, alpha=0.1, seed=13, min_samples_per_client=1
        )
        self.assertEqual(len(shards), 100)
        self.assertTrue(all(len(s) >= 1 for s in shards))
        self.assertEqual(sum(len(s) for s in shards), len(labels))

    def test_right_censoring_protocol(self) -> None:
        ema = None
        emas = []
        for val in (0.60, 0.70, 0.75):
            ema = update_ema(ema, val, rho=0.7)
            emas.append(ema)
        res = evaluate_target_censoring(emas, [100, 200, 300], target_score=0.90)
        self.assertFalse(res["reached_target"])
        self.assertEqual(res["report_label"], "not reached")


if __name__ == "__main__":
    unittest.main()
