"""Tests for Protocol v7: outer_split_seed, rc_non_iid, stc_best_val, int8 downlink, radios, and P2 runner/eval."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from heterocomp.compression.unified import compress_bakeoff_compressor
from heterocomp.config import load_config
from heterocomp.data.loaders import DatasetBundle, build_track_clients, load_dataset_bundle
from heterocomp.data.splits import rc_non_iid_partition
from heterocomp.fl.runner import run_fl_experiment
from heterocomp.models import build_model

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from eval_p2_report import (  # noqa: E402
    build_p2_report,
    compute_minimax_regret,
    paired_bootstrap_ci,
    paired_t_ci,
    render_p2_markdown,
    score_at_byte_budget,
)
from run_p2_evidence import (  # noqa: E402
    build_p2_jobs,
    load_frozen_stc_best_val,
    validate_p2_config,
)
from run_p2_evidence import main as run_p2_main  # noqa: E402
from select_stc_best_val import build_stc_selector_jobs, freeze_stc_best_val  # noqa: E402


def _write_synth_uci_har(data_root: Path) -> None:
    uci_root = data_root / "uci_har" / "UCI HAR Dataset"
    (uci_root / "train").mkdir(parents=True, exist_ok=True)
    (uci_root / "test").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(101)
    # 21 train subjects + 9 test subjects = 30 subjects, 10 rows per subject
    tr_subj = np.repeat(np.arange(1, 22), 10)
    te_subj = np.repeat(np.arange(22, 31), 10)
    np.savetxt(uci_root / "train" / "subject_train.txt", tr_subj, fmt="%d")
    np.savetxt(uci_root / "test" / "subject_test.txt", te_subj, fmt="%d")
    np.savetxt(uci_root / "train" / "X_train.txt", rng.normal(size=(len(tr_subj), 561)), fmt="%.5f")
    np.savetxt(uci_root / "test" / "X_test.txt", rng.normal(size=(len(te_subj), 561)), fmt="%.5f")
    np.savetxt(uci_root / "train" / "y_train.txt", (np.arange(len(tr_subj)) % 6) + 1, fmt="%d")
    np.savetxt(uci_root / "test" / "y_test.txt", (np.arange(len(te_subj)) % 6) + 1, fmt="%d")


def _write_synth_edge_csv(data_root: Path) -> None:
    edge_dir = data_root / "edge_iiot"
    edge_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(202)
    n_classes = 15
    rows_per_cls = 45
    data: dict[str, object] = {}
    for j in range(46):
        data[f"feat_{j}"] = rng.normal(size=n_classes * rows_per_cls).round(5)
    data["Attack_type"] = [f"cls_{c:02d}" for c in range(n_classes) for _ in range(rows_per_cls)]
    pd.DataFrame(data).to_csv(edge_dir / "DNN-EdgeIIoT-dataset.csv", index=False)


def _uci_bundle(seed: int = 11) -> DatasetBundle:
    rng = np.random.default_rng(seed)
    xs = [rng.normal(size=(24, 561)).astype(np.float32) for _ in range(21)]
    ys = [np.array([(i + j) % 6 for i in range(24)], dtype=np.int64) for j in range(21)]
    return DatasetBundle(
        name="uci_har",
        train_clients_x=xs,
        train_clients_y=ys,
        val_x=rng.normal(size=(36, 561)).astype(np.float32),
        val_y=np.arange(36, dtype=np.int64) % 6,
        test_x=rng.normal(size=(18, 561)).astype(np.float32),
        test_y=np.arange(18, dtype=np.int64) % 6,
        num_classes=6,
        metric_name="accuracy",
    )


class TestProtocolV7(unittest.TestCase):
    def test_outer_split_seed_locks_val_test_across_seeds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            data_root = Path(tmp) / "data"
            _write_synth_uci_har(data_root)
            _write_synth_edge_csv(data_root)

            cfg = load_config(ROOT_DIR / "configs" / "base.yaml")
            cfg["paths"]["data_root"] = str(data_root)
            cfg["data"]["outer_split_seed"] = 13
            cfg["datasets"]["edge_iiot"]["session_block_size"] = 3

            for ds in ("uci_har", "edge_iiot"):
                b13 = load_dataset_bundle(ds, cfg, seed=13)
                b29 = load_dataset_bundle(ds, cfg, seed=29)
                np.testing.assert_array_equal(b13.val_y, b29.val_y)
                np.testing.assert_array_equal(b13.val_x, b29.val_x)
                np.testing.assert_array_equal(b13.test_y, b29.test_y)
                np.testing.assert_array_equal(b13.test_x, b29.test_x)

                # While Track B Dirichlet shards remain distinct across seeds 13 vs 29
                c13_x, c13_y = build_track_clients(b13, track="track_b", seed=13, alpha=0.1, num_clients_track_b=100)
                c29_x, c29_y = build_track_clients(b29, track="track_b", seed=29, alpha=0.1, num_clients_track_b=100)
                self.assertFalse(all(np.array_equal(a, b) for a, b in zip(c13_y, c29_y, strict=True)))

    def test_rc_non_iid_skews_tier1_rare_classes_and_runs(self) -> None:
        # Rare classes {0, 1} vs frequent classes {2, 3}
        labels = np.array([0] * 120 + [1] * 120 + [2] * 600 + [3] * 600, dtype=np.int64)
        tiers = ["tier1_esp32s3"] * 60 + ["tier2_pi_zero_2w"] * 25 + ["tier3_gateway"] * 15
        shards = rc_non_iid_partition(labels, tiers, alpha=0.1, seed=13, tier1_skew_power=3.0)
        self.assertEqual(len(shards), 100)
        t1_rare = [float(np.isin(labels[shards[i]], [0, 1]).mean()) for i in range(60)]
        other_rare = [float(np.isin(labels[shards[i]], [0, 1]).mean()) for i in range(60, 100)]
        self.assertGreater(float(np.mean(t1_rare)), float(np.mean(other_rare)))

        cfg = load_config(ROOT_DIR / "configs" / "base.yaml")
        cfg["federated"]["server_rounds"] = 2
        cfg["federated"]["local_steps_S"] = 1
        cfg["partitions"]["rc_non_iid"]["num_clients_train"] = 20
        cfg["partitions"]["rc_non_iid"]["clients_per_round"] = 5
        bundle = _uci_bundle()
        with tempfile.TemporaryDirectory() as tmp:
            summary = run_fl_experiment(
                cfg=cfg,
                bundle=bundle,
                track="rc_non_iid",
                method="heterocomp",
                seed=13,
                run_dir=Path(tmp) / "rc_run",
                alpha=0.1,
                radio_speed="100kbps_tight",
                lambda_rd=32.0,
                skip_test_eval=True,
            )
            self.assertEqual(summary["track"], "rc_non_iid")
            self.assertIn("abstained_pct", summary)

    def test_stc_best_val_compressor_and_freeze_script(self) -> None:
        import torch

        g = torch.randn(400)
        r = torch.zeros_like(g)
        res, _ = compress_bakeoff_compressor(
            method="stc_best_val",
            gradient=g,
            residual=r,
            total_bit_budget=100_000,
            capped_ratio=0.03,
            capped_bit_width=2,
        )
        self.assertTrue(res.valid_update)
        self.assertEqual(res.bit_width, 2)
        self.assertEqual(res.k, 12)
        with self.assertRaises(ValueError):
            compress_bakeoff_compressor(
                method="stc_best_val",
                gradient=g,
                residual=r,
                total_bit_budget=100_000,
                capped_ratio=0.03,
                capped_bit_width=8,
            )

        cfg = load_config(ROOT_DIR / "configs" / "p2_evidence.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            cfg["paths"]["run_root"] = str(Path(tmp) / "runs")
            jobs = build_stc_selector_jobs(cfg)
            self.assertEqual(len(jobs), 72)
            for job in jobs:
                rdir = job.run_dir(cfg["paths"]["run_root"])
                rdir.mkdir(parents=True, exist_ok=True)
                # Prefer r03_b2 explicitly cleanly
                val = 0.77 if job.arm_tag == "r03_b2" else 0.70
                (rdir / "summary.json").write_text(
                    json.dumps(
                        {
                            "final_val_score": val,
                            "final_test_score": None,
                            "total_sim_bytes": 50_000 + job.bit_width * 1000,
                            "no_update_rate": 0.0,
                        }
                    ),
                    encoding="utf-8",
                )
            out_file = Path(tmp) / "stc_best_val_frozen.json"
            frozen = freeze_stc_best_val(cfg, output_path=out_file)
            self.assertEqual(len(frozen["selected"]), 6)
            for ds in ("uci_har", "wisdm", "edge_iiot"):
                for trk in ("track_a", "track_b"):
                    self.assertEqual(frozen["by_dataset_track"][ds][trk]["arm_tag"], "r03_b2")

    def test_downlink_int8_radios_and_wasted_bytes_telemetry(self) -> None:
        cfg_fp32 = load_config(ROOT_DIR / "configs" / "base.yaml")
        cfg_fp32["federated"]["server_rounds"] = 2
        cfg_fp32["federated"]["local_steps_S"] = 1
        cfg_fp32["datasets"]["uci_har"]["clients_per_round_natural"] = 3
        bundle = _uci_bundle()
        d_total = sum(p.numel() for p in build_model("uci_har").parameters())

        cfg_int8 = copy.deepcopy(cfg_fp32)
        cfg_int8["compression"]["downlink_int8"] = True

        with tempfile.TemporaryDirectory() as tmp:
            s_fp32 = run_fl_experiment(
                cfg=cfg_fp32,
                bundle=bundle,
                track="track_a",
                method="heterocomp",
                seed=13,
                run_dir=Path(tmp) / "fp32",
                radio_speed="250kbps_loose",
                lambda_rd=32.0,
                skip_test_eval=True,
            )
            s_int8 = run_fl_experiment(
                cfg=cfg_int8,
                bundle=bundle,
                track="track_a",
                method="heterocomp",
                seed=13,
                run_dir=Path(tmp) / "int8",
                radio_speed="50kbps_extreme",
                lambda_rd=32.0,
                skip_test_eval=True,
            )
            self.assertFalse(s_fp32["downlink_int8"])
            self.assertTrue(s_int8["downlink_int8"])
            self.assertEqual(s_fp32["total_sim_downlink_bytes"], d_total * 4 * 2)
            self.assertEqual(s_int8["total_sim_downlink_bytes"], ((d_total * 8 + 32 + 7) // 8) * 2)
            self.assertEqual(
                s_int8["total_sim_up_plus_down_bytes"],
                s_int8["total_sim_bytes"] + s_int8["total_sim_downlink_bytes"],
            )

            # Force true-channel deadline_exceeded with dense_sign_ef under tight deadline on 50kbps
            cfg_tight = copy.deepcopy(cfg_fp32)
            cfg_tight["csi"] = {"error_model": "uniform", "uniform_error_frac": 0.99, "backoff_factor": 1.0}
            for tname in ("tier1_esp32s3", "tier2_pi_zero_2w", "tier3_gateway"):
                cfg_tight["deadlines"][tname]["50kbps_extreme"] = 0.15
            s_loss = run_fl_experiment(
                cfg=cfg_tight,
                bundle=bundle,
                track="track_a",
                method="dense_sign_ef",
                seed=13,
                run_dir=Path(tmp) / "loss",
                radio_speed="50kbps_extreme",
                skip_test_eval=True,
            )
            self.assertGreater(s_loss["lost_pct"], 0.0)
            self.assertGreater(s_loss["on_air_cutoff_wasted_bytes"], 0)
            self.assertAlmostEqual(s_loss["abstained_pct"], 0.0)

    def test_p2_config_job_counts_and_frozen_guard(self) -> None:
        cfg = load_config(ROOT_DIR / "configs" / "p2_evidence.yaml")
        validate_p2_config(cfg)
        self.assertEqual(len(build_p2_jobs(cfg, "prep_val")), 60)
        self.assertEqual(len(build_stc_selector_jobs(cfg)), 72)
        self.assertEqual(len(build_p2_jobs(cfg, "main")), 240)
        self.assertEqual(len(build_p2_jobs(cfg, "alpha05")), 120)
        self.assertEqual(len(build_p2_jobs(cfg, "rc_non_iid")), 60)
        self.assertEqual(len(build_p2_jobs(cfg, "radios")), 150)
        self.assertEqual(len(build_p2_jobs(cfg, "ablations")), 45)
        self.assertEqual(len(build_p2_jobs(cfg, "int8_dl")), 18)
        self.assertEqual(len(build_p2_jobs(cfg, "all")), 633)

        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "does_not_exist.json"
            with self.assertRaises(FileNotFoundError):
                load_frozen_stc_best_val(missing, ["uci_har", "wisdm", "edge_iiot"])
            with self.assertRaises(FileNotFoundError):
                run_p2_main(["--block", "main", "--frozen-stc-path", str(missing)])

    def test_eval_p2_report_minimax_regret_and_paired_cis(self) -> None:
        reg = compute_minimax_regret(
            {
                "heterocomp": 0.81,
                "stc_capped_gr": 0.78,
                "stc_best_val": 0.82,
                "dense_sign_ef": 0.70,
            }
        )
        self.assertAlmostEqual(reg["stc_best_val"], 0.0)
        self.assertAlmostEqual(reg["heterocomp"], 0.01)

        score = score_at_byte_budget(
            [{"sim_cum_bytes": 100, "ema_score": 0.5}, {"sim_cum_bytes": 250, "ema_score": 0.7}],
            byte_budget=200,
        )
        self.assertAlmostEqual(score, 0.5)

        diffs = [0.02, 0.015, 0.01, 0.025, 0.03]
        b_ci = paired_bootstrap_ci(diffs, n_resamples=1000, seed=13)
        t_ci = paired_t_ci(diffs)
        self.assertGreater(b_ci["ci_low"], 0.0)
        self.assertGreater(t_ci["ci_low"], 0.0)
        self.assertLess(t_ci["p_value"], 0.05)

        cfg = load_config(ROOT_DIR / "configs" / "p2_evidence.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            run_root = Path(tmp) / "runs"
            cfg["paths"]["run_root"] = str(run_root)
            sample_jobs = [
                j
                for j in build_p2_jobs(cfg, "main")
                if j.dataset == "uci_har"
                and j.track == "track_a"
                and j.method in ("heterocomp", "stc_best_val", "dense_sign_ef")
            ]
            for job in sample_jobs:
                rdir = job.run_dir(run_root)
                rdir.mkdir(parents=True, exist_ok=True)
                base_sc = 0.84 if job.method == "heterocomp" else 0.80
                (rdir / "summary.json").write_text(
                    json.dumps(
                        {
                            "final_val_score": base_sc,
                            "final_test_score": base_sc - 0.01,
                            "total_sim_bytes": 40_000,
                            "total_sim_up_plus_down_bytes": 80_000,
                            "abstained_pct": 1.0,
                            "lost_pct": 2.0,
                            "on_air_cutoff_wasted_bytes": 1024,
                            "mean_sim_energy_j": 0.4,
                            "reached_target": True,
                            "bytes_to_target": 20_000,
                        }
                    ),
                    encoding="utf-8",
                )
                (rdir / "round_metrics.jsonl").write_text(
                    json.dumps({"round_idx": 1, "sim_cum_bytes": 20_000, "ema_score": base_sc}) + "\n",
                    encoding="utf-8",
                )
            rep = build_p2_report(cfg, block="main")
            md = render_p2_markdown(rep)
            self.assertIn("Minimax Regret Summary", md)
            self.assertIn("Bootstrap 95% CI", md)

    def test_committed_prep_val_frozen_artifacts_valid(self) -> None:
        frozen_stc_path = ROOT_DIR / "experiments" / "stc_best_val_frozen.json"
        anchors_path = ROOT_DIR / "experiments" / "p2_val_anchors.json"
        cent_path = ROOT_DIR / "experiments" / "p2_centralized_val_ref.json"
        self.assertTrue(frozen_stc_path.is_file())
        self.assertTrue(anchors_path.is_file())
        self.assertTrue(cent_path.is_file())

        stc_payload = load_frozen_stc_best_val(frozen_stc_path, ["uci_har", "wisdm", "edge_iiot"])
        self.assertTrue(stc_payload["validation_only"])
        self.assertEqual(stc_payload["outer_split_seed"], 13)
        self.assertEqual(len(stc_payload["selected"]), 6)

        anchors_payload = json.loads(anchors_path.read_text(encoding="utf-8"))
        self.assertEqual(anchors_payload["schema_version"], "p2_val_anchors_v1")
        self.assertTrue(anchors_payload["validation_only"])
        self.assertEqual(len(anchors_payload["anchors"]), 12)
        for entry in anchors_payload["anchors"].values():
            self.assertEqual(len(entry["by_seed"]), 5)

        cent_payload = json.loads(cent_path.read_text(encoding="utf-8"))
        self.assertEqual(len(cent_payload), 6)
        self.assertTrue(all(row["status"] == "ok" for row in cent_payload))

    def test_clipped_2bit_strictly_differs_on_spike_vector_k305(self) -> None:
        import torch

        from heterocomp.compression.quantizer import (
            clipped_symmetric_2bit_quantize_np,
            dual_init_2bit_quantize_np,
        )
        from heterocomp.compression.unified import UnifiedRDController

        # 1. Direct subset call with k=305 (previously silent no-op via ceil(0.999*305)==305)
        vals_k = np.full(305, 0.01, dtype=np.float32)
        vals_k[0] = 100.0
        q_unclip, _, c2_u = dual_init_2bit_quantize_np(vals_k)
        q_clip, _, c2_c = clipped_symmetric_2bit_quantize_np(vals_k, clip_percentile=99.9)
        self.assertFalse(np.allclose(q_unclip, q_clip))
        self.assertLess(c2_c, c2_u)

        # 2. Controller-level comparison on full residual d=15247 (Edge-IIoT dim)
        r_np = np.full(15247, 0.01, dtype=np.float32)
        r_np[0] = 100.0
        g_t = torch.from_numpy(r_np)
        e_t = torch.zeros_like(g_t)
        ctrl_u = UnifiedRDController(lambda_rd=32.0, delta_min=0.05, clipped_2bit=False)
        ctrl_c = UnifiedRDController(lambda_rd=32.0, delta_min=-1.0, clipped_2bit=True)
        res_u, _ = ctrl_u.compress(g_t, e_t, total_bit_budget=40_000)
        res_c, _ = ctrl_c.compress(g_t, e_t, total_bit_budget=40_000)
        self.assertTrue(res_u.valid_update and res_c.valid_update)
        self.assertNotEqual(res_u.realized_delta, res_c.realized_delta)
        self.assertFalse(torch.allclose(res_u.compressed_delta, res_c.compressed_delta))

        # 3. Sub-block filter schedules strictly the 9 clipped_2b rerun jobs
        cfg = load_config(ROOT_DIR / "configs" / "p2_evidence.yaml")
        c2b_jobs = build_p2_jobs(cfg, "audit_clipped_2b")
        self.assertEqual(len(c2b_jobs), 9)
        self.assertTrue(all(j.method == "heterocomp_clipped_2b" for j in c2b_jobs))


if __name__ == "__main__":
    unittest.main()
