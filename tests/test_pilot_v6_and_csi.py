"""Tests for Gaussian/log-normal CSI preregistration and pre-registered Pilot v6 logic."""

from __future__ import annotations

import copy
import json
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from heterocomp.config import load_config, validate_spec_v3
from heterocomp.data.loaders import DatasetBundle
from heterocomp.fl.runner import run_fl_experiment
from heterocomp.repro import protocol_sha256
from heterocomp.systems.radio import (
    CSI_ERROR_MODELS,
    sample_csi_rate_estimate,
    validate_csi_parameters,
)

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from audit_pilot_v6_preflight import (  # noqa: E402
    audit_baselines_and_seeds,
    audit_pilot_v6_logs,
    run_centralized_validation_check,
)
from run_pilot_v6 import (  # noqa: E402
    PILOT_V6_ANCHORS_SCHEMA,
    PILOT_V6_REPORT_SCHEMA,
    build_pilot_v6_jobs,
    build_pilot_v6_report,
    compute_target_anchors,
    compute_target_from_ref,
    generate_pilot_v6_report,
    load_frozen_anchors,
    pilot_v6_csi_grid,
    render_pilot_v6_markdown,
    validate_pilot_v6_config,
)
from run_precheck import build_precheck_jobs, generate_precheck_report, run_precheck_jobs  # noqa: E402


def _edge_bundle() -> DatasetBundle:
    rng = np.random.default_rng(11)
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


def _uci_bundle() -> DatasetBundle:
    rng = np.random.default_rng(17)
    xs = [rng.normal(size=(20, 561)).astype(np.float32) for _ in range(21)]
    ys = [rng.integers(0, 6, size=(20,), dtype=np.int64) for _ in range(21)]
    return DatasetBundle(
        name="uci_har",
        train_clients_x=xs,
        train_clients_y=ys,
        val_x=rng.normal(size=(30, 561)).astype(np.float32),
        val_y=rng.integers(0, 6, size=(30,), dtype=np.int64),
        test_x=rng.normal(size=(10, 561)).astype(np.float32),
        test_y=rng.integers(0, 6, size=(10,), dtype=np.int64),
        num_classes=6,
        metric_name="accuracy",
    )


def _runner_cfg(rounds: int = 2) -> dict:
    cfg = load_config(ROOT_DIR / "configs" / "base.yaml")
    cfg["federated"]["server_rounds"] = rounds
    cfg["federated"]["local_steps_S"] = 1
    return cfg


class TestCsiErrorModel(unittest.TestCase):
    def test_gaussian_log_normal_is_gaussian_in_log_domain(self) -> None:
        true_rate = 100_000.0
        sigma = 0.20
        rng = np.random.default_rng(123)
        ratios = []
        for _ in range(4000):
            raw, est = sample_csi_rate_estimate(
                true_rate,
                rng,
                model="gaussian_log_normal",
                error_sigma=sigma,
                backoff_factor=1.0,
            )
            self.assertAlmostEqual(raw, est)
            ratios.append(math.log(raw / true_rate))
        logs = np.asarray(ratios)
        self.assertAlmostEqual(float(logs.mean()), 0.0, delta=0.02)
        self.assertAlmostEqual(float(logs.std()), sigma, delta=0.02)

    def test_gaussian_can_overestimate_while_bounded_uniform_cannot(self) -> None:
        true_rate = 100_000.0
        gauss_rng = np.random.default_rng(7)
        gauss_raw_over = 0
        gauss_est_over = 0
        for _ in range(4000):
            raw, est = sample_csi_rate_estimate(
                true_rate,
                gauss_rng,
                model="gaussian_log_normal",
                error_sigma=0.10,
                backoff_factor=0.85,
            )
            if raw > true_rate:
                gauss_raw_over += 1
            if est > true_rate:
                gauss_est_over += 1
            self.assertGreater(est, 0.0)
        # Raw log-normal error overestimates ~50% of the time.
        self.assertGreater(gauss_raw_over / 4000.0, 0.40)
        self.assertLess(gauss_raw_over / 4000.0, 0.60)
        # sigma=0.10, beta=0.85 still overestimates true rate for z > ln(1/0.85)/0.10 ~ 1.63,
        # so P(est > true) ~ 5.2%: misses remain possible and must be reported.
        self.assertGreater(gauss_est_over, 0)
        self.assertLess(gauss_est_over / 4000.0, 0.12)
        uniform_rng = np.random.default_rng(9)
        for _ in range(4000):
            _, est = sample_csi_rate_estimate(
                true_rate,
                uniform_rng,
                model="uniform",
                rate_est_error_frac=0.15,
                backoff_factor=0.85,
            )
            self.assertLess(est, true_rate)

    def test_zero_error_consumes_no_rng_draw(self) -> None:
        base = np.random.default_rng(5).random(5)
        for kwargs in (
            {"model": "uniform", "rate_est_error_frac": 0.0},
            {"model": "gaussian_log_normal", "error_sigma": 0.0},
        ):
            rng = np.random.default_rng(5)
            raw, est = sample_csi_rate_estimate(50_000.0, rng, **kwargs)
            self.assertEqual(raw, 50_000.0)
            self.assertEqual(est, 50_000.0)
            self.assertTrue(np.array_equal(rng.random(5), base))

    def test_invalid_csi_parameters_rejected(self) -> None:
        self.assertEqual(CSI_ERROR_MODELS, ("uniform", "gaussian_log_normal"))
        for kwargs in (
            {"model": "additive"},
            {"model": "gaussian_log_normal", "error_sigma": -0.1},
            {"model": "gaussian_log_normal", "error_sigma": 1.5},
            {"model": "gaussian_log_normal", "backoff_factor": 0.0},
            {"model": "gaussian_log_normal", "backoff_factor": 1.1},
            {"model": "uniform", "rate_est_error_frac": 1.0},
        ):
            with self.assertRaises(ValueError):
                validate_csi_parameters(**kwargs)

    def test_config_validates_csi_block(self) -> None:
        cfg = load_config(ROOT_DIR / "configs" / "base.yaml")
        self.assertEqual(cfg["csi"]["error_model"], "gaussian_log_normal")
        validate_spec_v3(cfg)
        for field, bad in (
            ("error_model", "additive"),
            ("sigma", -0.01),
            ("sigma", 1.5),
            ("backoff_factor", 0.0),
            ("backoff_factor", 1.2),
            ("uniform_error_frac", 1.0),
        ):
            broken = copy.deepcopy(cfg)
            broken["csi"][field] = bad
            with self.assertRaises(ValueError):
                validate_spec_v3(broken)


class TestRunnerCsiAndConvMetrics(unittest.TestCase):
    def test_gaussian_csi_split_stream_and_honest_logging(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            oracle_cfg = _runner_cfg()
            oracle_cfg["csi"]["sigma"] = 0.0
            oracle_cfg["csi"]["backoff_factor"] = 1.0
            noisy_cfg = _runner_cfg()
            noisy_cfg["csi"]["sigma"] = 0.20
            noisy_cfg["csi"]["backoff_factor"] = 0.85
            self.assertNotEqual(protocol_sha256(oracle_cfg), protocol_sha256(noisy_cfg))
            bundle = _edge_bundle()

            s_oracle = run_fl_experiment(
                cfg=oracle_cfg,
                bundle=bundle,
                track="track_a",
                method="heterocomp",
                seed=13,
                run_dir=root / "oracle",
                radio_speed="100kbps_tight",
                lambda_rd=2.5,
                skip_test_eval=True,
            )
            s_noisy = run_fl_experiment(
                cfg=noisy_cfg,
                bundle=bundle,
                track="track_a",
                method="heterocomp",
                seed=13,
                run_dir=root / "noisy",
                radio_speed="100kbps_tight",
                lambda_rd=2.5,
                skip_test_eval=True,
            )
            s_replay = run_fl_experiment(
                cfg=copy.deepcopy(noisy_cfg),
                bundle=bundle,
                track="track_a",
                method="heterocomp",
                seed=13,
                run_dir=root / "noisy_replay",
                radio_speed="100kbps_tight",
                lambda_rd=2.5,
                skip_test_eval=True,
            )
            oracle_rows = [
                json.loads(line) for line in (root / "oracle" / "client_metrics.jsonl").open()
            ]
            noisy_rows = [
                json.loads(line) for line in (root / "noisy" / "client_metrics.jsonl").open()
            ]
            replay_rows = [
                json.loads(line)
                for line in (root / "noisy_replay" / "client_metrics.jsonl").open()
            ]

        self.assertEqual(
            [(r["round_idx"], r["client_id"], r["true_rate_bps"]) for r in oracle_rows],
            [(r["round_idx"], r["client_id"], r["true_rate_bps"]) for r in noisy_rows],
        )
        self.assertNotEqual(
            [r["est_rate_bps"] for r in oracle_rows],
            [r["est_rate_bps"] for r in noisy_rows],
        )
        self.assertEqual(
            [(r["raw_est_rate_bps"], r["est_rate_bps"], r["true_rate_bps"]) for r in noisy_rows],
            [(r["raw_est_rate_bps"], r["est_rate_bps"], r["true_rate_bps"]) for r in replay_rows],
        )
        for row in noisy_rows:
            self.assertEqual(row["csi_error_model"], "gaussian_log_normal")
            self.assertAlmostEqual(row["csi_error_sigma"], 0.20)
        self.assertEqual(s_oracle["csi_error_model"], "gaussian_log_normal")
        self.assertAlmostEqual(s_oracle["csi_error_sigma"], 0.0)
        self.assertEqual(s_noisy["csi_error_model"], "gaussian_log_normal")
        self.assertAlmostEqual(s_noisy["csi_error_sigma"], 0.20)
        self.assertAlmostEqual(s_noisy["csi_backoff_factor"], 0.85)
        self.assertGreater(s_noisy["csi_raw_overestimate_rate"], 0.0)
        self.assertEqual(
            s_noisy["protocol_sha256"], protocol_sha256(noisy_cfg)
        )
        self.assertEqual(
            s_noisy["run_config_sha256"], s_replay["run_config_sha256"]
        )
        self.assertEqual(s_noisy["final_val_score"], s_replay["final_val_score"])
        self.assertIn("conv_param_fraction", s_noisy)

    def test_legacy_uniform_caller_remains_backward_compatible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _runner_cfg(rounds=1)
            s = run_fl_experiment(
                cfg=cfg,
                bundle=_edge_bundle(),
                track="track_a",
                method="heterocomp",
                seed=13,
                run_dir=Path(tmp) / "legacy",
                radio_speed="100kbps_tight",
                lambda_rd=2.5,
                rate_est_error_frac=0.15,
                csi_backoff_factor=0.85,
                skip_test_eval=True,
            )
        self.assertEqual(s["csi_error_model"], "uniform")
        self.assertAlmostEqual(s["rate_est_error_frac"], 0.15)
        self.assertAlmostEqual(s["csi_error_sigma"], 0.0)
        self.assertEqual(s["deadline_exceeded_rate"], 0.0)

    def test_conv_layer_selection_metrics_logged(self) -> None:
        rng = np.random.default_rng(19)
        wisdm_bundle = DatasetBundle(
            name="wisdm",
            train_clients_x=[rng.normal(size=(16, 8, 200)).astype(np.float32) for _ in range(10)],
            train_clients_y=[rng.integers(0, 18, size=(16,), dtype=np.int64) for _ in range(10)],
            val_x=rng.normal(size=(24, 8, 200)).astype(np.float32),
            val_y=rng.integers(0, 18, size=(24,), dtype=np.int64),
            test_x=rng.normal(size=(10, 8, 200)).astype(np.float32),
            test_y=rng.integers(0, 18, size=(10,), dtype=np.int64),
            num_classes=18,
            metric_name="accuracy",
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _runner_cfg(rounds=1)
            s_wisdm = run_fl_experiment(
                cfg=cfg,
                bundle=wisdm_bundle,
                track="track_a",
                method="heterocomp",
                seed=13,
                run_dir=Path(tmp) / "wisdm",
                radio_speed="100kbps_tight",
                lambda_rd=2.5,
                skip_test_eval=True,
            )
            rows = [json.loads(line) for line in (Path(tmp) / "wisdm" / "client_metrics.jsonl").open()]
            s_uci = run_fl_experiment(
                cfg=cfg,
                bundle=_uci_bundle(),
                track="track_a",
                method="heterocomp",
                seed=13,
                run_dir=Path(tmp) / "uci",
                radio_speed="100kbps_tight",
                lambda_rd=2.5,
                skip_test_eval=True,
            )
        self.assertAlmostEqual(s_wisdm["conv_param_fraction"], 2624 / 11218, places=6)
        self.assertIn("conv_selected_fraction", s_wisdm)
        self.assertIn("sparse_accepted_updates", s_wisdm)
        self.assertIn("sparse_zero_conv_update_rate", s_wisdm)
        self.assertTrue(all("conv_selected_params" in r for r in rows))
        if s_wisdm["conv_selected_fraction"] is not None:
            self.assertAlmostEqual(
                s_wisdm["conv_selection_ratio"],
                s_wisdm["conv_selected_fraction"] / s_wisdm["conv_param_fraction"],
                places=9,
            )
        self.assertEqual(s_uci["conv_param_fraction"], 0.0)
        self.assertEqual(s_uci["sparse_zero_conv_update_rate"], 0.0)


def _write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


class TestPilotV6Preregistration(unittest.TestCase):
    def test_config_jobs_and_grid_are_fixed(self) -> None:
        cfg = load_config(ROOT_DIR / "configs" / "pilot_v6.yaml")
        validate_pilot_v6_config(cfg)
        self.assertEqual(cfg["seeds"], [13])
        self.assertEqual(cfg["federated"]["server_rounds"], 200)
        self.assertAlmostEqual(float(cfg["pilot_v6"]["lambda_rd"]), 32.0)
        self.assertEqual(cfg["pilot_v6"]["d3_2_gate"]["dataset"], "wisdm")
        self.assertEqual(
            cfg["pilot_v6"]["methods"],
            ["heterocomp", "stc_capped_gr", "stc_capped_gr_02", "topk2_capped_gr_05"],
        )
        grid = pilot_v6_csi_grid(cfg)
        self.assertEqual(
            grid,
            [(0.10, 1.0), (0.10, 0.90), (0.10, 0.85), (0.20, 1.0), (0.20, 0.90), (0.20, 0.85)],
        )
        jobs = build_pilot_v6_jobs(cfg)
        self.assertEqual(len(jobs), 6 * 3 * 2 * 4)
        self.assertEqual(len({j.run_dir("/runs") for j in jobs}), len(jobs))
        self.assertTrue(all(j.seed == 13 and j.radio_speed == "100kbps_tight" for j in jobs))
        self.assertEqual(
            {(j.track, j.alpha) for j in jobs}, {("track_a", None), ("track_b", 0.1)}
        )

        for mutate in (
            lambda c: c["pilot_v6"].update({"round_horizon": 150}),
            lambda c: c["pilot_v6"].update({"validation_only": False}),
            lambda c: c["pilot_v6"]["csi"].update({"sigmas": [0.10]}),
            lambda c: c["pilot_v6"]["csi"].update({"backoffs": [1.0]}),
            lambda c: c["pilot_v6"]["methods"].remove("stc_capped_gr"),
            lambda c: c["pilot_v6"]["target_anchor"]["target_rules"].update(
                {"other_offset": 0.02}
            ),
        ):
            broken = copy.deepcopy(cfg)
            mutate(broken)
            with self.assertRaises(ValueError):
                validate_pilot_v6_config(broken)

    def test_target_rule_and_missing_dataset_anchor_behavior(self) -> None:
        rows = [{"val_score": 0.61} for _ in range(10)]
        a_ref, tau = compute_target_from_ref(rows, "uci_har")
        self.assertAlmostEqual(a_ref, 0.61)
        self.assertAlmostEqual(tau, 0.600)
        _, edge_tau = compute_target_from_ref(rows, "edge_iiot")
        self.assertAlmostEqual(edge_tau, 0.5900)

        with tempfile.TemporaryDirectory() as tmp:
            temp_data = str(Path(tmp) / "data")
            temp_runs = str(Path(tmp) / "runs")
            with patch.dict(
                os.environ,
                {
                    "HETEROCOMP_DATA_ROOT": temp_data,
                    "HETEROCOMP_RUN_ROOT": temp_runs,
                    "HETEROCOMP_SPLIT_ROOT": str(Path(tmp) / "splits"),
                },
            ):
                cfg = load_config(ROOT_DIR / "configs" / "pilot_v6.yaml")
                self.assertEqual(cfg["paths"]["data_root"], temp_data)
                self.assertEqual(cfg["paths"]["run_root"], temp_runs)

                # Explicit temp data_root must never fall back to global /kaggle paths even if they exist.
                from heterocomp.data.loaders import resolve_dataset_dir

                orig_exists = Path.exists

                def _fake_exists(p: Path) -> bool:
                    if str(p).replace("\\", "/").startswith("/kaggle/"):
                        return True
                    return orig_exists(p)

                with patch.object(Path, "exists", _fake_exists):
                    self.assertEqual(
                        resolve_dataset_dir(temp_data, "uci_har"),
                        Path(temp_data) / "uci_har",
                    )

                payload = compute_target_anchors(cfg, skip_missing_datasets=True)
                self.assertFalse(payload["complete"])
                self.assertEqual(set(payload["missing_datasets"]), {"uci_har", "wisdm", "edge_iiot"})
                self.assertFalse((Path(cfg["paths"]["run_root"]) / "pilot_v6_targets.json").exists())
                with self.assertRaises(FileNotFoundError):
                    compute_target_anchors(cfg, skip_missing_datasets=False)

                with self.assertRaises(FileNotFoundError):
                    load_frozen_anchors(
                        cfg, Path(cfg["paths"]["run_root"]) / "pilot_v6_targets.json"
                    )
                report = build_pilot_v6_report(cfg, run_root=Path(tmp) / "runs")
                self.assertEqual(report["status"], "blocked_missing_anchors")
                self.assertTrue(report["empirical_gate_blocked"])

    def test_report_schema_gate_decisions_and_missing_artifacts(self) -> None:
        cfg = load_config(ROOT_DIR / "configs" / "pilot_v6.yaml")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "runs"
            cfg["paths"]["run_root"] = str(root)
            # Empty run root: report must be explicit and blocked, never fabricated.
            blocked = build_pilot_v6_report(cfg, run_root=root)
            self.assertEqual(blocked["schema_version"], PILOT_V6_REPORT_SCHEMA)
            self.assertEqual(blocked["status"], "blocked_missing_anchors")
            self.assertTrue(blocked["empirical_gate_blocked"])
            self.assertEqual(blocked["present_run_count"], 0)
            self.assertIsNone(blocked["kill_gate"]["passed"])
            self.assertEqual(blocked["d3_2_gate"]["decision"], "pending_empirical_runs")
            blocked_md = render_pilot_v6_markdown(blocked)
            self.assertIn("INCOMPLETE / BLOCKED", blocked_md)

            # Build a synthetic, non-empirical fixture only to test report/gate logic.
            anchor_entries = {}
            for track, alpha in (("track_a", None), ("track_b", 0.1)):
                for ds in ("uci_har", "wisdm", "edge_iiot"):
                    key = f"{track}|alpha={'natural' if alpha is None else '0.1'}|{ds}"
                    anchor_entries[key] = {
                        "track": track,
                        "alpha": alpha,
                        "dataset": ds,
                        "a_ref": 0.52,
                        "tau": 0.50,
                        "source_run": str(root / "synthetic_ref"),
                    }
            _write_json(
                root / "pilot_v6_targets.json",
                {
                    "schema_version": PILOT_V6_ANCHORS_SCHEMA,
                    "protocol": "pilot_v6",
                    "seed": 13,
                    "round_horizon": 200,
                    "anchor_method": "fedavg_ref",
                    "ref_window_rounds": 10,
                    "target_rules": {
                        "edge_iiot_offset": 0.02,
                        "other_offset": 0.01,
                        "rounding": "floor_milli",
                    },
                    "complete": True,
                    "missing_datasets": [],
                    "anchors": anchor_entries,
                },
            )

            def _write_fixture(hetero_ema: float, stc_ema: float, starved: bool) -> None:
                for job in build_pilot_v6_jobs(cfg):
                    rdir = job.run_dir(root)
                    ema = hetero_ema if job.method == "heterocomp" else stc_ema
                    rounds = [
                        {"round_idx": 1, "ema_score": ema, "sim_cum_bytes": 1024},
                        {"round_idx": 2, "ema_score": ema, "sim_cum_bytes": 2048},
                    ]
                    _write_jsonl(rdir / "round_metrics.jsonl", rounds)
                    conv_sel = 100 if starved else 450
                    zero_conv = 8 if starved else 0
                    summary = {
                        "dataset": job.dataset,
                        "track": job.track,
                        "method": job.method,
                        "seed": job.seed,
                        "final_val_score": ema,
                        "total_sim_bytes": 2048,
                        "client_rounds": 40,
                        "deadline_miss_rate": 0.05,
                        "deadline_exceeded_rate": 0.02,
                        "no_update_reason_counts": {"deadline_exceeded": 1, "contraction_infeasible": 1},
                        "arm_sp_1b_pct": 60.0,
                        "arm_sp_2b_pct": 35.0,
                        "arm_no_update_pct": 5.0,
                        "csi_error_model": "gaussian_log_normal",
                        "csi_error_sigma": job.csi_sigma,
                        "csi_backoff_factor": job.csi_backoff,
                        "csi_raw_overestimate_rate": 0.1,
                        "csi_est_overestimate_rate": 0.05,
                        "conv_param_fraction": 2624 / 11218
                        if job.dataset == "wisdm"
                        else 0.0,
                        "conv_selected_fraction": conv_sel / 1000.0 if job.dataset == "wisdm" else None,
                        "conv_selection_ratio": (conv_sel / 1000.0) / (2624 / 11218)
                        if job.dataset == "wisdm"
                        else None,
                        "accepted_conv_selected_params": conv_sel,
                        "accepted_fc_selected_params": 1000 - conv_sel,
                        "sparse_accepted_updates": 10,
                        "sparse_zero_conv_updates": zero_conv,
                        "sparse_zero_conv_update_rate": zero_conv / 10.0,
                        "reached_target": True,
                    }
                    _write_json(rdir / "summary.json", summary)

            _write_fixture(hetero_ema=0.55, stc_ema=0.45, starved=True)
            report = build_pilot_v6_report(cfg, run_root=root)
            self.assertEqual(report["status"], "complete")
            self.assertFalse(report["empirical_gate_blocked"])
            self.assertEqual(report["present_run_count"], report["expected_run_count"])
            self.assertEqual(report["kill_gate"]["datasets_won"], 3)
            self.assertTrue(report["kill_gate"]["passed"])
            self.assertEqual(
                set(report["secondary_comparisons"].keys()),
                {"stc_capped_gr_02", "topk2_capped_gr_05"},
            )
            self.assertEqual(report["secondary_comparisons"]["stc_capped_gr_02"]["datasets_won"], 3)
            self.assertEqual(report["d3_2_gate"]["decision"], "implement_d3_2_per_tensor_topk")
            self.assertTrue(report["d3_2_gate"]["triggered"])
            self.assertEqual(report["runs"][0]["reached_target"], True)
            self.assertAlmostEqual(report["runs"][0]["contraction_infeasible_pct"], 2.5)
            self.assertIn("sp_1b:60.0%", report["runs"][0]["arm_share"])
            self.assertEqual(report["reach_summary"]["heterocomp"]["uci_har"]["reached"], 12)
            md = render_pilot_v6_markdown(report)
            self.assertIn("implement_d3_2_per_tensor_topk", md)
            self.assertIn("pass_proceed_to_evidence_campaign", md)
            self.assertIn("Matched-Byte Comparisons vs. Additional Baselines", md)
            self.assertIn("Deadl. %", md)
            self.assertIn("Contr.Inf %", md)
            self.assertIn("Arm Share", md)

            out_md = Path(tmp) / "report.md"
            out_json = Path(tmp) / "report.json"
            written = generate_pilot_v6_report(
                cfg, output_report=out_md, output_json=out_json, run_root=root
            )
            self.assertTrue(out_md.is_file() and out_json.is_file())
            loaded = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(loaded["schema_version"], PILOT_V6_REPORT_SCHEMA)
            self.assertEqual(written["kill_gate"]["passed"], True)

            # Flip fixture: candidate loses at matched bytes and no conv starvation.
            _write_fixture(hetero_ema=0.40, stc_ema=0.55, starved=False)
            # Remove topk2 runs to also exercise incomplete status handling.
            for job in build_pilot_v6_jobs(cfg):
                if job.method == "topk2_capped_gr_05":
                    for p in job.run_dir(root).glob("*"):
                        p.unlink()
            incomplete = build_pilot_v6_report(cfg, run_root=root)
            self.assertEqual(incomplete["status"], "incomplete_missing_runs")
            self.assertTrue(incomplete["empirical_gate_blocked"])
            self.assertEqual(incomplete["kill_gate"]["datasets_won"], 0)
            self.assertFalse(incomplete["kill_gate"]["passed"])
            self.assertEqual(incomplete["kill_gate"]["decision"], "fail_pivot_per_contingency")
            self.assertEqual(incomplete["d3_2_gate"]["decision"], "skip_d3_2_keep_sparse_bits_1_2_4")

    def test_precheck_job_matrix_unique_and_complete(self) -> None:
        cfg = load_config(ROOT_DIR / "configs" / "pilot_v6.yaml")
        jobs = build_precheck_jobs(cfg)
        self.assertEqual(len(jobs), 36)
        self.assertEqual(len({j.run_dir("/runs") for j in jobs}), len(jobs))
        methods = {j.method for j in jobs}
        self.assertEqual(
            methods,
            {"heterocomp", "stc_capped_gr_02", "stc_capped_gr", "topk2_capped_gr_05"},
        )
        lambdas = {j.lambda_rd for j in jobs if j.method == "heterocomp"}
        self.assertEqual(lambdas, {24.0, 28.0, 32.0})
        self.assertEqual(
            {(j.csi_sigma, j.csi_backoff, j.staleness_decay) for j in jobs},
            {(0.20, 0.85, 0.9)},
        )

    def test_precheck_report_populates_arm_share(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            with patch.dict(
                os.environ,
                {
                    "HETEROCOMP_DATA_ROOT": str(troot / "data"),
                    "HETEROCOMP_RUN_ROOT": str(troot / "runs"),
                    "HETEROCOMP_SPLIT_ROOT": str(troot / "splits"),
                },
            ):
                cfg = load_config(ROOT_DIR / "configs" / "pilot_v6.yaml")
                jobs = build_precheck_jobs(cfg)
                anchor_path = troot / "runs" / "precheck_v2" / "precheck_targets.json"
                _write_json(
                    anchor_path,
                    {
                        "anchors": {
                            "track_a|alpha=natural|uci_har": {
                                "track": "track_a",
                                "alpha": None,
                                "dataset": "uci_har",
                                "lr": 0.02,
                                "params": 19238,
                                "final_val_ema": 0.95,
                                "round8_val_ema": 0.85,
                                "tail10_min": 0.94,
                                "tail10_mean": 0.95,
                                "tau": 0.94,
                                "tier1_energy_mean_j": 0.4,
                                "tier1_energy_max_j": 0.9,
                                "source": "synthetic",
                            }
                        }
                    },
                )
                target_job = next(
                    j
                    for j in jobs
                    if j.dataset == "uci_har" and j.track == "track_a" and j.label == "heterocomp_lam28"
                )
                rdir = target_job.run_dir(troot / "runs")
                _write_json(
                    rdir / "summary.json",
                    {
                        "dataset": "uci_har",
                        "final_val_score": 0.955,
                        "total_sim_bytes": 512000,
                        "deadline_miss_rate": 0.01,
                        "deadline_exceeded_rate": 0.01,
                        "reached_target": True,
                        "arm_sp_1b_pct": 60.0,
                        "arm_sp_2b_pct": 30.0,
                        "arm_sp_4b_pct": 10.0,
                    },
                )
                _write_jsonl(
                    rdir / "round_metrics.jsonl",
                    [{"round_idx": 1, "ema_score": 0.955, "sim_cum_bytes": 512000}],
                )
                _write_jsonl(
                    rdir / "client_metrics.jsonl",
                    [
                        {
                            "tier": "tier1_esp32s3",
                            "sim_energy_j": 0.45,
                            "valid_update": True,
                            "arm_name": "sp_1b",
                            "k": 385,
                            "bit_width": 1,
                        },
                        {
                            "tier": "tier2_pi_zero2w",
                            "sim_energy_j": 0.10,
                            "valid_update": True,
                            "arm_name": "sp_2b",
                            "k": 962,
                            "bit_width": 2,
                        },
                    ],
                )
                out_md = troot / "precheck_report.md"
                out_json = troot / "precheck_report.json"
                payload = generate_precheck_report(cfg, output_md=out_md, output_json=out_json)
                md_text = out_md.read_text(encoding="utf-8")
                self.assertIn("sp_1b:50.0% sp_2b:50.0%", md_text)
                self.assertIn("k/d=", md_text)
                self.assertNotIn("`n/a`", md_text)
                self.assertEqual(len(payload["runs"]), 1)
                self.assertIn("sp_1b:50.0%", payload["runs"][0]["arm_share"])

    def test_run_precheck_jobs_uses_time_budget_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            troot = Path(tmp)
            with patch.dict(
                os.environ,
                {
                    "HETEROCOMP_DATA_ROOT": str(troot / "data"),
                    "HETEROCOMP_RUN_ROOT": str(troot / "runs"),
                    "HETEROCOMP_SPLIT_ROOT": str(troot / "splits"),
                },
            ):
                cfg = load_config(ROOT_DIR / "configs" / "pilot_v6.yaml")
                jobs = build_precheck_jobs(cfg)

                # Expired session budget stops before starting any job (uses TimeBudgetGuard.has_budget).
                with patch("run_precheck.TimeBudgetGuard.has_budget", return_value=False):
                    stopped = run_precheck_jobs(cfg, num_shards=2, shard_index=0)
                self.assertEqual(stopped["stopped_budget"], 1)
                self.assertEqual(stopped["executed"], 0)

                # When all shard jobs are already complete, guard.has_budget() allows cleanly skipping them.
                shard0 = [j for idx, j in enumerate(jobs) if idx % 2 == 0]
                for job in shard0:
                    _write_json(job.run_dir(tmp + "/runs") / "summary.json", {"reached_target": False})
                resumed = run_precheck_jobs(cfg, num_shards=2, shard_index=0)
                self.assertEqual(resumed["total"], len(shard0))
                self.assertEqual(resumed["skipped_complete"], len(shard0))
                self.assertEqual(resumed["stopped_budget"], 0)
                self.assertEqual(resumed["executed"], 0)

    def test_audit_pilot_v6_preflight_helpers(self) -> None:
        cfg = load_config(ROOT_DIR / "configs" / "base.yaml")
        base_seed = audit_baselines_and_seeds(cfg)
        self.assertTrue(base_seed["seed_independence"]["dirichlet_partition_differs"])
        self.assertTrue(base_seed["seed_independence"]["model_init_weights_differs"])
        self.assertTrue(base_seed["seed_independence"]["wireless_channel_and_csi_differ"])
        self.assertEqual(len(base_seed["baselines"]), 10)
        self.assertTrue(all(row["in_runner"] for row in base_seed["baselines"]))

        with tempfile.TemporaryDirectory() as tmp:
            runs_dir = Path(tmp) / "runs_pilot_v6"
            rdir = (
                runs_dir
                / "sigma_0.20"
                / "beta_0.90"
                / "track_a"
                / "wisdm"
                / "heterocomp"
                / "seed_13"
            )
            _write_jsonl(
                rdir / "client_metrics.jsonl",
                [
                    {
                        "tier": "tier1_esp32s3",
                        "sim_comp_time_s": 5.5776,
                        "deadline_s": 1.5,
                        "true_rate_bps": 80_000.0,
                        "est_rate_bps": 90_000.0,
                        "sim_energy_j": 2.85,
                        "sim_tx_bytes": 320,
                        "reason_code": "ok",
                    },
                    {
                        "tier": "tier1_esp32s3",
                        "sim_comp_time_s": 5.5776,
                        "deadline_s": 1.5,
                        "true_rate_bps": 80_000.0,
                        "est_rate_bps": 100_000.0,
                        "sim_energy_j": 2.80,
                        "sim_tx_bytes": 49,
                        "reason_code": "deadline_exceeded",
                    },
                    {
                        "tier": "tier1_esp32s3",
                        "sim_comp_time_s": 5.5776,
                        "deadline_s": 1.5,
                        "true_rate_bps": 80_000.0,
                        "est_rate_bps": 80_000.0,
                        "sim_energy_j": 2.79,
                        "sim_tx_bytes": 49,
                        "reason_code": "contraction_infeasible",
                    },
                ],
            )
            audit = audit_pilot_v6_logs(cfg, runs_dir=runs_dir)
            self.assertEqual(audit["files_audited"], 1)
            eng = audit["energy_by_tier"][0]
            self.assertAlmostEqual(eng["b_eng_lt_b_time_true_pct"], 100.0)
            self.assertAlmostEqual(eng["rem_energy_le_zero_pct"], 0.0)
            waste = audit["waste_by_stratum"][0]
            self.assertAlmostEqual(waste["abstained_pct"], 100.0 / 3.0, places=2)
            self.assertAlmostEqual(waste["lost_pct"], 100.0 / 3.0, places=2)
            # 80_000 * (1.5 - 0.05) / 8 / 1024 = 14.16 KB
            self.assertAlmostEqual(waste["wasted_on_air_cutoff_kb"], (80_000 * 1.45 // 8) / 1024.0, places=2)

            with patch("audit_pilot_v6_preflight.load_dataset_bundle", return_value=_edge_bundle()):
                cent = run_centralized_validation_check(
                    cfg, datasets=("edge_iiot",), seed=13, epochs=1, batch_size=32
                )
            self.assertEqual(len(cent), 2)
            self.assertTrue(all(row["status"] == "ok" for row in cent))


if __name__ == "__main__":
    unittest.main()
