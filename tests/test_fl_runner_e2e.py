"""End-to-end tests for dataset loaders, FL simulation runner, and Kaggle sweep auto-resume."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import matplotlib
import numpy as np
import pandas as pd  # type: ignore[import-untyped]

matplotlib.use("Agg")

from heterocomp.compression.wire_bits import HEADER_BITS, total_wire_bits
from heterocomp.config import load_config
from heterocomp.data.loaders import (
    DatasetBundle,
    audit_edge_iiot_serialization_leak,
    load_edge_iiot,
    load_uci_har,
    load_wisdm,
)
from heterocomp.eval.plotting import (
    aggregate_summary_table,
    check_pilot_gates,
    plot_convergence_and_bytes,
    plot_dataset_overview,
    plot_deadline_miss_and_energy,
    summarize_runs,
)
from heterocomp.fl.runner import RADIO_SPEED_KEYS, run_fl_experiment
from heterocomp.models import build_model
from heterocomp.runtime.kaggle import SweepJob, TimeBudgetGuard
from heterocomp.systems.budget import compute_client_budget
from heterocomp.systems.hardware import load_hardware_tiers
from heterocomp.types import ChannelSample

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_bakeoff_v2 import BakeoffV2Spec, generate_bakeoff_v2_report  # noqa: E402
from run_kaggle_sweep import run_sweep  # noqa: E402
from run_validation_bakeoff import (  # noqa: E402
    BakeoffSpec,
    generate_bakeoff_report,
)


def _make_synthetic_bundle(name: str = "uci_har") -> DatasetBundle:
    rng = np.random.default_rng(13)
    if name == "uci_har":
        clients_x = [rng.normal(size=(40, 561)).astype(np.float32) for _ in range(21)]
        clients_y = [rng.integers(0, 6, size=(40,), dtype=np.int64) for _ in range(21)]
        return DatasetBundle(
            name="uci_har",
            train_clients_x=clients_x,
            train_clients_y=clients_y,
            val_x=rng.normal(size=(60, 561)).astype(np.float32),
            val_y=rng.integers(0, 6, size=(60,), dtype=np.int64),
            test_x=rng.normal(size=(60, 561)).astype(np.float32),
            test_y=rng.integers(0, 6, size=(60,), dtype=np.int64),
            num_classes=6,
            metric_name="accuracy",
        )
    clients_x = [rng.normal(size=(40, 46)).astype(np.float32) for _ in range(10)]
    clients_y = [rng.integers(0, 15, size=(40,), dtype=np.int64) for _ in range(10)]
    return DatasetBundle(
        name="edge_iiot",
        train_clients_x=clients_x,
        train_clients_y=clients_y,
        val_x=rng.normal(size=(60, 46)).astype(np.float32),
        val_y=rng.integers(0, 15, size=(60,), dtype=np.int64),
        test_x=rng.normal(size=(60, 46)).astype(np.float32),
        test_y=rng.integers(0, 15, size=(60,), dtype=np.int64),
        num_classes=15,
        metric_name="macro_f1",
    )


class TestFLRunnerAndLoadersE2E(unittest.TestCase):
    def test_uci_har_loader_disjoint_subject_split(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "uci_har" / "UCI HAR Dataset"
            for split, subj_start, subj_end in (("train", 1, 22), ("test", 22, 31)):
                (root / split).mkdir(parents=True, exist_ok=True)
                rng = np.random.default_rng(subj_start)
                subs = np.repeat(np.arange(subj_start, subj_end), 10)
                x = rng.normal(size=(len(subs), 561)).astype(np.float32)
                y = (subs % 6) + 1
                np.savetxt(root / split / f"X_{split}.txt", x, fmt="%.5f")
                np.savetxt(root / split / f"y_{split}.txt", y, fmt="%d")
                np.savetxt(root / split / f"subject_{split}.txt", subs, fmt="%d")

            bundle = load_uci_har(tmp, seed=13, download=False)
            self.assertEqual(len(bundle.train_clients_x), 21)
            self.assertEqual(bundle.val_x.shape[0], 40)
            self.assertEqual(bundle.test_x.shape[0], 50)

    def test_edge_iiot_sorted_csv_stratified_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ds_dir = Path(tmp) / "edge_iiot" / "Selected dataset for ML and DL"
            ds_dir.mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(7)
            n_rows = 300
            cols = ["frame.time", "ip.src_host", "http.request.method", *(f"f{i}" for i in range(46))]
            data = rng.normal(size=(n_rows, 46))
            header = ",".join([*cols, "Attack_label", "Attack_type"])
            labels = np.repeat([f"atk_{c}" for c in range(15)], 20)
            lines = [header]
            for idx, (row, lbl) in enumerate(zip(data, labels, strict=True)):
                lines.append(
                    ",".join(
                        [
                            f"2022-01-01 00:00:{idx % 60:02d}",
                            f"10.0.0.{idx % 5}",
                            "GET" if idx % 2 == 0 else "POST",
                            *(f"{v:.4f}" for v in row),
                            "0" if lbl == "atk_0" else "1",
                            str(lbl),
                        ]
                    )
                )
            (ds_dir / "DNN-EdgeIIoT-dataset.csv").write_text("\n".join(lines), encoding="utf-8")

            bundle = load_edge_iiot(tmp, seed=13, num_features=46, session_block_size=20)
            self.assertEqual(len(bundle.train_clients_x), 10)
            self.assertEqual(bundle.train_clients_x[0].shape[1], 46)
            self.assertEqual(bundle.num_classes, 15)
            self.assertEqual(bundle.metric_name, "macro_f1")

    def test_wisdm_watch_8ch_resampling_and_orientation_invariance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            watch_dir = Path(tmp) / "wisdm" / "wisdm-dataset" / "raw" / "watch"
            (watch_dir / "accel").mkdir(parents=True, exist_ok=True)
            (watch_dir / "gyro").mkdir(parents=True, exist_ok=True)
            rng = np.random.default_rng(13)
            # 220 samples @ 20Hz = 11 seconds -> yields >= 2 windows of length 200 per act
            ts = np.arange(0, 220 * 50_000_000, 50_000_000, dtype=np.int64)
            for sid in range(1600, 1651):
                bias_x = float(sid - 1600) * 0.5
                a_rows = []
                g_rows = []
                for idx, t in enumerate(ts):
                    act = "A" if idx < 110 else "B"
                    # Create two >11s blocks: give both A and B enough span (offset B by 100s)
                    t_a = int(t) if act == "A" else int(t + 100_000_000_000)
                    a_rows.append(
                        f"{sid},{act},{t_a},{bias_x + rng.normal():.4f},{rng.normal():.4f},{rng.normal():.4f};"
                    )
                    g_rows.append(
                        f"{sid},{act},{t_a},{rng.normal():.4f},{rng.normal():.4f},{rng.normal():.4f};"
                    )
                # Ensure each activity spans >= 200 samples
                extra_ts = np.arange(110 * 50_000_000, 220 * 50_000_000, 50_000_000, dtype=np.int64)
                for t in extra_ts:
                    a_rows.append(f"{sid},A,{int(t)},{bias_x + rng.normal():.4f},{rng.normal():.4f},{rng.normal():.4f};")
                    g_rows.append(f"{sid},A,{int(t)},{rng.normal():.4f},{rng.normal():.4f},{rng.normal():.4f};")
                (watch_dir / "accel" / f"data_{sid}_accel_watch.txt").write_text("\n".join(a_rows), encoding="utf-8")
                (watch_dir / "gyro" / f"data_{sid}_gyro_watch.txt").write_text("\n".join(g_rows), encoding="utf-8")

            bundle = load_wisdm(tmp, seed=13, download=False, window_samples=200, stride_samples=100)
            self.assertEqual(len(bundle.train_clients_x), 35)
            self.assertEqual(bundle.train_clients_x[0].shape[1:], (8, 200))
            self.assertEqual(bundle.num_classes, 18)
            self.assertTrue(np.isfinite(bundle.val_x).all())
            self.assertTrue(np.isfinite(bundle.test_x).all())

    def test_fl_runner_all_methods_and_kaggle_auto_resume(self) -> None:
        cfg = load_config(ROOT_DIR / "configs" / "kaggle.yaml")
        cfg["federated"]["server_rounds"] = 2
        cfg["federated"]["local_steps_S"] = 2

        bundle = _make_synthetic_bundle("uci_har")
        methods = (
            "heterocomp",
            "fedavg",
            "fedprox",
            "scaffold",
            "topk",
            "qsgd",
            "fedsparq",
            "adamc",
            "topk4_fixed",
            "topk4_capped",
            "topk4_ef",
            "fl_cate",
            "fedadaptq",
        )
        with tempfile.TemporaryDirectory() as tmp:
            cfg["paths"]["run_root"] = tmp
            for method in methods:
                job = SweepJob(track="track_a", dataset="uci_har", method=method, seed=13)
                out_dir = job.run_dir(tmp)
                summary = run_fl_experiment(
                    cfg=cfg,
                    bundle=bundle,
                    track="track_a",
                    method=method,
                    seed=13,
                    run_dir=out_dir,
                    radio_speed="500kbps",
                    target_score=0.99,
                )
                self.assertTrue((out_dir / "summary.json").is_file())
                self.assertTrue((out_dir / "round_metrics.jsonl").is_file())
                self.assertTrue((out_dir / "client_metrics.jsonl").is_file())
                self.assertTrue((out_dir / "config_resolved.yaml").is_file())

                first_client = json.loads(
                    (out_dir / "client_metrics.jsonl").read_text(encoding="utf-8").splitlines()[0]
                )
                self.assertIn("alpha_guard", first_client)
                round_lines = (out_dir / "round_metrics.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(round_lines), 2)
                first_round = json.loads(round_lines[0])
                self.assertIn("sim_round_bytes", first_round)
                self.assertIn("host_round_wall_clock_s", first_round)
                self.assertIn("final_test_score", summary)
                if method in ("topk4_capped", "topk4_ef", "adamc"):
                    # Every sent update must fit the estimated gross budget (header+scale included).
                    tiers = load_hardware_tiers(cfg)
                    profile_key, _ = RADIO_SPEED_KEYS["500kbps"]
                    access_delay = float(cfg["radio_profiles"][profile_key]["access_delay_s"])
                    d_total = sum(p.numel() for p in build_model("uci_har").parameters())
                    for line in (
                        out_dir / "client_metrics.jsonl"
                    ).read_text(encoding="utf-8").splitlines():
                        row = json.loads(line)
                        if not row["valid_update"]:
                            continue
                        budget = compute_client_budget(
                            tiers[row["tier"]],
                            ChannelSample(
                                rate_bps=float(row["est_rate_bps"]),
                                access_delay_s=access_delay,
                                deadline_s=float(row["deadline_s"]),
                            ),
                            comp_time_s=float(row["sim_comp_time_s"]),
                            enforce_energy_cap=bool(
                                cfg.get("deadlines", {}).get("enforce_energy_cap", False)
                            ),
                        )
                        if method in ("topk4_capped", "topk4_ef"):
                            sent_bits = total_wire_bits(int(row["k"]), 4, d_total)
                        else:
                            sent_bits = (
                                d_total * 32 + HEADER_BITS
                                if int(row["k"]) >= d_total
                                else total_wire_bits(int(row["k"]), 32, d_total)
                            )
                        self.assertLessEqual(sent_bits, budget.total_bits)
                if method == "adamc":
                    fedavg_bytes = json.loads(
                        (
                            SweepJob("track_a", "uci_har", "fedavg", 13).run_dir(tmp)
                            / "summary.json"
                        ).read_text(encoding="utf-8")
                    )["total_sim_bytes"]
                    self.assertLess(summary["total_sim_bytes"], fedavg_bytes)

            # Verify sweep auto-resume skips already-completed runs
            jobs = [
                SweepJob(track="track_a", dataset="uci_har", method="heterocomp", seed=13),
                SweepJob(track="track_a", dataset="uci_har", method="fedavg", seed=13),
            ]
            stats = run_sweep(cfg, jobs, guard=TimeBudgetGuard(11.5), auto_resume=True)
            self.assertEqual(stats["skipped_complete"], 2)
            self.assertEqual(stats["executed"], 0)

            # Verify summary tables, pilot gate checks, and publication figure generation
            df = summarize_runs(tmp)
            self.assertEqual(len(df), len(methods))
            agg = aggregate_summary_table(df)
            self.assertIn("bytes_to_target_kb", agg.columns)
            self.assertIn("tier1_energy_mean_max_j", agg.columns)
            gates = check_pilot_gates(df, dataset="uci_har", track="track_a")
            self.assertGreaterEqual(len(gates), 4)

            fig_dir = Path(tmp) / "figs"
            p_data = plot_dataset_overview(bundle, bundle.train_clients_y, fig_dir / "data.png")
            p_fig3 = plot_convergence_and_bytes(df, "uci_har", "track_a", fig_dir / "fig3.png")
            p_fig4 = plot_deadline_miss_and_energy(df, "uci_har", "track_a", fig_dir / "fig4.png")
            for img in (p_data, p_fig3, p_fig4):
                self.assertTrue(img.is_file())
                self.assertGreater(img.stat().st_size, 0)

            # Verify tight deadline profile triggers misses on topk4_fixed cleanly
            with tempfile.TemporaryDirectory() as tmp_tight:
                tight_hc = run_fl_experiment(
                    cfg=cfg,
                    bundle=bundle,
                    track="track_a",
                    method="heterocomp",
                    seed=13,
                    run_dir=Path(tmp_tight) / "tight_hc",
                    radio_speed="100kbps_tight",
                    target_score=0.99,
                )
                tight_fk = run_fl_experiment(
                    cfg=cfg,
                    bundle=bundle,
                    track="track_a",
                    method="topk4_fixed",
                    seed=13,
                    run_dir=Path(tmp_tight) / "tight_fk",
                    radio_speed="100kbps_tight",
                    target_score=0.99,
                )
                self.assertLessEqual(tight_hc["deadline_miss_rate"], tight_fk["deadline_miss_rate"])

    def test_pre_tx_abstention_logs_zero_transmitted_payload(self) -> None:
        cfg = load_config(ROOT_DIR / "configs" / "kaggle.yaml")
        cfg["federated"]["server_rounds"] = 1
        cfg["federated"]["local_steps_S"] = 1
        cfg["compression"]["delta_min"] = 0.99
        bundle = _make_synthetic_bundle("uci_har")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "abstain"
            summary = run_fl_experiment(
                cfg=cfg,
                bundle=bundle,
                track="track_a",
                method="heterocomp",
                seed=13,
                run_dir=out_dir,
                radio_speed="100kbps_tight",
                target_score=0.99,
            )
            rows = [
                json.loads(line)
                for line in (out_dir / "client_metrics.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            self.assertGreater(len(rows), 0)
            self.assertTrue(all(r["reason_code"] == "contraction_infeasible" for r in rows))
            for row in rows:
                self.assertFalse(row["tx_started"])
                self.assertEqual(row["transmitted_payload_bits"], 0)
                self.assertEqual(row["delivered_payload_bits"], 0)
                self.assertGreater(row["control_bits"], 0)
            self.assertEqual(summary["delivered_update_pct"], 0.0)
            self.assertEqual(summary["delivered_payload_bytes"], 0)
            self.assertGreater(summary["control_overhead_bytes"], 0)

    def test_in_flight_deadline_and_energy_cutoff_ledger(self) -> None:
        bundle = _make_synthetic_bundle("uci_har")

        def _run_case(tmp: Path, name: str, cfg_mod, true_rate: float, est_rate: float) -> dict:
            cfg = load_config(ROOT_DIR / "configs" / "kaggle.yaml")
            cfg["federated"]["server_rounds"] = 1
            cfg["federated"]["local_steps_S"] = 1
            cfg_mod(cfg)
            out_dir = tmp / name
            with mock.patch(
                "heterocomp.fl.runner.sample_rayleigh_rate_bps", return_value=true_rate
            ), mock.patch(
                "heterocomp.fl.runner.sample_csi_rate_estimate",
                return_value=(est_rate, est_rate),
            ):
                summary = run_fl_experiment(
                    cfg=cfg,
                    bundle=bundle,
                    track="track_a",
                    method="heterocomp",
                    seed=13,
                    run_dir=out_dir,
                    radio_speed="100kbps_tight",
                    target_score=0.99,
                )
            rows = [
                json.loads(line)
                for line in (out_dir / "client_metrics.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            return {"summary": summary, "rows": rows}

        with tempfile.TemporaryDirectory() as tmp_s:
            tmp = Path(tmp_s)
            # Deadline cutoff: generous estimated budget, true rate too slow for 1.5 s deadline.
            deadline_case = _run_case(tmp, "deadline", lambda cfg: None, 20_000.0, 180_000.0)
            self.assertTrue(deadline_case["rows"])
            for row in deadline_case["rows"]:
                self.assertTrue(row["tx_started"])
                if row["reason_code"] == "deadline_exceeded":
                    self.assertEqual(row["delivered_payload_bits"], 0)
                    self.assertGreater(row["transmitted_payload_bits"], 0)
                    self.assertGreater(row["intended_payload_bits"], 0)
                    self.assertLess(
                        row["transmitted_payload_bits"], row["intended_payload_bits"]
                    )
                else:
                    self.assertEqual(row["reason_code"], "ok")
                    self.assertGreater(row["delivered_payload_bits"], 0)
            self.assertTrue(any(r["reason_code"] == "deadline_exceeded" for r in deadline_case["rows"]))
            summary = deadline_case["summary"]
            self.assertGreater(summary["on_air_cutoff_wasted_bytes"], 0)
            self.assertGreater(summary["transmitted_total_bytes"], summary["delivered_payload_bytes"])

            # Energy cutoff: long deadline, true rate so slow the 3 J cap cuts the upload mid-frame.
            def _long_deadlines(cfg) -> None:
                cfg["deadlines"]["enforce_energy_cap"] = True
                for tier_name in ("tier1_esp32s3", "tier2_pi_zero_2w", "tier3_gateway"):
                    cfg["deadlines"][tier_name]["100kbps_tight"] = 60.0

            energy_case = _run_case(tmp, "energy", _long_deadlines, 2_000.0, 200_000.0)
            for row in energy_case["rows"]:
                if row["reason_code"] == "energy_exceeded":
                    self.assertTrue(row["tx_started"])
                    self.assertEqual(row["delivered_payload_bits"], 0)
                    self.assertGreater(row["transmitted_payload_bits"], 0)
            self.assertTrue(any(r["reason_code"] == "energy_exceeded" for r in energy_case["rows"]))

    def test_three_round_fl_determinism_bit_exact(self) -> None:
        bundle = _make_synthetic_bundle("uci_har")
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            for idx in (0, 1):
                cfg = load_config(ROOT_DIR / "configs" / "kaggle.yaml")
                cfg["federated"]["server_rounds"] = 3
                cfg["federated"]["local_steps_S"] = 1
                out_dir = Path(tmp) / f"det_{idx}"
                summary = run_fl_experiment(
                    cfg=cfg,
                    bundle=bundle,
                    track="track_a",
                    method="heterocomp",
                    seed=13,
                    run_dir=out_dir,
                    radio_speed="100kbps_tight",
                    target_score=0.99,
                )
                results.append(summary)
        for key in ("final_val_score", "final_test_score", "total_sim_bytes",
                    "transmitted_total_bytes", "delivered_payload_bytes", "control_overhead_bytes"):
            self.assertEqual(results[0][key], results[1][key])

    def test_edge_iiot_serialization_leak_canonicalized_and_deduped(self) -> None:
        # Adversarial synthetic CSV mimicking F5 mixed '0' vs '0.0'/''/'None' encoding + duplicate rows
        rng = np.random.default_rng(99)
        n_per_class = 30
        rows = []
        for cls_idx in range(15):
            cls_name = "Normal" if cls_idx == 7 else f"Atk_{cls_idx}"
            for r_i in range(n_per_class):
                base_feats = [f"{v:.4f}" for v in rng.normal(size=44)]
                # Leak col 1: Normal -> '0.0', Attack -> '0' or ''
                leak_col_1 = "0.0" if cls_name == "Normal" else ("0" if r_i % 2 == 0 else "")
                # Leak col 2: Normal -> 'None', Attack -> 'nan' or '0.00' (plus mixed string 'GET')
                if r_i % 5 == 0:
                    leak_col_2 = "GET"
                else:
                    leak_col_2 = "None" if cls_name == "Normal" else ("nan" if r_i % 2 == 0 else "0.00")
                row = {
                    "frame.time": f"2022-01-01 00:00:{r_i:02d}",
                    "ip.src_host": f"10.0.0.{cls_idx}",
                    "leak_num_zero": leak_col_1,
                    "leak_cat_zero": leak_col_2,
                    **{f"f_{j}": base_feats[j] for j in range(44)},
                    "Attack_label": "0" if cls_name == "Normal" else "1",
                    "Attack_type": cls_name,
                }
                rows.append(row)
        # Inject exact duplicate rows from Normal and Attack across streams
        rows.extend(rows[:5])
        rows.extend(rows[120:125])
        df_raw = pd.DataFrame(rows)

        audit = audit_edge_iiot_serialization_leak(
            df_raw, seed=13, num_features=46, session_block_size=20
        )
        self.assertGreaterEqual(audit["mixed_absence_cols_before_count"], 2)
        self.assertEqual(audit["mixed_absence_cols_after_count"], 0)
        self.assertEqual(audit["dedup_removed"], 10)
        self.assertEqual(audit["cross_split_exact_duplicates_after"], 0)
        self.assertTrue(audit["leak_free_passed"])
        # Confirm BEFORE leak columns separated Normal/Attack trivially (>0.98) and dropped AFTER
        before_max = max(c["stump_acc_before"] for c in audit["per_column"])
        after_max = max(c["stump_acc_after"] for c in audit["per_column"])
        self.assertGreater(before_max, 0.98)
        self.assertLess(after_max, 0.95)

    def test_bakeoff_validation_only_and_csi_noise(self) -> None:
        cfg = load_config(ROOT_DIR / "configs" / "kaggle.yaml")
        cfg["federated"]["server_rounds"] = 2
        cfg["federated"]["local_steps_S"] = 2
        bundle = _make_synthetic_bundle("uci_har")

        with tempfile.TemporaryDirectory() as tmp:
            for method in (
                "fedavg_ref",
                "dense_sign_ef",
                "dense_2bit_ef",
                "sparse_02_8b_ef",
                "stc_golomb_ef",
                "stc_capped_gr",
                "topk4_capped_gr",
                "topk2_capped_gr",
                "anycost_rate_map",
                "unified_rd_controller",
            ):
                s = run_fl_experiment(
                    cfg=cfg,
                    bundle=bundle,
                    track="track_a",
                    method=method,
                    seed=13,
                    run_dir=Path(tmp) / method,
                    radio_speed="100kbps_tight",
                    lambda_rd=2.0,
                    rate_est_error_frac=0.15 if method == "unified_rd_controller" else 0.0,
                    skip_test_eval=True,
                )
                self.assertIsNone(s["final_test_score"])
                self.assertIn("energy_binding_pct", s)
                self.assertIn("arm_dense_1b_pct", s)
                if method == "unified_rd_controller" and s["min_realized_delta"] is not None:
                    self.assertGreaterEqual(s["min_realized_delta"], 0.05)

            # Verify generate_bakeoff_report works end-to-end on reached & uncensored runs
            cfg["paths"]["run_root"] = tmp
            ref_dir = BakeoffSpec(
                label="fedavg_ref",
                method="fedavg_ref",
                lambda_rd=0.0,
                track="track_a",
                dataset="uci_har",
                seed=13,
                radio_speed="100kbps_tight",
                subdir="main",
            ).run_dir(Path(tmp))
            run_fl_experiment(
                cfg=cfg,
                bundle=bundle,
                track="track_a",
                method="fedavg_ref",
                seed=13,
                run_dir=ref_dir,
                radio_speed="100kbps_tight",
                skip_test_eval=True,
            )
            rd2_dir = BakeoffSpec(
                label="unified_rd_lam2",
                method="unified_rd_controller",
                lambda_rd=2.0,
                track="track_a",
                dataset="uci_har",
                seed=13,
                radio_speed="100kbps_tight",
                subdir="main",
            ).run_dir(Path(tmp))
            run_fl_experiment(
                cfg=cfg,
                bundle=bundle,
                track="track_a",
                method="unified_rd_controller",
                seed=13,
                run_dir=rd2_dir,
                radio_speed="100kbps_tight",
                lambda_rd=2.0,
                skip_test_eval=True,
            )
            csi_dir = BakeoffSpec(
                label="unified_rd_lam2_csi15",
                method="unified_rd_controller",
                lambda_rd=2.0,
                rate_est_error_frac=0.15,
                track="track_a",
                dataset="uci_har",
                seed=13,
                radio_speed="100kbps_tight",
                subdir="csi_noise_15pct",
            ).run_dir(Path(tmp))
            run_fl_experiment(
                cfg=cfg,
                bundle=bundle,
                track="track_a",
                method="unified_rd_controller",
                seed=13,
                run_dir=csi_dir,
                radio_speed="100kbps_tight",
                lambda_rd=2.0,
                rate_est_error_frac=0.15,
                skip_test_eval=True,
            )
            out_md = Path(tmp) / "bakeoff_v1_report.md"
            md_text = generate_bakeoff_report(
                cfg=cfg, seed=13, radio_speed="100kbps_tight", report_path=out_md
            )
            self.assertTrue(out_md.is_file())
            self.assertIn("Part 2B", md_text)
            self.assertIn("unified_rd_lam2", md_text)
            self.assertNotIn("test_score", md_text.lower())

            # Verify csi_backoff_factor=0.85 eliminates ±15% CSI overflow & v2 report generates cleanly
            v2_csi_dir = BakeoffV2Spec(
                label="stc_capped_gr_csi15_bo85",
                method="stc_capped_gr",
                lambda_rd=0.0,
                rate_est_error_frac=0.15,
                csi_backoff_factor=0.85,
                track="track_a",
                dataset="uci_har",
                seed=13,
                radio_speed="100kbps_tight",
                subdir="csi_noise_15pct_backoff85",
            ).run_dir(Path(tmp))
            s_v2 = run_fl_experiment(
                cfg=cfg,
                bundle=bundle,
                track="track_a",
                method="stc_capped_gr",
                seed=13,
                run_dir=v2_csi_dir,
                radio_speed="100kbps_tight",
                rate_est_error_frac=0.15,
                csi_backoff_factor=0.85,
                skip_test_eval=True,
            )
            # Backoff eliminates CSI-overflow deadline misses. Legacy
            # deadline_miss_rate counts every no-update (including energy-exceeded
            # Tier 1 CNN clients under the approved measured FLOPs config).
            self.assertEqual(s_v2["deadline_exceeded_rate"], 0.0)
            self.assertEqual(
                s_v2["no_update_reason_counts"].get("deadline_exceeded", 0), 0
            )
            self.assertEqual(s_v2["bytes_to_target_accounting"], "uplink_only")
            self.assertFalse(s_v2["downlink_included_in_bytes_to_target"])
            self.assertGreater(s_v2["total_sim_downlink_bytes"], 0)
            v2_main_dir = BakeoffV2Spec(
                label="unified_rd_v2_lam5",
                method="unified_rd_controller",
                lambda_rd=5.0,
                track="track_a",
                dataset="uci_har",
                seed=13,
                radio_speed="100kbps_tight",
                subdir="main",
            ).run_dir(Path(tmp))
            s_v2_rd = run_fl_experiment(
                cfg=cfg,
                bundle=bundle,
                track="track_a",
                method="unified_rd_controller",
                seed=13,
                run_dir=v2_main_dir,
                radio_speed="100kbps_tight",
                lambda_rd=5.0,
                skip_test_eval=True,
            )
            self.assertIn("arm_sp_1b_pct", s_v2_rd)
            out_v2_md = Path(tmp) / "bakeoff_v2_report.md"
            v2_text = generate_bakeoff_v2_report(
                cfg=cfg, seed=13, radio_speed="100kbps_tight", report_path=out_v2_md
            )
            self.assertTrue(out_v2_md.is_file())
            self.assertIn("unified_rd_v2_lam5", v2_text)
            self.assertNotIn("test_score", v2_text.lower())


if __name__ == "__main__":
    unittest.main()
