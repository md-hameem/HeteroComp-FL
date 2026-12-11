"""End-to-end tests for dataset loaders, FL simulation runner, and Kaggle sweep auto-resume."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")

from heterocomp.config import load_config
from heterocomp.data.loaders import DatasetBundle, load_edge_iiot, load_uci_har
from heterocomp.eval.plotting import (
    check_pilot_gates,
    plot_convergence_and_bytes,
    plot_dataset_overview,
    plot_deadline_miss_and_energy,
    summarize_runs,
)
from heterocomp.fl.runner import run_fl_experiment
from heterocomp.runtime.kaggle import SweepJob, TimeBudgetGuard

ROOT_DIR = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_kaggle_sweep import run_sweep  # noqa: E402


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
    clients_x = [rng.normal(size=(40, 61)).astype(np.float32) for _ in range(10)]
    clients_y = [rng.integers(0, 15, size=(40,), dtype=np.int64) for _ in range(10)]
    return DatasetBundle(
        name="edge_iiot",
        train_clients_x=clients_x,
        train_clients_y=clients_y,
        val_x=rng.normal(size=(60, 61)).astype(np.float32),
        val_y=rng.integers(0, 15, size=(60,), dtype=np.int64),
        test_x=rng.normal(size=(60, 61)).astype(np.float32),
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

            bundle = load_edge_iiot(tmp, seed=13, num_features=61, session_block_size=20)
            self.assertEqual(len(bundle.train_clients_x), 10)
            self.assertEqual(bundle.train_clients_x[0].shape[1], 61)
            self.assertEqual(bundle.num_classes, 15)
            self.assertEqual(bundle.metric_name, "macro_f1")

    def test_fl_runner_all_methods_and_kaggle_auto_resume(self) -> None:
        cfg = load_config(ROOT_DIR / "configs" / "kaggle.yaml")
        cfg["federated"]["server_rounds"] = 2
        cfg["federated"]["local_steps_S"] = 2

        bundle = _make_synthetic_bundle("uci_har")
        with tempfile.TemporaryDirectory() as tmp:
            cfg["paths"]["run_root"] = tmp
            for method in (
                "heterocomp",
                "fedavg",
                "fedprox",
                "scaffold",
                "topk",
                "qsgd",
                "fedsparq",
                "adamc",
                "topk4_ef",
                "fl_cate",
                "fedadaptq",
            ):
                job = SweepJob(track="track_a", dataset="uci_har", method=method, seed=13)
                out_dir = job.run_dir(tmp)
                summary = run_fl_experiment(
                    cfg=cfg,
                    bundle=bundle,
                    track="track_a",
                    method=method,
                    seed=13,
                    run_dir=out_dir,
                    target_score=0.99,
                )
                self.assertTrue((out_dir / "summary.json").is_file())
                self.assertTrue((out_dir / "round_metrics.jsonl").is_file())
                self.assertTrue((out_dir / "client_metrics.jsonl").is_file())
                self.assertTrue((out_dir / "config_resolved.yaml").is_file())

                round_lines = (out_dir / "round_metrics.jsonl").read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(round_lines), 2)
                first_round = json.loads(round_lines[0])
                self.assertIn("sim_round_bytes", first_round)
                self.assertIn("host_round_wall_clock_s", first_round)
                self.assertIn("final_test_score", summary)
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
            self.assertEqual(len(df), 11)
            gates = check_pilot_gates(df, dataset="uci_har", track="track_a")
            self.assertGreaterEqual(len(gates), 4)

            fig_dir = Path(tmp) / "figs"
            p_data = plot_dataset_overview(bundle, bundle.train_clients_y, fig_dir / "data.png")
            p_fig3 = plot_convergence_and_bytes(df, "uci_har", "track_a", fig_dir / "fig3.png")
            p_fig4 = plot_deadline_miss_and_energy(df, "uci_har", "track_a", fig_dir / "fig4.png")
            for img in (p_data, p_fig3, p_fig4):
                self.assertTrue(img.is_file())
                self.assertGreater(img.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
