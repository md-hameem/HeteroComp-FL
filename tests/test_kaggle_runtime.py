"""Unit tests for Kaggle config, env path overrides, sharding, auto-resume, and time guard."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from heterocomp.config import load_config
from heterocomp.runtime.kaggle import (
    TimeBudgetGuard,
    build_sweep_jobs,
    is_run_complete,
    shard_jobs,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


class TestKaggleRuntime(unittest.TestCase):
    def test_kaggle_config_inherits_spec_v3(self) -> None:
        cfg = load_config(REPO_ROOT / "configs" / "kaggle.yaml")
        self.assertEqual(cfg["project"]["spec_version"], "v3.0")
        self.assertEqual(cfg["runtime"]["platform"], "kaggle")
        self.assertEqual(cfg["runtime"]["num_gpus"], 2)
        self.assertEqual(cfg["runtime"]["max_workers"], 4)
        self.assertEqual(cfg["seeds"], [13, 29, 47, 71, 101])

    def test_env_path_overrides(self) -> None:
        with mock.patch.dict(
            os.environ,
            {
                "HETEROCOMP_DATA_ROOT": "/kaggle/input/custom-ds",
                "HETEROCOMP_RUN_ROOT": "/kaggle/working/custom-runs",
            },
        ):
            cfg = load_config(REPO_ROOT / "configs" / "kaggle.yaml")
            self.assertEqual(cfg["paths"]["data_root"], "/kaggle/input/custom-ds")
            self.assertEqual(cfg["paths"]["run_root"], "/kaggle/working/custom-runs")

    def test_dual_gpu_sharding_partitions_all_jobs(self) -> None:
        jobs = build_sweep_jobs(
            tracks=["track_a", "track_b"],
            datasets=["uci_har", "wisdm"],
            methods=["heterocomp", "fedavg"],
            seeds=[13, 29],
            track_b_alphas=[0.1, 0.5],
        )
        # track_a: 1*2*2*2=8, track_b: 2*2*2*2=16 -> 24 total
        self.assertEqual(len(jobs), 24)
        shard0 = shard_jobs(jobs, shard_index=0, num_shards=2)
        shard1 = shard_jobs(jobs, shard_index=1, num_shards=2)
        self.assertEqual(len(shard0) + len(shard1), len(jobs))
        self.assertTrue(set(shard0).isdisjoint(set(shard1)))
        self.assertEqual(set(shard0) | set(shard1), set(jobs))

    def test_multi_radio_sweep_isolates_run_dirs(self) -> None:
        jobs = build_sweep_jobs(
            tracks=["track_a"],
            datasets=["uci_har"],
            methods=["heterocomp"],
            seeds=[13],
            radio_speeds=["500kbps", "100kbps"],
        )
        self.assertEqual(len(jobs), 2)
        dir_500 = jobs[0].run_dir("/tmp/runs")
        dir_100 = jobs[1].run_dir("/tmp/runs")
        self.assertNotEqual(dir_500, dir_100)
        self.assertIn("500kbps", dir_500.parts)
        self.assertIn("100kbps", dir_100.parts)

    def test_summarize_runs_excludes_ablations_by_default(self) -> None:
        from heterocomp.eval.plotting import summarize_runs

        with tempfile.TemporaryDirectory() as tmp:
            main_dir = Path(tmp) / "500kbps" / "track_a" / "uci_har" / "heterocomp" / "seed_13"
            abl_dir = Path(tmp) / "ablations" / "no_ef" / "500kbps" / "track_a" / "uci_har" / "heterocomp" / "seed_13"
            for d, val in ((main_dir, 0.90), (abl_dir, 0.70)):
                d.mkdir(parents=True)
                (d / "summary.json").write_text(
                    json.dumps(
                        {
                            "dataset": "uci_har",
                            "track": "track_a",
                            "method": "heterocomp",
                            "seed": 13,
                            "radio_speed": "500kbps",
                            "final_val_score": val,
                            "final_test_score": val,
                            "total_sim_bytes": 1000,
                            "reached_target": True,
                        }
                    ),
                    encoding="utf-8",
                )
            df_main = summarize_runs(tmp)
            df_all = summarize_runs(tmp, include_ablations=True)
            self.assertEqual(len(df_main), 1)
            self.assertEqual(len(df_all), 2)

    def test_auto_resume_detects_valid_summary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "run1"
            run_dir.mkdir()
            self.assertFalse(is_run_complete(run_dir))

            (run_dir / "summary.json").write_text("{bad json", encoding="utf-8")
            self.assertFalse(is_run_complete(run_dir))

            (run_dir / "summary.json").write_text(
                json.dumps({"reached_target": False, "report_label": "not reached"}),
                encoding="utf-8",
            )
            self.assertTrue(is_run_complete(run_dir))

    def test_time_budget_guard(self) -> None:
        guard = TimeBudgetGuard(max_hours=11.5)
        self.assertTrue(guard.has_budget(min_margin_seconds=300.0))
        expired = TimeBudgetGuard(max_hours=0.0)
        self.assertFalse(expired.has_budget(min_margin_seconds=1.0))


if __name__ == "__main__":
    unittest.main()
