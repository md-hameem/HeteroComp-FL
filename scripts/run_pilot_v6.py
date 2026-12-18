"""Pre-registered Pilot v6 runner: 200-round, Validation-only, Gaussian/log-normal CSI."""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
for _p in (SRC_DIR,):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from heterocomp.config import load_config  # noqa: E402
from heterocomp.data.loaders import DatasetBundle, load_dataset_bundle  # noqa: E402
from heterocomp.eval.metrics import evaluate_target_censoring  # noqa: E402
from heterocomp.fl.runner import run_fl_experiment  # noqa: E402
from heterocomp.repro import protocol_sha256  # noqa: E402
from heterocomp.runtime.kaggle import TimeBudgetGuard, is_run_complete, shard_jobs  # noqa: E402

PILOT_V6_CONFIG_SCHEMA = "pilot_v6_config_v1"
PILOT_V6_ANCHORS_SCHEMA = "pilot_v6_targets_v1"
PILOT_V6_REPORT_SCHEMA = "pilot_v6_report_v1"
PILOT_V6_REQUIRED_SIGMAS = (0.10, 0.20)
PILOT_V6_REQUIRED_BACKOFFS = (1.0, 0.90, 0.85)
MODEL_DIMS: dict[str, int] = {"uci_har": 19238, "wisdm": 11218, "edge_iiot": 15247}


@dataclass(frozen=True)
class PilotV6Job:
    """One pre-registered Pilot v6 validation run."""

    track: str
    alpha: float | None
    dataset: str
    method: str
    csi_sigma: float
    csi_backoff: float
    seed: int
    radio_speed: str

    def run_dir(self, run_root: str | Path) -> Path:
        tag = f"{self.track}_alpha{self.alpha}" if self.alpha is not None else self.track
        return (
            Path(run_root)
            / "pilot_v6"
            / f"sigma_{self.csi_sigma:.2f}"
            / f"beta_{self.csi_backoff:.2f}"
            / tag
            / self.dataset
            / self.method
            / f"seed_{self.seed}"
        )


def _pilot_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    pilot = cfg.get("pilot_v6")
    if not isinstance(pilot, dict):
        raise ValueError("Pilot v6 requires a mapping under `pilot_v6` in the config")
    return pilot


def _tracks(cfg: dict[str, Any]) -> list[tuple[str, float | None]]:
    tracks: list[tuple[str, float | None]] = []
    for item in _pilot_cfg(cfg).get("tracks", []):
        track = str(item["track"])
        alpha_raw = item.get("alpha")
        alpha = None if alpha_raw is None else float(alpha_raw)
        tracks.append((track, alpha))
    return tracks


def _stratum_key(track: str, alpha: float | None, dataset: str) -> str:
    alpha_tag = "natural" if alpha is None else f"{float(alpha):g}"
    return f"{track}|alpha={alpha_tag}|{dataset}"


def validate_pilot_v6_config(cfg: dict[str, Any]) -> None:
    """Validate the frozen Pilot v6 pre-registration fields before any run."""
    pilot = _pilot_cfg(cfg)
    if pilot.get("schema_version") != PILOT_V6_CONFIG_SCHEMA:
        raise ValueError(f"pilot_v6.schema_version must be {PILOT_V6_CONFIG_SCHEMA!r}")
    if pilot.get("validation_only") is not True:
        raise ValueError("pilot_v6.validation_only must be true (Test split is forbidden)")
    horizon = int(pilot.get("round_horizon", 0))
    if horizon != 200:
        raise ValueError(f"pilot_v6.round_horizon must be 200, got {horizon}")
    if int(cfg.get("federated", {}).get("server_rounds", 0)) != horizon:
        raise ValueError("federated.server_rounds must equal pilot_v6.round_horizon (200)")
    seed = int(pilot.get("seed", -1))
    if seed < 0 or [int(s) for s in cfg.get("seeds", [])] != [seed]:
        raise ValueError("pilot_v6 requires a fixed single seed matching cfg.seeds")
    if not isinstance(pilot.get("radio_speed"), str) or not pilot["radio_speed"]:
        raise ValueError("pilot_v6.radio_speed must be a non-empty string")
    datasets = list(pilot.get("datasets", []))
    if not datasets or any(str(d) not in cfg.get("datasets", {}) for d in datasets):
        raise ValueError("pilot_v6.datasets must be non-empty and declared in cfg.datasets")
    methods = list(pilot.get("methods", []))
    if not methods:
        raise ValueError("pilot_v6.methods must be non-empty")
    kill = pilot.get("kill_gate", {})
    if kill.get("candidate") not in methods or kill.get("baseline") not in methods:
        raise ValueError("pilot_v6 kill gate candidate and baseline must be in pilot_v6.methods")
    if int(kill.get("min_dataset_wins", 0)) < 1:
        raise ValueError("pilot_v6.kill_gate.min_dataset_wins must be >= 1")
    tracks = _tracks(cfg)
    if not tracks:
        raise ValueError("pilot_v6.tracks must be non-empty")
    for track, alpha in tracks:
        if track not in ("track_a", "track_b"):
            raise ValueError(f"Unsupported Pilot v6 track: {track!r}")
        if track == "track_a" and alpha is not None:
            raise ValueError("pilot_v6 track_a must have alpha: null")
        if track == "track_b" and alpha is None:
            raise ValueError("pilot_v6 track_b must specify alpha")
    csi = pilot.get("csi", {})
    if csi.get("error_model") != "gaussian_log_normal":
        raise ValueError("pilot_v6.csi.error_model must be 'gaussian_log_normal'")
    sigmas = [float(s) for s in csi.get("sigmas", [])]
    backoffs = [float(b) for b in csi.get("backoffs", [])]
    if tuple(sorted(sigmas)) != PILOT_V6_REQUIRED_SIGMAS:
        raise ValueError(
            f"pilot_v6.csi.sigmas must be {list(PILOT_V6_REQUIRED_SIGMAS)}, got {sigmas}"
        )
    if tuple(sorted(backoffs)) != tuple(sorted(PILOT_V6_REQUIRED_BACKOFFS)):
        raise ValueError(
            f"pilot_v6.csi.backoffs must be {list(PILOT_V6_REQUIRED_BACKOFFS)}, got {backoffs}"
        )
    anchor = pilot.get("target_anchor", {})
    if anchor.get("method") != "fedavg_ref" or int(anchor.get("ref_window_rounds", 0)) < 1:
        raise ValueError("pilot_v6.target_anchor must use fedavg_ref with ref_window_rounds >= 1")
    rules = anchor.get("target_rules", {})
    if (
        abs(float(rules.get("edge_iiot_offset", -1.0)) - 0.02) > 1e-12
        or abs(float(rules.get("other_offset", -1.0)) - 0.01) > 1e-12
        or rules.get("rounding") != "floor_milli"
    ):
        raise ValueError("pilot_v6.target_anchor.target_rules changed from the pre-registration")
    d3 = pilot.get("d3_2_gate", {})
    for key in ("dataset", "track", "decision_if_starved", "decision_if_not_starved"):
        if not d3.get(key):
            raise ValueError(f"pilot_v6.d3_2_gate.{key} is required")
    if float(d3.get("conv_selection_ratio_threshold", -1.0)) <= 0.0:
        raise ValueError("pilot_v6.d3_2_gate.conv_selection_ratio_threshold must be > 0")
    if float(d3.get("sparse_zero_conv_rate_threshold", -1.0)) <= 0.0:
        raise ValueError("pilot_v6.d3_2_gate.sparse_zero_conv_rate_threshold must be > 0")


def pilot_v6_csi_grid(cfg: dict[str, Any]) -> list[tuple[float, float]]:
    """Return the pre-registered (sigma, backoff) Gaussian/log-normal CSI grid."""
    validate_pilot_v6_config(cfg)
    csi = _pilot_cfg(cfg)["csi"]
    return [(float(s), float(b)) for s in csi["sigmas"] for b in csi["backoffs"]]


def build_pilot_v6_jobs(cfg: dict[str, Any]) -> list[PilotV6Job]:
    """Cartesian product: tracks x datasets x methods x pre-registered CSI grid."""
    validate_pilot_v6_config(cfg)
    pilot = _pilot_cfg(cfg)
    jobs: list[PilotV6Job] = []
    for track, alpha in _tracks(cfg):
        for dataset in pilot["datasets"]:
            for method in pilot["methods"]:
                for sigma, backoff in pilot_v6_csi_grid(cfg):
                    jobs.append(
                        PilotV6Job(
                            track=track,
                            alpha=alpha,
                            dataset=str(dataset),
                            method=str(method),
                            csi_sigma=sigma,
                            csi_backoff=backoff,
                            seed=int(pilot["seed"]),
                            radio_speed=str(pilot["radio_speed"]),
                        )
                    )
    return jobs


def anchor_run_dir(
    run_root: str | Path,
    track: str,
    alpha: float | None,
    dataset: str,
    seed: int,
) -> Path:
    tag = f"{track}_alpha{alpha}" if alpha is not None else track
    return (
        Path(run_root)
        / "pilot_v6"
        / "anchors"
        / tag
        / dataset
        / "fedavg_ref"
        / f"seed_{seed}"
    )


def _anchor_cfg(cfg: dict[str, Any]) -> dict[str, Any]:
    pilot = _pilot_cfg(cfg)
    anchor_cfg = copy.deepcopy(cfg)
    anchor_cfg["federated"]["server_rounds"] = int(pilot["round_horizon"])
    anchor_cfg["csi"] = {
        "error_model": "gaussian_log_normal",
        "sigma": 0.0,
        "backoff_factor": 1.0,
        "uniform_error_frac": 0.0,
    }
    anchor_cfg["seeds"] = [int(pilot["seed"])]
    return anchor_cfg


def compute_target_from_ref(
    round_rows: list[dict[str, Any]],
    dataset: str,
    *,
    edge_iiot_offset: float = 0.02,
    other_offset: float = 0.01,
    ref_window_rounds: int = 10,
) -> tuple[float, float] | None:
    """Apply the pre-registered zero-miss fedavg_ref target rule to validation scores."""
    if not round_rows:
        return None
    tail = round_rows[-min(ref_window_rounds, len(round_rows)) :]
    a_ref = sum(float(row["val_score"]) for row in tail) / len(tail)
    if dataset == "edge_iiot":
        tau = max(0.0, round(a_ref - edge_iiot_offset, 4))
    else:
        tau = max(0.0, math.floor((a_ref - other_offset) * 1000.0) / 1000.0)
    return float(a_ref), float(tau)


def load_frozen_anchors(cfg: dict[str, Any], anchor_path: str | Path | None = None) -> dict[str, Any]:
    """Read frozen target anchors; never recompute or overwrite them after freeze."""
    validate_pilot_v6_config(cfg)
    pilot = _pilot_cfg(cfg)
    path = (
        Path(anchor_path)
        if anchor_path is not None
        else Path(cfg["paths"]["run_root"]) / "pilot_v6_targets.json"
    )
    if not path.is_file():
        raise FileNotFoundError(f"Frozen Pilot v6 target anchors not found at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema_version") != PILOT_V6_ANCHORS_SCHEMA:
        raise ValueError("Invalid Pilot v6 target-anchor schema_version")
    if int(data.get("seed", -1)) != int(pilot["seed"]):
        raise ValueError("Frozen Pilot v6 target-anchor seed does not match config")
    if int(data.get("round_horizon", -1)) != int(pilot["round_horizon"]):
        raise ValueError("Frozen Pilot v6 target-anchor horizon does not match config")
    if data.get("anchor_method") != pilot["target_anchor"]["method"]:
        raise ValueError("Frozen Pilot v6 target-anchor method does not match config")
    if data.get("target_rules") != pilot["target_anchor"]["target_rules"]:
        raise ValueError("Frozen Pilot v6 target rules do not match pre-registration")
    if not isinstance(data.get("anchors"), dict):
        raise ValueError("Frozen Pilot v6 target-anchor file has no anchors mapping")
    return data


def compute_target_anchors(
    cfg: dict[str, Any],
    *,
    download_public: bool = False,
    skip_missing_datasets: bool = False,
) -> dict[str, Any]:
    """Compute and freeze fedavg_ref validation targets before any Pilot v6 methods run."""
    validate_pilot_v6_config(cfg)
    pilot = _pilot_cfg(cfg)
    run_root = Path(cfg["paths"]["run_root"])
    anchor_path = run_root / "pilot_v6_targets.json"
    if anchor_path.is_file():
        # Pre-registration: a frozen anchor file is authoritative. Refuse to overwrite it.
        return load_frozen_anchors(cfg, anchor_path)

    anchor_cfg = _anchor_cfg(cfg)
    seed = int(pilot["seed"])
    radio_speed = str(pilot["radio_speed"])
    horizon = int(pilot["round_horizon"])
    ref_window = int(pilot["target_anchor"]["ref_window_rounds"])
    guard = TimeBudgetGuard(max_hours=float(cfg.get("runtime", {}).get("session_budget_hours", 11.5)))
    bundle_cache: dict[str, DatasetBundle | None] = {}
    anchors: dict[str, dict[str, Any]] = {}
    missing_datasets: list[str] = []

    for track, alpha in _tracks(cfg):
        for dataset in pilot["datasets"]:
            ds = str(dataset)
            if ds not in bundle_cache:
                try:
                    bundle_cache[ds] = load_dataset_bundle(
                        ds,
                        anchor_cfg,
                        seed=seed,
                        download=download_public and ds != "edge_iiot",
                    )
                except FileNotFoundError as exc:
                    if skip_missing_datasets:
                        print(f"[Pilot v6] Skipping missing dataset {ds}: {exc}", flush=True)
                        bundle_cache[ds] = None
                    else:
                        raise
            bundle = bundle_cache[ds]
            if bundle is None:
                if ds not in missing_datasets:
                    missing_datasets.append(ds)
                continue
            if not guard.has_budget():
                raise RuntimeError("Time budget exhausted before Pilot v6 target anchors completed")
            ref_dir = anchor_run_dir(run_root, track, alpha, ds, seed)
            if not is_run_complete(ref_dir):
                run_fl_experiment(
                    cfg=anchor_cfg,
                    bundle=bundle,
                    track=track,
                    method="fedavg_ref",
                    seed=seed,
                    run_dir=ref_dir,
                    alpha=alpha,
                    radio_speed=radio_speed,
                    lambda_rd=0.0,
                    skip_test_eval=True,
                    csi_error_model="gaussian_log_normal",
                    csi_error_sigma=0.0,
                    csi_backoff_factor=1.0,
                )
            rows = _read_jsonl(ref_dir / "round_metrics.jsonl")
            tau_info = compute_target_from_ref(
                rows,
                ds,
                edge_iiot_offset=float(pilot["target_anchor"]["target_rules"]["edge_iiot_offset"]),
                other_offset=float(pilot["target_anchor"]["target_rules"]["other_offset"]),
                ref_window_rounds=ref_window,
            )
            if tau_info is None:
                raise ValueError(f"fedavg_ref produced no validation rounds for {(track, alpha, ds)}")
            a_ref, tau = tau_info
            key = _stratum_key(track, alpha, ds)
            anchors[key] = {
                "track": track,
                "alpha": alpha,
                "dataset": ds,
                "a_ref": a_ref,
                "tau": tau,
                "source_run": str(ref_dir),
            }

    payload = {
        "schema_version": PILOT_V6_ANCHORS_SCHEMA,
        "protocol": "pilot_v6",
        "seed": seed,
        "round_horizon": horizon,
        "anchor_method": pilot["target_anchor"]["method"],
        "ref_window_rounds": ref_window,
        "target_rules": pilot["target_anchor"]["target_rules"],
        "config_protocol_sha256": protocol_sha256(cfg),
        "anchor_run_protocol_sha256": protocol_sha256(anchor_cfg),
        "complete": not missing_datasets,
        "missing_datasets": missing_datasets,
        "anchors": anchors,
    }
    if missing_datasets:
        # Never write a partial frozen anchor file that could be mistaken for complete.
        print(
            "[Pilot v6] Target anchors incomplete (no file frozen): missing "
            + ", ".join(missing_datasets),
            flush=True,
        )
        return payload
    anchor_path.parent.mkdir(parents=True, exist_ok=True)
    anchor_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Pilot v6] Froze {len(anchors)} validation target anchors -> {anchor_path}", flush=True)
    return payload


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _execute_pilot_v6_jobs(
    cfg: dict[str, Any],
    jobs: list[PilotV6Job],
    *,
    shard_index: int = 0,
    num_shards: int = 1,
    download_public: bool = False,
    skip_missing_datasets: bool = False,
) -> dict[str, int]:
    validate_pilot_v6_config(cfg)
    pilot = _pilot_cfg(cfg)
    if num_shards > 1:
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // num_shards))
    run_cfg = copy.deepcopy(cfg)
    run_cfg["federated"]["server_rounds"] = int(pilot["round_horizon"])
    run_root = Path(cfg["paths"]["run_root"])
    sharded = shard_jobs(jobs, shard_index=shard_index, num_shards=num_shards)
    print(
        f"[Pilot v6] Shard {shard_index}/{num_shards}: {len(sharded)}/{len(jobs)} jobs "
        f"| validation_only=True, {pilot['round_horizon']} rounds",
        flush=True,
    )
    guard = TimeBudgetGuard(max_hours=float(cfg.get("runtime", {}).get("session_budget_hours", 11.5)))
    bundle_cache: dict[tuple[str, int], DatasetBundle | None] = {}
    stats = {
        "total": len(sharded),
        "skipped_complete": 0,
        "executed": 0,
        "skipped_missing_dataset": 0,
        "stopped_budget": 0,
    }
    for job in sharded:
        out_dir = job.run_dir(run_root)
        if is_run_complete(out_dir):
            stats["skipped_complete"] += 1
            continue
        if not guard.has_budget():
            stats["stopped_budget"] += 1
            print("[Pilot v6] Budget guard stopping before next job", flush=True)
            break
        b_key = (job.dataset, job.seed)
        if b_key not in bundle_cache:
            try:
                bundle_cache[b_key] = load_dataset_bundle(
                    job.dataset,
                    run_cfg,
                    seed=job.seed,
                    download=download_public and job.dataset != "edge_iiot",
                )
            except FileNotFoundError as exc:
                if skip_missing_datasets:
                    print(f"[Pilot v6] Skipping missing dataset {job.dataset}: {exc}", flush=True)
                    bundle_cache[b_key] = None
                else:
                    raise
        bundle = bundle_cache[b_key]
        if bundle is None:
            stats["skipped_missing_dataset"] += 1
            continue

        job_cfg = copy.deepcopy(run_cfg)
        job_cfg["csi"] = {
            "error_model": "gaussian_log_normal",
            "sigma": job.csi_sigma,
            "backoff_factor": job.csi_backoff,
            "uniform_error_frac": 0.0,
        }
        summary = run_fl_experiment(
            cfg=job_cfg,
            bundle=bundle,
            track=job.track,
            method=job.method,
            seed=job.seed,
            run_dir=out_dir,
            alpha=job.alpha,
            radio_speed=job.radio_speed,
            lambda_rd=float(pilot.get("lambda_rd", job_cfg["compression"]["lambda_rd"])),
            skip_test_eval=True,
            csi_error_model="gaussian_log_normal",
            csi_error_sigma=job.csi_sigma,
            csi_backoff_factor=job.csi_backoff,
        )
        summary["pilot_v6"] = {
            "schema_version": "pilot_v6_run_v1",
            "validation_only": True,
            "round_horizon": int(pilot["round_horizon"]),
            "dataset": job.dataset,
            "track": job.track,
            "alpha": job.alpha,
            "method": job.method,
            "seed": job.seed,
            "csi_error_model": "gaussian_log_normal",
            "csi_error_sigma": job.csi_sigma,
            "csi_backoff_factor": job.csi_backoff,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(
            f"[Done] sigma={job.csi_sigma:.2f} beta={job.csi_backoff:.2f} "
            f"{job.track}/{job.dataset}/{job.method} -> "
            f"val_ema={summary['final_val_score']:.4f}, "
            f"miss={summary['deadline_miss_rate'] * 100:.2f}%",
            flush=True,
        )
        stats["executed"] += 1
    return stats


def _ema_at_budget(rows: list[dict[str, Any]], budget_bytes: int) -> dict[str, Any] | None:
    if not rows:
        return None
    candidate = rows[0]
    for row in rows:
        if int(row.get("sim_cum_bytes", 0)) <= budget_bytes:
            candidate = row
        else:
            break
    return {
        "ema": float(candidate.get("ema_score", 0.0)),
        "round": int(candidate.get("round_idx", 0)),
        "sim_cum_bytes": int(candidate.get("sim_cum_bytes", 0)),
    }


def format_arm_share(
    summary: dict[str, Any],
    run_dir: Path | None = None,
) -> str:
    """Format exact arm mix and mean active k/d % from ``summary.json`` and ``client_metrics.jsonl``."""
    dataset = str(summary.get("dataset", ""))
    d_dim = MODEL_DIMS.get(dataset, 0)
    mean_kd_pct: float | None = None
    top_rb: list[str] = []

    client_path = None if run_dir is None else run_dir / "client_metrics.jsonl"
    if client_path is not None and client_path.is_file():
        rows = _read_jsonl(client_path)
        if rows:
            arm_counter: Counter[str] = Counter()
            kd_vals: list[float] = []
            rb_counter: Counter[str] = Counter()
            for r in rows:
                arm = str(r.get("arm_name") or ("no_update" if not r.get("valid_update") else "other"))
                arm_counter[arm] += 1
                if r.get("valid_update") and d_dim > 0:
                    k_val = int(r.get("k", 0))
                    b_val = int(r.get("bit_width", 0))
                    kd = 100.0 * k_val / d_dim
                    kd_vals.append(kd)
                    rb_counter[f"{round(kd):d}%-{b_val}b"] += 1
            total = max(1, len(rows))
            ordered_arms = (
                "dense_1b",
                "dense_2b",
                "sp_1b",
                "sp_2b",
                "sp_4b",
                "sp_8b",
                "stc_1b",
                "no_update",
            )
            parts = [
                f"{arm}:{100.0 * arm_counter[arm] / total:.1f}%"
                for arm in ordered_arms
                if arm_counter.get(arm, 0) > 0
            ]
            if kd_vals:
                mean_kd_pct = sum(kd_vals) / len(kd_vals)
                top_rb = [
                    f"{tag}:{100.0 * cnt / len(kd_vals):.0f}%"
                    for tag, cnt in rb_counter.most_common(3)
                ]
            if parts:
                base_str = " ".join(parts)
                if mean_kd_pct is not None:
                    rb_str = f" [{' '.join(top_rb)}]" if top_rb else ""
                    return f"{base_str} (k/d={mean_kd_pct:.1f}%{rb_str})"
                return base_str

    arm_fields = (
        ("dense_1b", float(summary.get("arm_dense_1b_pct", 0.0))),
        ("dense_2b", float(summary.get("arm_dense_2b_pct", 0.0))),
        ("sp_1b", float(summary.get("arm_sp_1b_pct", 0.0))),
        ("sp_2b", float(summary.get("arm_sp_2b_pct", 0.0))),
        ("sp_4b", float(summary.get("arm_sp_4b_pct", 0.0))),
        ("sp_8b", float(summary.get("arm_sp_8b_pct", 0.0))),
        ("stc_1b", float(summary.get("arm_stc_1b_pct", 0.0))),
        ("no_update", float(summary.get("arm_no_update_pct", 0.0))),
    )
    parts = [f"{name}:{pct:.1f}%" for name, pct in arm_fields if pct > 0.0]
    if not parts:
        bit_fields = (
            ("1b", float(summary.get("bit_1_pct", 0.0))),
            ("2b", float(summary.get("bit_2_pct", 0.0))),
            ("4b", float(summary.get("bit_4_pct", 0.0))),
            ("8b", float(summary.get("bit_8_pct", 0.0))),
            ("no", float(summary.get("no_update_pct", 0.0))),
        )
        parts = [f"{name}:{pct:.1f}%" for name, pct in bit_fields if pct > 0.0]

    accepted = int(summary.get("sparse_accepted_updates", 0))
    sel_total = int(summary.get("accepted_conv_selected_params", 0)) + int(
        summary.get("accepted_fc_selected_params", 0)
    )
    if accepted > 0 and d_dim > 0 and sel_total > 0:
        kd_est = 100.0 * sel_total / (accepted * d_dim)
        if parts:
            return f"{' '.join(parts)} (k/d={kd_est:.1f}%)"
    return " ".join(parts) if parts else "n/a"


def _evaluate_run(run_dir: Path, tau: float | None, consecutive_required: int = 2) -> dict[str, Any] | None:
    s_path = run_dir / "summary.json"
    r_path = run_dir / "round_metrics.jsonl"
    if not s_path.is_file() or not r_path.is_file():
        return None
    summary = json.loads(s_path.read_text(encoding="utf-8"))
    rows = _read_jsonl(r_path)
    if not rows:
        return None
    if tau is not None:
        censor = evaluate_target_censoring(
            [float(row["ema_score"]) for row in rows],
            [int(row["sim_cum_bytes"]) for row in rows],
            target_score=float(tau),
            consecutive_required=consecutive_required,
        )
        reached = bool(censor["reached_target"])
        bytes_to_target = censor.get("bytes_to_target")
        round_to_target = censor.get("round_to_target")
        best_score = float(censor.get("best_score", max(float(r["ema_score"]) for r in rows)))
        gap = censor.get("gap_to_target")
        longest_streak = censor.get("longest_streak_at_or_above_target")
    else:
        reached = False
        bytes_to_target = None
        round_to_target = None
        best_score = max(float(r["ema_score"]) for r in rows)
        gap = None
        longest_streak = None
    total_bytes = int(summary.get("total_sim_bytes", rows[-1].get("sim_cum_bytes", 0)))
    total_kb = total_bytes / 1024.0
    miss_pct = 100.0 * float(summary.get("deadline_miss_rate", 0.0))
    reason_counts = summary.get("no_update_reason_counts") or {}
    client_rounds = int(summary.get("client_rounds", 0))
    contraction_infeasible_count = int(reason_counts.get("contraction_infeasible", 0))
    contraction_infeasible_pct = (
        100.0 * contraction_infeasible_count / client_rounds
        if client_rounds > 0
        else 0.0
    )
    return {
        "reached_target": reached,
        "bytes_to_target": None if bytes_to_target is None else int(bytes_to_target),
        "bytes_to_target_kb": None if bytes_to_target is None else round(int(bytes_to_target) / 1024.0, 1),
        "round_to_target": None if round_to_target is None else int(round_to_target),
        "censored_at_round": None if reached else int(len(rows)),
        "censored_at_bytes": None if reached else total_bytes,
        "best_score": best_score,
        "gap_to_target": gap,
        "longest_streak_at_or_above_target": longest_streak,
        "final_val_score": float(summary.get("final_val_score", 0.0)),
        "total_sim_bytes": total_bytes,
        "total_kb": total_kb,
        "miss_pct": miss_pct,
        "deadline_exceeded_pct": 100.0 * float(summary.get("deadline_exceeded_rate", 0.0)),
        "contraction_infeasible_pct": contraction_infeasible_pct,
        "no_update_reason_counts": reason_counts,
        "arm_share": format_arm_share(summary, run_dir),
        "csi_error_model": summary.get("csi_error_model"),
        "csi_error_sigma": summary.get("csi_error_sigma"),
        "csi_backoff_factor": summary.get("csi_backoff_factor"),
        "csi_raw_overestimate_rate": summary.get("csi_raw_overestimate_rate"),
        "csi_est_overestimate_rate": summary.get("csi_est_overestimate_rate"),
        "conv_param_fraction": summary.get("conv_param_fraction"),
        "conv_selected_fraction": summary.get("conv_selected_fraction"),
        "conv_selection_ratio": summary.get("conv_selection_ratio"),
        "sparse_accepted_updates": int(summary.get("sparse_accepted_updates", 0)),
        "sparse_zero_conv_updates": int(summary.get("sparse_zero_conv_updates", 0)),
        "sparse_zero_conv_update_rate": summary.get("sparse_zero_conv_update_rate"),
        "accepted_conv_selected_params": int(summary.get("accepted_conv_selected_params", 0)),
        "accepted_fc_selected_params": int(summary.get("accepted_fc_selected_params", 0)),
        "protocol_sha256": summary.get("protocol_sha256"),
        "run_config_sha256": summary.get("run_config_sha256"),
    }


def _matched_bytes_compare(
    candidate_dir: Path,
    baseline_dir: Path,
) -> dict[str, Any] | None:
    cand_rows = _read_jsonl(candidate_dir / "round_metrics.jsonl")
    base_rows = _read_jsonl(baseline_dir / "round_metrics.jsonl")
    if not cand_rows or not base_rows:
        return None
    cand_total = int(cand_rows[-1]["sim_cum_bytes"])
    base_total = int(base_rows[-1]["sim_cum_bytes"])
    budget = min(cand_total, base_total)
    cand_point = _ema_at_budget(cand_rows, budget)
    base_point = _ema_at_budget(base_rows, budget)
    if cand_point is None or base_point is None:
        return None
    diff = cand_point["ema"] - base_point["ema"]
    if diff > 1e-12:
        outcome = "win"
    elif diff < -1e-12:
        outcome = "loss"
    else:
        outcome = "tie"
    return {
        "matched_budget_bytes": budget,
        "matched_budget_kb": round(budget / 1024.0, 1),
        "candidate_ema_at_budget": cand_point["ema"],
        "baseline_ema_at_budget": base_point["ema"],
        "delta_ema": diff,
        "outcome": outcome,
        "candidate_round_at_budget": cand_point["round"],
        "baseline_round_at_budget": base_point["round"],
    }


def _compare_against_baseline(
    cfg: dict[str, Any],
    run_dirs: dict[tuple[str, float | None, str, str, float, float], Path],
    grid: list[tuple[float, float]],
    *,
    candidate: str,
    baseline: str,
    require_strict_majority: bool,
    min_dataset_wins: int,
    matched_bytes_metric: Any,
) -> dict[str, Any]:
    pilot = _pilot_cfg(cfg)
    dataset_results: dict[str, dict[str, Any]] = {}
    for dataset in pilot["datasets"]:
        ds = str(dataset)
        strata_details: list[dict[str, Any]] = []
        wins = losses = ties = incomplete = 0
        for track, alpha in _tracks(cfg):
            for sigma, backoff in grid:
                cand_dir = run_dirs.get((track, alpha, ds, candidate, sigma, backoff))
                base_dir = run_dirs.get((track, alpha, ds, baseline, sigma, backoff))
                cmp = (
                    _matched_bytes_compare(cand_dir, base_dir)
                    if cand_dir is not None and base_dir is not None
                    else None
                )
                entry: dict[str, Any] = {
                    "track": track,
                    "alpha": alpha,
                    "csi_error_sigma": sigma,
                    "csi_backoff_factor": backoff,
                }
                if cmp is None:
                    incomplete += 1
                    entry["outcome"] = "missing"
                else:
                    entry.update(cmp)
                    if cmp["outcome"] == "win":
                        wins += 1
                    elif cmp["outcome"] == "loss":
                        losses += 1
                    else:
                        ties += 1
                strata_details.append(entry)
        if incomplete > 0:
            won: bool | None = None
        elif require_strict_majority:
            won = wins > losses
        else:
            won = wins >= losses
        dataset_results[ds] = {
            "won": won,
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "incomplete": incomplete,
            "strata": strata_details,
        }
    datasets_won = sum(1 for item in dataset_results.values() if item["won"] is True)
    all_dataset_decisions_complete = all(
        item["won"] is not None for item in dataset_results.values()
    )
    passed: bool | None = None
    if all_dataset_decisions_complete:
        passed = datasets_won >= int(min_dataset_wins)
    return {
        "candidate": candidate,
        "baseline": baseline,
        "matched_bytes_metric": matched_bytes_metric,
        "min_dataset_wins": int(min_dataset_wins),
        "datasets_won": datasets_won,
        "datasets_total": len(dataset_results),
        "dataset_results": dataset_results,
        "passed": passed,
        "decision": (
            "pass_proceed_to_evidence_campaign"
            if passed is True
            else (
                "fail_pivot_per_contingency"
                if passed is False
                else "pending_empirical_runs"
            )
        ),
    }


def build_pilot_v6_report(
    cfg: dict[str, Any],
    *,
    anchor_path: str | Path | None = None,
    run_root: str | Path | None = None,
) -> dict[str, Any]:
    """Build the Pilot v6 report JSON object. Missing runs/anchors stay explicitly incomplete."""
    validate_pilot_v6_config(cfg)
    pilot = _pilot_cfg(cfg)
    root = Path(run_root) if run_root is not None else Path(cfg["paths"]["run_root"])
    anchor_file = Path(anchor_path) if anchor_path is not None else root / "pilot_v6_targets.json"

    anchors_data: dict[str, Any] | None = None
    anchors_error: str | None = None
    if anchor_file.is_file():
        try:
            anchors_data = load_frozen_anchors(cfg, anchor_file)
        except (ValueError, json.JSONDecodeError) as exc:
            anchors_error = str(exc)
    anchors = {} if anchors_data is None else dict(anchors_data.get("anchors", {}))

    strata = [
        (track, alpha, str(dataset))
        for track, alpha in _tracks(cfg)
        for dataset in pilot["datasets"]
    ]
    missing_anchor_strata = [
        _stratum_key(track, alpha, ds)
        for track, alpha, ds in strata
        if _stratum_key(track, alpha, ds) not in anchors
    ]
    expected_jobs = build_pilot_v6_jobs(cfg)
    grid = pilot_v6_csi_grid(cfg)
    runs: list[dict[str, Any]] = []
    missing_runs: list[str] = []
    run_dirs: dict[tuple[str, float | None, str, str, float, float], Path] = {}
    for job in expected_jobs:
        rdir = job.run_dir(root)
        key = (
            job.track,
            job.alpha,
            job.dataset,
            job.method,
            job.csi_sigma,
            job.csi_backoff,
        )
        run_dirs[key] = rdir
        tau_entry = anchors.get(_stratum_key(job.track, job.alpha, job.dataset))
        tau = None if tau_entry is None else float(tau_entry["tau"])
        ev = _evaluate_run(rdir, tau)
        label = (
            f"{job.track}|alpha={job.alpha}|{job.dataset}|{job.method}|"
            f"sigma={job.csi_sigma:.2f}|beta={job.csi_backoff:.2f}"
        )
        if ev is None:
            missing_runs.append(label)
            continue
        runs.append(
            {
                "track": job.track,
                "alpha": job.alpha,
                "dataset": job.dataset,
                "method": job.method,
                "csi_error_sigma": job.csi_sigma,
                "csi_backoff_factor": job.csi_backoff,
                "seed": job.seed,
                "tau": tau,
                **ev,
            }
        )

    if anchors_data is None:
        status = "blocked_missing_anchors" if not runs else "incomplete_missing_anchors"
    elif missing_anchor_strata:
        status = "blocked_incomplete_anchors"
    elif missing_runs:
        status = "incomplete_missing_runs"
    else:
        status = "complete"

    # Reach/miss summary (only over runs that actually exist; no fabricated rows).
    reach_summary: dict[str, dict[str, dict[str, Any]]] = {}
    for run in runs:
        method = str(run["method"])
        dataset = str(run["dataset"])
        bucket = reach_summary.setdefault(method, {}).setdefault(
            dataset, {"runs": 0, "reached": 0, "not_reached": 0, "miss_pct_sum": 0.0}
        )
        bucket["runs"] += 1
        if run["reached_target"]:
            bucket["reached"] += 1
        else:
            bucket["not_reached"] += 1
        bucket["miss_pct_sum"] += float(run["miss_pct"])
    for by_ds in reach_summary.values():
        for bucket in by_ds.values():
            bucket["mean_miss_pct"] = round(bucket["miss_pct_sum"] / max(1, bucket["runs"]), 3)
            del bucket["miss_pct_sum"]

    kill_cfg = pilot["kill_gate"]
    candidate = str(kill_cfg["candidate"])
    baseline = str(kill_cfg["baseline"])
    require_strict = bool(kill_cfg.get("require_strict_dataset_majority", True))
    kill_gate = _compare_against_baseline(
        cfg,
        run_dirs,
        grid,
        candidate=candidate,
        baseline=baseline,
        require_strict_majority=require_strict,
        min_dataset_wins=int(kill_cfg["min_dataset_wins"]),
        matched_bytes_metric=kill_cfg.get("matched_bytes_metric"),
    )
    secondary_comparisons = {
        str(other): _compare_against_baseline(
            cfg,
            run_dirs,
            grid,
            candidate=candidate,
            baseline=str(other),
            require_strict_majority=require_strict,
            min_dataset_wins=int(kill_cfg["min_dataset_wins"]),
            matched_bytes_metric=kill_cfg.get("matched_bytes_metric"),
        )
        for other in pilot["methods"]
        if str(other) not in (candidate, baseline)
    }

    d3_cfg = pilot["d3_2_gate"]
    d3_dataset = str(d3_cfg["dataset"])
    d3_track = str(d3_cfg["track"])
    d3_alpha = None if d3_cfg.get("alpha") is None else float(d3_cfg["alpha"])
    d3_strata: list[dict[str, Any]] = []
    d3_incomplete = 0
    pooled_conv = pooled_fc = pooled_sparse = pooled_zero = 0
    for sigma, backoff in grid:
        rdir = run_dirs.get((d3_track, d3_alpha, d3_dataset, candidate, sigma, backoff))
        ev = (
            _evaluate_run(rdir, None)
            if rdir is not None and rdir.is_dir()
            else None
        )
        if ev is None:
            d3_incomplete += 1
            d3_strata.append(
                {
                    "csi_error_sigma": sigma,
                    "csi_backoff_factor": backoff,
                    "present": False,
                }
            )
            continue
        pooled_conv += int(ev["accepted_conv_selected_params"])
        pooled_fc += int(ev["accepted_fc_selected_params"])
        pooled_sparse += int(ev["sparse_accepted_updates"])
        pooled_zero += int(ev["sparse_zero_conv_updates"])
        d3_strata.append(
            {
                "csi_error_sigma": sigma,
                "csi_backoff_factor": backoff,
                "present": True,
                "conv_param_fraction": ev["conv_param_fraction"],
                "conv_selected_fraction": ev["conv_selected_fraction"],
                "conv_selection_ratio": ev["conv_selection_ratio"],
                "sparse_accepted_updates": ev["sparse_accepted_updates"],
                "sparse_zero_conv_update_rate": ev["sparse_zero_conv_update_rate"],
            }
        )
    total_selected = pooled_conv + pooled_fc
    pooled_conv_share = pooled_conv / total_selected if total_selected > 0 else None
    conv_param_fraction = None
    for run in runs:
        if (
            run["dataset"] == d3_dataset
            and run["track"] == d3_track
            and run["alpha"] == d3_alpha
            and run["method"] == candidate
            and run.get("conv_param_fraction") is not None
        ):
            conv_param_fraction = float(run["conv_param_fraction"])
            break
    pooled_ratio = (
        pooled_conv_share / conv_param_fraction
        if pooled_conv_share is not None and conv_param_fraction is not None and conv_param_fraction > 0
        else None
    )
    pooled_zero_rate = pooled_zero / pooled_sparse if pooled_sparse > 0 else None
    ratio_threshold = float(d3_cfg["conv_selection_ratio_threshold"])
    zero_threshold = float(d3_cfg["sparse_zero_conv_rate_threshold"])
    d3_triggered: bool | None = None
    if d3_incomplete == 0:
        ratio_starved = pooled_ratio is not None and pooled_ratio < ratio_threshold
        zero_starved = pooled_zero_rate is not None and pooled_zero_rate > zero_threshold
        d3_triggered = bool(ratio_starved or zero_starved)
    d3_decision = (
        str(d3_cfg["decision_if_starved"])
        if d3_triggered is True
        else (
            str(d3_cfg["decision_if_not_starved"])
            if d3_triggered is False
            else "pending_empirical_runs"
        )
    )
    d3_gate = {
        "dataset": d3_dataset,
        "track": d3_track,
        "alpha": d3_alpha,
        "candidate": candidate,
        "conv_selection_ratio_threshold": ratio_threshold,
        "sparse_zero_conv_rate_threshold": zero_threshold,
        "conv_param_fraction": conv_param_fraction,
        "pooled_conv_selected_fraction": pooled_conv_share,
        "pooled_conv_selection_ratio": pooled_ratio,
        "pooled_sparse_accepted_updates": pooled_sparse,
        "pooled_sparse_zero_conv_update_rate": pooled_zero_rate,
        "strata": d3_strata,
        "triggered": d3_triggered,
        "decision": d3_decision,
    }

    return {
        "schema_version": PILOT_V6_REPORT_SCHEMA,
        "protocol": "pilot_v6",
        "config_protocol_sha256": protocol_sha256(cfg),
        "validation_only": True,
        "seed": int(pilot["seed"]),
        "round_horizon": int(pilot["round_horizon"]),
        "radio_speed": str(pilot["radio_speed"]),
        "status": status,
        "empirical_gate_blocked": status != "complete",
        "anchors_present": anchors_data is not None,
        "anchors_error": anchors_error,
        "missing_anchor_strata": missing_anchor_strata,
        "target_anchors": anchors,
        "expected_run_count": len(expected_jobs),
        "present_run_count": len(runs),
        "missing_runs": missing_runs,
        "runs": runs,
        "reach_summary": reach_summary,
        "kill_gate": kill_gate,
        "secondary_comparisons": secondary_comparisons,
        "d3_2_gate": d3_gate,
        "notes": [
            "Validation split only (`skip_test_eval=True`); Test split is never evaluated.",
            "Targets are frozen zero-miss fedavg_ref validation anchors; never recomputed post hoc.",
            "Gaussian/log-normal CSI is unbounded above: report both reach and misses.",
            "Missing datasets/runs remain missing; no synthetic values are substituted.",
        ],
    }


def _fmt_num(value: Any, digits: int = 4) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def render_pilot_v6_markdown(report: dict[str, Any]) -> str:
    """Render the JSON report schema as a human-readable Markdown report."""
    lines: list[str] = [
        "# HeteroComp-FL Pre-Registered Pilot v6 Report (`200` rounds, Validation-only)",
        "",
        f"- **Status:** `{report['status']}` (empirical gate blocked: `{report['empirical_gate_blocked']}`)",
        f"- **Seed / horizon / radio:** `{report['seed']}` / `{report['round_horizon']}` / `{report['radio_speed']}`",
        f"- **Protocol SHA-256:** `{report['config_protocol_sha256']}`",
        f"- **Runs present:** `{report['present_run_count']}/{report['expected_run_count']}`",
        f"- **Target anchors present:** `{report['anchors_present']}`; missing strata: `{len(report['missing_anchor_strata'])}`",
        "",
    ]
    if report["anchors_error"]:
        lines.extend([f"> **Anchor error:** {report['anchors_error']}", ""])
    if report["status"] != "complete":
        lines.extend(
            [
                "> **INCOMPLETE / BLOCKED:** Pilot v6 requires frozen validation anchors and all "
                "pre-registered runs (raw UCI-HAR, WISDM, Edge-IIoTset datasets). "
                "No missing number is fabricated.",
                "",
            ]
        )
    if report["missing_anchor_strata"]:
        lines.extend(
            [
                "## Missing Target Anchors",
                "",
                *[f"- `{key}`" for key in report["missing_anchor_strata"]],
                "",
            ]
        )
    if report["target_anchors"]:
        lines.extend(
            [
                "## Frozen Validation Targets",
                "",
                "| Stratum | `fedavg_ref` final 10r mean | Frozen $\\tau$ |",
                "| :--- | ---: | ---: |",
            ]
        )
        for key, item in sorted(report["target_anchors"].items()):
            lines.append(f"| `{key}` | {float(item['a_ref']):.4f} | **{float(item['tau']):.4f}** |")
        lines.append("")

    lines.extend(["## Reach / Miss Summary (existing runs only)", ""])
    if not report["runs"]:
        lines.extend(["*(No Pilot v6 runs found under the run root.)*", ""])
    else:
        lines.extend(
            [
                "| Method | Dataset | Runs | Reached | Not reached | Mean miss % |",
                "| :--- | :--- | ---: | ---: | ---: | ---: |",
            ]
        )
        for method, by_ds in sorted(report["reach_summary"].items()):
            for dataset, item in sorted(by_ds.items()):
                lines.append(
                    f"| `{method}` | `{dataset}` | {item['runs']} | {item['reached']} | "
                    f"{item['not_reached']} | {item['mean_miss_pct']:.2f} |"
                )
        lines.append("")
        lines.extend(
            [
                "## Per-Stratum Runs",
                "",
                "| Track | Dataset | Method | $\\sigma$ | $\\beta$ | Reached | $\\tau$ | "
                "`bytes_to_target` (KB) | Total KB | Val EMA | Miss % | Deadl. % | Contr.Inf % | "
                "CSI raw overest. % | Arm Share |",
                "| :--- | :--- | :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
            ]
        )
        for run in report["runs"]:
            b2t = (
                f"{run['bytes_to_target_kb']:.1f}"
                if run["bytes_to_target_kb"] is not None
                else f">{run['total_kb']:.1f} (NR)"
            )
            raw_over = run.get("csi_raw_overestimate_rate")
            raw_pct = "—" if raw_over is None else f"{100.0 * float(raw_over):.1f}"
            lines.append(
                f"| `{run['track']}` | `{run['dataset']}` | `{run['method']}` | "
                f"{run['csi_error_sigma']:.2f} | {run['csi_backoff_factor']:.2f} | "
                f"{'Y' if run['reached_target'] else 'N'} | {_fmt_num(run['tau'])} | "
                f"{b2t} | {run['total_kb']:.1f} | {run['final_val_score']:.4f} | "
                f"{run['miss_pct']:.2f} | {run['deadline_exceeded_pct']:.2f} | "
                f"{run['contraction_infeasible_pct']:.2f} | {raw_pct} | `{run['arm_share']}` |"
            )
        lines.append("")

    kg = report["kill_gate"]
    lines.extend(
        [
            "## Kill / Reach Gate",
            "",
            f"- Candidate: `{kg['candidate']}` vs baseline `{kg['baseline']}`",
            f"- Rule: `{kg['matched_bytes_metric']}`; need `{kg['min_dataset_wins']}` dataset wins "
            f"out of `{kg['datasets_total']}`.",
            f"- **Passed:** `{kg['passed']}`; **decision:** `{kg['decision']}`",
            "",
            "| Dataset | Won | Wins | Losses | Ties | Missing strata |",
            "| :--- | :---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for ds, item in sorted(kg["dataset_results"].items()):
        lines.append(
            f"| `{ds}` | {item['won']} | {item['wins']} | {item['losses']} | "
            f"{item['ties']} | {item['incomplete']} |"
        )
    lines.append("")

    secondary = report.get("secondary_comparisons") or {}
    if secondary:
        lines.extend(["## Matched-Byte Comparisons vs. Additional Baselines", ""])
        for base_name, cmp_block in sorted(secondary.items()):
            lines.extend(
                [
                    f"### `{cmp_block['candidate']}` vs `{base_name}`",
                    "",
                    f"- Dataset wins: `{cmp_block['datasets_won']}/{cmp_block['datasets_total']}`",
                    "",
                    "| Dataset | Won | Wins | Losses | Ties | Missing strata |",
                    "| :--- | :---: | ---: | ---: | ---: | ---: |",
                ]
            )
            for ds, item in sorted(cmp_block["dataset_results"].items()):
                lines.append(
                    f"| `{ds}` | {item['won']} | {item['wins']} | {item['losses']} | "
                    f"{item['ties']} | {item['incomplete']} |"
                )
            lines.append("")

    d3 = report["d3_2_gate"]
    lines.extend(
        [
            "## Conditional D3.2 Conv-Starvation Gate",
            "",
            f"- Scope: `{d3['track']}` / `{d3['dataset']}` / alpha=`{d3['alpha']}` "
            f"for `{d3['candidate']}`.",
            f"- Trigger: pooled `conv_selection_ratio < {d3['conv_selection_ratio_threshold']}` "
            f"or pooled `sparse_zero_conv_update_rate > {d3['sparse_zero_conv_rate_threshold']}`.",
            f"- Pooled stats: conv param fraction `{_fmt_num(d3['conv_param_fraction'])}`, "
            f"conv selected fraction `{_fmt_num(d3['pooled_conv_selected_fraction'])}`, "
            f"ratio `{_fmt_num(d3['pooled_conv_selection_ratio'])}`, "
            f"zero-conv sparse rate `{_fmt_num(d3['pooled_sparse_zero_conv_update_rate'])}` "
            f"over `{d3['pooled_sparse_accepted_updates']}` sparse updates.",
            f"- **Triggered:** `{d3['triggered']}`; **decision:** `{d3['decision']}`",
            "",
            "| $\\sigma$ | $\\beta$ | Present | Conv selection ratio | Sparse zero-conv rate | Sparse updates |",
            "| ---: | ---: | :---: | ---: | ---: | ---: |",
        ]
    )
    for item in d3["strata"]:
        if not item.get("present"):
            lines.append(
                f"| {item['csi_error_sigma']:.2f} | {item['csi_backoff_factor']:.2f} | N | — | — | — |"
            )
        else:
            lines.append(
                f"| {item['csi_error_sigma']:.2f} | {item['csi_backoff_factor']:.2f} | Y | "
                f"{_fmt_num(item['conv_selection_ratio'])} | "
                f"{_fmt_num(item['sparse_zero_conv_update_rate'])} | "
                f"{item['sparse_accepted_updates']} |"
            )
    lines.append("")
    if report["missing_runs"]:
        lines.extend(
            [
                "## Missing Runs",
                "",
                f"`{len(report['missing_runs'])}` pre-registered runs are absent:",
                "",
                *[f"- `{label}`" for label in report["missing_runs"][:50]],
                *(
                    [f"- ... and `{len(report['missing_runs']) - 50}` more"]
                    if len(report["missing_runs"]) > 50
                    else []
                ),
                "",
            ]
        )
    return "\n".join(lines)


def generate_pilot_v6_report(
    cfg: dict[str, Any],
    *,
    output_report: str | Path,
    output_json: str | Path | None = None,
    anchor_path: str | Path | None = None,
    run_root: str | Path | None = None,
) -> dict[str, Any]:
    """Build and write Pilot v6 Markdown + JSON reports."""
    report = build_pilot_v6_report(cfg, anchor_path=anchor_path, run_root=run_root)
    output_json_path = (
        Path(output_json)
        if output_json is not None
        else Path(output_report).with_suffix(".json")
    )
    output_report_path = Path(output_report)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_report_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    markdown = render_pilot_v6_markdown(report)
    output_report_path.write_text(markdown, encoding="utf-8")
    print(f"[Pilot v6] Status={report['status']} | wrote {output_report} and {output_json_path}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-registered Pilot v6 200-round Validation gate.")
    parser.add_argument("--config", default="configs/pilot_v6.yaml")
    parser.add_argument("--stage", required=True, choices=["anchors", "run", "report", "all"])
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--download-public", action="store_true")
    parser.add_argument("--skip-missing-datasets", action="store_true")
    parser.add_argument("--output-report", default="/kaggle/working/pilot_v6_report.md")
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--anchor-path", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    try:
        validate_pilot_v6_config(cfg)
        if args.stage == "anchors":
            payload = compute_target_anchors(
                cfg,
                download_public=args.download_public,
                skip_missing_datasets=args.skip_missing_datasets,
            )
            if not payload.get("complete", False):
                print("[Pilot v6] BLOCKED: target anchors incomplete due to missing datasets.", flush=True)
                raise SystemExit(2)
        elif args.stage == "run":
            if args.anchor_path is not None:
                load_frozen_anchors(cfg, args.anchor_path)
            else:
                load_frozen_anchors(cfg)
            jobs = build_pilot_v6_jobs(cfg)
            stats = _execute_pilot_v6_jobs(
                cfg,
                jobs,
                shard_index=args.shard_index,
                num_shards=args.num_shards,
                download_public=args.download_public,
                skip_missing_datasets=args.skip_missing_datasets,
            )
            print(f"[Pilot v6] Run summary: {stats}", flush=True)
        elif args.stage == "report":
            generate_pilot_v6_report(
                cfg,
                output_report=args.output_report,
                output_json=args.output_json,
                anchor_path=args.anchor_path,
            )
        else:
            payload = compute_target_anchors(
                cfg,
                download_public=args.download_public,
                skip_missing_datasets=args.skip_missing_datasets,
            )
            if payload.get("complete", False):
                jobs = build_pilot_v6_jobs(cfg)
                stats = _execute_pilot_v6_jobs(
                    cfg,
                    jobs,
                    shard_index=args.shard_index,
                    num_shards=args.num_shards,
                    download_public=args.download_public,
                    skip_missing_datasets=args.skip_missing_datasets,
                )
                print(f"[Pilot v6] Run summary: {stats}", flush=True)
            else:
                print(
                    "[Pilot v6] Anchors incomplete; skipping Pilot v6 method runs and "
                    "writing a blocked report.",
                    flush=True,
                )
            generate_pilot_v6_report(
                cfg,
                output_report=args.output_report,
                output_json=args.output_json,
                anchor_path=args.anchor_path,
            )
    except FileNotFoundError as exc:
        print(f"[Pilot v6] BLOCKED: {exc}", flush=True)
        raise SystemExit(2) from exc


if __name__ == "__main__":
    main()
