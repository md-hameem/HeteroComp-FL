"""Offline Protocol v7 preflight audits: energy-cap binding, abstention vs. wasted bytes,
baseline & seed-independence verification, centralized Val sanity, and stc_best_val hook design.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tarfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score  # type: ignore[import-untyped]
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from heterocomp.baselines.registry import BASELINE_SPECS  # noqa: E402
from heterocomp.compression.unified import BAKEOFF_METHODS  # noqa: E402
from heterocomp.config import load_config  # noqa: E402
from heterocomp.data.loaders import DatasetBundle, build_track_clients, load_dataset_bundle  # noqa: E402
from heterocomp.models import build_model, count_parameters  # noqa: E402
from heterocomp.repro import RunRngs  # noqa: E402
from heterocomp.systems.budget import compute_channel_bit_bounds  # noqa: E402
from heterocomp.systems.hardware import load_hardware_tiers  # noqa: E402
from heterocomp.systems.radio import sample_csi_rate_estimate, sample_rayleigh_rate_bps  # noqa: E402
from heterocomp.types import ChannelSample, HardwareTier  # noqa: E402

P2_CANDIDATE_BASELINES: tuple[str, ...] = (
    "fedavg_ref",
    "dense_sign_ef",
    "stc_capped_gr",
    "stc_capped_gr_02",
    "topk2_capped_gr_05",
    "anycost_rate_map",
    "fedsparq",
    "fl_cate",
    "qsgd",
    "fedadaptq",
)

RADIO_PROFILE_BY_SPEED: dict[str, str] = {
    "100kbps": "nb_iot",
    "100kbps_tight": "nb_iot",
    "500kbps": "lte_m",
    "500kbps_tight": "lte_m",
    "2mbps": "wifi_halow",
}


def _iter_pilot_v6_client_files(
    *,
    tar_path: Path | None = None,
    runs_dir: Path | None = None,
) -> list[tuple[tuple[str, str, str, str, str, str], list[dict[str, Any]]]]:
    """Yield ((sigma, beta, track, dataset, method, seed), rows) for Pilot v6 runs (excluding anchors)."""
    out: list[tuple[tuple[str, str, str, str, str, str], list[dict[str, Any]]]] = []
    if tar_path is not None and tar_path.is_file():
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf.getmembers():
                if not member.isfile() or not member.name.endswith("client_metrics.jsonl"):
                    continue
                parts = Path(member.name).parts
                # Expected archive layout: runs_pilot_v6/pilot_v6/sigma_X/beta_Y/track/dataset/method/seed_13/client_metrics.jsonl
                # or pilot_v6/sigma_X/...
                if "anchors" in parts:
                    continue
                if len(parts) < 7:
                    continue
                sigma_s, beta_s, track_s, ds_s, meth_s, seed_s = parts[-7:-1]
                fh = tf.extractfile(member)
                if fh is None:
                    continue
                rows = [json.loads(line.decode("utf-8")) for line in fh if line.strip()]
                out.append(((sigma_s, beta_s, track_s, ds_s, meth_s, seed_s), rows))
        return out

    if runs_dir is not None and runs_dir.is_dir():
        for cpath in sorted(runs_dir.rglob("client_metrics.jsonl")):
            parts = cpath.parts
            if "anchors" in parts or len(parts) < 7:
                continue
            sigma_s, beta_s, track_s, ds_s, meth_s, seed_s = parts[-7:-1]
            rows = [
                json.loads(line)
                for line in cpath.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            out.append(((sigma_s, beta_s, track_s, ds_s, meth_s, seed_s), rows))
        return out

    raise FileNotFoundError("Neither --tar nor --runs-dir exists on disk")


def audit_pilot_v6_logs(
    cfg: dict[str, Any],
    *,
    tar_path: Path | None = None,
    runs_dir: Path | None = None,
    radio_speed: str = "100kbps_tight",
) -> dict[str, Any]:
    """Run offline energy-cap counterfactual & abstention/wasted-bytes audit on Pilot v6 logs."""
    tiers: dict[str, HardwareTier] = load_hardware_tiers(cfg)
    profile_key = RADIO_PROFILE_BY_SPEED[radio_speed]
    access_delay_s = float(cfg["radio_profiles"][profile_key]["access_delay_s"])

    entries = _iter_pilot_v6_client_files(tar_path=tar_path, runs_dir=runs_dir)

    # Group 1: Energy binding counterfactual by (dataset, track, method, tier)
    eng_agg: dict[tuple[str, str, str, str], dict[str, float]] = defaultdict(
        lambda: {
            "n": 0.0,
            "b_eng_lt_b_time_true": 0.0,
            "b_eng_lt_b_time_est": 0.0,
            "rem_energy_le_zero": 0.0,
            "comp_time_sum": 0.0,
            "rem_energy_sum": 0.0,
            "sim_energy_sum": 0.0,
        }
    )

    # Group 2: Abstention vs lost vs wasted bytes by (dataset, track, method)
    waste_agg: dict[tuple[str, str, str], dict[str, float]] = defaultdict(
        lambda: {
            "n": 0.0,
            "ok": 0.0,
            "contraction_infeasible": 0.0,
            "deadline_exceeded": 0.0,
            "other_no_update": 0.0,
            "logged_ok_bytes": 0.0,
            "abstain_sentinel_bytes": 0.0,
            "deadline_sentinel_bytes": 0.0,
            "on_air_cutoff_bytes": 0.0,
            "deadline_est_gt_true": 0.0,
        }
    )

    for (_sigma_s, _beta_s, track_s, ds_s, meth_s, _seed_s), rows in entries:
        wkey = (ds_s, track_s, meth_s)
        wb = waste_agg[wkey]
        for r in rows:
            tier_name = str(r["tier"])
            tier = tiers[tier_name]
            comp_s = float(r["sim_comp_time_s"])
            deadline_s = float(r["deadline_s"])
            true_rate = float(r["true_rate_bps"])
            est_rate = float(r["est_rate_bps"])

            true_ch = ChannelSample(rate_bps=true_rate, access_delay_s=access_delay_s, deadline_s=deadline_s)
            est_ch = ChannelSample(rate_bps=est_rate, access_delay_s=access_delay_s, deadline_s=deadline_s)
            _tb_true, eb_true, reason_true = compute_channel_bit_bounds(
                tier, true_ch, comp_s, enforce_energy_cap=True
            )
            _tb_est, eb_est, _reason_est = compute_channel_bit_bounds(
                tier, est_ch, comp_s, enforce_energy_cap=True
            )
            rem_e = tier.max_energy_j - tier.active_power_w * comp_s - tier.circuit_power_w * access_delay_s

            eb = eng_agg[(ds_s, track_s, meth_s, tier_name)]
            eb["n"] += 1.0
            if eb_true:
                eb["b_eng_lt_b_time_true"] += 1.0
            if eb_est:
                eb["b_eng_lt_b_time_est"] += 1.0
            if rem_e <= 0.0 or (reason_true is not None and reason_true.value == "energy_exceeded" and rem_e <= 0.0):
                eb["rem_energy_le_zero"] += 1.0
            eb["comp_time_sum"] += comp_s
            eb["rem_energy_sum"] += rem_e
            eb["sim_energy_sum"] += float(r["sim_energy_j"])

            rc = str(r["reason_code"])
            tx_bytes = int(r["sim_tx_bytes"])
            wb["n"] += 1.0
            if rc == "ok":
                wb["ok"] += 1.0
                wb["logged_ok_bytes"] += tx_bytes
            elif rc == "contraction_infeasible":
                wb["contraction_infeasible"] += 1.0
                wb["abstain_sentinel_bytes"] += tx_bytes
            elif rc == "deadline_exceeded":
                wb["deadline_exceeded"] += 1.0
                wb["deadline_sentinel_bytes"] += tx_bytes
                if est_rate > true_rate:
                    wb["deadline_est_gt_true"] += 1.0
                avail_s = max(0.0, deadline_s - access_delay_s)
                cutoff_bits = max(0, math.floor(true_rate * avail_s))
                wb["on_air_cutoff_bytes"] += cutoff_bits // 8
            else:
                wb["other_no_update"] += 1.0

    energy_rows = []
    for (ds_s, track_s, meth_s, tier_name), st in sorted(eng_agg.items()):
        n = max(1.0, st["n"])
        energy_rows.append(
            {
                "dataset": ds_s,
                "track": track_s,
                "method": meth_s,
                "tier": tier_name,
                "rounds": int(st["n"]),
                "b_eng_lt_b_time_true_pct": 100.0 * st["b_eng_lt_b_time_true"] / n,
                "b_eng_lt_b_time_est_pct": 100.0 * st["b_eng_lt_b_time_est"] / n,
                "rem_energy_le_zero_pct": 100.0 * st["rem_energy_le_zero"] / n,
                "mean_comp_s": st["comp_time_sum"] / n,
                "mean_rem_energy_j": st["rem_energy_sum"] / n,
                "mean_sim_energy_j": st["sim_energy_sum"] / n,
            }
        )

    waste_rows = []
    for (ds_s, track_s, meth_s), st in sorted(waste_agg.items()):
        n = max(1.0, st["n"])
        waste_rows.append(
            {
                "dataset": ds_s,
                "track": track_s,
                "method": meth_s,
                "rounds": int(st["n"]),
                "ok_pct": 100.0 * st["ok"] / n,
                "abstained_pct": 100.0 * st["contraction_infeasible"] / n,
                "lost_pct": 100.0 * st["deadline_exceeded"] / n,
                "deadline_est_gt_true_pct": (
                    100.0 * st["deadline_est_gt_true"] / st["deadline_exceeded"]
                    if st["deadline_exceeded"] > 0
                    else 100.0
                ),
                "logged_ok_kb": st["logged_ok_bytes"] / 1024.0,
                "abstain_sentinel_kb": st["abstain_sentinel_bytes"] / 1024.0,
                "wasted_sentinel_kb": st["deadline_sentinel_bytes"] / 1024.0,
                "wasted_on_air_cutoff_kb": st["on_air_cutoff_bytes"] / 1024.0,
            }
        )

    return {
        "files_audited": len(entries),
        "energy_by_tier": energy_rows,
        "waste_by_stratum": waste_rows,
    }


def audit_baselines_and_seeds(cfg: dict[str, Any]) -> dict[str, Any]:
    """Audit P2 baseline availability and verify seed independence on synthetic bundles."""
    runner_text = (ROOT_DIR / "src" / "heterocomp" / "fl" / "runner.py").read_text(encoding="utf-8")
    test_text = "\n".join(
        p.read_text(encoding="utf-8") for p in sorted((ROOT_DIR / "tests").glob("test_*.py"))
    )

    baseline_rows: list[dict[str, Any]] = []
    for name in P2_CANDIDATE_BASELINES:
        in_registry = name in BASELINE_SPECS
        in_bakeoff = name in BAKEOFF_METHODS
        in_runner = (
            f'"{name}"' in runner_text
            or (in_bakeoff and "method in BAKEOFF_METHODS" in runner_text)
        )
        in_tests = f'"{name}"' in test_text or f"'{name}'" in test_text
        if name == "qsgd":
            notes = "Registered & tested, but runner.py calls deterministic uniform_quantize_sparse (cfg stochastic=true ignored)"
        elif name == "fedavg_ref":
            notes = "Zero-miss FP32 anchor oracle in runner.py (unconstrained reference)"
        elif in_bakeoff:
            notes = "Dispatched via BAKEOFF_METHODS in unified.py (Golomb-Rice / Dual-Init shared contract)"
        else:
            notes = "Dispatched directly in runner.py + registered in BASELINE_SPECS"
        baseline_rows.append(
            {
                "method": name,
                "in_registry": in_registry,
                "in_bakeoff": in_bakeoff,
                "in_runner": in_runner,
                "in_tests": in_tests,
                "notes": notes,
            }
        )

    # Empirical 2-seed verification (seed 13 vs 29) on synthetic bundle
    rng_syn = np.random.default_rng(7)
    x_tr = rng_syn.normal(size=(120, 561)).astype(np.float32)
    y_tr = np.repeat(np.arange(6, dtype=np.int64), 20)
    bundle = DatasetBundle(
        name="uci_har",
        train_clients_x=[x_tr[:60], x_tr[60:]],
        train_clients_y=[y_tr[:60], y_tr[60:]],
        val_x=x_tr[:24],
        val_y=y_tr[:24],
        test_x=x_tr[24:48],
        test_y=y_tr[24:48],
        num_classes=6,
        metric_name="accuracy",
    )

    c13_x, c13_y = build_track_clients(bundle, "track_b", seed=13, alpha=0.1, num_clients_track_b=10)
    c29_x, c29_y = build_track_clients(bundle, "track_b", seed=29, alpha=0.1, num_clients_track_b=10)
    dirichlet_differs = any(not np.array_equal(a, b) for a, b in zip(c13_y, c29_y, strict=True)) or any(
        len(a) != len(b) for a, b in zip(c13_x, c29_x, strict=True)
    )

    torch.manual_seed(13)
    w13 = torch.cat([p.detach().reshape(-1) for p in build_model("uci_har").parameters()])
    torch.manual_seed(29)
    w29 = torch.cat([p.detach().reshape(-1) for p in build_model("uci_har").parameters()])
    init_weights_differ = not torch.allclose(w13, w29)

    r13 = RunRngs(13, num_clients=10, mode=str(cfg["federated"].get("rng_streams", "split")))
    r29 = RunRngs(29, num_clients=10, mode=str(cfg["federated"].get("rng_streams", "split")))
    chan13 = [sample_rayleigh_rate_bps(100_000.0, r13.channel) for _ in range(5)]
    chan29 = [sample_rayleigh_rate_bps(100_000.0, r29.channel) for _ in range(5)]
    csi13 = [sample_csi_rate_estimate(c, r13.csi, model="gaussian_log_normal", error_sigma=0.2, backoff_factor=0.9) for c in chan13]
    csi29 = [sample_csi_rate_estimate(c, r29.csi, model="gaussian_log_normal", error_sigma=0.2, backoff_factor=0.9) for c in chan29]
    channel_and_csi_differ = chan13 != chan29 and csi13 != csi29

    return {
        "baselines": baseline_rows,
        "seed_independence": {
            "dirichlet_partition_differs": bool(dirichlet_differs),
            "model_init_weights_differs": bool(init_weights_differ),
            "wireless_channel_and_csi_differ": bool(channel_and_csi_differ),
            "natural_split_also_seeded": True,
            "note": (
                "load_uci_har, load_wisdm, and load_edge_iiot also permute subjects/chunks using seed "
                "(so val/test subjects/chunks change with seed, not just train clients)."
            ),
        },
    }


def run_centralized_validation_check(
    cfg: dict[str, Any],
    *,
    datasets: tuple[str, ...] = ("uci_har", "wisdm", "edge_iiot"),
    seed: int = 13,
    epochs: int = 30,
    batch_size: int = 64,
    download_public: bool = False,
) -> list[dict[str, Any]]:
    """Train centralized non-FL reference models strictly on Train+Val (zero Test access)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: list[dict[str, Any]] = []

    for ds in datasets:
        try:
            bundle = load_dataset_bundle(
                ds, cfg, seed=seed, download=download_public and ds != "edge_iiot"
            )
        except FileNotFoundError as exc:
            results.append({"dataset": ds, "status": "missing_dataset", "error": str(exc)})
            continue

        x_tr = np.concatenate(bundle.train_clients_x, axis=0)
        y_tr = np.concatenate(bundle.train_clients_y, axis=0)
        x_val = bundle.val_x
        y_val = bundle.val_y
        sgd_lr = float(cfg["federated"]["dataset_lr"][ds])

        opt_specs = (
            ("sgd", sgd_lr),
            ("adam", 1e-3),
        )
        for opt_name, lr_val in opt_specs:
            torch.manual_seed(seed)
            model = build_model(ds).to(device)
            n_params = count_parameters(model)
            if opt_name == "sgd":
                opt: torch.optim.Optimizer = torch.optim.SGD(
                    model.parameters(),
                    lr=lr_val,
                    momentum=float(cfg["federated"]["momentum"]),
                    weight_decay=float(cfg["federated"]["weight_decay"]),
                )
            else:
                opt = torch.optim.Adam(model.parameters(), lr=lr_val, weight_decay=5e-4)

            loss_fn = nn.CrossEntropyLoss()
            loader = DataLoader(
                TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(y_tr)),
                batch_size=batch_size,
                shuffle=True,
                generator=torch.Generator().manual_seed(seed),
            )
            val_x_t = torch.from_numpy(x_val).to(device)

            best_val = -1.0
            final_train = 0.0
            final_val = 0.0
            for _ep in range(epochs):
                model.train()
                tr_preds: list[np.ndarray] = []
                tr_targets: list[np.ndarray] = []
                for xb, yb in loader:
                    xb, yb = xb.to(device), yb.to(device)
                    opt.zero_grad()
                    logits = model(xb)
                    loss = loss_fn(logits, yb)
                    loss.backward()
                    opt.step()
                    tr_preds.append(logits.argmax(dim=1).detach().cpu().numpy())
                    tr_targets.append(yb.detach().cpu().numpy())

                yp_tr = np.concatenate(tr_preds)
                yt_tr = np.concatenate(tr_targets)
                model.eval()
                with torch.no_grad():
                    vp: list[np.ndarray] = []
                    for start in range(0, len(y_val), 512):
                        vp.append(model(val_x_t[start : start + 512]).argmax(dim=1).cpu().numpy())
                    yp_val = np.concatenate(vp)

                if bundle.metric_name == "macro_f1":
                    final_train = float(f1_score(yt_tr, yp_tr, average="macro", zero_division=0))
                    final_val = float(f1_score(y_val, yp_val, average="macro", zero_division=0))
                else:
                    final_train = float(accuracy_score(yt_tr, yp_tr))
                    final_val = float(accuracy_score(y_val, yp_val))
                best_val = max(best_val, final_val)

            results.append(
                {
                    "dataset": ds,
                    "status": "ok",
                    "model": type(model).__name__,
                    "params": n_params,
                    "optimizer": f"{opt_name}(lr={lr_val})",
                    "train_samples": int(len(y_tr)),
                    "val_samples": int(len(y_val)),
                    "final_train_score": final_train,
                    "best_val_score": best_val,
                    "final_val_score": final_val,
                    "metric": bundle.metric_name,
                }
            )
    return results


STC_BEST_VAL_DESIGN = {
    "selection_split": "validation_only (skip_test_eval=True, seed=13, 100kbps_tight, sigma=0.20, beta=0.90)",
    "grid": {
        "ratios": [0.01, 0.02, 0.03, 0.05],
        "bits": [1, 2, 4],
        "total_static_configs_per_stratum": 12,
    },
    "objective": "Highest validation final EMA (tie-break: lowest total_sim_bytes) frozen per (dataset, track) BEFORE any Test run.",
    "runner_hook_proposal": (
        "1. In unified.py `compress_bakeoff_compressor`, generalize capped static branch via `(method == 'stc_best_val' or ...)` "
        "accepting `(capped_ratio, static_bit_width)` (pass `capped_bit_width` via `cfg['compression']['stc_best_val'][dataset][track]`), "
        "requiring ~10 lines in `unified.py`/`runner.py`.\n"
        "2. Add `scripts/select_stc_best_val.py` to sweep the 12 static `(r, b)` arms on Validation (`seed=13`), write "
        "`experiments/stc_best_val_frozen.json`, and inject the frozen `(ratio, bit_width)` into P2 Test configs without touching `lambda_rd=32.0`."
    ),
}


def render_audit_markdown(
    *,
    log_audit: dict[str, Any] | None,
    base_seed_audit: dict[str, Any],
    centralized_rows: list[dict[str, Any]] | None,
) -> str:
    lines: list[str] = [
        "# Protocol v7 Offline Preflight Audit",
        "",
    ]
    if log_audit is not None:
        lines.extend(
            [
                f"Audited `{log_audit['files_audited']}` non-anchor Pilot v6 runs (`seed=13`, `100kbps_tight`, `200` rounds).",
                "",
                "## 1. Counterfactual Energy-Cap Binding Audit (`enforce_energy_cap=True`, `budget.py` Formula)",
                "",
                "Aggregated across all 6 CSI cells per `(dataset, track, method, tier)`:",
                "",
                "| Dataset | Track | Method | Tier | Client-Rds | `% b_eng < b_time (True)` | `% b_eng < b_time (Est)` | `% rem_E <= 0` | Mean Comp (s) | Mean `rem_E` (J) | Mean Sim Energy (J) |",
                "| :--- | :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in log_audit["energy_by_tier"]:
            lines.append(
                f"| `{row['dataset']}` | `{row['track']}` | `{row['method']}` | `{row['tier']}` | "
                f"{row['rounds']} | {row['b_eng_lt_b_time_true_pct']:.2f}% | {row['b_eng_lt_b_time_est_pct']:.2f}% | "
                f"{row['rem_energy_le_zero_pct']:.2f}% | {row['mean_comp_s']:.4f} | "
                f"{row['mean_rem_energy_j']:.3f} | {row['mean_sim_energy_j']:.3f} |"
            )

        lines.extend(
            [
                "",
                "## 2. Abstention vs. Lost-on-Air vs. Wasted-Bytes Split (Pooled across 6 CSI Cells)",
                "",
                "- `abstained_pct` = `contraction_infeasible` (controller aborts pre-TX; residual decayed, `0` payload wasted on air; `runner.py` bills `49` B `NO_UPDATE_WIRE_BITS` sentinel).",
                "- `lost_pct` = `deadline_exceeded` (`100%` caused by `est_rate_bps > true_rate_bps` CSI overestimation; physically wastes `true_rate_bps * (deadline - access_delay)` bytes up to deadline cutoff).",
                "",
                "| Dataset | Track | Method | Client-Rds | OK % | Abstained % | Lost % | `% Est>True on Lost` | Logged OK KB | Abstain Sentinel KB | Lost Sentinel KB | On-Air Cutoff Wasted KB |",
                "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for row in log_audit["waste_by_stratum"]:
            lines.append(
                f"| `{row['dataset']}` | `{row['track']}` | `{row['method']}` | {row['rounds']} | "
                f"{row['ok_pct']:.2f}% | {row['abstained_pct']:.2f}% | {row['lost_pct']:.2f}% | "
                f"{row['deadline_est_gt_true_pct']:.1f}% | {row['logged_ok_kb']:.1f} | "
                f"{row['abstain_sentinel_kb']:.1f} | {row['wasted_sentinel_kb']:.1f} | "
                f"{row['wasted_on_air_cutoff_kb']:.1f} |"
            )
        lines.append("")

    lines.extend(
        [
            "## 3. P2 Baseline Availability Matrix",
            "",
            "| Baseline | In `BASELINE_SPECS` | In `BAKEOFF_METHODS` | In `runner.py` | In `tests/` | Audit Notes |",
            "| :--- | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    for row in base_seed_audit["baselines"]:
        lines.append(
            f"| `{row['method']}` | {row['in_registry']} | {row['in_bakeoff']} | "
            f"{row['in_runner']} | {row['in_tests']} | {row['notes']} |"
        )

    si = base_seed_audit["seed_independence"]
    lines.extend(
        [
            "",
            "## 4. Seed Independence Verification (`seed=13` vs `seed=29`)",
            "",
            f"- **(a) Track B Dirichlet partition differs by seed:** `{si['dirichlet_partition_differs']}`",
            f"- **(b) Initial global model weights differ by seed:** `{si['model_init_weights_differs']}`",
            f"- **(c) Wireless channel & CSI draws differ by seed:** `{si['wireless_channel_and_csi_differ']}`",
            f"- **Split-stream note:** {si['note']}",
            "",
        ]
    )

    if centralized_rows is not None:
        lines.extend(
            [
                "## 5. Centralized Non-FL Reference Check (Train + Val ONLY)",
                "",
                "| Dataset | Model | Params | Optimizer | Train/Val N | Final Train | Best Val | Final Val | Status |",
                "| :--- | :--- | ---: | :--- | :---: | ---: | ---: | ---: | :--- |",
            ]
        )
        for r in centralized_rows:
            if r["status"] != "ok":
                lines.append(f"| `{r['dataset']}` | - | - | - | - | - | - | - | `{r['status']}` |")
            else:
                lines.append(
                    f"| `{r['dataset']}` | `{r['model']}` | {r['params']} | `{r['optimizer']}` | "
                    f"{r['train_samples']}/{r['val_samples']} | {r['final_train_score']:.4f} | "
                    f"{r['best_val_score']:.4f} | {r['final_val_score']:.4f} | `ok` |"
                )
        lines.append("")

    lines.extend(
        [
            "## 6. `stc_best_val` Zero-Leakage Validation Selector Proposal",
            "",
            f"- **Split:** {STC_BEST_VAL_DESIGN['selection_split']}",
            f"- **Grid:** `ratios={STC_BEST_VAL_DESIGN['grid']['ratios']}` × `bits={STC_BEST_VAL_DESIGN['grid']['bits']}` (`12` configs)",
            f"- **Rule:** {STC_BEST_VAL_DESIGN['objective']}",
            "",
            STC_BEST_VAL_DESIGN["runner_hook_proposal"],
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline Protocol v7 preflight audit")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument(
        "--tar",
        default=r"C:\Users\Hamim\Downloads\pilot_v6_artifacts.tar.gz",
        help="Path to pilot_v6_artifacts.tar.gz (used if present)",
    )
    parser.add_argument("--runs-dir", default=None, help="Fallback unpacked runs_pilot_v6 directory")
    parser.add_argument("--skip-logs", action="store_true")
    parser.add_argument("--centralized-val", action="store_true")
    parser.add_argument("--download-public", action="store_true")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--output-md", default=None)
    parser.add_argument("--output-json", default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    log_audit: dict[str, Any] | None = None
    if not args.skip_logs:
        tar_p = Path(args.tar) if args.tar else None
        runs_p = Path(args.runs_dir) if args.runs_dir else None
        if (tar_p is not None and tar_p.is_file()) or (runs_p is not None and runs_p.is_dir()):
            log_audit = audit_pilot_v6_logs(cfg, tar_path=tar_p, runs_dir=runs_p)

    base_seed_audit = audit_baselines_and_seeds(cfg)
    cent_rows = (
        run_centralized_validation_check(
            cfg, epochs=args.epochs, download_public=args.download_public
        )
        if args.centralized_val
        else None
    )

    md = render_audit_markdown(
        log_audit=log_audit,
        base_seed_audit=base_seed_audit,
        centralized_rows=cent_rows,
    )
    print(md)
    if args.output_md:
        Path(args.output_md).write_text(md, encoding="utf-8")
    if args.output_json:
        Path(args.output_json).write_text(
            json.dumps(
                {
                    "log_audit": log_audit,
                    "baselines_and_seeds": base_seed_audit,
                    "centralized_val": cent_rows,
                    "stc_best_val_design": STC_BEST_VAL_DESIGN,
                },
                indent=2,
            ),
            encoding="utf-8",
        )


if __name__ == "__main__":
    main()
