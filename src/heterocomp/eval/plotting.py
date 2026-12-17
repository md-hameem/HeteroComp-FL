"""Publication-ready tables, pilot-gate checks, and IEEE IoT-J matplotlib visualizations."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd  # type: ignore[import-untyped]

from heterocomp.data.loaders import DatasetBundle
from heterocomp.eval.metrics import evaluate_target_censoring

SINGLE_COLUMN_WIDTH_IN = 3.5
DOUBLE_COLUMN_WIDTH_IN = 7.16

METHOD_ORDER = [
    "heterocomp",
    "topk4_capped",
    "topk4_fixed",
    "qsgd",
    "topk",
    "adamc",
    "fedadaptq",
    "fedsparq",
    "fl_cate",
    "scaffold",
    "fedprox",
    "fedavg",
    "topk4_ef",
]


def _compute_reference_targets(
    raw_rows: list[dict[str, Any]],
    ref_window_rounds: int = 10,
) -> dict[tuple[str, Any, str, str], float]:
    """Compute Spec v3.0 frozen target score tau_{d, alpha} per (track, alpha, dataset, radio)."""
    fedavg_vals: dict[tuple[str, Any, str, str], list[float]] = {}
    for row in raw_rows:
        if row["method"] != "fedavg":
            continue
        r_path = Path(row["run_dir"]) / "round_metrics.jsonl"
        if not r_path.is_file():
            continue
        lines = [json.loads(ln) for ln in r_path.read_text(encoding="utf-8").splitlines() if ln]
        if len(lines) < ref_window_rounds:
            continue
        tail_vals = [float(ln["val_score"]) for ln in lines[-ref_window_rounds:]]
        key = (str(row["track"]), row.get("alpha"), str(row["dataset"]), str(row["radio_speed"]))
        fedavg_vals.setdefault(key, []).extend(tail_vals)

    targets: dict[tuple[str, Any, str, str], float] = {}
    for key, vals in fedavg_vals.items():
        a_ref = sum(vals) / len(vals)
        _, _, dataset, _ = key
        if dataset == "edge_iiot":
            targets[key] = max(0.0, a_ref - 0.02)
        else:
            targets[key] = max(0.0, math.floor((a_ref - 0.01) * 1000.0) / 1000.0)
    return targets


def summarize_runs(
    run_root: str | Path,
    include_step0: bool = False,
    include_ablations: bool = False,
) -> pd.DataFrame:
    """Scan `run_root/**/summary.json` into a clean summary DataFrame with right-censoring."""
    root = Path(run_root)
    rows: list[dict[str, Any]] = []
    if not root.exists():
        return pd.DataFrame()

    for summary_path in sorted(root.rglob("summary.json")):
        if not include_step0 and "step0_sanity" in summary_path.parts:
            continue
        if not include_ablations and "ablations" in summary_path.parts:
            continue
        try:
            data = json.loads(summary_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        track_val = str(data.get("track", "unknown"))
        if not include_step0 and track_val == "step0_sanity":
            continue
        t1_mean = float("nan")
        t1_max = float("nan")
        c_path = summary_path.parent / "client_metrics.jsonl"
        if c_path.is_file():
            t1_vals: list[float] = []
            for cln in c_path.read_text(encoding="utf-8").splitlines():
                if not cln:
                    continue
                crec = json.loads(cln)
                if crec.get("tier") == "tier1_esp32s3":
                    t1_vals.append(float(crec.get("sim_energy_j", 0.0)))
            if t1_vals:
                t1_mean = float(np.mean(t1_vals))
                t1_max = float(np.max(t1_vals))

        total_bytes = int(data.get("total_sim_bytes", 0))
        rows.append(
            {
                "track": track_val,
                "radio_speed": str(data.get("radio_speed", "500kbps")),
                "dataset": str(data.get("dataset", "unknown")),
                "method": str(data.get("method", "unknown")),
                "seed": data.get("seed", -1),
                "alpha": data.get("alpha"),
                "lr": data.get("lr"),
                "val_score": float(data.get("final_val_score", 0.0)),
                "test_score": float(data.get("final_test_score", 0.0)),
                "total_sim_bytes": total_bytes,
                "total_kb": float(total_bytes) / 1024.0,
                "miss_pct": float(data.get("deadline_miss_rate", 0.0)) * 100.0,
                "guard_pct": float(data.get("guard_trigger_rate", 0.0)) * 100.0,
                "bit_1_pct": float(data.get("bit_1_pct", 0.0)),
                "bit_2_pct": float(data.get("bit_2_pct", 0.0)),
                "bit_4_pct": float(data.get("bit_4_pct", 0.0)),
                "bit_8_pct": float(data.get("bit_8_pct", 0.0)),
                "no_update_pct": float(data.get("no_update_pct", 0.0)),
                "ctrl_ms": float(data.get("median_host_ctrl_ms", 0.0)),
                "energy_j": float(data.get("mean_sim_energy_j", 0.0)),
                "tier1_energy_mean_j": t1_mean,
                "tier1_energy_max_j": t1_max,
                "reached_target": bool(data.get("reached_target", False)),
                "round_to_target": data.get("round_to_target"),
                "bytes_to_target_bytes": int(data.get("bytes_to_target", total_bytes)),
                "bytes_to_target": (
                    f"{data['bytes_to_target'] / 1024:.1f} KB"
                    if data.get("reached_target") and "bytes_to_target" in data
                    else (data.get("report_label", "not reached") if not data.get("reached_target") else "n/a")
                ),
                "target_score": None,
                "run_dir": str(summary_path.parent),
            }
        )

    targets = _compute_reference_targets(rows)
    for row in rows:
        tau = targets.get((row["track"], row.get("alpha"), row["dataset"], row["radio_speed"]))
        if tau is None:
            continue
        row["target_score"] = round(tau, 4)
        r_path = Path(row["run_dir"]) / "round_metrics.jsonl"
        if not r_path.is_file():
            continue
        lines = [json.loads(ln) for ln in r_path.read_text(encoding="utf-8").splitlines() if ln]
        emas = [float(ln["ema_score"]) for ln in lines]
        cum_b = [int(ln["sim_cum_bytes"]) for ln in lines]
        censor = evaluate_target_censoring(emas, cum_b, target_score=tau, consecutive_required=2)
        row["reached_target"] = bool(censor["reached_target"])
        if censor["reached_target"]:
            row["round_to_target"] = int(censor["round_to_target"])  # type: ignore[call-overload]
            row["bytes_to_target_bytes"] = int(censor["bytes_to_target"])  # type: ignore[call-overload]
            row["bytes_to_target"] = f"{int(censor['bytes_to_target']) / 1024:.1f} KB"  # type: ignore[call-overload]
        else:
            row["round_to_target"] = int(censor["censored_at_round"])  # type: ignore[call-overload]
            row["bytes_to_target_bytes"] = int(censor["censored_at_bytes"])  # type: ignore[call-overload]
            row["bytes_to_target"] = "not reached"

    df = pd.DataFrame(rows)
    if not df.empty:
        rank = {m: i for i, m in enumerate(METHOD_ORDER)}
        df["_order"] = df["method"].map(lambda m: rank.get(m, 999))
        df = df.sort_values(["radio_speed", "track", "dataset", "_order", "seed"]).drop(
            columns=["_order"]
        )
        df = df.reset_index(drop=True)
    return df


def aggregate_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Build aggregated table with censored-LB bytes_to_target, rounds, and Tier-1 energy."""
    if df.empty:
        return pd.DataFrame()

    group_cols = [c for c in ("radio_speed", "track", "alpha", "dataset", "method") if c in df.columns]
    agg_rows: list[dict[str, Any]] = []
    for keys, grp in df.groupby(group_cols, dropna=False, sort=False):
        key_dict = dict(zip(group_cols, keys if isinstance(keys, tuple) else (keys,), strict=True))
        n_runs = len(grp)
        reached = int(grp["reached_target"].sum())
        b_kb = grp["bytes_to_target_bytes"].astype(float) / 1024.0
        b_med = float(b_kb.median())
        b_iqr = float(b_kb.quantile(0.75) - b_kb.quantile(0.25))
        r_vals = grp["round_to_target"].fillna(0).astype(float)
        r_med = float(r_vals.median())
        r_iqr = float(r_vals.quantile(0.75) - r_vals.quantile(0.25))
        t1_mean = float(grp["tier1_energy_mean_j"].mean())
        t1_max = float(grp["tier1_energy_max_j"].max())
        agg_rows.append(
            {
                **key_dict,
                "tau_d": grp["target_score"].iloc[0] if "target_score" in grp else None,
                "reached": f"{reached}/{n_runs}",
                "bytes_to_target_kb": f"{b_med:.1f} [{b_iqr:.1f}]",
                "rounds_to_target": f"{r_med:.1f} [{r_iqr:.1f}]",
                "total_kb": round(float(grp["total_kb"].mean()), 1),
                "val_ema": round(float(grp["val_score"].mean()), 4),
                "test_score": round(float(grp["test_score"].mean()), 4),
                "miss_pct": round(float(grp["miss_pct"].mean()), 2),
                "bits_1_2_4_no": (
                    f"{grp['bit_1_pct'].mean():.1f}/{grp['bit_2_pct'].mean():.1f}/"
                    f"{grp['bit_4_pct'].mean():.1f}/{grp['no_update_pct'].mean():.1f}"
                ),
                "bits_2_4_8_no": (
                    f"{grp['bit_2_pct'].mean():.1f}/{grp['bit_4_pct'].mean():.1f}/"
                    f"{grp['bit_8_pct'].mean():.1f}/{grp['no_update_pct'].mean():.1f}"
                ),
                "tier1_energy_mean_max_j": f"{t1_mean:.3f} / {t1_max:.3f}",
                "ctrl_ms": round(float(grp["ctrl_ms"].median()), 3),
            }
        )
    return pd.DataFrame(agg_rows)


def _filter_sub(
    df: pd.DataFrame,
    dataset: str,
    track: str,
    radio_speed: str | None = None,
    alpha: float | None = None,
) -> pd.DataFrame:
    mask = (df["dataset"] == dataset) & (df["track"] == track)
    if radio_speed is not None and "radio_speed" in df.columns:
        mask = mask & (df["radio_speed"] == radio_speed)
    if alpha is not None and "alpha" in df.columns:
        mask = mask & (df["alpha"] == alpha)
    return df[mask]


def check_pilot_gates(
    df: pd.DataFrame,
    dataset: str,
    track: str = "track_a",
    radio_speed: str | None = None,
    alpha: float | None = None,
) -> pd.DataFrame:
    """Evaluate Spec v3.0 Section 8 pilot pass/fail gates from summarized run results."""
    sub = _filter_sub(df, dataset, track, radio_speed, alpha)
    hc = sub[sub["method"] == "heterocomp"]
    fa = sub[sub["method"] == "fedavg"]
    if hc.empty:
        return pd.DataFrame([{"gate": "Pilot data", "status": "PENDING", "detail": "No heterocomp runs"}])

    checks: list[dict[str, str]] = []
    ctrl_ms = float(hc["ctrl_ms"].median())
    checks.append(
        {
            "gate": "Controller < 1.0 ms",
            "status": "PASS" if ctrl_ms < 1.0 else "WARN",
            "detail": f"{ctrl_ms:.3f} ms",
        }
    )

    guard_pct = float(hc["guard_pct"].mean())
    checks.append(
        {
            "gate": "Contraction guard < 5%",
            "status": "PASS" if guard_pct < 5.0 else "WARN",
            "detail": f"{guard_pct:.2f}%",
        }
    )

    if not fa.empty:
        fa_kb = float(fa["total_kb"].mean())
        hc_kb = float(hc["total_kb"].mean())
        byte_drop_pct = ((fa_kb - hc_kb) / max(1e-9, fa_kb)) * 100.0
        fa_miss = float(fa["miss_pct"].mean())
        hc_miss = float(hc["miss_pct"].mean())
        miss_drop_pp = fa_miss - hc_miss

        checks.append(
            {
                "gate": ">=10% byte drop or >=2 pp miss drop",
                "status": "PASS" if (byte_drop_pct >= 10.0 or miss_drop_pp >= 2.0) else "CHECK",
                "detail": f"bytes {byte_drop_pct:+.1f}%, miss {miss_drop_pp:+.1f} pp",
            }
        )
        checks.append(
            {
                "gate": "FedAvg miss calibrated (15%-35%)",
                "status": "PASS" if (15.0 <= fa_miss <= 35.0) else "INFO",
                "detail": f"FedAvg miss = {fa_miss:.1f}%",
            }
        )

    return pd.DataFrame(checks)


def plot_dataset_overview(
    bundle: DatasetBundle,
    clients_y: Sequence[np.ndarray],
    save_path: str | Path,
    max_clients: int = 21,
) -> Path:
    """Plot per-client class counts and global class distribution for non-IID inspection."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    show_n = min(len(clients_y), max_clients)
    mat = np.zeros((show_n, bundle.num_classes), dtype=np.int64)
    for cid in range(show_n):
        vals, counts = np.unique(clients_y[cid], return_counts=True)
        for v, c in zip(vals, counts, strict=True):
            mat[cid, int(v)] = int(c)

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH_IN * 1.35, 3.6))
    im = axes[0].imshow(mat, aspect="auto", cmap="YlGnBu")
    axes[0].set_title(f"{bundle.name}: Samples / Client × Class")
    axes[0].set_xlabel("Class ID")
    axes[0].set_ylabel("Client ID")
    fig.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04)

    totals = np.sum([np.bincount(y, minlength=bundle.num_classes) for y in clients_y], axis=0)
    axes[1].bar(np.arange(bundle.num_classes), totals, color="#2b6cb0")
    axes[1].set_title(f"{bundle.name}: Train Class Counts ({len(clients_y)} clients)")
    axes[1].set_xlabel("Class ID")
    axes[1].set_ylabel("Train Samples")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_convergence_and_bytes(
    df: pd.DataFrame,
    dataset: str,
    track: str,
    save_path: str | Path,
    radio_speed: str | None = None,
    alpha: float | None = None,
) -> Path:
    """Two-panel Paper Fig. 3 plot: (a) EMA score vs. round, (b) Test score vs. Total KB."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub = _filter_sub(df, dataset, track, radio_speed, alpha)
    track_lbl = f"{track}_alpha{alpha}" if alpha is not None else track
    label_ctx = f"{track_lbl}, {radio_speed}" if radio_speed else track_lbl

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH_IN * 1.35, 3.6))
    for method, grp in sub.groupby("method", sort=False):
        round_series: list[pd.DataFrame] = []
        for rdir in grp["run_dir"]:
            r_path = Path(rdir) / "round_metrics.jsonl"
            if not r_path.is_file():
                continue
            rows = [json.loads(line) for line in r_path.read_text(encoding="utf-8").splitlines() if line]
            if rows:
                round_series.append(pd.DataFrame(rows))
        if round_series:
            merged = pd.concat(round_series, ignore_index=True)
            agg = merged.groupby("round_idx")["ema_score"].mean().reset_index()
            lw = 2.4 if method == "heterocomp" else 1.5
            axes[0].plot(agg["round_idx"], agg["ema_score"], label=method, linewidth=lw)

        axes[1].scatter(
            grp["total_kb"].mean(),
            grp["test_score"].mean(),
            s=80 if method == "heterocomp" else 55,
            label=method,
            marker="*" if method == "heterocomp" else "o",
        )

    axes[0].set_title(f"{dataset} ({label_ctx}): EMA Convergence")
    axes[0].set_xlabel("Server Round")
    axes[0].set_ylabel("Validation Score (EMA)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8, ncol=2)

    axes[1].set_title(f"{dataset} ({label_ctx}): Accuracy vs. Uploaded Volume")
    axes[1].set_xlabel("Cumulative Uploaded Volume (KB)")
    axes[1].set_ylabel("Final Test Score")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_deadline_miss_and_energy(
    df: pd.DataFrame,
    dataset: str,
    track: str,
    save_path: str | Path,
    radio_speed: str | None = None,
    alpha: float | None = None,
) -> Path:
    """Two-panel Paper Fig. 4 plot: (a) Deadline miss rate %, (b) Bit-width selection / Energy."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sub = _filter_sub(df, dataset, track, radio_speed, alpha)
    track_lbl = f"{track}_alpha{alpha}" if alpha is not None else track
    label_ctx = f"{track_lbl}, {radio_speed}" if radio_speed else track_lbl
    agg = sub.groupby("method", sort=False).agg(
        miss_pct=("miss_pct", "mean"),
        energy_j=("energy_j", "mean"),
    ).reset_index()

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_COLUMN_WIDTH_IN * 1.35, 3.6))
    colors = ["#2f855a" if m == "heterocomp" else "#718096" for m in agg["method"]]
    axes[0].bar(agg["method"], agg["miss_pct"], color=colors)
    axes[0].axhspan(15.0, 35.0, color="#ecc94b", alpha=0.18, label="15-35% calibration band")
    axes[0].set_title(f"{dataset} ({label_ctx}): Deadline Miss Rate", fontsize=10, pad=8)
    axes[0].set_ylabel("Deadline Miss Rate (%)")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].legend(fontsize=8)
    axes[0].grid(axis="y", alpha=0.3)

    # Panel (b): canonical D3.1 menu bit-width selection counts across client logs
    hc_dirs = sub[sub["method"] == "heterocomp"]["run_dir"].tolist()
    bit_counts = {1: 0, 2: 0, 4: 0, 0: 0}
    for rdir in hc_dirs:
        c_path = Path(rdir) / "client_metrics.jsonl"
        if not c_path.is_file():
            continue
        for line in c_path.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("valid_update") is False:
                bit_counts[0] += 1
                continue
            bw = int(rec.get("bit_width", 0))
            if bw in bit_counts:
                bit_counts[bw] += 1
            elif bw == 0:
                bit_counts[0] += 1

    labels = ["1-bit", "2-bit", "4-bit", "no_update"]
    vals = [bit_counts[1], bit_counts[2], bit_counts[4], bit_counts[0]]
    axes[1].bar(labels, vals, color=["#63b3ed", "#3182ce", "#2b6cb0", "#e53e3e"])
    axes[1].set_title(f"{dataset} ({label_ctx}): Bit-Width Choices", fontsize=10, pad=8)
    axes[1].set_ylabel("Client-Round Decisions")
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out
