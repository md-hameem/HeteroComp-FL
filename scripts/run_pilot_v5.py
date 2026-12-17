"""Step D2 Kill-Gate Pilot v5 runner: Stage A lambda_rd selection, Stage B Track A, Stage C Track B."""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score  # type: ignore[import-untyped]

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
SCRIPTS_DIR = ROOT_DIR / "scripts"
for _p in (SRC_DIR, SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from heterocomp.config import load_config  # noqa: E402
from heterocomp.data.loaders import load_dataset_bundle  # noqa: E402
from heterocomp.eval.metrics import evaluate_target_censoring  # noqa: E402
from heterocomp.eval.plotting import (  # noqa: E402
    aggregate_summary_table,
    plot_convergence_and_bytes,
    plot_deadline_miss_and_energy,
    summarize_runs,
)
from heterocomp.fl.runner import run_fl_experiment  # noqa: E402
from heterocomp.runtime.kaggle import (  # noqa: E402
    SweepJob,
    TimeBudgetGuard,
    is_run_complete,
    shard_jobs,
)
from run_data_diagnostic import _inspect_and_load_edge_iiot, _run_edge_fl_eval  # noqa: E402
from run_kaggle_sweep import make_fl_executor, run_sweep  # noqa: E402

PILOT_METHODS = [
    "fedavg",
    "qsgd",
    "fedsparq",
    "fl_cate",
    "fedadaptq",
    "topk4_fixed",
    "topk4_capped",
    "heterocomp",
]
STAGE_A_LAMBDAS = [1.5, 2.5, 4.0, 6.0]


def run_stage_a(
    cfg: dict[str, Any],
    seed: int = 13,
    rounds: int = 100,
    download_public: bool = False,
) -> tuple[float, list[dict[str, Any]]]:
    """Select lambda_rd* using ONLY validation EMA + bytes_to_tau on uci_har @ 100kbps_tight."""
    stage_cfg = copy.deepcopy(cfg)
    stage_cfg["federated"]["server_rounds"] = rounds
    run_root = Path(cfg["paths"]["run_root"]).parent / "runs_v5_stage_a"
    bundle = load_dataset_bundle("uci_har", stage_cfg, seed=seed, download=download_public)

    fedavg_dir = run_root / "fedavg" / f"seed_{seed}"
    if not is_run_complete(fedavg_dir):
        run_fl_experiment(
            cfg=stage_cfg,
            bundle=bundle,
            track="track_a",
            method="fedavg",
            seed=seed,
            run_dir=fedavg_dir,
            radio_speed="100kbps_tight",
        )
    r_lines = [
        json.loads(ln)
        for ln in (fedavg_dir / "round_metrics.jsonl").read_text(encoding="utf-8").splitlines()
        if ln
    ]
    a_ref = sum(float(ln["val_score"]) for ln in r_lines[-10:]) / max(1, min(10, len(r_lines)))
    tau_d = max(0.0, np.floor((a_ref - 0.01) * 1000.0) / 1000.0)

    candidates: list[dict[str, Any]] = []
    for lam in STAGE_A_LAMBDAS:
        lam_dir = run_root / f"lambda_{lam}" / f"seed_{seed}"
        if is_run_complete(lam_dir):
            summary = json.loads((lam_dir / "summary.json").read_text(encoding="utf-8"))
        else:
            summary = run_fl_experiment(
                cfg=stage_cfg,
                bundle=bundle,
                track="track_a",
                method="heterocomp",
                seed=seed,
                run_dir=lam_dir,
                radio_speed="100kbps_tight",
                lambda_rd=lam,
            )
        lines = [
            json.loads(ln)
            for ln in (lam_dir / "round_metrics.jsonl").read_text(encoding="utf-8").splitlines()
            if ln
        ]
        censor = evaluate_target_censoring(
            [float(ln["ema_score"]) for ln in lines],
            [int(ln["sim_cum_bytes"]) for ln in lines],
            target_score=float(tau_d),
            consecutive_required=2,
        )
        b2t_kb = (
            float(censor["bytes_to_target"]) / 1024.0  # type: ignore[arg-type]
            if censor["reached_target"]
            else float(summary["total_sim_bytes"]) / 1024.0
        )
        candidates.append(
            {
                "lambda_rd": lam,
                "tau_d": float(tau_d),
                "reached": bool(censor["reached_target"]),
                "bytes_to_target_kb": round(b2t_kb, 1),
                "val_ema": round(float(summary["final_val_score"]), 4),
                "total_kb": round(float(summary["total_sim_bytes"]) / 1024.0, 1),
                "miss_pct": round(float(summary["deadline_miss_rate"]) * 100.0, 2),
                "bits_2_4_8_no": (
                    f"{summary['bit_2_pct']:.1f}/{summary['bit_4_pct']:.1f}/"
                    f"{summary['bit_8_pct']:.1f}/{summary['no_update_pct']:.1f}"
                ),
                "ctrl_ms": round(float(summary["median_host_ctrl_ms"]), 3),
            }
        )

    low_miss = [c for c in candidates if float(c["miss_pct"]) < 2.0] or candidates
    best_val = max(float(c["val_ema"]) for c in low_miss)
    within_band = [
        c for c in low_miss if (bool(c["reached"]) and float(c["val_ema"]) >= best_val - 0.005)
    ] or low_miss
    chosen = min(within_band, key=lambda c: (float(c["bytes_to_target_kb"]), float(c["total_kb"])))
    lambda_star = float(chosen["lambda_rd"])

    sel_path = Path(cfg["paths"]["run_root"]) / "stage_a_selection.json"
    sel_path.parent.mkdir(parents=True, exist_ok=True)
    sel_path.write_text(
        json.dumps({"lambda_rd_star": lambda_star, "tau_d": float(tau_d), "candidates": candidates}, indent=2),
        encoding="utf-8",
    )
    print(f"[Stage A] Selected lambda_rd* = {lambda_star} (Val EMA={chosen['val_ema']}, tau_d={tau_d:.4f})", flush=True)
    return lambda_star, candidates


def _resolve_lambda_star(cfg: dict[str, Any], cli_lambda: float | None) -> float:
    if cli_lambda is not None:
        return float(cli_lambda)
    sel_path = Path(cfg["paths"]["run_root"]) / "stage_a_selection.json"
    if sel_path.is_file():
        return float(json.loads(sel_path.read_text(encoding="utf-8"))["lambda_rd_star"])
    return float(cfg["compression"].get("lambda_rd", 2.5))


def run_stage_jobs(
    cfg: dict[str, Any],
    stage: str,
    lambda_rd_star: float,
    shard_index: int = 0,
    num_shards: int = 1,
    download_public: bool = False,
    skip_missing_datasets: bool = False,
) -> dict[str, int]:
    """Execute Stage B (Track A tight) or Stage C (Track B alpha=0.1) sharded jobs."""
    if num_shards > 1:
        torch.set_num_threads(max(1, (os.cpu_count() or 2) // num_shards))

    seed = int(cfg["seeds"][0])
    if stage == "stage_b":
        jobs = [
            SweepJob(track="track_a", dataset=ds, method=m, seed=seed, radio_speed=spd)
            for spd in ("100kbps_tight", "500kbps_tight")
            for ds in ("uci_har", "wisdm", "edge_iiot")
            for m in PILOT_METHODS
        ]
    elif stage == "stage_c":
        jobs = [
            SweepJob(
                track="track_b", dataset=ds, method=m, seed=seed, alpha=0.1, radio_speed="100kbps_tight"
            )
            for ds in ("uci_har", "wisdm")
            for m in PILOT_METHODS
        ]
    else:
        raise ValueError(f"Unknown stage: {stage!r}")

    sharded = shard_jobs(jobs, shard_index=shard_index, num_shards=num_shards)
    print(f"[{stage}] Shard {shard_index}/{num_shards}: {len(sharded)}/{len(jobs)} jobs | lambda_rd={lambda_rd_star}", flush=True)

    guard = TimeBudgetGuard(max_hours=float(cfg.get("runtime", {}).get("session_budget_hours", 11.5)))
    executor = make_fl_executor(
        download_public=download_public,
        skip_missing_datasets=skip_missing_datasets,
        lambda_rd=lambda_rd_star,
    )
    return run_sweep(cfg=cfg, jobs=sharded, guard=guard, auto_resume=True, executor=executor)


def _df_to_md(df: pd.DataFrame) -> list[str]:
    if df.empty:
        return ["*(no rows)*"]
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in df.iterrows():
        vals = [str(row[c]) for c in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return lines


def _edge_per_class_f1_section(
    cfg: dict[str, Any],
    lambda_rd_star: float,
    seed: int = 13,
    rounds: int = 150,
    radio_speed: str = "500kbps_tight",
) -> list[str]:
    """Compute Edge-IIoTset 15-class F1 breakdown under updated 46-feature / 20k-block config."""
    try:
        ds_cfg = cfg["datasets"]["edge_iiot"]
        bundle, meta = _inspect_and_load_edge_iiot(
            data_root=Path(cfg["paths"]["data_root"]),
            seed=seed,
            num_features=int(ds_cfg["num_features"]),
            session_block_size=int(ds_cfg["session_block_size"]),
        )
    except FileNotFoundError as exc:
        return [f"## Edge-IIoTset 15-Class F1 Breakdown (`skipped`: {exc})", ""]

    cfg_local = copy.deepcopy(cfg)
    cfg_local["compression"]["lambda_rd"] = lambda_rd_star
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    classes: list[str] = meta["classes"]
    c_te = Counter(bundle.test_y.tolist())
    methods = ("fedavg", "heterocomp", "topk4_fixed", "topk4_capped")
    results: dict[str, dict[str, Any]] = {}
    for method in methods:
        if method in ("fedavg", "heterocomp"):
            results[method] = _run_edge_fl_eval(
                cfg=cfg_local, bundle=bundle, method=method, rounds=rounds, seed=seed,
                radio_speed=radio_speed, device=device,
            )
        else:
            results[method] = _run_edge_topk4_variant(
                cfg=cfg_local, bundle=bundle, capped=(method == "topk4_capped"),
                rounds=rounds, seed=seed, radio_speed=radio_speed, device=device,
            )

    lines = [
        f"## Edge-IIoTset 15-Class F1 Breakdown (`{meta['csv_name']}`, `{meta['align_note']}`, `{rounds}` rounds @ `{radio_speed}`)",
        "",
        "| Idx | Attack Type | Test N | `fedavg` F1 | `heterocomp` F1 | `topk4_fixed` F1 | `topk4_capped` F1 |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for i, cname in enumerate(classes):
        lines.append(
            f"| {i} | `{cname}` | {c_te[i]:,} | "
            f"{results['fedavg']['per_class_f1'][i]:.4f} | "
            f"{results['heterocomp']['per_class_f1'][i]:.4f} | "
            f"{results['topk4_fixed']['per_class_f1'][i]:.4f} | "
            f"{results['topk4_capped']['per_class_f1'][i]:.4f} |"
        )
    lines.append(
        f"| — | **Macro-F1 / Acc** | **{len(bundle.test_y):,}** | "
        + " | ".join(f"{results[m]['test_macro_f1']:.4f} / {results[m]['test_acc']:.4f}" for m in methods)
        + " |"
    )
    lines.append("")
    return lines


def _run_edge_topk4_variant(
    cfg: dict[str, Any],
    bundle: Any,
    capped: bool,
    rounds: int,
    seed: int,
    radio_speed: str,
    device: torch.device,
) -> dict[str, Any]:
    """Fast inline eval for topk4_fixed vs topk4_capped per-class Edge-IIoT F1."""
    from heterocomp.compression.quantizer import uniform_quantize_sparse
    from heterocomp.compression.wire_bits import total_wire_bits
    from heterocomp.fl.runner import RADIO_SPEED_KEYS, _assign_client_tiers, _local_train_step
    from heterocomp.fl.server import aggregate_active_updates
    from heterocomp.models import build_model
    from heterocomp.systems.budget import compute_client_budget, max_feasible_baseline_k
    from heterocomp.systems.hardware import compute_local_compute_time_s, load_hardware_tiers
    from heterocomp.systems.radio import sample_rayleigh_rate_bps
    from heterocomp.types import ChannelSample

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fed_cfg = cfg["federated"]
    lr = float(fed_cfg.get("dataset_lr", {}).get("edge_iiot", 0.05))
    local_steps = int(fed_cfg["local_steps_S"])
    batch_size = int(fed_cfg["batch_size"])
    momentum = float(fed_cfg["momentum"])
    weight_decay = float(fed_cfg["weight_decay"])
    k_per_round = int(cfg["datasets"]["edge_iiot"]["clients_per_round_natural"])
    flops_per_step = batch_size * float(cfg["models"]["edge_iiot"]["flops_per_sample_mflops"]) * 1e6

    cx_t = [torch.from_numpy(x).to(device) for x in bundle.train_clients_x]
    cy_t = [torch.from_numpy(y).to(device) for y in bundle.train_clients_y]
    tx_t = torch.from_numpy(bundle.test_x).to(device)
    tiers = load_hardware_tiers(cfg)
    c_tiers = _assign_client_tiers(len(cx_t), tiers, cfg["tier_mixture"], rng)
    profile_key, median_bps = RADIO_SPEED_KEYS[radio_speed]
    acc_delay = float(cfg["radio_profiles"][profile_key]["access_delay_s"])

    g_mod = build_model("edge_iiot").to(device)
    l_mod = copy.deepcopy(g_mod).to(device)
    shapes = [p.shape for p in g_mod.parameters()]
    numels = [p.numel() for p in g_mod.parameters()]
    d_total = sum(numels)
    res_cpu = [torch.zeros(d_total, dtype=torch.float32) for _ in cx_t]
    budget_no_update_reasons: Counter[str] = Counter()

    for _ in range(rounds):
        sel = rng.choice(len(cx_t), size=min(k_per_round, len(cx_t)), replace=False)
        a_deltas, a_cnts = [], []
        for cid in sel.tolist():
            tier = c_tiers[cid]
            dl_s = float(cfg["deadlines"][tier.name][radio_speed])
            comp_s = compute_local_compute_time_s(local_steps, flops_per_step, tier)
            rate = sample_rayleigh_rate_bps(median_bps, rng)
            budget = compute_client_budget(
                tier, ChannelSample(rate, acc_delay, dl_s), comp_s
            )
            d_flat = _local_train_step(
                g_mod, l_mod, cx_t[cid], cy_t[cid], local_steps, batch_size, lr, momentum, weight_decay, rng
            )
            r_vec = d_flat.detach().cpu() + res_cpu[cid]
            used_k = int(0.25 * d_total)
            if capped:
                used_k, budget_reason = max_feasible_baseline_k(
                    budget, 4, d_total, target_k=used_k
                )
                if budget_reason is not None:
                    # No k >= 1 fits the gross budget: explicit no_update + 0.9 decay.
                    budget_no_update_reasons[budget_reason.value] += 1
                    res_cpu[cid] = (
                        float(cfg["compression"]["residual_staleness_decay"]) * res_cpu[cid]
                    )
                    continue
            _, top_i = torch.topk(r_vec.abs(), k=used_k, sorted=False)
            q_sub, _ = uniform_quantize_sparse(r_vec[top_i], bit_width=4, clip_percentile=99.9)
            q_vec = torch.zeros_like(r_vec)
            q_vec[top_i] = q_sub
            res_cpu[cid] = r_vec - q_vec
            wb = total_wire_bits(used_k, 4, d_total)
            if (wb / rate + acc_delay) <= dl_s and (tier.active_power_w * (comp_s + wb / rate)) <= tier.max_energy_j:
                sp = list(torch.split(q_vec.to(device), numels))
                a_deltas.append([t.reshape(s) for t, s in zip(sp, shapes, strict=True)])
                a_cnts.append(len(bundle.train_clients_y[cid]))
        with torch.no_grad():
            nw = aggregate_active_updates(
                [p.detach().clone() for p in g_mod.parameters()], a_deltas, a_cnts
            )
            for p, n in zip(g_mod.parameters(), nw, strict=True):
                p.copy_(n)

    g_mod.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(bundle.test_y), 512):
            preds.append(g_mod(tx_t[i : i + 512]).argmax(dim=1).cpu().numpy())
    yp = np.concatenate(preds)
    labels = list(range(bundle.num_classes))
    return {
        "test_macro_f1": float(f1_score(bundle.test_y, yp, average="macro", zero_division=0)),
        "test_acc": float(accuracy_score(bundle.test_y, yp)),
        "budget_no_update_reason_counts": dict(sorted(budget_no_update_reasons.items())),
        "per_class_f1": f1_score(bundle.test_y, yp, labels=labels, average=None, zero_division=0),
        "per_class_recall": recall_score(bundle.test_y, yp, labels=labels, average=None, zero_division=0),
    }


def generate_pilot_v5_report(cfg: dict[str, Any], output_report: Path, fig_dir: Path) -> str:
    """Compile Stage A, Stage B, Stage C, and Edge-IIoT 15-class breakdown into Markdown."""
    run_root = Path(cfg["paths"]["run_root"])
    sel_path = run_root / "stage_a_selection.json"
    sel_data = json.loads(sel_path.read_text(encoding="utf-8")) if sel_path.is_file() else {}
    lam_star = float(sel_data.get("lambda_rd_star", cfg["compression"].get("lambda_rd", 2.5)))

    lines: list[str] = ["# HeteroComp-FL Kill-Gate Pilot v5 Report (`seed=13`, Spec v3.1)", ""]
    if sel_data:
        lines.extend(
            [
                f"## Stage A: Validation-Only $\\lambda_{{\\text{{rd}}}}$ Selection (`uci_har @ 100kbps_tight`, 100r -> $\\lambda_{{\\text{{rd}}}}^* = {lam_star}$, $\\tau_d = {sel_data['tau_d']:.4f}$)",
                "",
                *_df_to_md(pd.DataFrame(sel_data["candidates"])),
                "",
            ]
        )

    df = summarize_runs(run_root)
    df = df[df["track"].isin(["track_a", "track_b"])].copy()
    agg = aggregate_summary_table(df)
    stage_b = agg[agg["track"] == "track_a"]
    stage_c = agg[agg["track"] == "track_b"]

    lines.extend(["## Stage B: Track A Tight-Deadline Kill-Gate (`150` rounds, `seed=13`)", "", *_df_to_md(stage_b), ""])
    lines.extend(["## Stage C: Track B Non-IID Preview (`N=100, K=20, alpha=0.1, 100kbps_tight`, `150` rounds, `seed=13`)", "", *_df_to_md(stage_c), ""])

    fig_dir.mkdir(parents=True, exist_ok=True)
    for (spd, trk, alp, ds), _ in df.groupby(["radio_speed", "track", "alpha", "dataset"], dropna=False):
        a_val = None if pd.isna(alp) else float(alp)
        tag = f"{ds}_{trk}{f'_a{a_val}' if a_val is not None else ''}_{spd}"
        plot_convergence_and_bytes(df, ds, trk, fig_dir / f"{tag}_fig3.png", radio_speed=spd, alpha=a_val)
        plot_deadline_miss_and_energy(df, ds, trk, fig_dir / f"{tag}_fig4.png", radio_speed=spd, alpha=a_val)

    lines.extend(_edge_per_class_f1_section(cfg=cfg, lambda_rd_star=lam_star))

    text = "\n".join(lines)
    output_report.parent.mkdir(parents=True, exist_ok=True)
    output_report.write_text(text, encoding="utf-8")
    print(text, flush=True)
    print(f"[Pilot v5] Saved report -> {output_report}", flush=True)
    return text


def main() -> None:
    parser = argparse.ArgumentParser(description="Execute Step D2 Kill-Gate Pilot v5 stages.")
    parser.add_argument("--config", default="configs/pilot_v5.yaml")
    parser.add_argument(
        "--stage",
        required=True,
        choices=["stage_a", "stage_b", "stage_c", "summarize"],
    )
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--lambda-rd", type=float, default=None)
    parser.add_argument("--download-public", action="store_true")
    parser.add_argument("--skip-missing-datasets", action="store_true")
    parser.add_argument("--output-report", default="/kaggle/working/pilot_v5_report.md")
    parser.add_argument("--fig-dir", default="/kaggle/working/figures_v5")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.stage == "stage_a":
        run_stage_a(cfg=cfg, seed=int(cfg["seeds"][0]), rounds=100, download_public=args.download_public)
    elif args.stage in ("stage_b", "stage_c"):
        lam_star = _resolve_lambda_star(cfg, args.lambda_rd)
        run_stage_jobs(
            cfg=cfg,
            stage=args.stage,
            lambda_rd_star=lam_star,
            shard_index=args.shard_index,
            num_shards=args.num_shards,
            download_public=args.download_public,
            skip_missing_datasets=args.skip_missing_datasets,
        )
    else:
        generate_pilot_v5_report(cfg, output_report=Path(args.output_report), fig_dir=Path(args.fig_dir))


if __name__ == "__main__":
    main()
