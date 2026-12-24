"""Spec v3.0 federated learning simulation runner for local & Kaggle T4 x2 execution."""

from __future__ import annotations

import copy
import json
import math
import os
import statistics
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score  # type: ignore[import-untyped]
from torch import nn

from heterocomp.compression.quantizer import (
    quantize_model_symmetric_int8,
    uniform_quantize_sparse,
)
from heterocomp.compression.unified import (
    BAKEOFF_METHODS,
    UnifiedRDController,
    compress_bakeoff_compressor,
)
from heterocomp.compression.wire_bits import (
    ACK_WIRE_BITS,
    GUARD_BITS,
    HEADER_BITS,
    NO_UPDATE_WIRE_BITS,
    SCALE_BITS,
    index_bit_width,
    total_wire_bits,
)
from heterocomp.data.loaders import DatasetBundle, build_track_clients
from heterocomp.eval.metrics import evaluate_target_censoring, update_ema
from heterocomp.fl.server import aggregate_active_updates
from heterocomp.models import build_model
from heterocomp.repro import RunRngs, git_commit, protocol_sha256, stable_sha256
from heterocomp.systems.budget import compute_client_budget, max_feasible_baseline_k
from heterocomp.systems.hardware import compute_local_compute_time_s, load_hardware_tiers
from heterocomp.systems.radio import (
    sample_csi_rate_estimate,
    sample_rayleigh_rate_bps,
    validate_csi_parameters,
)
from heterocomp.types import ChannelSample, HardwareTier, NoUpdateReason

RADIO_SPEED_KEYS = {
    "50kbps_extreme": ("nb_iot", 50_000.0),
    "100kbps": ("nb_iot", 100_000.0),
    "100kbps_tight": ("nb_iot", 100_000.0),
    "250kbps_loose": ("lte_m", 250_000.0),
    "500kbps": ("lte_m", 500_000.0),
    "500kbps_tight": ("lte_m", 500_000.0),
    "2mbps": ("wifi_halow", 2_000_000.0),
}


def _resolve_stc_best_val(
    cfg: dict[str, Any],
    dataset: str,
    track: str,
) -> tuple[float | None, int | None]:
    """Resolve frozen validation-selected ``(ratio, bit_width)`` for ``stc_best_val``."""
    comp_cfg = cfg.get("compression", {}) or {}
    sbv_cfg = comp_cfg.get("stc_best_val") or {}
    ds_entry = sbv_cfg.get(dataset)
    if isinstance(ds_entry, dict):
        spec = ds_entry.get(track)
        if isinstance(spec, dict) and "ratio" in spec and "bit_width" in spec:
            return float(spec["ratio"]), int(spec["bit_width"])

    default_path = Path(__file__).resolve().parents[3] / "experiments" / "stc_best_val_frozen.json"
    frozen_path = Path(str(comp_cfg.get("stc_best_val_path", default_path)))
    if frozen_path.is_file():
        try:
            payload = json.loads(frozen_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = {}
        selected = payload.get("selected", {})
        if isinstance(selected, dict):
            key = f"{dataset}|{track}"
            spec = selected.get(key) or (selected.get(dataset) or {}).get(track)
            if isinstance(spec, dict) and "ratio" in spec and "bit_width" in spec:
                return float(spec["ratio"]), int(spec["bit_width"])
    return None, None

_FROM_CFG: Any = object()


def _assign_client_tiers(
    num_clients: int,
    tiers: dict[str, HardwareTier],
    mixture: dict[str, float],
    rng: np.random.Generator,
) -> list[HardwareTier]:
    names = ["tier1_esp32s3", "tier2_pi_zero_2w", "tier3_gateway"]
    probs = [
        float(mixture["tier1_fraction"]),
        float(mixture["tier2_fraction"]),
        float(mixture["tier3_fraction"]),
    ]
    chosen = rng.choice(names, size=num_clients, p=probs)
    return [tiers[str(name)] for name in chosen]


def _true_channel_check(
    wire_bits: int,
    rate_bps: float,
    access_delay_s: float,
    deadline_s: float,
    tier: HardwareTier,
    sim_comp_s: float,
    enforce_energy_cap: bool = True,
) -> NoUpdateReason | None:
    """Physical check of one upload against the TRUE channel; None means it arrives in time.

    Shared by every method branch so that deadline/energy failures are judged identically.
    """
    tx_s = wire_bits / rate_bps + access_delay_s
    energy_j = tier.active_power_w * (sim_comp_s + wire_bits / rate_bps)
    if tx_s > deadline_s:
        return NoUpdateReason.DEADLINE_EXCEEDED
    if enforce_energy_cap and energy_j > tier.max_energy_j:
        return NoUpdateReason.ENERGY_EXCEEDED
    return None


def _attempted_frame_accounting(
    method: str,
    wire_bits: int,
    used_b: int,
    guard_triggered: bool,
    dense_legacy: bool = False,
) -> tuple[int, int]:
    """Split an attempted update frame into ``(metadata_bits, payload_bits)``.

    Metadata is the fixed wire framing (header, 32-bit scale(s), optional guard) that is
    emitted even when the payload is only partially transmitted before an in-flight cutoff.
    ``dense_legacy`` covers legacy baselines whose dense formula omits ``SCALE_BITS``.
    """
    if method in ("fedavg_ref", "fedavg", "fedprox", "scaffold", "fedsparq") or dense_legacy:
        meta = HEADER_BITS
    else:
        extra_scale = 32 if int(used_b) == 2 and method not in ("qsgd", "topk4_fixed",
                                                                "topk4_capped", "topk4_ef",
                                                                "fl_cate", "fedadaptq",
                                                                "topk", "adamc") else 0
        meta = HEADER_BITS + SCALE_BITS + extra_scale + (GUARD_BITS if guard_triggered else 0)
    meta = min(int(wire_bits), int(meta))
    return meta, max(0, int(wire_bits) - meta)


def _next_baseline_residual(
    r_vec: torch.Tensor,
    q_vec: torch.Tensor,
    old_residual: torch.Tensor,
    sent: bool,
    update_ef: bool,
    staleness_decay: float,
) -> torch.Tensor:
    """Error-feedback residual after one client-round of a legacy baseline.

    Same no-update rule as the bake-off and controller paths: only a delivered update moves
    ``q`` out of the residual; on a miss the round's delta is dropped and the old residual decays.
    """
    if not update_ef:
        return torch.zeros_like(r_vec)
    if sent:
        return r_vec - q_vec
    return staleness_decay * old_residual


def _evaluate_model(
    model: nn.Module,
    x_tensor: torch.Tensor,
    y_arr: np.ndarray,
    metric_name: str,
    batch_size: int = 512,
) -> float:
    model.eval()
    preds: list[np.ndarray] = []
    n_total = len(y_arr)
    with torch.no_grad():
        for start in range(0, n_total, batch_size):
            xb = x_tensor[start : start + batch_size]
            logits = model(xb)
            preds.append(logits.argmax(dim=1).cpu().numpy())
    y_pred = np.concatenate(preds, axis=0)
    if metric_name == "macro_f1":
        return float(f1_score(y_arr, y_pred, average="macro", zero_division=0))
    return float(accuracy_score(y_arr, y_pred))


def _local_train_step(
    global_model: nn.Module,
    local_model: nn.Module,
    x_client_t: torch.Tensor,
    y_client_t: torch.Tensor,
    local_steps: int,
    batch_size: int,
    lr: float,
    momentum: float,
    weight_decay: float,
    rng: np.random.Generator,
    prox_mu: float = 0.0,
    scaffold_correction: torch.Tensor | None = None,
) -> torch.Tensor:
    with torch.no_grad():
        for lp, gp in zip(local_model.parameters(), global_model.parameters(), strict=True):
            lp.copy_(gp)
    local_model.train()

    global_flat = torch.cat([p.detach().reshape(-1) for p in global_model.parameters()])
    opt = torch.optim.SGD(
        local_model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
    loss_fn = nn.CrossEntropyLoss()

    n_samples = int(y_client_t.shape[0])
    step_batch = min(batch_size, n_samples)
    for _ in range(local_steps):
        idx_np = rng.integers(0, n_samples, size=step_batch)
        idx_t = torch.from_numpy(idx_np).to(x_client_t.device)
        xb = x_client_t[idx_t]
        yb = y_client_t[idx_t]
        opt.zero_grad()
        loss = loss_fn(local_model(xb), yb)
        if prox_mu > 0.0:
            cur_flat = torch.cat([p.reshape(-1) for p in local_model.parameters()])
            loss = loss + 0.5 * prox_mu * torch.sum((cur_flat - global_flat) ** 2)
        loss.backward()
        if scaffold_correction is not None:
            offset = 0
            for p in local_model.parameters():
                n_p = p.numel()
                if p.grad is not None:
                    p.grad.add_(scaffold_correction[offset : offset + n_p].reshape(p.shape))
                offset += n_p
        opt.step()

    local_flat = torch.cat([p.detach().reshape(-1) for p in local_model.parameters()])
    return global_flat - local_flat


def _eval_client_loss(
    model: nn.Module,
    x_client_t: torch.Tensor,
    y_client_t: torch.Tensor,
) -> float:
    model.eval()
    loss_fn = nn.CrossEntropyLoss()
    with torch.no_grad():
        return float(loss_fn(model(x_client_t), y_client_t).item())


def run_fl_experiment(
    cfg: dict[str, Any],
    bundle: DatasetBundle,
    track: str,
    method: str,
    seed: int,
    run_dir: Path,
    alpha: float | None = None,
    radio_speed: str = "500kbps",
    lr: float | None = None,
    target_score: float | None = None,
    lambda_rd: float | None = _FROM_CFG,
    rate_est_error_frac: float = 0.0,
    csi_backoff_factor: float | None = None,
    csi_error_model: str | None = None,
    csi_error_sigma: float | None = None,
    skip_test_eval: bool = False,
) -> dict[str, Any]:
    """Execute one complete FL run and write all required artifacts."""
    if bool(cfg.get("project", {}).get("deterministic", False)):
        # Honour `project.deterministic: true`; warn_only keeps unsupported CUDA ops running.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    fed_cfg = cfg["federated"]
    comp_cfg = cfg["compression"]
    deadlines_cfg = cfg.get("deadlines", {}) or {}
    enforce_energy_cap = bool(deadlines_cfg.get("enforce_energy_cap", False))
    rng_mode = str(fed_cfg.get("rng_streams", "split"))
    unified_cfg = comp_cfg.get("unified", {}) or {}
    unified_sparse_bits = tuple(int(b) for b in unified_cfg.get("sparse_bits", (1, 2, 4)))
    unified_sparse_ratios = tuple(
        float(r) for r in unified_cfg.get("sparse_ratios", (0.02, 0.05, 0.10, 0.25))
    )
    capped_ratio_cfg = (comp_cfg.get("capped_ratios", {}) or {}).get(method)
    capped_ratio = None if capped_ratio_cfg is None else float(capped_ratio_cfg)
    capped_bit_width: int | None = None
    if method == "stc_best_val":
        sbv_ratio, sbv_bits = _resolve_stc_best_val(cfg, bundle.name, track)
        if sbv_ratio is not None:
            capped_ratio = sbv_ratio
        if sbv_bits is not None:
            capped_bit_width = sbv_bits
    downlink_int8 = bool(comp_cfg.get("downlink_int8", False))
    outer_split_seed = (cfg.get("data") or {}).get("outer_split_seed")
    resolved_lr = (
        float(lr)
        if lr is not None
        else float(fed_cfg.get("dataset_lr", {}).get(bundle.name, 0.05))
    )
    if lambda_rd is _FROM_CFG:
        resolved_lambda = float(comp_cfg.get("lambda_rd", 2.5))
    else:
        resolved_lambda = 0.0 if lambda_rd is None else float(lambda_rd)

    # Resolve CSI estimation-error model without changing historical uniform callers.
    csi_cfg = cfg.get("csi", {}) or {}
    if csi_error_model is None:
        if rate_est_error_frac > 0.0:
            resolved_csi_model = "uniform"
        else:
            resolved_csi_model = str(csi_cfg.get("error_model", "uniform"))
    else:
        resolved_csi_model = str(csi_error_model)
    if resolved_csi_model == "gaussian_log_normal":
        if rate_est_error_frac > 0.0:
            raise ValueError(
                "rate_est_error_frac applies only to the legacy uniform CSI model; "
                "use csi_error_sigma with gaussian_log_normal"
            )
        resolved_csi_sigma = float(
            csi_error_sigma if csi_error_sigma is not None else csi_cfg.get("sigma", 0.0)
        )
        resolved_rate_frac = 0.0
    else:
        if csi_error_sigma is not None and float(csi_error_sigma) > 0.0:
            raise ValueError("csi_error_sigma applies only to gaussian_log_normal CSI")
        resolved_csi_sigma = 0.0
        resolved_rate_frac = float(rate_est_error_frac)
        if resolved_rate_frac == 0.0 and csi_error_model is None:
            resolved_rate_frac = float(csi_cfg.get("uniform_error_frac", 0.0))
    resolved_backoff = float(
        csi_backoff_factor if csi_backoff_factor is not None else csi_cfg.get("backoff_factor", 1.0)
    )
    validate_csi_parameters(
        resolved_csi_model,
        rate_est_error_frac=resolved_rate_frac,
        error_sigma=resolved_csi_sigma,
        backoff_factor=resolved_backoff,
    )

    run_settings = {
        "track": track,
        "dataset": bundle.name,
        "method": method,
        "seed": seed,
        "alpha": alpha,
        "radio_speed": radio_speed,
        "lr": resolved_lr,
        "lambda_rd": resolved_lambda,
        "rate_est_error_frac": resolved_rate_frac,
        "csi_error_model": resolved_csi_model,
        "csi_error_sigma": resolved_csi_sigma,
        "csi_backoff_factor": resolved_backoff,
        "rng_streams": rng_mode,
        "enforce_energy_cap": enforce_energy_cap,
        "downlink_int8": downlink_int8,
        "outer_split_seed": None if outer_split_seed is None else int(outer_split_seed),
        "capped_ratio": capped_ratio,
        "capped_bit_width": capped_bit_width,
    }
    fingerprints = {
        "protocol_sha256": protocol_sha256(cfg),
        "run_config_sha256": stable_sha256({"protocol": protocol_sha256(cfg), **run_settings}),
        "git_commit": git_commit(),
    }

    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "config_resolved.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(
            {
                **run_settings,
                "skip_test_eval": skip_test_eval,
                "device": str(device),
                **fingerprints,
                "cfg": cfg,
            },
            fh,
            sort_keys=False,
        )

    tiers = load_hardware_tiers(cfg)
    if track == "rc_non_iid":
        rc_cfg = (cfg.get("partitions", {}) or {}).get("rc_non_iid", {}) or {}
        num_rc_clients = int(rc_cfg.get("num_clients_train", 100))
        rngs = RunRngs(seed, num_clients=num_rc_clients, mode=rng_mode)
        client_tiers = _assign_client_tiers(num_rc_clients, tiers, cfg["tier_mixture"], rngs.tiers)
        clients_x, clients_y = build_track_clients(
            bundle,
            track=track,
            seed=seed,
            alpha=alpha,
            num_clients_track_b=num_rc_clients,
            tier_names=[t.name for t in client_tiers],
            tier1_skew_power=float(rc_cfg.get("tier1_skew_power", 3.0)),
        )
        num_clients = len(clients_x)
        k_per_round = min(int(rc_cfg.get("clients_per_round", 20)), num_clients)
        clients_x_t = [torch.from_numpy(x).to(device) for x in clients_x]
        clients_y_t = [torch.from_numpy(y).to(device) for y in clients_y]
        val_x_t = torch.from_numpy(bundle.val_x).to(device)
        test_x_t = None if skip_test_eval else torch.from_numpy(bundle.test_x).to(device)
    else:
        num_b_clients = int(cfg["partitions"]["track_b"]["num_clients_train"])
        clients_x, clients_y = build_track_clients(
            bundle, track=track, seed=seed, alpha=alpha, num_clients_track_b=num_b_clients
        )
        num_clients = len(clients_x)
        if track in ("track_a", "step0_sanity"):
            k_per_round = int(cfg["datasets"][bundle.name]["clients_per_round_natural"])
        else:
            k_per_round = int(cfg["partitions"]["track_b"]["clients_per_round"])
        k_per_round = min(k_per_round, num_clients)

        # Pre-stage client & eval tensors on device once to avoid per-step PCIe transfers
        clients_x_t = [torch.from_numpy(x).to(device) for x in clients_x]
        clients_y_t = [torch.from_numpy(y).to(device) for y in clients_y]
        val_x_t = torch.from_numpy(bundle.val_x).to(device)
        test_x_t = None if skip_test_eval else torch.from_numpy(bundle.test_x).to(device)

        rngs = RunRngs(seed, num_clients=num_clients, mode=rng_mode)
        client_tiers = _assign_client_tiers(num_clients, tiers, cfg["tier_mixture"], rngs.tiers)
    profile_key, median_bps = RADIO_SPEED_KEYS[radio_speed]
    access_delay_s = float(cfg["radio_profiles"][profile_key]["access_delay_s"])

    server_rounds = int(fed_cfg["server_rounds"])
    local_steps = int(fed_cfg["local_steps_S"])
    batch_size = int(fed_cfg["batch_size"])
    base_momentum = float(fed_cfg["momentum"])
    local_momentum = 0.0 if method == "scaffold" else base_momentum
    weight_decay = float(fed_cfg["weight_decay"])
    flops_per_sample = float(cfg["models"][bundle.name]["flops_per_sample_mflops"]) * 1e6
    flops_per_step = batch_size * flops_per_sample

    global_model = build_model(bundle.name).to(device)
    local_model = copy.deepcopy(global_model).to(device)
    broadcast_model = copy.deepcopy(global_model).to(device) if downlink_int8 else global_model
    param_shapes = [p.shape for p in global_model.parameters()]
    param_numels = [p.numel() for p in global_model.parameters()]
    d_total = sum(param_numels)
    conv_mod_names = {
        mname for mname, mod in global_model.named_modules() if isinstance(mod, nn.Conv1d | nn.Conv2d)
    }
    is_conv_param = torch.cat(
        [
            torch.full(
                (p.numel(),),
                any(pname == cm or pname.startswith(f"{cm}.") for cm in conv_mod_names),
                dtype=torch.bool,
            )
            for pname, p in global_model.named_parameters()
        ]
    )

    # Keep compression state on CPU for O(1) zero-CUDA-sync controller execution
    residuals_cpu = [torch.zeros(d_total, dtype=torch.float32) for _ in range(num_clients)]
    c_global = torch.zeros(d_total, dtype=torch.float32, device=device)
    c_clients = [torch.zeros(d_total, dtype=torch.float32, device=device) for _ in range(num_clients)]
    ema_thresh = [0.0 for _ in range(num_clients)]
    avg_var_prev = 0.0
    global_loss_est = 0.0
    # Canonical D3.1 controller: one UnifiedRDController shared by `heterocomp`
    # and the `unified_rd_controller` bake-off arm; sparse menu is locked by config.
    controller = UnifiedRDController(
        lambda_rd=resolved_lambda,
        delta_min=float(comp_cfg["delta_min"]),
        sparse_ratios=unified_sparse_ratios,
        sparse_bits=unified_sparse_bits,
        clipping_percentile=float(comp_cfg["clipping_percentile"]),
        staleness_decay=float(comp_cfg["residual_staleness_decay"]),
        clipped_2bit=(method == "heterocomp_clipped_2b"),
    )

    prox_mu = 0.01 if method == "fedprox" else 0.0
    cum_bytes = 0
    cum_downlink_bytes = 0
    on_air_cutoff_wasted_bytes = 0
    cum_transmitted_payload_bits = 0
    cum_delivered_payload_bits = 0
    cum_control_bits = 0
    accepted_updates = 0
    ema_score: float | None = None
    ema_history: list[float] = []
    bytes_history: list[int] = []
    total_samples_seen = 0
    deadline_misses = 0
    guard_triggers = 0
    energy_binding_count = 0
    energy_drop_count = 0
    no_update_reasons: Counter[str] = Counter()
    staleness_decay = float(comp_cfg["residual_staleness_decay"])
    min_realized_delta: float | None = None
    bit_counts = {1: 0, 2: 0, 4: 0, 8: 0, 0: 0}
    arm_counts: dict[str, int] = {
        "dense_1b": 0,
        "dense_2b": 0,
        "sp_1b": 0,
        "sp_2b": 0,
        "sp_4b": 0,
        "sp_8b": 0,
        "stc_1b": 0,
        "no_update": 0,
    }
    conv_param_total = int(is_conv_param.sum().item())
    fc_param_total = d_total - conv_param_total
    accepted_conv_selected = 0
    accepted_fc_selected = 0
    sparse_accepted_updates = 0
    sparse_zero_conv_updates = 0
    csi_raw_overestimates = 0
    csi_est_overestimates = 0
    ctrl_times_ms: list[float] = []
    sim_energies_j: list[float] = []

    round_log_path = run_dir / "round_metrics.jsonl"
    client_log_path = run_dir / "client_metrics.jsonl"

    with (
        round_log_path.open("w", encoding="utf-8") as r_fh,
        client_log_path.open("w", encoding="utf-8") as c_fh,
    ):
        for r_idx in range(1, server_rounds + 1):
            t_round0 = time.perf_counter()
            if downlink_int8:
                quantize_model_symmetric_int8(global_model, broadcast_model)
            selected = rngs.selection.choice(num_clients, size=k_per_round, replace=False)

            active_deltas: list[list[torch.Tensor]] = []
            active_counts: list[int] = []
            round_bytes = 0
            round_misses = 0
            round_transmitted_bits = 0
            round_delivered_payload_bits = 0
            round_control_bits = 0
            round_client_vars: list[float] = []
            round_client_losses: list[float] = []

            for cid in selected.tolist():
                tier = client_tiers[cid]
                deadline_s = float(cfg["deadlines"][tier.name][radio_speed])
                sim_comp_s = compute_local_compute_time_s(local_steps, flops_per_step, tier)
                rate_bps = sample_rayleigh_rate_bps(median_bps, rngs.channel)
                raw_est_bps, est_rate_bps = sample_csi_rate_estimate(
                    rate_bps,
                    rngs.csi,
                    model=resolved_csi_model,
                    rate_est_error_frac=resolved_rate_frac,
                    error_sigma=resolved_csi_sigma,
                    backoff_factor=resolved_backoff,
                )
                raw_csi_overestimated = raw_est_bps > rate_bps
                est_csi_overestimated = est_rate_bps > rate_bps

                est_channel = ChannelSample(
                    rate_bps=est_rate_bps, access_delay_s=access_delay_s, deadline_s=deadline_s
                )
                true_channel = ChannelSample(
                    rate_bps=rate_bps, access_delay_s=access_delay_s, deadline_s=deadline_s
                )
                # One gross wire-bit Budget ledger shared by every method branch.
                est_budget = compute_client_budget(
                    tier, est_channel, sim_comp_s, enforce_energy_cap=enforce_energy_cap
                )
                infeasible_reason = est_budget.infeasible_reason
                true_budget = compute_client_budget(
                    tier, true_channel, sim_comp_s, enforce_energy_cap=enforce_energy_cap
                )
                true_energy_binding = true_budget.energy_binding

                client_loss_val = (
                    _eval_client_loss(broadcast_model, clients_x_t[cid], clients_y_t[cid])
                    if method == "fedadaptq"
                    else 0.0
                )
                scaffold_corr = (c_global - c_clients[cid]) if method == "scaffold" else None
                delta_flat = _local_train_step(
                    global_model=broadcast_model,
                    local_model=local_model,
                    x_client_t=clients_x_t[cid],
                    y_client_t=clients_y_t[cid],
                    local_steps=local_steps,
                    batch_size=batch_size,
                    lr=resolved_lr,
                    momentum=local_momentum,
                    weight_decay=weight_decay,
                    rng=rngs.batches(cid),
                    prox_mu=prox_mu,
                    scaffold_correction=scaffold_corr,
                )

                t_ctrl0 = time.perf_counter()
                valid_update = True
                guard_triggered = False
                alpha_guard: float | None = None
                realized_delta: float | None = None
                arm_name: str | None = None
                reason_str = "ok"
                used_k = d_total
                used_b = 32
                wire_bits = d_total * 32 + HEADER_BITS
                host_topk_ms = 0.0
                conv_selected_params = 0
                fc_selected_params = 0
                sparse_update = False
                tx_attempted = False
                attempted_wire_bits = 0
                attempted_payload_bits = 0
                attempted_metadata_bits = 0

                if method == "fedavg_ref":
                    # Zero-miss unconstrained FedAvg reference used strictly to anchor tau_{d, alpha}
                    valid_update = True
                    tx_attempted = True
                    attempted_wire_bits = wire_bits
                    meta_b, payload_b = _attempted_frame_accounting(
                        method, wire_bits, used_b, False
                    )
                    attempted_metadata_bits = meta_b
                    attempted_payload_bits = payload_b
                    send_flat = delta_flat
                elif method in ("fedavg", "fedprox", "scaffold"):
                    tx_attempted = True
                    attempted_wire_bits = wire_bits
                    meta_b, payload_b = _attempted_frame_accounting(
                        method, wire_bits, used_b, False
                    )
                    attempted_metadata_bits = meta_b
                    attempted_payload_bits = payload_b
                    miss_reason = _true_channel_check(
                        wire_bits,
                        rate_bps,
                        access_delay_s,
                        deadline_s,
                        tier,
                        sim_comp_s,
                        enforce_energy_cap=enforce_energy_cap,
                    )
                    if miss_reason is not None:
                        valid_update = False
                        reason_str = miss_reason.value
                        wire_bits = HEADER_BITS + 1
                    send_flat = delta_flat
                elif (
                    method in ("heterocomp", "heterocomp_clipped_2b")
                    or method in BAKEOFF_METHODS
                ):
                    delta_cpu = delta_flat.detach().cpu()
                    ef_enabled = not bool(comp_cfg.get("disable_error_feedback", False))
                    cur_res = (
                        residuals_cpu[cid]
                        if ef_enabled
                        else torch.zeros_like(residuals_cpu[cid])
                    )
                    if method in (
                        "heterocomp",
                        "heterocomp_clipped_2b",
                        "unified_rd_controller",
                    ):
                        res, next_e = controller.compress(
                            gradient=delta_cpu,
                            residual=cur_res,
                            total_bit_budget=est_budget.total_bits,
                            infeasible_reason=infeasible_reason,
                        )
                    else:
                        res, next_e = compress_bakeoff_compressor(
                            method=method,
                            gradient=delta_cpu,
                            residual=cur_res,
                            total_bit_budget=est_budget.total_bits,
                            infeasible_reason=infeasible_reason,
                            lambda_rd=resolved_lambda,
                            delta_min=float(comp_cfg["delta_min"]),
                            clipping_percentile=float(comp_cfg["clipping_percentile"]),
                            staleness_decay=staleness_decay,
                            sparse_bits=unified_sparse_bits,
                            sparse_ratios=unified_sparse_ratios,
                            capped_ratio=capped_ratio,
                            capped_bit_width=capped_bit_width,
                        )
                    valid_update = res.valid_update
                    guard_triggered = res.guard_triggered
                    alpha_guard = res.alpha_guard
                    realized_delta = res.realized_delta
                    arm_name = res.arm_name
                    used_k = res.k
                    used_b = res.bit_width or 0
                    wire_bits = res.wire_bits
                    host_topk_ms = res.host_topk_time_ms
                    reason_str = res.reason_code.value if res.reason_code else "ok"
                    if res.valid_update:
                        if res.selected_indices is not None:
                            selected_idx_t = torch.as_tensor(
                                res.selected_indices, dtype=torch.long
                            )
                            conv_selected_params = int(
                                is_conv_param[selected_idx_t].sum().item()
                            )
                            fc_selected_params = int(
                                selected_idx_t.numel() - conv_selected_params
                            )
                            sparse_update = True
                        else:
                            conv_selected_params = conv_param_total
                            fc_selected_params = fc_param_total
                    if res.valid_update:
                        tx_attempted = True
                        attempted_wire_bits = wire_bits
                        meta_b, payload_b = _attempted_frame_accounting(
                            method, wire_bits, used_b, guard_triggered
                        )
                        attempted_metadata_bits = meta_b
                        attempted_payload_bits = payload_b
                    # Physical check against TRUE channel rate (captures CSI estimation errors F11).
                    miss_reason = (
                        _true_channel_check(
                            wire_bits,
                            rate_bps,
                            access_delay_s,
                            deadline_s,
                            tier,
                            sim_comp_s,
                            enforce_energy_cap=enforce_energy_cap,
                        )
                        if valid_update
                        else None
                    )
                    if valid_update:
                        if miss_reason is not None:
                            # Rejected/no-ACK update never commits: decay ONLY the old residual
                            # (no residual norm cap), matching every other D3.1 path.
                            valid_update = False
                            arm_name = "no_update"
                            realized_delta = None
                            guard_triggered = False
                            alpha_guard = None
                            used_k = 0
                            used_b = 0
                            conv_selected_params = 0
                            fc_selected_params = 0
                            sparse_update = False
                            reason_str = miss_reason.value
                            wire_bits = HEADER_BITS + 1
                            next_e = (staleness_decay * cur_res).to(next_e.dtype)
                            send_flat = torch.zeros_like(delta_flat)
                        else:
                            send_flat = (
                                res.compressed_delta.to(device)
                                if res.compressed_delta is not None
                                else torch.zeros_like(delta_flat)
                            )
                    else:
                        send_flat = torch.zeros_like(delta_flat)
                    residuals_cpu[cid] = next_e if ef_enabled else torch.zeros_like(next_e)
                else:
                    delta_cpu = delta_flat.detach().cpu()
                    bl_cfg = cfg.get("baselines", {})
                    r_vec = delta_cpu + residuals_cpu[cid]
                    update_ef = True
                    budget_no_update_reason: NoUpdateReason | None = None
                    if method == "qsgd":
                        q_bits = int(bl_cfg.get("qsgd", {}).get("bits", 4))
                        q_vec, _ = uniform_quantize_sparse(
                            r_vec, bit_width=q_bits, clip_percentile=99.9
                        )
                        wire_bits = d_total * q_bits + HEADER_BITS + 32
                        used_b = q_bits
                    elif method == "topk4_fixed":
                        topk4_ratio = float(
                            bl_cfg.get("topk4_fixed", bl_cfg.get("topk4", {})).get("ratio", 0.25)
                        )
                        used_k = max(1, min(d_total, int(topk4_ratio * d_total)))
                        _, top_idx = torch.topk(r_vec.abs(), k=used_k, sorted=False)
                        q_sub, _ = uniform_quantize_sparse(
                            r_vec[top_idx], bit_width=4, clip_percentile=99.9
                        )
                        q_vec = torch.zeros_like(r_vec)
                        q_vec[top_idx] = q_sub
                        used_b = 4
                        wire_bits = total_wire_bits(used_k, 4, d_total)
                    elif method in ("topk4_capped", "topk4_ef"):
                        topk4_ratio = float(
                            bl_cfg.get("topk4_capped", bl_cfg.get("topk4", {})).get("ratio", 0.25)
                        )
                        target_k = max(1, min(d_total, int(topk4_ratio * d_total)))
                        used_k, budget_no_update_reason = max_feasible_baseline_k(
                            est_budget, 4, d_total, target_k=target_k
                        )
                        if budget_no_update_reason is not None:
                            used_k = 0
                            used_b = 0
                            q_vec = torch.zeros_like(r_vec)
                            wire_bits = HEADER_BITS + 1
                        else:
                            _, top_idx = torch.topk(r_vec.abs(), k=used_k, sorted=False)
                            q_sub, _ = uniform_quantize_sparse(
                                r_vec[top_idx], bit_width=4, clip_percentile=99.9
                            )
                            q_vec = torch.zeros_like(r_vec)
                            q_vec[top_idx] = q_sub
                            used_b = 4
                            wire_bits = total_wire_bits(used_k, 4, d_total)
                    elif method == "fl_cate":
                        # Vaishnav et al. (IEEE IoT-J 2025): argmax_B (||S_B(r)||^2/||r||^2) / Cost_B
                        grid_ratios = bl_cfg.get("fl_cate", {}).get(
                            "grid_ratios", [0.01, 0.02, 0.05, 0.10, 0.15, 0.25, 0.50, 1.0]
                        )
                        grid_b = sorted(
                            {max(1, min(d_total, int(round(float(f) * d_total)))) for f in grid_ratios}
                        )
                        r_norm_sq = float(torch.dot(r_vec, r_vec).item())
                        if r_norm_sq <= 1e-12:
                            used_k = grid_b[0]
                            q_vec = torch.zeros_like(r_vec)
                        else:
                            sorted_abs, sorted_idx = torch.sort(r_vec.abs(), descending=True)
                            prefix_sq = torch.cumsum(sorted_abs.square(), dim=0)
                            b_idx_t = torch.tensor(grid_b, dtype=torch.long) - 1
                            gains = prefix_sq[b_idx_t] / (r_norm_sq + 1e-12)
                            costs = torch.tensor(
                                [
                                    d_total * 32 + HEADER_BITS
                                    if b >= d_total
                                    else total_wire_bits(b, 32, d_total)
                                    for b in grid_b
                                ],
                                dtype=torch.float32,
                            )
                            best_pos = int(torch.argmax(gains / costs).item())
                            used_k = grid_b[best_pos]
                            top_idx = sorted_idx[:used_k]
                            q_vec = torch.zeros_like(r_vec)
                            q_vec[top_idx] = r_vec[top_idx]
                        used_b = 32
                        wire_bits = (
                            d_total * 32 + HEADER_BITS
                            if used_k >= d_total
                            else total_wire_bits(used_k, 32, d_total)
                        )
                    elif method == "fedadaptq":
                        # Hemmati et al. (IEEE DCHPC 2026): var+loss adaptive Top-K, 8b Conv / 4b FC
                        update_ef = False
                        r_vec = delta_cpu
                        cur_var = float(torch.var(delta_cpu, unbiased=False).item())
                        round_client_vars.append(cur_var)
                        round_client_losses.append(client_loss_val)

                        fq_cfg = bl_cfg.get("fedadaptq", {})
                        alpha_fq = float(fq_cfg.get("alpha", 0.5))
                        beta_fq = float(fq_cfg.get("beta", 0.5))
                        min_r = float(fq_cfg.get("min_ratio", 0.15))
                        max_r = float(fq_cfg.get("max_ratio", 1.0))

                        var_ratio = (
                            1.0 if r_idx == 1 or avg_var_prev <= 1e-12 else cur_var / avg_var_prev
                        )
                        loss_ratio = (
                            1.0
                            if r_idx == 1 or global_loss_est <= 1e-12
                            else client_loss_val / global_loss_est
                        )
                        keep_ratio = max(min_r, min(max_r, alpha_fq * var_ratio + beta_fq * loss_ratio))
                        used_k = max(1, min(d_total, int(round(keep_ratio * d_total))))
                        if used_k >= d_total:
                            sel_mask = torch.ones(d_total, dtype=torch.bool)
                        else:
                            _, top_idx = torch.topk(r_vec.abs(), k=used_k, sorted=False)
                            sel_mask = torch.zeros(d_total, dtype=torch.bool)
                            sel_mask[top_idx] = True

                        conv_sel = sel_mask & is_conv_param
                        fc_sel = sel_mask & (~is_conv_param)
                        k_conv = int(conv_sel.sum().item())
                        k_fc = int(fc_sel.sum().item())
                        q_vec = torch.zeros_like(r_vec)
                        if k_conv > 0:
                            q_c, _ = uniform_quantize_sparse(
                                r_vec[conv_sel], bit_width=8, clip_percentile=99.9
                            )
                            q_vec[conv_sel] = q_c
                        if k_fc > 0:
                            q_f, _ = uniform_quantize_sparse(
                                r_vec[fc_sel], bit_width=4, clip_percentile=99.9
                            )
                            q_vec[fc_sel] = q_f

                        idx_bits = (
                            0
                            if used_k >= d_total
                            else min(used_k * index_bit_width(d_total), d_total)
                        )
                        wire_bits = idx_bits + k_conv * 8 + k_fc * 4 + HEADER_BITS + 32
                        used_b = 8 if k_conv >= k_fc else 4
                    elif method == "fedsparq":
                        scale = float(bl_cfg.get("fedsparq", {}).get("threshold_scale", 1.0))
                        mean_abs = float(r_vec.abs().mean().item())
                        ema_thresh[cid] = 0.9 * ema_thresh[cid] + 0.1 * mean_abs
                        mask = r_vec.abs() >= (scale * ema_thresh[cid])
                        if not mask.any():
                            top_i = int(r_vec.abs().argmax().item())
                            mask[top_i] = True
                        q_vec = torch.where(mask, r_vec, torch.zeros_like(r_vec))
                        used_k = int(mask.sum().item())
                        used_b = 16
                        wire_bits = used_k * (32 + used_b) + HEADER_BITS
                    else:
                        # topk (configurable ratio) or adamc (adaptive sparsity up to max_ratio)
                        if method == "adamc":
                            max_ratio = float(bl_cfg.get("adamc", {}).get("max_ratio", 0.15))
                            target_k = max(1, min(d_total, int(max_ratio * d_total)))
                            used_k, budget_no_update_reason = max_feasible_baseline_k(
                                est_budget, 32, d_total, target_k=target_k
                            )
                        else:
                            topk_ratio = float(bl_cfg.get("topk", {}).get("ratio", 0.10))
                            used_k = max(1, min(d_total, int(topk_ratio * d_total)))
                        if budget_no_update_reason is not None:
                            used_k = 0
                            used_b = 0
                            q_vec = torch.zeros_like(r_vec)
                            wire_bits = HEADER_BITS + 1
                        else:
                            _, top_idx = torch.topk(r_vec.abs(), k=used_k, sorted=False)
                            q_vec = torch.zeros_like(r_vec)
                            q_vec[top_idx] = r_vec[top_idx]
                            used_b = 32
                            wire_bits = (
                                d_total * 32 + HEADER_BITS
                                if used_k >= d_total
                                else total_wire_bits(used_k, 32, d_total)
                            )

                    if budget_no_update_reason is None:
                        tx_attempted = True
                        attempted_wire_bits = wire_bits
                        dense_legacy = method in ("fl_cate", "topk", "adamc") and used_k >= d_total
                        meta_b, payload_b = _attempted_frame_accounting(
                            method,
                            wire_bits,
                            used_b,
                            False,
                            dense_legacy=dense_legacy,
                        )
                        attempted_metadata_bits = meta_b
                        attempted_payload_bits = payload_b
                        miss_reason = _true_channel_check(
                            wire_bits,
                            rate_bps,
                            access_delay_s,
                            deadline_s,
                            tier,
                            sim_comp_s,
                            enforce_energy_cap=enforce_energy_cap,
                        )
                    else:
                        miss_reason = budget_no_update_reason
                    # Residual moves only AFTER the physical check: a missed upload must not
                    # remove q from the client's error-feedback memory (it never reached the server).
                    residuals_cpu[cid] = _next_baseline_residual(
                        r_vec,
                        q_vec,
                        residuals_cpu[cid],
                        sent=miss_reason is None,
                        update_ef=update_ef,
                        staleness_decay=staleness_decay,
                    )
                    if miss_reason is not None:
                        valid_update = False
                        reason_str = miss_reason.value
                        wire_bits = HEADER_BITS + 1
                    send_flat = q_vec.to(device)

                host_ctrl_ms = (time.perf_counter() - t_ctrl0) * 1000.0
                if valid_update:
                    tx_started = True
                    intended_payload_bits = attempted_payload_bits
                    transmitted_payload_bits = attempted_payload_bits
                    delivered_payload_bits = attempted_payload_bits
                    control_bits_this = attempted_metadata_bits + ACK_WIRE_BITS
                    accepted_updates += 1
                elif tx_attempted:
                    # In-flight cutoff: header/scale and a partial payload went on air,
                    # nothing was delivered. Keep capacity strictly below attempted wire bits.
                    tx_started = True
                    intended_payload_bits = attempted_payload_bits
                    deadline_capacity_bits = max(
                        0, math.floor(rate_bps * max(0.0, deadline_s - access_delay_s))
                    )
                    capacity_bits = deadline_capacity_bits
                    if reason_str == NoUpdateReason.ENERGY_EXCEEDED.value:
                        energy_tx_time_s = max(
                            0.0,
                            tier.max_energy_j / max(1e-12, tier.active_power_w) - sim_comp_s,
                        )
                        energy_capacity_bits = max(0, math.floor(rate_bps * energy_tx_time_s))
                        capacity_bits = min(capacity_bits, energy_capacity_bits)
                    sent_bits = min(attempted_wire_bits, max(0, capacity_bits))
                    control_bits_this = min(attempted_metadata_bits, sent_bits)
                    transmitted_payload_bits = max(
                        0, min(attempted_payload_bits, sent_bits - control_bits_this)
                    )
                    delivered_payload_bits = 0
                else:
                    # Pre-TX rejection/abstention: no update frame left the device; only
                    # the explicit NO_UPDATE status sentinel (+ server ACK) is billed.
                    tx_started = False
                    intended_payload_bits = 0
                    transmitted_payload_bits = 0
                    delivered_payload_bits = 0
                    control_bits_this = NO_UPDATE_WIRE_BITS + ACK_WIRE_BITS
                sim_tx_s = wire_bits / rate_bps + access_delay_s
                sim_energy_j = tier.active_power_w * (sim_comp_s + wire_bits / rate_bps)
                sim_bytes = (wire_bits + 7) // 8
                missed = not valid_update

                total_samples_seen += 1
                ctrl_times_ms.append(host_ctrl_ms)
                sim_energies_j.append(sim_energy_j)
                if true_energy_binding:
                    energy_binding_count += 1
                if guard_triggered:
                    guard_triggers += 1
                if realized_delta is not None and valid_update:
                    min_realized_delta = (
                        realized_delta
                        if min_realized_delta is None
                        else min(min_realized_delta, realized_delta)
                    )
                if raw_csi_overestimated:
                    csi_raw_overestimates += 1
                if est_csi_overestimated:
                    csi_est_overestimates += 1
                if missed:
                    deadline_misses += 1
                    no_update_reasons[reason_str] += 1
                    round_misses += 1
                    bit_counts[0] += 1
                    arm_counts["no_update"] += 1
                    if reason_str == NoUpdateReason.ENERGY_EXCEEDED.value:
                        energy_drop_count += 1
                    if reason_str == NoUpdateReason.DEADLINE_EXCEEDED.value:
                        on_air_cutoff_wasted_bytes += (
                            max(0, math.floor(rate_bps * max(0.0, deadline_s - access_delay_s))) // 8
                        )
                else:
                    if used_b in bit_counts:
                        bit_counts[used_b] += 1
                    if arm_name in arm_counts:
                        arm_counts[arm_name] += 1
                    accepted_conv_selected += conv_selected_params
                    accepted_fc_selected += fc_selected_params
                    if sparse_update:
                        sparse_accepted_updates += 1
                        if conv_param_total > 0 and conv_selected_params == 0:
                            sparse_zero_conv_updates += 1
                round_bytes += sim_bytes
                round_transmitted_bits += transmitted_payload_bits
                round_delivered_payload_bits += delivered_payload_bits
                round_control_bits += control_bits_this
                cum_transmitted_payload_bits += transmitted_payload_bits
                cum_delivered_payload_bits += delivered_payload_bits
                cum_control_bits += control_bits_this

                if valid_update:
                    if method == "scaffold":
                        # Only update client control variate on active valid updates (Spec v3.0)
                        c_new = (
                            c_clients[cid] - c_global + delta_flat / max(1e-8, local_steps * resolved_lr)
                        )
                        c_global = c_global + (c_new - c_clients[cid]) / num_clients
                        c_clients[cid] = c_new
                    split_tensors = list(torch.split(send_flat, param_numels))
                    reshaped = [
                        t.reshape(shape) for t, shape in zip(split_tensors, param_shapes, strict=True)
                    ]
                    active_deltas.append(reshaped)
                    active_counts.append(len(clients_y[cid]))

                c_fh.write(
                    json.dumps(
                        {
                            "round_idx": r_idx,
                            "client_id": cid,
                            "tier": tier.name,
                            "sim_comp_time_s": sim_comp_s,
                            "sim_tx_time_s": sim_tx_s,
                            "sim_energy_j": sim_energy_j,
                            "sim_tx_bytes": sim_bytes,
                            "sim_deadline_miss": missed,
                            "energy_binding": true_energy_binding,
                            "true_rate_bps": rate_bps,
                            "raw_est_rate_bps": raw_est_bps,
                            "est_rate_bps": est_rate_bps,
                            "csi_error_model": resolved_csi_model,
                            "csi_error_sigma": resolved_csi_sigma,
                            "csi_backoff_factor": resolved_backoff,
                            "deadline_s": deadline_s,
                            "host_controller_time_ms": host_ctrl_ms,
                            "host_topk_time_ms": host_topk_ms,
                            "valid_update": valid_update,
                            "tx_started": tx_started,
                            "intended_payload_bits": intended_payload_bits,
                            "transmitted_payload_bits": transmitted_payload_bits,
                            "delivered_payload_bits": delivered_payload_bits,
                            "control_bits": control_bits_this,
                            "k": used_k,
                            "bit_width": used_b,
                            "arm_name": arm_name,
                            "conv_selected_params": conv_selected_params,
                            "fc_selected_params": fc_selected_params,
                            "conv_param_total": conv_param_total,
                            "fc_param_total": fc_param_total,
                            "realized_delta": realized_delta,
                            "guard_triggered": guard_triggered,
                            "alpha_guard": alpha_guard,
                            "reason_code": reason_str,
                        }
                    )
                    + "\n"
                )

            if round_client_vars:
                avg_var_prev = sum(round_client_vars) / len(round_client_vars)
            if round_client_losses:
                global_loss_est = sum(round_client_losses) / len(round_client_losses)

            with torch.no_grad():
                curr_weights = [p.detach().clone() for p in global_model.parameters()]
                next_weights = aggregate_active_updates(
                    curr_weights,
                    active_deltas,
                    active_counts,
                    norm_clip=float(cfg["aggregation"]["norm_clip_global"]),
                    eps=float(cfg["aggregation"]["denominator_epsilon"]),
                )
                for p, nw in zip(global_model.parameters(), next_weights, strict=True):
                    p.copy_(nw)

            # Server broadcasts the full flat-float32 (or opt-in int8) global model each round.
            # This downlink is logged separately and is NOT part of uplink-only bytes_to_target.
            round_downlink_bytes = ((d_total * 8 + 32 + 7) // 8) if downlink_int8 else (d_total * 4)
            cum_bytes += round_bytes
            cum_downlink_bytes += round_downlink_bytes
            val_score = _evaluate_model(global_model, val_x_t, bundle.val_y, bundle.metric_name)
            ema_score = update_ema(ema_score, val_score, rho=float(fed_cfg["target_ema_rho"]))
            ema_history.append(ema_score)
            bytes_history.append(cum_bytes)
            host_round_s = time.perf_counter() - t_round0
            round_transmitted_payload_bytes = (round_transmitted_bits + 7) // 8
            round_transmitted_total_bytes = (round_transmitted_bits + round_control_bits + 7) // 8
            round_delivered_payload_bytes = (round_delivered_payload_bits + 7) // 8
            round_control_bytes = (round_control_bits + 7) // 8

            r_fh.write(
                json.dumps(
                    {
                        "round_idx": r_idx,
                        "active_clients": len(active_deltas),
                        "no_update_clients": round_misses,
                        "sim_round_bytes": round_bytes,
                        "sim_cum_bytes": cum_bytes,
                        "sim_round_transmitted_payload_bytes": round_transmitted_payload_bytes,
                        "sim_round_transmitted_total_bytes": round_transmitted_total_bytes,
                        "sim_round_delivered_payload_bytes": round_delivered_payload_bytes,
                        "sim_round_control_bytes": round_control_bytes,
                        "transmitted_total_bytes": (cum_transmitted_payload_bits + cum_control_bits + 7)
                        // 8,
                        "delivered_payload_bytes": (cum_delivered_payload_bits + 7) // 8,
                        "control_overhead_bytes": (cum_control_bits + 7) // 8,
                        "delivered_update_pct": 100.0
                        * accepted_updates
                        / max(1, total_samples_seen),
                        "sim_round_downlink_bytes": round_downlink_bytes,
                        "sim_cum_downlink_bytes": cum_downlink_bytes,
                        "val_score": val_score,
                        "ema_score": ema_score,
                        "host_round_wall_clock_s": host_round_s,
                    }
                )
                + "\n"
            )

    test_score = (
        None
        if test_x_t is None
        else _evaluate_model(global_model, test_x_t, bundle.test_y, bundle.metric_name)
    )
    if target_score is not None:
        censor_info = evaluate_target_censoring(
            ema_history,
            bytes_history,
            target_score=target_score,
            consecutive_required=int(fed_cfg["target_consecutive_evals"]),
        )
    else:
        censor_info = {
            "reached_target": True,
            "best_score": max(ema_history) if ema_history else 0.0,
        }

    total_cnt = max(1, total_samples_seen)
    summary = {
        **censor_info,
        "dataset": bundle.name,
        "track": track,
        "method": method,
        "seed": seed,
        "alpha": alpha,
        "radio_speed": radio_speed,
        "lr": resolved_lr,
        "lambda_rd": resolved_lambda,
        "rate_est_error_frac": resolved_rate_frac,
        "csi_error_model": resolved_csi_model,
        "csi_error_sigma": resolved_csi_sigma,
        "csi_backoff_factor": resolved_backoff,
        "csi_raw_overestimate_rate": csi_raw_overestimates / total_cnt,
        "csi_est_overestimate_rate": csi_est_overestimates / total_cnt,
        "final_val_score": ema_history[-1] if ema_history else 0.0,
        "final_test_score": test_score,
        "total_sim_bytes": cum_bytes,
        "total_sim_downlink_bytes": cum_downlink_bytes,
        "total_sim_up_plus_down_bytes": cum_bytes + cum_downlink_bytes,
        # Explicit pre-TX vs. in-flight byte ledger (backwards-compatible with total_sim_bytes).
        "transmitted_total_bytes": (cum_transmitted_payload_bits + cum_control_bits + 7) // 8,
        "delivered_payload_bytes": (cum_delivered_payload_bits + 7) // 8,
        "control_overhead_bytes": (cum_control_bits + 7) // 8,
        "transmitted_payload_bytes": (cum_transmitted_payload_bits + 7) // 8,
        "delivered_update_pct": 100.0 * accepted_updates / total_cnt,
        "accepted_updates": accepted_updates,
        "selected_client_rounds": total_samples_seen,
        "downlink_int8": downlink_int8,
        "bytes_to_target_accounting": "uplink_only",
        "downlink_included_in_bytes_to_target": False,
        # Legacy name kept for existing reports: counts EVERY no-update (deadline, energy,
        # contraction, zero residual). Use the explicit rates below in new tables.
        "deadline_miss_rate": deadline_misses / total_cnt,
        "client_rounds": total_samples_seen,
        "no_update_rate": deadline_misses / total_cnt,
        "deadline_exceeded_rate": no_update_reasons[NoUpdateReason.DEADLINE_EXCEEDED.value]
        / total_cnt,
        "energy_exceeded_rate": no_update_reasons[NoUpdateReason.ENERGY_EXCEEDED.value] / total_cnt,
        "abstained_pct": 100.0
        * no_update_reasons[NoUpdateReason.CONTRACTION_INFEASIBLE.value]
        / total_cnt,
        "lost_pct": 100.0 * no_update_reasons[NoUpdateReason.DEADLINE_EXCEEDED.value] / total_cnt,
        "on_air_cutoff_wasted_bytes": on_air_cutoff_wasted_bytes,
        "no_update_reason_counts": dict(sorted(no_update_reasons.items())),
        "rng_streams": rng_mode,
        "enforce_energy_cap": enforce_energy_cap,
        **fingerprints,
        "guard_trigger_rate": guard_triggers / total_cnt,
        "conv_param_fraction": conv_param_total / max(1, d_total),
        "conv_selected_fraction": (
            accepted_conv_selected / (accepted_conv_selected + accepted_fc_selected)
            if (accepted_conv_selected + accepted_fc_selected) > 0
            else None
        ),
        "conv_selection_ratio": (
            (accepted_conv_selected / (accepted_conv_selected + accepted_fc_selected))
            / (conv_param_total / d_total)
            if (accepted_conv_selected + accepted_fc_selected) > 0 and conv_param_total > 0
            else None
        ),
        "accepted_conv_selected_params": accepted_conv_selected,
        "accepted_fc_selected_params": accepted_fc_selected,
        "sparse_accepted_updates": sparse_accepted_updates,
        "sparse_zero_conv_updates": sparse_zero_conv_updates,
        "sparse_zero_conv_update_rate": (
            sparse_zero_conv_updates / sparse_accepted_updates
            if sparse_accepted_updates > 0
            else None
        ),
        "min_realized_delta": min_realized_delta,
        "energy_binding_pct": 100.0 * energy_binding_count / total_cnt,
        "energy_drop_pct": 100.0 * energy_drop_count / total_cnt,
        "bit_1_pct": 100.0 * bit_counts[1] / total_cnt,
        "bit_2_pct": 100.0 * bit_counts[2] / total_cnt,
        "bit_4_pct": 100.0 * bit_counts[4] / total_cnt,
        "bit_8_pct": 100.0 * bit_counts[8] / total_cnt,
        "no_update_pct": 100.0 * bit_counts[0] / total_cnt,
        "arm_dense_1b_pct": 100.0 * arm_counts["dense_1b"] / total_cnt,
        "arm_dense_2b_pct": 100.0 * arm_counts["dense_2b"] / total_cnt,
        "arm_sp_1b_pct": 100.0 * arm_counts["sp_1b"] / total_cnt,
        "arm_sp_2b_pct": 100.0 * arm_counts["sp_2b"] / total_cnt,
        "arm_sp_4b_pct": 100.0 * arm_counts["sp_4b"] / total_cnt,
        "arm_sp_8b_pct": 100.0 * arm_counts["sp_8b"] / total_cnt,
        "arm_stc_1b_pct": 100.0 * arm_counts["stc_1b"] / total_cnt,
        "arm_no_update_pct": 100.0 * arm_counts["no_update"] / total_cnt,
        "median_host_ctrl_ms": statistics.median(ctrl_times_ms) if ctrl_times_ms else 0.0,
        "mean_sim_energy_j": (sum(sim_energies_j) / len(sim_energies_j)) if sim_energies_j else 0.0,
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
