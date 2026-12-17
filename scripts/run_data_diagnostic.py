"""Standalone WISDM v2.0 (4-variant) & Edge-IIoTset (15-class F1) Kaggle diagnostic script.

Strictly read-only with respect to `src/` and `configs/`: inspects alignment,
orientation-invariant 20 Hz resampling, wrist vs. phone sensors, 6 gross activities,
and Edge-IIoTset per-class F1 breakdown without mutating core experiment code.
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]
from torch import nn

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from heterocomp.compression.quantizer import uniform_quantize_sparse  # noqa: E402
from heterocomp.compression.unified import UnifiedRDController  # noqa: E402
from heterocomp.compression.wire_bits import (  # noqa: E402
    HEADER_BITS,
    total_wire_bits,
)
from heterocomp.config import load_config  # noqa: E402
from heterocomp.data.loaders import (  # noqa: E402
    DatasetBundle,
    _find_wisdm_phone_dir,
    _parse_wisdm_sensor_file,
    ensure_wisdm,
    load_wisdm,
    resolve_dataset_dir,
)
from heterocomp.data.splits import inspect_edge_iiot_ordering  # noqa: E402
from heterocomp.eval.metrics import update_ema  # noqa: E402
from heterocomp.fl.runner import (  # noqa: E402
    RADIO_SPEED_KEYS,
    _assign_client_tiers,
    _local_train_step,
)
from heterocomp.fl.server import aggregate_active_updates  # noqa: E402
from heterocomp.models import CNN1DTwoBlock, build_model, count_parameters  # noqa: E402
from heterocomp.systems.budget import (  # noqa: E402
    compute_client_budget,
    max_feasible_baseline_k,
)
from heterocomp.systems.hardware import (  # noqa: E402
    compute_local_compute_time_s,
    load_hardware_tiers,
)
from heterocomp.systems.radio import sample_rayleigh_rate_bps  # noqa: E402
from heterocomp.types import ChannelSample  # noqa: E402

ALL_18_ACTS = list("ABCDEFGHIJKLMOPQRS")
GROSS_6_ACTS = ["A", "B", "C", "D", "E", "M"]


class CNN1DNoMeanStats(nn.Module):
    """2-block GroupNorm 1D-CNN keeping [ch_std, ch_peak] only (omits static ch_mean)."""

    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, 32, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(4, 32),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(32, 64, kernel_size=5, padding=2, bias=False),
            nn.GroupNorm(8, 64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
        )
        self.avg_pool = nn.AdaptiveAvgPool1d(2)
        self.max_pool = nn.AdaptiveMaxPool1d(2)
        in_classifier_dim = 64 * 4 + 2 * in_channels
        self.classifier = nn.Sequential(
            nn.Linear(in_classifier_dim, 44),
            nn.ReLU(inplace=True),
            nn.Linear(44, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.unsqueeze(1)
        ch_std = torch.sqrt(x.var(dim=-1, unbiased=False) + 1e-6)
        ch_peak = x.abs().amax(dim=-1)
        feat = self.features(x)
        pooled = torch.cat(
            [
                self.avg_pool(feat).flatten(1),
                self.max_pool(feat).flatten(1),
                ch_std,
                ch_peak,
            ],
            dim=1,
        )
        return self.classifier(pooled)


def _find_wisdm_sensor_dir(data_root: Path, sensor: str) -> Path | None:
    """Locate `raw/<sensor>` (`phone` or `watch`) under data_root or /kaggle/input."""
    if sensor == "phone":
        ds_dir = resolve_dataset_dir(data_root, "wisdm")
        found = _find_wisdm_phone_dir(ds_dir)
        if found is not None:
            return found

    search_roots = [data_root, Path("/kaggle/working/data"), Path("/kaggle/input")]
    pattern = f"data_*_accel_{sensor}.txt"
    for root in search_roots:
        if not root.exists():
            continue
        for match in root.rglob(pattern):
            sensor_dir = match.parent.parent
            if sensor_dir.name == sensor and (sensor_dir / "gyro").is_dir():
                return sensor_dir
    return None


def _resample_and_window_subject(
    accel_path: Path,
    gyro_path: Path,
    act_to_idx: dict[str, int],
    window_samples: int = 200,
    stride_samples: int = 100,
    dt_ns: int = 50_000_000,
    max_gap_ns: int = 2_000_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly resample accel+gyro to 20 Hz, mean-center accel per window, add |a|, |g|."""
    df_a = _parse_wisdm_sensor_file(accel_path)
    df_g = _parse_wisdm_sensor_file(gyro_path)
    if df_a.empty or df_g.empty:
        return np.empty((0, 8, window_samples), dtype=np.float32), np.empty((0,), dtype=np.int64)

    win_x: list[np.ndarray] = []
    win_y: list[int] = []
    min_span_ns = (window_samples - 1) * dt_ns

    for act, grp_a_raw in df_a.groupby("act"):
        act_str = str(act)
        if act_str not in act_to_idx:
            continue
        grp_g_raw = df_g[df_g["act"] == act_str]
        if grp_g_raw.empty:
            continue

        grp_a = grp_a_raw.groupby("ts", as_index=False)[["x", "y", "z"]].mean().sort_values("ts")
        grp_g = grp_g_raw.groupby("ts", as_index=False)[["x", "y", "z"]].mean().sort_values("ts")
        ts_a = grp_a["ts"].to_numpy(dtype=np.int64)
        ts_g = grp_g["ts"].to_numpy(dtype=np.int64)
        if len(ts_a) < 2 or len(ts_g) < 2:
            continue

        # Split into contiguous segments where neither stream pauses > max_gap_ns
        gap_splits = np.where(np.diff(ts_a) > max_gap_ns)[0] + 1
        seg_starts = np.concatenate(([0], gap_splits))
        seg_ends = np.concatenate((gap_splits, [len(ts_a)]))
        cls_idx = act_to_idx[act_str]

        for s_i, e_i in zip(seg_starts, seg_ends, strict=True):
            if e_i - s_i < 2:
                continue
            t0 = max(int(ts_a[s_i]), int(ts_g[0]))
            t1 = min(int(ts_a[e_i - 1]), int(ts_g[-1]))
            if t1 - t0 < min_span_ns:
                continue

            grid = np.arange(t0, t1 + 1, dt_ns, dtype=np.int64)
            if len(grid) < window_samples:
                continue

            grid_f = grid.astype(np.float64)
            ts_a_seg = ts_a[s_i:e_i].astype(np.float64)
            ts_g_f = ts_g.astype(np.float64)

            ax = np.interp(grid_f, ts_a_seg, grp_a["x"].to_numpy()[s_i:e_i])
            ay = np.interp(grid_f, ts_a_seg, grp_a["y"].to_numpy()[s_i:e_i])
            az = np.interp(grid_f, ts_a_seg, grp_a["z"].to_numpy()[s_i:e_i])
            gx = np.interp(grid_f, ts_g_f, grp_g["x"].to_numpy())
            gy = np.interp(grid_f, ts_g_f, grp_g["y"].to_numpy())
            gz = np.interp(grid_f, ts_g_f, grp_g["z"].to_numpy())

            seq = np.stack([ax, ay, az, gx, gy, gz], axis=0).astype(np.float32)  # (6, T)
            for start in range(0, seq.shape[1] - window_samples + 1, stride_samples):
                w6 = seq[:, start : start + window_samples].copy()
                # Remove static gravity / phone orientation offset per window
                w6[:3] -= w6[:3].mean(axis=1, keepdims=True)
                mag_a = np.linalg.norm(w6[:3], axis=0, keepdims=True)
                mag_g = np.linalg.norm(w6[3:6], axis=0, keepdims=True)
                w8 = np.concatenate([w6, mag_a, mag_g], axis=0).astype(np.float32)
                win_x.append(w8)
                win_y.append(cls_idx)

    if not win_x:
        return np.empty((0, 8, window_samples), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.stack(win_x, axis=0), np.array(win_y, dtype=np.int64)


def load_wisdm_variant_resampled(
    data_root: Path,
    sensor: str,
    act_codes: list[str],
    seed: int = 13,
    window_samples: int = 200,
    stride_samples: int = 100,
) -> DatasetBundle:
    """Build 20 Hz resampled, orientation-invariant WISDM variant using 35/8/8 subject split."""
    sensor_dir = _find_wisdm_sensor_dir(data_root, sensor=sensor)
    if sensor_dir is None:
        raise FileNotFoundError(f"WISDM {sensor} directory missing under {data_root}")

    accel_files = sorted((sensor_dir / "accel").glob(f"data_*_accel_{sensor}.txt"))
    subj_ids = sorted(
        int(p.name.split("_")[1])
        for p in accel_files
        if (sensor_dir / "gyro" / f"data_{p.name.split('_')[1]}_gyro_{sensor}.txt").is_file()
    )
    if len(subj_ids) < 51:
        raise ValueError(f"Expected 51 WISDM {sensor} subjects, found {len(subj_ids)}")

    act_to_idx = {code: idx for idx, code in enumerate(act_codes)}
    rng = np.random.default_rng(seed)
    perm = rng.permutation(subj_ids[:51])
    train_subj, val_subj, test_subj = perm[:35], perm[35:43], perm[43:51]

    def _collect(sids: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        xs, ys = [], []
        for sid in sids:
            wx, wy = _resample_and_window_subject(
                sensor_dir / "accel" / f"data_{sid}_accel_{sensor}.txt",
                sensor_dir / "gyro" / f"data_{sid}_gyro_{sensor}.txt",
                act_to_idx=act_to_idx,
                window_samples=window_samples,
                stride_samples=stride_samples,
            )
            if len(wy) > 0:
                xs.append(wx)
                ys.append(wy)
        return xs, ys

    tr_xs, tr_ys = _collect(train_subj)
    va_xs, va_ys = _collect(val_subj)
    te_xs, te_ys = _collect(test_subj)

    tr_cat = np.concatenate(tr_xs, axis=0)
    mean = tr_cat.mean(axis=(0, 2), keepdims=True)
    std = np.maximum(tr_cat.std(axis=(0, 2), keepdims=True), 1e-6)

    tr_xs = [((x - mean) / std).astype(np.float32) for x in tr_xs]
    val_x = ((np.concatenate(va_xs, axis=0) - mean) / std).astype(np.float32)
    test_x = ((np.concatenate(te_xs, axis=0) - mean) / std).astype(np.float32)

    return DatasetBundle(
        name=f"wisdm_{sensor}_{len(act_codes)}c",
        train_clients_x=tr_xs,
        train_clients_y=tr_ys,
        val_x=val_x,
        val_y=np.concatenate(va_ys, axis=0),
        test_x=test_x,
        test_y=np.concatenate(te_ys, axis=0),
        num_classes=len(act_codes),
        metric_name="accuracy",
    )


def _eval_acc(model: nn.Module, x_t: torch.Tensor, y_t: torch.Tensor, bs: int = 512) -> float:
    model.eval()
    correct = 0
    total = int(y_t.shape[0])
    with torch.no_grad():
        for i in range(0, total, bs):
            preds = model(x_t[i : i + bs]).argmax(dim=1)
            correct += int((preds == y_t[i : i + bs]).sum().item())
    return correct / max(1, total)


def _train_centralized_run(
    bundle: DatasetBundle,
    model_builder: Any,
    opt_label: str,
    opt_kind: str,
    lr: float,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> dict[str, Any]:
    """Run centralized training with pre-staged GPU tensors for speed."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    x_tr_np = np.concatenate(bundle.train_clients_x, axis=0)
    y_tr_np = np.concatenate(bundle.train_clients_y, axis=0)
    x_tr_t = torch.from_numpy(x_tr_np).to(device)
    y_tr_t = torch.from_numpy(y_tr_np).to(device)
    x_val_t = torch.from_numpy(bundle.val_x).to(device)
    y_val_t = torch.from_numpy(bundle.val_y).to(device)
    x_te_t = torch.from_numpy(bundle.test_x).to(device)
    y_te_t = torch.from_numpy(bundle.test_y).to(device)

    model: nn.Module = model_builder().to(device)
    n_params = count_parameters(model)
    if n_params > 25000:
        raise ValueError(f"Model exceeded 25,000 params: {n_params}")

    if opt_kind == "sgd":
        opt: torch.optim.Optimizer = torch.optim.SGD(
            model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4
        )
    else:
        opt = torch.optim.Adam(model.parameters(), lr=lr)

    loss_fn = nn.CrossEntropyLoss()
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    n_train = int(y_tr_t.shape[0])

    best_val = -1.0
    test_at_best_val = 0.0
    final_train = 0.0
    final_val = 0.0
    final_test = 0.0

    for _ep in range(epochs):
        model.train()
        perm = torch.randperm(n_train, generator=gen, device=device)
        tr_correct = 0
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            xb, yb = x_tr_t[idx], y_tr_t[idx]
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
            tr_correct += int((logits.argmax(dim=1) == yb).sum().item())

        final_train = tr_correct / max(1, n_train)
        final_val = _eval_acc(model, x_val_t, y_val_t)
        final_test = _eval_acc(model, x_te_t, y_te_t)
        if final_val > best_val:
            best_val = final_val
            test_at_best_val = final_test

    return {
        "opt_label": opt_label,
        "params": n_params,
        "windows": f"{n_train:,} / {len(bundle.val_y):,} / {len(bundle.test_y):,}",
        "final_train": final_train,
        "best_val": best_val,
        "test_at_best_val": test_at_best_val,
        "final_test": final_test,
    }


def run_part1_wisdm_diagnostic(
    cfg: dict[str, Any],
    data_root: Path,
    epochs: int,
    seed: int,
    download_public: bool,
    device: torch.device,
) -> list[str]:
    """Run all 4 WISDM variants x 4 optimizers and return Markdown lines."""
    lines: list[str] = [
        "## Part 1: WISDM v2.0 Centralized 4-Variant Diagnostic "
        f"(`seed={seed}`, `epochs={epochs}`, `device={device}`)",
        "",
    ]

    if download_public and (
        _find_wisdm_sensor_dir(data_root, "phone") is None
        or _find_wisdm_sensor_dir(data_root, "watch") is None
    ):
        write_dir = (
            Path("/kaggle/working/data/wisdm")
            if str(data_root).startswith("/kaggle/input")
            else data_root / "wisdm"
        )
        print(f"[Part 1] Downloading public WISDM v2.0 to {write_dir} ...", flush=True)
        ensure_wisdm(write_dir)

    ds_cfg = cfg["datasets"]["wisdm"]
    win_s = int(ds_cfg["window_samples"])
    str_s = int(ds_cfg["stride_samples"])

    print("[Part 1] Loading WISDM variants A, B, C, D ...", flush=True)
    bundle_a = load_wisdm(
        data_root, seed=seed, download=download_public, window_samples=win_s, stride_samples=str_s
    )
    bundle_b = load_wisdm_variant_resampled(
        data_root, sensor="phone", act_codes=ALL_18_ACTS, seed=seed, window_samples=win_s, stride_samples=str_s
    )
    bundle_c = load_wisdm_variant_resampled(
        data_root, sensor="watch", act_codes=ALL_18_ACTS, seed=seed, window_samples=win_s, stride_samples=str_s
    )
    bundle_d = load_wisdm_variant_resampled(
        data_root, sensor="phone", act_codes=GROSS_6_ACTS, seed=seed, window_samples=win_s, stride_samples=str_s
    )

    variants: list[tuple[str, DatasetBundle, Any]] = [
        ("A: Current WISDM-P (6ch, 18c, +ch_mean)", bundle_a, lambda: CNN1DTwoBlock(6, 18)),
        ("B: Orient-Inv WISDM-P (20Hz, 8ch, 18c)", bundle_b, lambda: CNN1DNoMeanStats(8, 18)),
        ("C: Orient-Inv WISDM-W Watch (20Hz, 8ch, 18c)", bundle_c, lambda: CNN1DNoMeanStats(8, 18)),
        ("D: Orient-Inv WISDM-P Gross 6c (A-E,M)", bundle_d, lambda: CNN1DNoMeanStats(8, 6)),
    ]
    optimizers: list[tuple[str, str, float]] = [
        ("SGD lr=0.01", "sgd", 0.01),
        ("SGD lr=0.03", "sgd", 0.03),
        ("SGD lr=0.05", "sgd", 0.05),
        ("Adam lr=1e-3", "adam", 1e-3),
    ]

    lines.append(
        "| Variant | Optimizer & LR | Params | Train/Val/Test Windows | "
        "Final Train Acc | Best Val Acc | Test Acc @ Best Val | Final Test Acc |"
    )
    lines.append("| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: |")

    for v_name, bdl, builder in variants:
        for opt_label, opt_kind, lr in optimizers:
            t0 = time.perf_counter()
            res = _train_centralized_run(
                bundle=bdl,
                model_builder=builder,
                opt_label=opt_label,
                opt_kind=opt_kind,
                lr=lr,
                epochs=epochs,
                batch_size=32,
                seed=seed,
                device=device,
            )
            dt = time.perf_counter() - t0
            print(
                f"[Part 1] {v_name} | {opt_label:12s} | train={res['final_train']:.4f} "
                f"best_val={res['best_val']:.4f} test@val={res['test_at_best_val']:.4f} "
                f"final_test={res['final_test']:.4f} ({dt:.1f}s)",
                flush=True,
            )
            lines.append(
                f"| {v_name} | {opt_label} | {res['params']:,} | {res['windows']} | "
                f"{res['final_train']:.4f} | {res['best_val']:.4f} | "
                f"{res['test_at_best_val']:.4f} | {res['final_test']:.4f} |"
            )

    lines.append("")
    return lines


def _locate_edge_iiot_csv(data_root: Path) -> Path:
    """Resolve mounted Edge-IIoTset CSV matching `load_edge_iiot` precedence."""
    ds_dir = resolve_dataset_dir(data_root, "edge_iiot")
    candidates = sorted(ds_dir.rglob("*.csv")) if ds_dir.exists() else []
    if not candidates and Path("/kaggle/input").exists():
        for csv_p in sorted(Path("/kaggle/input").rglob("*.csv")):
            if "iiot" in csv_p.name.lower() or "edge" in str(csv_p).lower():
                candidates.append(csv_p)
    if not candidates:
        raise FileNotFoundError(
            f"No Edge-IIoTset CSV found under {ds_dir} or /kaggle/input."
        )
    preferred = [p for p in candidates if "DNN-EdgeIIoT" in p.name] or [
        p for p in candidates if "ML-EdgeIIoT" in p.name or "DNN" in p.name or "ML" in p.name
    ]
    return preferred[0] if preferred else candidates[0]


def _inspect_and_load_edge_iiot(
    data_root: Path,
    seed: int = 13,
    num_features: int = 61,
    session_block_size: int = 2000,
) -> tuple[DatasetBundle, dict[str, Any]]:
    """Load Edge-IIoTset identically to `load_edge_iiot`, retaining class names & metadata."""
    csv_path = _locate_edge_iiot_csv(data_root)
    df = pd.read_csv(csv_path, low_memory=False)
    total_rows = int(len(df))
    total_cols = int(len(df.columns))

    label_col = "Attack_type" if "Attack_type" in df.columns else str(df.columns[-1])
    labels_raw = df[label_col].astype(str).tolist()
    ordering_report = inspect_edge_iiot_ordering(list(df.columns), labels_raw)

    leaky_and_label_cols = {
        label_col,
        "Attack_label",
        "frame.time",
        "ip.src_host",
        "ip.dst_host",
        "arp.src.proto_ipv4",
        "arp.dst.proto_ipv4",
        "http.file_data",
        "http.request.full_uri",
        "icmp.transmit_timestamp",
        "http.request.uri.query",
        "tcp.options",
        "tcp.payload",
        "tcp.srcport",
        "tcp.dstport",
        "udp.port",
        "mqtt.msg",
    }
    dropped_cols = [c for c in df.columns if c in leaky_and_label_cols]
    feat_df = df.drop(columns=dropped_cols, errors="ignore")
    raw_feat_count = int(feat_df.shape[1])

    for col in feat_df.columns:
        if not pd.api.types.is_numeric_dtype(feat_df[col]):
            codes, _ = pd.factorize(feat_df[col].fillna("missing").astype(str), sort=True)
            feat_df[col] = codes.astype(np.float32)
    feat_df = feat_df.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    x_raw = feat_df.to_numpy(dtype=np.float32)
    if x_raw.shape[1] > num_features:
        x_all = x_raw[:, :num_features]
        align_note = f"truncated from {raw_feat_count} to {num_features} (dropped: {list(feat_df.columns[num_features:])})"
    elif x_raw.shape[1] < num_features:
        pad = np.zeros((x_raw.shape[0], num_features - x_raw.shape[1]), dtype=np.float32)
        x_all = np.concatenate([x_raw, pad], axis=1)
        align_note = f"zero-padded from {raw_feat_count} to {num_features} (+{num_features - raw_feat_count} zeros)"
    else:
        x_all = x_raw
        align_note = f"exact match ({raw_feat_count} == {num_features}; no truncation or padding)"

    classes = sorted(set(labels_raw))
    cls_map = {name: idx for idx, name in enumerate(classes)}
    y_all = np.array([cls_map[v] for v in labels_raw], dtype=np.int64)

    n_chunks = 15
    target_total = n_chunks * session_block_size
    rng = np.random.default_rng(seed)

    if ordering_report["recommended_split"] == "stratified_session_chunks" or len(y_all) >= target_total:
        chunk_indices: list[list[int]] = [[] for _ in range(n_chunks)]
        for cls_idx in range(len(classes)):
            cls_pos = np.where(y_all == cls_idx)[0]
            rng.shuffle(cls_pos)
            take = min(
                len(cls_pos),
                max(n_chunks, int(len(cls_pos) * min(1.0, target_total / len(y_all)))),
            )
            for j, idx in enumerate(cls_pos[:take]):
                chunk_indices[j % n_chunks].append(int(idx))
        chunks = [np.array(sorted(c), dtype=np.int64) for c in chunk_indices]
    else:
        chunks = [
            np.array(c, dtype=np.int64) for c in np.array_split(np.arange(len(y_all)), n_chunks)
        ]

    perm = rng.permutation(n_chunks)
    tr_chunks = [chunks[i] for i in perm[:10]]
    va_idx = np.concatenate([chunks[i] for i in perm[10:12]])
    te_idx = np.concatenate([chunks[i] for i in perm[12:15]])

    tr_concat = np.concatenate(tr_chunks)
    scaler = StandardScaler()
    scaler.fit(x_all[tr_concat])
    x_scaled = scaler.transform(x_all).astype(np.float32)

    bundle = DatasetBundle(
        name="edge_iiot",
        train_clients_x=[x_scaled[idx] for idx in tr_chunks],
        train_clients_y=[y_all[idx] for idx in tr_chunks],
        val_x=x_scaled[va_idx],
        val_y=y_all[va_idx],
        test_x=x_scaled[te_idx],
        test_y=y_all[te_idx],
        num_classes=len(classes),
        metric_name="macro_f1",
    )
    meta = {
        "csv_name": csv_path.name,
        "csv_path": str(csv_path),
        "total_rows": total_rows,
        "total_cols": total_cols,
        "dropped_cols": dropped_cols,
        "raw_feat_count": raw_feat_count,
        "retained_features": num_features,
        "align_note": align_note,
        "classes": classes,
        "ordering_report": ordering_report,
    }
    return bundle, meta


def _run_edge_fl_eval(
    cfg: dict[str, Any],
    bundle: DatasetBundle,
    method: str,
    rounds: int,
    seed: int,
    radio_speed: str,
    device: torch.device,
) -> dict[str, Any]:
    """Run Spec v3.0 FL simulation keeping final global_model for per-class F1 breakdown."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    fed_cfg = cfg["federated"]
    comp_cfg = cfg["compression"]
    bl_cfg = cfg.get("baselines", {})
    resolved_lr = float(fed_cfg.get("dataset_lr", {}).get("edge_iiot", 0.05))
    local_steps = int(fed_cfg["local_steps_S"])
    batch_size = int(fed_cfg["batch_size"])
    momentum = float(fed_cfg["momentum"])
    weight_decay = float(fed_cfg["weight_decay"])
    k_per_round = int(cfg["datasets"]["edge_iiot"]["clients_per_round_natural"])
    flops_per_sample = float(cfg["models"]["edge_iiot"]["flops_per_sample_mflops"]) * 1e6
    flops_per_step = batch_size * flops_per_sample

    clients_x = bundle.train_clients_x
    clients_y = bundle.train_clients_y
    num_clients = len(clients_x)
    clients_x_t = [torch.from_numpy(x).to(device) for x in clients_x]
    clients_y_t = [torch.from_numpy(y).to(device) for y in clients_y]
    val_x_t = torch.from_numpy(bundle.val_x).to(device)
    test_x_t = torch.from_numpy(bundle.test_x).to(device)

    tiers = load_hardware_tiers(cfg)
    client_tiers = _assign_client_tiers(num_clients, tiers, cfg["tier_mixture"], rng)
    profile_key, median_bps = RADIO_SPEED_KEYS[radio_speed]
    access_delay_s = float(cfg["radio_profiles"][profile_key]["access_delay_s"])

    global_model = build_model("edge_iiot").to(device)
    local_model = copy.deepcopy(global_model).to(device)
    param_shapes = [p.shape for p in global_model.parameters()]
    param_numels = [p.numel() for p in global_model.parameters()]
    d_total = sum(param_numels)

    residuals_cpu = [torch.zeros(d_total, dtype=torch.float32) for _ in range(num_clients)]
    lambda_val = float(comp_cfg.get("lambda_rd", 2.5))
    unified_cfg = comp_cfg.get("unified", {}) or {}
    controller = UnifiedRDController(
        lambda_rd=lambda_val,
        delta_min=float(comp_cfg["delta_min"]),
        sparse_ratios=tuple(
            float(r) for r in unified_cfg.get("sparse_ratios", (0.02, 0.05, 0.10, 0.25))
        ),
        sparse_bits=tuple(int(b) for b in unified_cfg.get("sparse_bits", (1, 2, 4))),
        clipping_percentile=float(comp_cfg["clipping_percentile"]),
        staleness_decay=float(comp_cfg["residual_staleness_decay"]),
    )

    cum_bytes = 0
    ema_score: float | None = None
    misses = 0
    total_draws = 0
    budget_no_update_reasons: Counter[str] = Counter()

    for _r in range(1, rounds + 1):
        selected = rng.choice(num_clients, size=min(k_per_round, num_clients), replace=False)
        active_deltas: list[list[torch.Tensor]] = []
        active_counts: list[int] = []

        for cid in selected.tolist():
            tier = client_tiers[cid]
            deadline_s = float(cfg["deadlines"][tier.name][radio_speed])
            sim_comp_s = compute_local_compute_time_s(local_steps, flops_per_step, tier)
            rate_bps = sample_rayleigh_rate_bps(median_bps, rng)
            channel = ChannelSample(rate_bps=rate_bps, access_delay_s=access_delay_s, deadline_s=deadline_s)
            budget = compute_client_budget(tier, channel, sim_comp_s)
            b_max = budget.total_bits
            infeasible_reason = budget.infeasible_reason

            delta_flat = _local_train_step(
                global_model=global_model,
                local_model=local_model,
                x_client_t=clients_x_t[cid],
                y_client_t=clients_y_t[cid],
                local_steps=local_steps,
                batch_size=batch_size,
                lr=resolved_lr,
                momentum=momentum,
                weight_decay=weight_decay,
                rng=rng,
            )

            valid_update = True
            wire_bits = d_total * 32 + HEADER_BITS
            if method == "fedavg":
                tx_time_s = wire_bits / rate_bps + access_delay_s
                energy_j = tier.active_power_w * (sim_comp_s + wire_bits / rate_bps)
                if tx_time_s > deadline_s or energy_j > tier.max_energy_j:
                    valid_update = False
                    wire_bits = HEADER_BITS + 1
                send_flat = delta_flat
            elif method == "heterocomp":
                res, next_e = controller.compress(
                    gradient=delta_flat.detach().cpu(),
                    residual=residuals_cpu[cid],
                    total_bit_budget=b_max,
                    infeasible_reason=infeasible_reason,
                )
                residuals_cpu[cid] = next_e
                valid_update = res.valid_update
                wire_bits = res.wire_bits
                send_flat = (
                    res.compressed_delta.to(device)
                    if res.compressed_delta is not None
                    else torch.zeros_like(delta_flat)
                )
            elif method == "topk4_ef":
                r_vec = delta_flat.detach().cpu() + residuals_cpu[cid]
                topk4_ratio = float(bl_cfg.get("topk", {}).get("ratio", 0.25))
                target_k = max(1, min(d_total, int(topk4_ratio * d_total)))
                used_k, budget_reason = max_feasible_baseline_k(
                    budget, 4, d_total, target_k=target_k
                )
                if budget_reason is not None:
                    # No k >= 1 fits the gross budget: explicit no_update and 0.9 decay.
                    valid_update = False
                    wire_bits = HEADER_BITS + 1
                    send_flat = torch.zeros_like(delta_flat)
                    budget_no_update_reasons[budget_reason.value] += 1
                    residuals_cpu[cid] = (
                        float(comp_cfg["residual_staleness_decay"]) * residuals_cpu[cid]
                    )
                else:
                    _, top_idx = torch.topk(r_vec.abs(), k=used_k, sorted=False)
                    q_sub, _ = uniform_quantize_sparse(
                        r_vec[top_idx], bit_width=4, clip_percentile=99.9
                    )
                    q_vec = torch.zeros_like(r_vec)
                    q_vec[top_idx] = q_sub
                    wire_bits = total_wire_bits(used_k, 4, d_total)
                    residuals_cpu[cid] = r_vec - q_vec
                    tx_time_s = wire_bits / rate_bps + access_delay_s
                    energy_j = tier.active_power_w * (sim_comp_s + wire_bits / rate_bps)
                    if tx_time_s > deadline_s or energy_j > tier.max_energy_j:
                        valid_update = False
                        wire_bits = HEADER_BITS + 1
                    send_flat = q_vec.to(device)
            else:
                raise ValueError(f"Unsupported method: {method!r}")

            total_draws += 1
            if not valid_update:
                misses += 1
            else:
                split_t = list(torch.split(send_flat, param_numels))
                active_deltas.append(
                    [t.reshape(shape) for t, shape in zip(split_t, param_shapes, strict=True)]
                )
                active_counts.append(len(clients_y[cid]))
            cum_bytes += (wire_bits + 7) // 8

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

        global_model.eval()
        val_preds: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(bundle.val_y), 512):
                val_preds.append(global_model(val_x_t[i : i + 512]).argmax(dim=1).cpu().numpy())
        val_f1 = float(f1_score(bundle.val_y, np.concatenate(val_preds), average="macro", zero_division=0))
        ema_score = update_ema(ema_score, val_f1, rho=float(fed_cfg["target_ema_rho"]))

    global_model.eval()
    test_preds_list: list[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(bundle.test_y), 512):
            test_preds_list.append(global_model(test_x_t[i : i + 512]).argmax(dim=1).cpu().numpy())
    y_pred = np.concatenate(test_preds_list)
    labels_all = list(range(bundle.num_classes))

    return {
        "method": method,
        "val_ema": float(ema_score or 0.0),
        "test_macro_f1": float(f1_score(bundle.test_y, y_pred, average="macro", zero_division=0)),
        "test_acc": float(accuracy_score(bundle.test_y, y_pred)),
        "total_kb": cum_bytes / 1024.0,
        "miss_pct": 100.0 * misses / max(1, total_draws),
        "budget_no_update_reason_counts": dict(sorted(budget_no_update_reasons.items())),
        "per_class_f1": f1_score(bundle.test_y, y_pred, labels=labels_all, average=None, zero_division=0),
        "per_class_recall": recall_score(bundle.test_y, y_pred, labels=labels_all, average=None, zero_division=0),
    }


def run_part2_edge_iiot_diagnostic(
    cfg: dict[str, Any],
    data_root: Path,
    rounds: int,
    seed: int,
    device: torch.device,
) -> list[str]:
    """Inspect Edge-IIoTset schema, class balance, and 50-round 15-class F1 breakdown."""
    ds_cfg = cfg["datasets"]["edge_iiot"]
    bundle, meta = _inspect_and_load_edge_iiot(
        data_root=data_root,
        seed=seed,
        num_features=int(ds_cfg["num_features"]),
        session_block_size=int(ds_cfg["session_block_size"]),
    )
    classes: list[str] = meta["classes"]
    y_tr = np.concatenate(bundle.train_clients_y, axis=0)
    c_tr = Counter(y_tr.tolist())
    c_va = Counter(bundle.val_y.tolist())
    c_te = Counter(bundle.test_y.tolist())

    lines: list[str] = [
        f"## Part 2: `Edge-IIoTset` Schema & 15-Class Per-Class F1 Diagnostic (`seed={seed}`, `rounds={rounds}`, `500kbps`)",
        "",
        f"- **CSV Filename:** `{meta['csv_name']}` (`{meta['csv_path']}`)",
        f"- **Total Raw Rows / Columns:** `{meta['total_rows']:,}` rows × `{meta['total_cols']}` columns",
        f"- **Dropped Columns ({len(meta['dropped_cols'])}):** `{meta['dropped_cols']}`",
        f"- **Remaining Raw Features Before Alignment:** `{meta['raw_feat_count']}` -> **Retained:** `{meta['retained_features']}` (`{meta['align_note']}`)",
        f"- **Ordering Check:** `{meta['ordering_report']}`",
        "",
        "### Edge-IIoTset 15-Class Sample Count Table (`10` Train / `2` Val / `3` Test Stratified Chunks)",
        "",
        "| Idx | Attack Type | Train (`10` chunks) | Val (`2` chunks) | Test (`3` chunks) | Total | Test Share |",
        "| ---: | :--- | ---: | ---: | ---: | ---: | ---: |",
    ]
    n_te_total = len(bundle.test_y)
    for i, cname in enumerate(classes):
        tr_n, va_n, te_n = c_tr[i], c_va[i], c_te[i]
        tot_n = tr_n + va_n + te_n
        lines.append(
            f"| {i} | `{cname}` | {tr_n:,} | {va_n:,} | {te_n:,} | {tot_n:,} | {100.0 * te_n / max(1, n_te_total):.2f}% |"
        )
    lines.append(
        f"| — | **Total** | **{len(y_tr):,}** | **{len(bundle.val_y):,}** | **{n_te_total:,}** | **{len(y_tr) + len(bundle.val_y) + n_te_total:,}** | **100.00%** |"
    )
    lines.append("")

    results: dict[str, dict[str, Any]] = {}
    for method in ("fedavg", "heterocomp", "topk4_ef"):
        t0 = time.perf_counter()
        r = _run_edge_fl_eval(
            cfg=cfg,
            bundle=bundle,
            method=method,
            rounds=rounds,
            seed=seed,
            radio_speed="500kbps",
            device=device,
        )
        results[method] = r
        print(
            f"[Part 2] {method:10s} (r={rounds}) -> ValEMA={r['val_ema']:.4f}, "
            f"TestMacroF1={r['test_macro_f1']:.4f}, TestAcc={r['test_acc']:.4f}, "
            f"TotKB={r['total_kb']:.1f}, Miss={r['miss_pct']:.2f}% ({time.perf_counter() - t0:.1f}s)",
            flush=True,
        )

    lines.extend(
        [
            f"### 50-Round Summary (`500kbps`, `seed={seed}`)",
            "",
            "| Method | Test Macro-F1 | Test Accuracy | Final Val EMA | Total KB | Miss % |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for method in ("fedavg", "heterocomp", "topk4_ef"):
        r = results[method]
        lines.append(
            f"| `{method}` | {r['test_macro_f1']:.4f} | {r['test_acc']:.4f} | "
            f"{r['val_ema']:.4f} | {r['total_kb']:.1f} | {r['miss_pct']:.2f}% |"
        )

    lines.extend(
        [
            "",
            f"### 15-Class Test Per-Class F1 & Recall (`500kbps`, `rounds={rounds}`, `seed={seed}`)",
            "",
            "| Idx | Attack Type | Test N | `fedavg` F1 | `fedavg` Rec | `heterocomp` F1 | `heterocomp` Rec | `topk4_ef` F1 | `topk4_ef` Rec |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    fa, hc, tk = results["fedavg"], results["heterocomp"], results["topk4_ef"]
    for i, cname in enumerate(classes):
        lines.append(
            f"| {i} | `{cname}` | {c_te[i]:,} | "
            f"{fa['per_class_f1'][i]:.4f} | {fa['per_class_recall'][i]:.4f} | "
            f"{hc['per_class_f1'][i]:.4f} | {hc['per_class_recall'][i]:.4f} | "
            f"{tk['per_class_f1'][i]:.4f} | {tk['per_class_recall'][i]:.4f} |"
        )
    lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Run WISDM 4-variant and Edge-IIoTset F1 diagnostics.")
    parser.add_argument("--config", default="configs/kaggle.yaml", help="Config path.")
    parser.add_argument("--data-root", default=None, help="Optional override for dataset root.")
    parser.add_argument("--seed", type=int, default=13, help="Random seed (default: 13).")
    parser.add_argument("--epochs", type=int, default=30, help="WISDM centralized epochs (default: 30).")
    parser.add_argument("--edge-rounds", type=int, default=50, help="Edge-IIoTset FL rounds (default: 50).")
    parser.add_argument("--skip-wisdm", action="store_true", help="Skip Part 1 WISDM diagnostic.")
    parser.add_argument("--skip-edge", action="store_true", help="Skip Part 2 Edge-IIoTset diagnostic.")
    parser.add_argument("--download-public", action="store_true", help="Download public WISDM if missing.")
    parser.add_argument(
        "--output-report",
        default=None,
        help="Markdown report path (default: /kaggle/working/diagnostic_report.md on Kaggle).",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    data_root = Path(args.data_root) if args.data_root else Path(cfg["paths"]["data_root"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Diagnostic] Device: {device} | Data root: {data_root}", flush=True)

    report_lines: list[str] = ["# HeteroComp-FL Data & Model Diagnostic Report", ""]
    if not args.skip_wisdm:
        report_lines.extend(
            run_part1_wisdm_diagnostic(
                cfg=cfg,
                data_root=data_root,
                epochs=args.epochs,
                seed=args.seed,
                download_public=args.download_public,
                device=device,
            )
        )
    if not args.skip_edge:
        report_lines.extend(
            run_part2_edge_iiot_diagnostic(
                cfg=cfg,
                data_root=data_root,
                rounds=args.edge_rounds,
                seed=args.seed,
                device=device,
            )
        )

    out_path = (
        Path(args.output_report)
        if args.output_report
        else (
            Path("/kaggle/working/diagnostic_report.md")
            if Path("/kaggle/working").exists()
            else Path("runs/diagnostic_report.md")
        )
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report_text = "\n".join(report_lines)
    out_path.write_text(report_text, encoding="utf-8")
    print("\n" + "=" * 72, flush=True)
    print(report_text, flush=True)
    print("=" * 72, flush=True)
    print(f"[Diagnostic] Saved report to {out_path}", flush=True)


if __name__ == "__main__":
    main()
