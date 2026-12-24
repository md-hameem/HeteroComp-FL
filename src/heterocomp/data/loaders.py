"""Leakage-free dataset downloaders, loaders, and Track A/B client builders (Spec v3.0)."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from sklearn.metrics import accuracy_score  # type: ignore[import-untyped]
from sklearn.naive_bayes import GaussianNB  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]
from sklearn.tree import DecisionTreeClassifier  # type: ignore[import-untyped]

from heterocomp.data.splits import (
    dirichlet_partition,
    inspect_edge_iiot_ordering,
    rc_non_iid_partition,
)

EDGE_IIOT_LEAKY_AND_LABEL_COLS = frozenset(
    {
        "Attack_type",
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
)
EDGE_IIOT_ABSENCE_STRINGS = frozenset(
    {"", "0", "0.0", "0.00", "nan", "none", "null", "na", "n/a", "missing", "-"}
)

UCI_HAR_URL = (
    "https://archive.ics.uci.edu/static/public/240/"
    "human+activity+recognition+using+smartphones.zip"
)
WISDM_URL = (
    "https://archive.ics.uci.edu/static/public/507/"
    "wisdm+smartphone+and+smartwatch+activity+and+biometrics+dataset.zip"
)


@dataclass
class DatasetBundle:
    """Subject/chunk-split tensors ready for Track A or Track B FL simulation."""

    name: str
    train_clients_x: list[np.ndarray]
    train_clients_y: list[np.ndarray]
    val_x: np.ndarray
    val_y: np.ndarray
    test_x: np.ndarray
    test_y: np.ndarray
    num_classes: int
    metric_name: str


def _extract_zip_bytes(raw_bytes: bytes, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
        zf.extractall(dest_dir)
    # Unpack nested zip archives (common in UCI ML Repository bundles)
    for inner_zip in list(dest_dir.glob("*.zip")):
        with zipfile.ZipFile(inner_zip) as izf:
            izf.extractall(dest_dir)
        inner_zip.unlink(missing_ok=True)


def download_and_extract(url: str, dest_dir: Path) -> Path:
    """Download a ZIP archive from `url` and extract it (including nested zips) to `dest_dir`."""
    req = urllib.request.Request(url, headers={"User-Agent": "HeteroComp-FL/0.3"})
    with urllib.request.urlopen(req, timeout=120) as resp:  # noqa: S310
        raw_bytes = resp.read()
    _extract_zip_bytes(raw_bytes, dest_dir)
    return dest_dir


def resolve_dataset_dir(data_root: str | Path, ds_name: str) -> Path:
    """Resolve dataset directory across `data_root`, plus Kaggle mount fallback on default/Kaggle roots."""
    primary = Path(data_root) / ds_name
    if primary.exists():
        return primary

    # Only fall back to global Kaggle directories when using default or Kaggle-root paths,
    # never when the caller explicitly passes a local/temp directory to test missing datasets.
    root_norm = Path(data_root).as_posix().rstrip("/")
    allow_kaggle_fallback = root_norm in ("data", "/kaggle/working/data") or root_norm.startswith(
        "/kaggle/input"
    )
    if not allow_kaggle_fallback:
        return primary

    kaggle_work_ds = Path("/kaggle/working/data") / ds_name
    if kaggle_work_ds.exists():
        return kaggle_work_ds

    kaggle_input = Path("/kaggle/input")
    if kaggle_input.exists():
        for child in sorted(kaggle_input.iterdir()):
            candidate = child / ds_name
            if candidate.exists():
                return candidate
            if ds_name == "edge_iiot" and (
                "edge" in child.name.lower() and "iiot" in child.name.lower()
                or list(child.rglob("*EdgeIIoT*.csv"))
            ):
                return child
            if ds_name == "uci_har" and (
                (child / "UCI HAR Dataset").exists() or list(child.rglob("X_train.txt"))
            ):
                return child
            if ds_name == "wisdm" and (
                (child / "wisdm-dataset").exists()
                or list(child.rglob("data_*_accel_watch.txt"))
                or list(child.rglob("data_*_accel_phone.txt"))
            ):
                return child
    return primary


def _find_uci_har_root(ds_dir: Path) -> Path | None:
    for candidate in (ds_dir / "UCI HAR Dataset", ds_dir):
        if (candidate / "train" / "X_train.txt").is_file():
            return candidate
    for match in ds_dir.rglob("X_train.txt"):
        return match.parent.parent
    return None


def ensure_uci_har(ds_dir: Path) -> Path:
    """Ensure UCI-HAR files exist in `ds_dir`, downloading if absent."""
    found = _find_uci_har_root(ds_dir)
    if found is None:
        download_and_extract(UCI_HAR_URL, ds_dir)
        found = _find_uci_har_root(ds_dir)
    if found is None:
        raise FileNotFoundError(f"Could not locate UCI-HAR train/X_train.txt under {ds_dir}")
    return found


def load_uci_har(
    data_root: str | Path,
    seed: int = 13,
    download: bool = False,
    outer_split_seed: int | None = None,
) -> DatasetBundle:
    """Load UCI-HAR with disjoint 21 train / 4 val / 5 test subject split and train-only scaling."""
    ds_dir = resolve_dataset_dir(data_root, "uci_har")
    root = ensure_uci_har(ds_dir) if download else _find_uci_har_root(ds_dir)
    if root is None:
        raise FileNotFoundError(f"UCI-HAR missing at {ds_dir}. Pass download=True or mount dataset.")

    x_tr = np.loadtxt(root / "train" / "X_train.txt", dtype=np.float32)
    y_tr = np.loadtxt(root / "train" / "y_train.txt", dtype=np.int64) - 1
    s_tr = np.loadtxt(root / "train" / "subject_train.txt", dtype=np.int64)

    x_te = np.loadtxt(root / "test" / "X_test.txt", dtype=np.float32)
    y_te = np.loadtxt(root / "test" / "y_test.txt", dtype=np.int64) - 1
    s_te = np.loadtxt(root / "test" / "subject_test.txt", dtype=np.int64)

    x_all = np.concatenate([x_tr, x_te], axis=0)
    y_all = np.concatenate([y_tr, y_te], axis=0)
    s_all = np.concatenate([s_tr, s_te], axis=0)

    subjects = np.unique(s_all)
    split_seed = seed if outer_split_seed is None else int(outer_split_seed)
    rng = np.random.default_rng(split_seed)
    perm_subj = rng.permutation(subjects)
    train_subj = perm_subj[:21]
    val_subj = perm_subj[21:25]
    test_subj = perm_subj[25:30]

    train_mask = np.isin(s_all, train_subj)
    scaler = StandardScaler()
    scaler.fit(x_all[train_mask])
    x_scaled = scaler.transform(x_all).astype(np.float32)

    clients_x = [x_scaled[s_all == sid] for sid in train_subj]
    clients_y = [y_all[s_all == sid] for sid in train_subj]
    val_mask = np.isin(s_all, val_subj)
    test_mask = np.isin(s_all, test_subj)

    return DatasetBundle(
        name="uci_har",
        train_clients_x=clients_x,
        train_clients_y=clients_y,
        val_x=x_scaled[val_mask],
        val_y=y_all[val_mask],
        test_x=x_scaled[test_mask],
        test_y=y_all[test_mask],
        num_classes=6,
        metric_name="accuracy",
    )


def _find_wisdm_sensor_dir(ds_dir: Path, sensor: str) -> Path | None:
    for candidate in (ds_dir / "wisdm-dataset" / "raw" / sensor, ds_dir / "raw" / sensor):
        if (candidate / "accel").is_dir() and (candidate / "gyro").is_dir():
            return candidate
    for match in ds_dir.rglob("accel"):
        if match.parent.name == sensor and (match.parent / "gyro").is_dir():
            return match.parent
    return None


def _find_wisdm_phone_dir(ds_dir: Path) -> Path | None:
    return _find_wisdm_sensor_dir(ds_dir, "phone")


def _find_wisdm_watch_dir(ds_dir: Path) -> Path | None:
    return _find_wisdm_sensor_dir(ds_dir, "watch")


def _parse_wisdm_sensor_file(path: Path) -> pd.DataFrame:
    rows: list[tuple[str, int, float, float, float]] = []
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            for rec in line.strip().split(";"):
                rec = rec.strip()
                if not rec:
                    continue
                parts = rec.split(",")
                if len(parts) != 6:
                    continue
                try:
                    act = parts[1].strip()
                    ts = int(float(parts[2]))
                    x_v, y_v, z_v = float(parts[3]), float(parts[4]), float(parts[5])
                    rows.append((act, ts, x_v, y_v, z_v))
                except ValueError:
                    continue
    return pd.DataFrame(rows, columns=["act", "ts", "x", "y", "z"])


def _window_wisdm_subject(
    accel_path: Path,
    gyro_path: Path,
    act_to_idx: dict[str, int],
    window_samples: int = 200,
    stride_samples: int = 100,
    dt_ns: int = 50_000_000,
    max_gap_ns: int = 2_000_000_000,
) -> tuple[np.ndarray, np.ndarray]:
    """Uniformly resample 20 Hz accel+gyro, mean-center accel per window, add |a_c|, |g|."""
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

            seq = np.stack([ax, ay, az, gx, gy, gz], axis=0).astype(np.float32)
            for start in range(0, seq.shape[1] - window_samples + 1, stride_samples):
                w6 = seq[:, start : start + window_samples].copy()
                w6[:3] -= w6[:3].mean(axis=1, keepdims=True)
                mag_a = np.linalg.norm(w6[:3], axis=0, keepdims=True)
                mag_g = np.linalg.norm(w6[3:6], axis=0, keepdims=True)
                win_x.append(np.concatenate([w6, mag_a, mag_g], axis=0).astype(np.float32))
                win_y.append(cls_idx)

    if not win_x:
        return np.empty((0, 8, window_samples), dtype=np.float32), np.empty((0,), dtype=np.int64)
    return np.stack(win_x, axis=0), np.array(win_y, dtype=np.int64)


def ensure_wisdm(ds_dir: Path) -> Path:
    """Ensure WISDM v2.0 raw watch files exist in `ds_dir`, downloading if absent."""
    found = _find_wisdm_watch_dir(ds_dir)
    if found is None:
        download_and_extract(WISDM_URL, ds_dir)
        found = _find_wisdm_watch_dir(ds_dir)
    if found is None:
        raise FileNotFoundError(f"Could not locate wisdm-dataset/raw/watch under {ds_dir}")
    return found


def load_wisdm(
    data_root: str | Path,
    seed: int = 13,
    download: bool = False,
    window_samples: int = 200,
    stride_samples: int = 100,
    outer_split_seed: int | None = None,
) -> DatasetBundle:
    """Load WISDM-W (smartwatch 8-ch, 20 Hz resampled, orient-inv) with 35/8/8 subject split."""
    ds_dir = resolve_dataset_dir(data_root, "wisdm")
    watch_dir = ensure_wisdm(ds_dir) if download else _find_wisdm_watch_dir(ds_dir)
    if watch_dir is None:
        raise FileNotFoundError(f"WISDM-W missing at {ds_dir}. Pass download=True or mount dataset.")

    accel_files = sorted((watch_dir / "accel").glob("data_*_accel_watch.txt"))
    subj_ids = sorted(
        int(p.name.split("_")[1])
        for p in accel_files
        if (watch_dir / "gyro" / f"data_{p.name.split('_')[1]}_gyro_watch.txt").is_file()
    )
    if len(subj_ids) < 51:
        raise ValueError(f"Expected 51 WISDM smartwatch subjects, found {len(subj_ids)}")

    # 18 WISDM activities: A..M, O..S (excluding N)
    act_codes = [c for c in "ABCDEFGHIJKLMOPQRS"]
    act_to_idx = {code: idx for idx, code in enumerate(act_codes)}

    split_seed = seed if outer_split_seed is None else int(outer_split_seed)
    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(subj_ids[:51])
    train_subj, val_subj, test_subj = perm[:35], perm[35:43], perm[43:51]

    def _collect(sids: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray]]:
        xs, ys = [], []
        for sid in sids:
            wx, wy = _window_wisdm_subject(
                watch_dir / "accel" / f"data_{sid}_accel_watch.txt",
                watch_dir / "gyro" / f"data_{sid}_gyro_watch.txt",
                act_to_idx,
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
        name="wisdm",
        train_clients_x=tr_xs,
        train_clients_y=tr_ys,
        val_x=val_x,
        val_y=np.concatenate(va_ys, axis=0),
        test_x=test_x,
        test_y=np.concatenate(te_ys, axis=0),
        num_classes=18,
        metric_name="accuracy",
    )


def _extract_absence_token(raw_val: object) -> str | None:
    """Return normalized raw absence/zero spelling if `raw_val` encodes absence/zero, else None."""
    if raw_val is None:
        return "<NA>"
    try:
        if pd.isna(raw_val):
            return "<NA>"
    except TypeError:
        pass
    if isinstance(raw_val, (int, float, np.integer, np.floating)):
        fval = float(raw_val)
        if np.isnan(fval):
            return "<NA>"
        if fval == 0.0:
            return "0.0" if isinstance(raw_val, (float, np.floating)) else "0"
        return None
    s = str(raw_val).strip()
    low = s.lower()
    if low in EDGE_IIOT_ABSENCE_STRINGS:
        return "<EMPTY>" if s == "" else low
    try:
        fval = float(s)
        if np.isfinite(fval) and fval == 0.0:
            return low
    except ValueError:
        pass
    return None


def canonicalize_edge_iiot_features(
    feat_df: pd.DataFrame,
    num_features: int = 46,
) -> tuple[np.ndarray, list[str]]:
    """Collapse all mixed absence/zero spellings to numeric 0.0 BEFORE encoding strings."""
    clean_cols: list[np.ndarray] = []
    col_names = list(feat_df.columns)
    for col in col_names:
        series = feat_df[col]
        if pd.api.types.is_numeric_dtype(series):
            arr = pd.to_numeric(series, errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            arr = np.where(np.isfinite(arr), arr, np.float32(0.0)).astype(np.float32, copy=False)
            clean_cols.append(arr)
            continue

        str_s = series.astype("string").str.strip()
        is_missing = str_s.isna()
        low_s = str_s.fillna("__NA__").str.lower()
        is_abs = is_missing | low_s.isin(EDGE_IIOT_ABSENCE_STRINGS)

        num_coerced = pd.to_numeric(str_s.where(~is_abs, "0.0"), errors="coerce")
        non_abs_mask = ~is_abs
        # Check if every non-absence entry parses cleanly as a finite number
        all_numeric = bool(
            (num_coerced[non_abs_mask].notna() & np.isfinite(num_coerced[non_abs_mask])).all()
        )
        if all_numeric:
            arr = num_coerced.fillna(0.0).to_numpy(dtype=np.float32)
            arr[is_abs.to_numpy()] = 0.0
            clean_cols.append(arr)
            continue

        # Mixed categorical string column: collapse all absence/zero spellings to exact 0.0 first
        num_zero_mask = num_coerced.notna() & np.isfinite(num_coerced) & (num_coerced == 0.0)
        is_zero_final = (is_abs | num_zero_mask).to_numpy()
        non_zero_strs = str_s.where(~(is_abs | num_zero_mask), "__ZERO__").fillna("__ZERO__")
        uniq_non_zero = sorted({v for v in non_zero_strs.unique().tolist() if v != "__ZERO__"})
        cat_map: dict[str, float] = {"__ZERO__": 0.0}
        for idx, tok in enumerate(uniq_non_zero, start=1):
            cat_map[str(tok)] = float(idx)
        arr = non_zero_strs.map(cat_map).fillna(0.0).to_numpy(dtype=np.float32)
        arr[is_zero_final] = 0.0
        clean_cols.append(arr)

    x_raw = (
        np.column_stack(clean_cols).astype(np.float32, copy=False)
        if clean_cols
        else np.zeros((len(feat_df), 0), dtype=np.float32)
    )
    if x_raw.shape[1] > num_features:
        return x_raw[:, :num_features], col_names[:num_features]
    if x_raw.shape[1] < num_features:
        pad = np.zeros((x_raw.shape[0], num_features - x_raw.shape[1]), dtype=np.float32)
        return np.concatenate([x_raw, pad], axis=1), col_names
    return x_raw, col_names


def _legacy_encode_edge_iiot_features(feat_df: pd.DataFrame, num_features: int = 46) -> np.ndarray:
    """Reproduce the pre-fix factorize-before-coercion bug strictly for BEFORE leak auditing."""
    work = feat_df.copy()
    for col in work.columns:
        if not pd.api.types.is_numeric_dtype(work[col]):
            codes, _ = pd.factorize(work[col].fillna("missing").astype(str), sort=True)
            work[col] = codes.astype(np.float32)
    work = work.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    x_raw = work.to_numpy(dtype=np.float32)
    if x_raw.shape[1] > num_features:
        return x_raw[:, :num_features]
    if x_raw.shape[1] < num_features:
        pad = np.zeros((x_raw.shape[0], num_features - x_raw.shape[1]), dtype=np.float32)
        return np.concatenate([x_raw, pad], axis=1)
    return x_raw


def _build_contiguous_edge_chunks(
    y_all: np.ndarray,
    n_classes: int,
    n_chunks: int = 15,
    session_block_size: int = 20000,
) -> list[np.ndarray]:
    """Split each ordered attack stream into contiguous session blocks (zero interleaving)."""
    target_total = n_chunks * session_block_size
    scale = min(1.0, float(target_total) / max(1, len(y_all)))
    chunk_indices: list[list[int]] = [[] for _ in range(n_chunks)]
    for cls_idx in range(n_classes):
        cls_pos = np.where(y_all == cls_idx)[0]
        if len(cls_pos) == 0:
            continue
        # Partition class stream into contiguous capture segments rather than round-robin shuffling
        blocks = np.array_split(cls_pos, n_chunks)
        for m, blk in enumerate(blocks):
            if len(blk) == 0:
                continue
            take = min(len(blk), max(1, int(round(len(blk) * scale)))) if scale < 1.0 else len(blk)
            chunk_indices[m].extend(blk[:take].tolist())
    return [np.array(sorted(c), dtype=np.int64) for c in chunk_indices]


def audit_edge_iiot_serialization_leak(
    df_raw: pd.DataFrame,
    seed: int = 13,
    num_features: int = 46,
    session_block_size: int = 20000,
    max_single_col_acc: float = 0.98,
) -> dict[str, Any]:
    """Audit mixed absence spellings, token purity, dedup, and 1-col stumps BEFORE vs AFTER fix."""
    label_col = "Attack_type" if "Attack_type" in df_raw.columns else df_raw.columns[-1]
    labels_raw = df_raw[label_col].astype(str).tolist()
    y_binary_full = np.array([0 if v == "Normal" else 1 for v in labels_raw], dtype=np.int64)
    classes = sorted(set(labels_raw))
    cls_map = {name: idx for idx, name in enumerate(classes)}
    y_multi_full = np.array([cls_map[v] for v in labels_raw], dtype=np.int64)

    drop_cols = (EDGE_IIOT_LEAKY_AND_LABEL_COLS | {label_col}) & set(df_raw.columns)
    feat_df_raw = df_raw.drop(columns=sorted(drop_cols), errors="ignore")
    col_names = list(feat_df_raw.columns)[:num_features]
    feat_df = feat_df_raw[col_names]

    # Legacy BEFORE split (round-robin on un-deduplicated rows for true BEFORE baseline)
    x_before_all = _legacy_encode_edge_iiot_features(feat_df, num_features=num_features)
    x_after_raw, _ = canonicalize_edge_iiot_features(feat_df, num_features=num_features)

    # Compute exact deduplication & cross-split overlap stats
    keep_mask = ~pd.DataFrame(x_after_raw).duplicated(keep="first").to_numpy()
    rows_total = int(len(df_raw))
    rows_after_dedup = int(keep_mask.sum())
    dedup_removed = rows_total - rows_after_dedup

    # Build contiguous Train (chunks 0..9) vs Val (chunks 10..11) split AFTER dedup (never touch Test!)
    x_after_dedup = x_after_raw[keep_mask]
    y_multi_dedup = y_multi_full[keep_mask]
    y_bin_dedup = y_binary_full[keep_mask]
    rng = np.random.default_rng(seed)
    chunks_after = _build_contiguous_edge_chunks(
        y_multi_dedup,
        n_classes=len(classes),
        n_chunks=15,
        session_block_size=session_block_size,
    )
    perm = rng.permutation(15)
    tr_idx_a = np.concatenate([chunks_after[i] for i in perm[:10]])
    va_idx_a = np.concatenate([chunks_after[i] for i in perm[10:12]])
    te_idx_a = np.concatenate([chunks_after[i] for i in perm[12:15]])

    # Verify zero exact feature-row overlap across Train/Val/Test after dedup
    tr_hashes = set(pd.util.hash_pandas_object(pd.DataFrame(x_after_dedup[tr_idx_a]), index=False))
    va_hashes = set(pd.util.hash_pandas_object(pd.DataFrame(x_after_dedup[va_idx_a]), index=False))
    te_hashes = set(pd.util.hash_pandas_object(pd.DataFrame(x_after_dedup[te_idx_a]), index=False))
    cross_split_exact_dups = (
        len(tr_hashes & va_hashes) + len(tr_hashes & te_hashes) + len(va_hashes & te_hashes)
    )

    # Legacy BEFORE split (legacy stratified round-robin on raw rows, Train vs Val only)
    n_chunks = 15
    target_total = n_chunks * session_block_size
    rng_legacy = np.random.default_rng(seed)
    leg_chunks: list[list[int]] = [[] for _ in range(n_chunks)]
    for cls_idx in range(len(classes)):
        cls_pos = np.where(y_multi_full == cls_idx)[0]
        rng_legacy.shuffle(cls_pos)
        take = min(
            len(cls_pos), max(n_chunks, int(len(cls_pos) * min(1.0, target_total / max(1, len(y_multi_full)))))
        )
        for j, idx in enumerate(cls_pos[:take]):
            leg_chunks[j % n_chunks].append(int(idx))
    leg_perm = rng_legacy.permutation(n_chunks)
    tr_idx_b = np.concatenate([np.array(sorted(leg_chunks[i]), dtype=np.int64) for i in leg_perm[:10]])
    va_idx_b = np.concatenate([np.array(sorted(leg_chunks[i]), dtype=np.int64) for i in leg_perm[10:12]])

    # Subsample Train/Val up to 100k rows for fast audit classifier evaluation on Kaggle/CPU
    def _cap_idx(arr: np.ndarray, limit: int = 80000) -> np.ndarray:
        return arr[:limit] if len(arr) > limit else arr

    tr_b_eval, va_b_eval = _cap_idx(tr_idx_b), _cap_idx(va_idx_b)
    tr_a_eval, va_a_eval = _cap_idx(tr_idx_a), _cap_idx(va_idx_a)

    maj_val_before = float(max((y_binary_full[va_b_eval] == 0).mean(), (y_binary_full[va_b_eval] == 1).mean()))
    maj_val_after = float(max((y_bin_dedup[va_a_eval] == 0).mean(), (y_bin_dedup[va_a_eval] == 1).mean()))

    per_col: list[dict[str, Any]] = []
    for c_idx, col in enumerate(col_names):
        raw_col = feat_df[col]
        if pd.api.types.is_numeric_dtype(raw_col):
            has_na = bool(raw_col.isna().any())
            has_zero = bool((raw_col == 0.0).any())
            distinct_abs_before = []
            if has_zero:
                distinct_abs_before.append("0.0" if pd.api.types.is_float_dtype(raw_col) else "0")
            if has_na:
                distinct_abs_before.append("<NA>")
            is_mixed_before = len(distinct_abs_before) >= 2
            abs_arr = np.full(len(raw_col), None, dtype=object)
            if has_zero:
                abs_arr[raw_col.to_numpy() == 0.0] = distinct_abs_before[0]
            if has_na:
                abs_arr[raw_col.isna().to_numpy()] = "<NA>"
        else:
            uniq_vals = raw_col.unique().tolist()
            tok_map = {uv: _extract_absence_token(uv) for uv in uniq_vals}
            abs_arr = raw_col.map(tok_map).to_numpy(dtype=object)
            distinct_abs_before = sorted({v for v in tok_map.values() if v is not None})
            is_mixed_before = len(distinct_abs_before) >= 2

        valid_mask = pd.notna(abs_arr)
        if bool(valid_mask.any()):
            grp_df = pd.DataFrame({"tok": abs_arr[valid_mask], "y": y_binary_full[valid_mask]})
            counts = grp_df.groupby(["tok", "y"]).size().unstack(fill_value=0)
            purity_before = float(counts.max(axis=1).sum() / int(valid_mask.sum()))
        else:
            purity_before = float("nan")

        # Held-out 1-feature decision stump & GaussianNB BEFORE vs AFTER
        xb_tr = x_before_all[tr_b_eval, c_idx : c_idx + 1]
        xb_va = x_before_all[va_b_eval, c_idx : c_idx + 1]
        yb_tr, yb_va = y_binary_full[tr_b_eval], y_binary_full[va_b_eval]
        stump_b = DecisionTreeClassifier(max_depth=1, random_state=seed).fit(xb_tr, yb_tr)
        stump_acc_before = float(accuracy_score(yb_va, stump_b.predict(xb_va)))
        nb_b = GaussianNB(var_smoothing=1e-6).fit(xb_tr, yb_tr)
        with np.errstate(divide="ignore", invalid="ignore"):
            nb_acc_before = float(accuracy_score(yb_va, nb_b.predict(xb_va)))

        xa_tr = x_after_dedup[tr_a_eval, c_idx : c_idx + 1]
        xa_va = x_after_dedup[va_a_eval, c_idx : c_idx + 1]
        ya_tr, ya_va = y_bin_dedup[tr_a_eval], y_bin_dedup[va_a_eval]
        stump_a = DecisionTreeClassifier(max_depth=1, random_state=seed).fit(xa_tr, ya_tr)
        stump_acc_after = float(accuracy_score(ya_va, stump_a.predict(xa_va)))
        nb_a = GaussianNB(var_smoothing=1e-6).fit(xa_tr, ya_tr)
        with np.errstate(divide="ignore", invalid="ignore"):
            nb_acc_after = float(accuracy_score(ya_va, nb_a.predict(xa_va)))

        after_vals = x_after_dedup[:, c_idx]
        after_has_zero = bool((after_vals == 0.0).any())
        per_col.append(
            {
                "column": col,
                "absence_spellings_before": distinct_abs_before,
                "mixed_absence_before": is_mixed_before,
                "absence_purity_before": purity_before,
                "absence_spellings_after": ["0.0"] if after_has_zero else [],
                "mixed_absence_after": False,
                "stump_acc_before": stump_acc_before,
                "nb_acc_before": nb_acc_before,
                "stump_acc_after": stump_acc_after,
                "nb_acc_after": nb_acc_after,
            }
        )

    with np.errstate(divide="ignore", invalid="ignore"):
        canary_nb_before = float(
            accuracy_score(
                y_binary_full[va_b_eval],
                GaussianNB(var_smoothing=1e-6)
                .fit(x_before_all[tr_b_eval], y_binary_full[tr_b_eval])
                .predict(x_before_all[va_b_eval]),
            )
        )
    with np.errstate(divide="ignore", invalid="ignore"):
        canary_nb_after = float(
            accuracy_score(
                y_bin_dedup[va_a_eval],
                GaussianNB(var_smoothing=1e-6)
                .fit(x_after_dedup[tr_a_eval], y_bin_dedup[tr_a_eval])
                .predict(x_after_dedup[va_a_eval]),
            )
        )
    top5_before = sorted(per_col, key=lambda r: r["stump_acc_before"], reverse=True)[:5]
    top5_after = sorted(per_col, key=lambda r: r["stump_acc_after"], reverse=True)[:5]
    max_single_after = max(
        (max(r["stump_acc_after"], r["nb_acc_after"]) for r in per_col), default=0.0
    )
    mixed_cols_before = [r for r in per_col if r["mixed_absence_before"]]
    mixed_cols_after = [r for r in per_col if r["mixed_absence_after"]]

    return {
        "rows_total": rows_total,
        "rows_after_dedup": rows_after_dedup,
        "dedup_removed": dedup_removed,
        "num_features": len(col_names),
        "cross_split_exact_duplicates_after": cross_split_exact_dups,
        "majority_baseline_val_before": maj_val_before,
        "majority_baseline_val_after": maj_val_after,
        "mixed_absence_cols_before_count": len(mixed_cols_before),
        "mixed_absence_cols_after_count": len(mixed_cols_after),
        "canary_gnb_46f_before": canary_nb_before,
        "canary_gnb_46f_after": canary_nb_after,
        "max_single_col_acc_after": max_single_after,
        "leak_free_passed": (
            len(mixed_cols_after) == 0
            and cross_split_exact_dups == 0
            and max_single_after < max_single_col_acc
        ),
        "top5_before": top5_before,
        "top5_after": top5_after,
        "per_column": per_col,
    }


def load_edge_iiot(
    data_root: str | Path,
    seed: int = 13,
    num_features: int = 46,
    session_block_size: int = 20000,
    outer_split_seed: int | None = None,
) -> DatasetBundle:
    """Load Edge-IIoTset CSV with zero-canonicalization, exact-row dedup, and contiguous chunks."""
    ds_dir = resolve_dataset_dir(data_root, "edge_iiot")
    csv_candidates = sorted(ds_dir.rglob("*.csv")) if ds_dir.exists() else []
    if not csv_candidates:
        raise FileNotFoundError(
            f"No Edge-IIoTset CSV found under {ds_dir}. Attach Edge-IIoTset via Kaggle Input."
        )
    preferred = [p for p in csv_candidates if "DNN-EdgeIIoT" in p.name] or [
        p for p in csv_candidates if "ML-EdgeIIoT" in p.name or "DNN" in p.name or "ML" in p.name
    ]
    csv_path = preferred[0] if preferred else csv_candidates[0]

    df = pd.read_csv(csv_path, low_memory=False)
    label_col = "Attack_type" if "Attack_type" in df.columns else df.columns[-1]
    labels_raw = df[label_col].astype(str).tolist()
    inspect_edge_iiot_ordering(list(df.columns), labels_raw)

    leaky_and_label_cols = set(EDGE_IIOT_LEAKY_AND_LABEL_COLS) | {label_col}
    feat_df = df.drop(columns=[c for c in leaky_and_label_cols if c in df.columns], errors="ignore")
    x_raw, _ = canonicalize_edge_iiot_features(feat_df, num_features=num_features)

    classes = sorted(set(labels_raw))
    cls_map = {name: idx for idx, name in enumerate(classes)}
    y_raw = np.array([cls_map[v] for v in labels_raw], dtype=np.int64)

    # Deduplicate exact feature rows BEFORE splitting so identical flows never cross Train/Val/Test
    keep_mask = ~pd.DataFrame(x_raw).duplicated(keep="first").to_numpy()
    x_all = x_raw[keep_mask]
    y_all = y_raw[keep_mask]

    n_chunks = 15
    split_seed = seed if outer_split_seed is None else int(outer_split_seed)
    rng = np.random.default_rng(split_seed)
    chunks = _build_contiguous_edge_chunks(
        y_all=y_all,
        n_classes=len(classes),
        n_chunks=n_chunks,
        session_block_size=session_block_size,
    )

    perm = rng.permutation(n_chunks)
    tr_chunks = [chunks[i] for i in perm[:10] if len(chunks[i]) > 0]
    va_idx = np.concatenate([chunks[i] for i in perm[10:12] if len(chunks[i]) > 0])
    te_idx = np.concatenate([chunks[i] for i in perm[12:15] if len(chunks[i]) > 0])

    tr_concat = np.concatenate(tr_chunks)
    scaler = StandardScaler()
    scaler.fit(x_all[tr_concat])
    x_scaled = scaler.transform(x_all).astype(np.float32)

    return DatasetBundle(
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


def load_dataset_bundle(
    dataset_name: str,
    cfg: dict[str, Any],
    seed: int = 13,
    download: bool = False,
    outer_split_seed: int | None = None,
) -> DatasetBundle:
    """Dispatch loader by dataset name using frozen Spec v3.0 parameters."""
    data_root = cfg["paths"]["data_root"]
    if outer_split_seed is None:
        raw_outer = (cfg.get("data") or {}).get("outer_split_seed")
        if raw_outer is not None:
            outer_split_seed = int(raw_outer)
    if dataset_name == "uci_har":
        return load_uci_har(data_root, seed=seed, download=download, outer_split_seed=outer_split_seed)
    if dataset_name == "wisdm":
        ds_cfg = cfg["datasets"]["wisdm"]
        return load_wisdm(
            data_root,
            seed=seed,
            download=download,
            window_samples=int(ds_cfg["window_samples"]),
            stride_samples=int(ds_cfg["stride_samples"]),
            outer_split_seed=outer_split_seed,
        )
    if dataset_name == "edge_iiot":
        ds_cfg = cfg["datasets"]["edge_iiot"]
        return load_edge_iiot(
            data_root,
            seed=seed,
            num_features=int(ds_cfg["num_features"]),
            session_block_size=int(ds_cfg["session_block_size"]),
            outer_split_seed=outer_split_seed,
        )
    raise ValueError(f"Unknown dataset: {dataset_name!r}")


def build_track_clients(
    bundle: DatasetBundle,
    track: str,
    seed: int,
    alpha: float | None = None,
    num_clients_track_b: int = 100,
    tier_names: Sequence[str] | None = None,
    tier1_skew_power: float = 3.0,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build Track A (natural), Track B (Dirichlet), or rc_non_iid (tier-skewed) clients."""
    if track in ("track_a", "step0_sanity"):
        return bundle.train_clients_x, bundle.train_clients_y
    if track == "track_b":
        if alpha is None:
            raise ValueError("alpha must be set for track_b")
        x_train = np.concatenate(bundle.train_clients_x, axis=0)
        y_train = np.concatenate(bundle.train_clients_y, axis=0)
        shards = dirichlet_partition(
            labels=y_train,
            num_clients=num_clients_track_b,
            alpha=float(alpha),
            seed=seed,
            min_samples_per_client=1,
        )
        return [x_train[idx] for idx in shards], [y_train[idx] for idx in shards]
    if track == "rc_non_iid":
        use_alpha = 0.1 if alpha is None else float(alpha)
        if tier_names is None or len(tier_names) != num_clients_track_b:
            raise ValueError(
                f"rc_non_iid requires tier_names of length {num_clients_track_b}, "
                f"got {None if tier_names is None else len(tier_names)}"
            )
        x_train = np.concatenate(bundle.train_clients_x, axis=0)
        y_train = np.concatenate(bundle.train_clients_y, axis=0)
        shards = rc_non_iid_partition(
            labels=y_train,
            tier_names=tier_names,
            alpha=use_alpha,
            seed=seed,
            tier1_skew_power=float(tier1_skew_power),
            min_samples_per_client=1,
        )
        return [x_train[idx] for idx in shards], [y_train[idx] for idx in shards]
    raise ValueError(f"Unknown track: {track!r}")
