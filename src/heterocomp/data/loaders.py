"""Leakage-free dataset downloaders, loaders, and Track A/B client builders (Spec v3.0)."""

from __future__ import annotations

import io
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd  # type: ignore[import-untyped]
from sklearn.preprocessing import StandardScaler  # type: ignore[import-untyped]

from heterocomp.data.splits import dirichlet_partition, inspect_edge_iiot_ordering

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
    """Resolve dataset directory across `data_root`, `/kaggle/working/data`, and `/kaggle/input/*`."""
    primary = Path(data_root) / ds_name
    if primary.exists():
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


def load_uci_har(data_root: str | Path, seed: int = 13, download: bool = False) -> DatasetBundle:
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
    rng = np.random.default_rng(seed)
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

    rng = np.random.default_rng(seed)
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


def load_edge_iiot(
    data_root: str | Path,
    seed: int = 13,
    num_features: int = 46,
    session_block_size: int = 20000,
) -> DatasetBundle:
    """Load Edge-IIoTset CSV using pre-split ordering check and 10/2/3 stratified chunks."""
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
    feat_df = df.drop(columns=[c for c in leaky_and_label_cols if c in df.columns], errors="ignore")
    for col in feat_df.columns:
        if not pd.api.types.is_numeric_dtype(feat_df[col]):
            codes, _ = pd.factorize(feat_df[col].fillna("missing").astype(str), sort=True)
            feat_df[col] = codes.astype(np.float32)
    feat_df = feat_df.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    x_raw = feat_df.to_numpy(dtype=np.float32)
    if x_raw.shape[1] > num_features:
        x_all = x_raw[:, :num_features]
    elif x_raw.shape[1] < num_features:
        pad = np.zeros((x_raw.shape[0], num_features - x_raw.shape[1]), dtype=np.float32)
        x_all = np.concatenate([x_raw, pad], axis=1)
    else:
        x_all = x_raw
    classes = sorted(set(labels_raw))
    cls_map = {name: idx for idx, name in enumerate(classes)}
    y_all = np.array([cls_map[v] for v in labels_raw], dtype=np.int64)

    n_chunks = 15
    target_total = n_chunks * session_block_size
    rng = np.random.default_rng(seed)

    if ordering_report["recommended_split"] == "stratified_session_chunks" or len(y_all) >= target_total:
        # Stratified 15 chunks (2,000 flows each when dataset >= 30,000 rows)
        chunk_indices: list[list[int]] = [[] for _ in range(n_chunks)]
        for cls_idx in range(len(classes)):
            cls_pos = np.where(y_all == cls_idx)[0]
            rng.shuffle(cls_pos)
            take = min(len(cls_pos), max(n_chunks, int(len(cls_pos) * min(1.0, target_total / len(y_all)))))
            for j, idx in enumerate(cls_pos[:take]):
                chunk_indices[j % n_chunks].append(int(idx))
        chunks = [np.array(sorted(c), dtype=np.int64) for c in chunk_indices]
    else:
        chunks = [np.array(c, dtype=np.int64) for c in np.array_split(np.arange(len(y_all)), n_chunks)]

    perm = rng.permutation(n_chunks)
    tr_chunks = [chunks[i] for i in perm[:10]]
    va_idx = np.concatenate([chunks[i] for i in perm[10:12]])
    te_idx = np.concatenate([chunks[i] for i in perm[12:15]])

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
) -> DatasetBundle:
    """Dispatch loader by dataset name using frozen Spec v3.0 parameters."""
    data_root = cfg["paths"]["data_root"]
    if dataset_name == "uci_har":
        return load_uci_har(data_root, seed=seed, download=download)
    if dataset_name == "wisdm":
        ds_cfg = cfg["datasets"]["wisdm"]
        return load_wisdm(
            data_root,
            seed=seed,
            download=download,
            window_samples=int(ds_cfg["window_samples"]),
            stride_samples=int(ds_cfg["stride_samples"]),
        )
    if dataset_name == "edge_iiot":
        ds_cfg = cfg["datasets"]["edge_iiot"]
        return load_edge_iiot(
            data_root,
            seed=seed,
            num_features=int(ds_cfg["num_features"]),
            session_block_size=int(ds_cfg["session_block_size"]),
        )
    raise ValueError(f"Unknown dataset: {dataset_name!r}")


def build_track_clients(
    bundle: DatasetBundle,
    track: str,
    seed: int,
    alpha: float | None = None,
    num_clients_track_b: int = 100,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Build Track A / Step 0 (natural) or Track B (Dirichlet shard over train split only)."""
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
    raise ValueError(f"Unknown track: {track!r}")
