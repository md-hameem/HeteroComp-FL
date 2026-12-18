"""Physical/host profiler for the canonical UnifiedRDController (Spec v3.0 Section 3 & 7.1).

Measures wall-clock latency (ms) and memory (peak RSS / swap) of
``UnifiedRDController`` on <=25k-parameter gradient vectors, optionally on a
model/dataset dimension. Results are strictly ``host_*`` measurements; label
x86 host, Raspberry Pi, and ESP32 runs separately.
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import socket

try:
    import resource as _resource
except ImportError:  # POSIX-only stdlib module (absent on Windows)
    _resource = None  # type: ignore[assignment]
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import psutil
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from heterocomp.compression.unified import UnifiedRDController  # noqa: E402
from heterocomp.config import load_config  # noqa: E402
from heterocomp.models import build_model, count_parameters  # noqa: E402

_MODEL_TO_DATASET = {
    "synthetic": "synthetic",
    "edge_mlp": "edge_iiot",
    "uci_cnn": "uci_har",
    "wisdm_cnn": "wisdm",
}
_DATASET_TO_MODEL = {v: k for k, v in _MODEL_TO_DATASET.items()}


def _detect_label() -> str:
    model_path = Path("/proc/device-tree/model")
    if model_path.is_file():
        try:
            if "raspberry pi" in model_path.read_text(errors="ignore").lower():
                return "pi"
        except OSError:
            pass
    machine = platform.machine().lower()
    if machine in {"xtensa", "esp32", "riscv32"}:
        return "esp"
    if machine.startswith(("armv7", "aarch64")) and "raspberrypi" in platform.node().lower():
        return "pi"
    return "x86"


def _peak_rss_mb() -> tuple[float, float]:
    # Linux VmHWM is the process high-water RSS; resource.ru_maxrss / Windows peak_wset is the fallback.
    mem = psutil.Process().memory_info()
    current_mb = mem.rss / (1024.0**2)
    status = Path("/proc/self/status")
    if status.is_file():
        try:
            for line in status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0, current_mb
        except (OSError, ValueError, IndexError):
            pass
    if _resource is not None:
        maxrss = float(_resource.getrusage(_resource.RUSAGE_SELF).ru_maxrss)
        # macOS reports bytes; Linux reports KiB.
        peak_mb = maxrss / (1024.0**2) if sys.platform == "darwin" else maxrss / 1024.0
        return peak_mb, current_mb
    peak_wset = getattr(mem, "peak_wset", mem.rss)
    return float(peak_wset) / (1024.0**2), current_mb


def _process_swap_mb() -> float | None:
    try:
        info = psutil.Process().memory_full_info()
        swap = getattr(info, "swap", None)
        return None if swap is None else float(swap) / (1024.0**2)
    except (AttributeError, OSError):
        return None


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(math.ceil(q * len(sorted_vals))) - 1))
    return float(sorted_vals[idx])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark UnifiedRDController latency/memory on host or SBC."
    )
    parser.add_argument("--controller", choices=["unified"], default="unified")
    parser.add_argument(
        "--dataset",
        choices=["synthetic", "uci_har", "wisdm", "edge_iiot"],
        default="synthetic",
        help="Dataset/model dimension; synthetic uses --dim.",
    )
    parser.add_argument(
        "--model",
        choices=["auto", "synthetic", "edge_mlp", "uci_cnn", "wisdm_cnn"],
        default="auto",
        help="Model layout; mapped to its dataset when --dataset is synthetic.",
    )
    parser.add_argument("--dim", type=int, default=20114, help="Synthetic dimension d <= 25000.")
    parser.add_argument("--b-max", type=int, default=40000, help="Gross wire-bit budget B_max.")
    parser.add_argument("--warmups", type=int, default=5, help="Warm-up controller calls.")
    parser.add_argument("--iters", type=int, default=50, help="Measured iterations (>=50).")
    parser.add_argument("--seed", type=int, default=13, help="Input fixture seed.")
    parser.add_argument("--threads", type=int, default=1, help="Torch intra-op CPU threads.")
    parser.add_argument(
        "--label",
        choices=["auto", "x86", "pi", "esp"],
        default="auto",
        help="Reported device class label (x86/Pi/ESP kept separate).",
    )
    args = parser.parse_args()
    if args.iters < 50:
        parser.error("--iters must be >= 50 (required measured-iteration floor)")
    if args.warmups < 0:
        parser.error("--warmups must be >= 0")
    if args.threads < 1:
        parser.error("--threads must be >= 1")

    if args.dataset != "synthetic" and args.model != "auto":
        if _DATASET_TO_MODEL[args.dataset] != args.model:
            parser.error(f"--dataset {args.dataset} conflicts with --model {args.model}")
        dataset = args.dataset
        model_name = args.model
    elif args.dataset != "synthetic":
        dataset = args.dataset
        model_name = _DATASET_TO_MODEL[dataset]
    elif args.model != "auto" and args.model != "synthetic":
        model_name = args.model
        dataset = _MODEL_TO_DATASET[model_name]
    else:
        dataset = "synthetic"
        model_name = "synthetic"

    torch.set_num_threads(int(args.threads))
    torch.manual_seed(int(args.seed))
    cfg = load_config(ROOT_DIR / "configs" / "base.yaml")
    comp_cfg = cfg["compression"]
    unified_cfg = comp_cfg.get("unified", {}) or {}
    sparse_bits = tuple(int(b) for b in unified_cfg.get("sparse_bits", (1, 2, 4)))
    sparse_ratios = tuple(float(r) for r in unified_cfg.get("sparse_ratios", (0.02, 0.05, 0.10, 0.25)))

    if dataset == "synthetic":
        dim = int(args.dim)
        model_label = "synthetic"
    else:
        model = build_model(dataset)
        dim = int(count_parameters(model))
        model_label = model_name
    if not (1 <= dim <= 25000):
        parser.error(f"dimension d={dim} must lie in [1, 25000]")

    controller = UnifiedRDController(
        lambda_rd=float(comp_cfg.get("lambda_rd", 2.5)),
        delta_min=float(comp_cfg.get("delta_min", 0.05)),
        sparse_ratios=sparse_ratios,
        sparse_bits=sparse_bits,
        clipping_percentile=float(comp_cfg.get("clipping_percentile", 99.9)),
        staleness_decay=float(comp_cfg.get("residual_staleness_decay", 0.9)),
    )
    g = torch.randn(dim, dtype=torch.float32)
    e = torch.zeros(dim, dtype=torch.float32)

    for _ in range(int(args.warmups)):
        controller.compress(
            gradient=g,
            residual=e,
            total_bit_budget=int(args.b_max),
        )

    times_ms: list[float] = []
    reasons: Counter[str] = Counter()
    for _ in range(int(args.iters)):
        t0 = time.perf_counter()
        res, _ = controller.compress(
            gradient=g,
            residual=e,
            total_bit_budget=int(args.b_max),
        )
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        if res.valid_update:
            reasons["valid_update"] += 1
        else:
            reasons[res.reason_code.value if res.reason_code else "unknown"] += 1

    peak_rss_mb, current_rss_mb = _peak_rss_mb()
    process_swap = _process_swap_mb()
    sys_swap_mb = float(psutil.swap_memory().used) / (1024.0**2)
    sorted_ms = sorted(times_ms)
    label = _detect_label() if args.label == "auto" else args.label
    model_path = Path("/proc/device-tree/model")
    board_model = (
        model_path.read_text(errors="ignore").strip()
        if model_path.is_file()
        else platform.processor() or platform.machine()
    )
    result: dict[str, Any] = {
        "controller": "UnifiedRDController",
        "protocol_version": "v3.0",
        "schema": "profile_sbc_v1",
        "label": label,
        "device": {
            "identity": f"{platform.system()} {platform.release()} {platform.machine()}",
            "board_model": board_model or platform.machine(),
            "hostname": socket.gethostname(),
            "torch_device": "cpu",
            "cuda_available": bool(torch.cuda.is_available()),
            "torch_version": torch.__version__,
        },
        "dataset": dataset,
        "model": model_label,
        "dim": dim,
        "b_max": int(args.b_max),
        "seed": int(args.seed),
        "warmups": int(args.warmups),
        "iters": int(args.iters),
        "torch_threads": int(torch.get_num_threads()),
        "median_ms": float(statistics.median(times_ms)),
        "p95_ms": _percentile(sorted_ms, 0.95),
        "min_ms": float(sorted_ms[0]),
        "max_ms": float(sorted_ms[-1]),
        "host_controller_time_ms_median": float(statistics.median(times_ms)),
        "host_controller_time_ms_p95": _percentile(sorted_ms, 0.95),
        "peak_rss_mb": float(peak_rss_mb),
        "current_rss_mb": float(current_rss_mb),
        "process_swap_mb": process_swap,
        "system_swap_used_mb": sys_swap_mb,
        "valid_updates": int(reasons["valid_update"]),
        "reason_counts": dict(sorted(reasons.items())),
        "sparse_bits": list(sparse_bits),
        "sparse_ratios": list(sparse_ratios),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
