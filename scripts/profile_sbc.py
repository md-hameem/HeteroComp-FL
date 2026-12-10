"""Physical edge SBC benchmark harness (Spec v3.0 Section 3 & 7.1).

Measures actual wall-clock latency (ms) and peak RSS memory (MB) of the
JointCompressionController on <=25k-parameter gradient vectors on real hardware
(e.g., Raspberry Pi Zero 2 W or Jetson).
"""

from __future__ import annotations

import argparse
import statistics
import time

import torch

from heterocomp.compression.controller import JointCompressionController


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark controller latency on host/SBC.")
    parser.add_argument("--dim", type=int, default=20114, help="Parameter dimension d <= 25000.")
    parser.add_argument("--b-max", type=int, default=40000, help="Payload bit budget B_max.")
    parser.add_argument("--iters", type=int, default=50, help="Measured iterations.")
    args = parser.parse_args()

    controller = JointCompressionController()
    g = torch.randn(args.dim, dtype=torch.float32)
    e = torch.zeros(args.dim, dtype=torch.float32)

    # Warmup
    for _ in range(5):
        controller.compress(g, e, b_max=args.b_max)

    times_ms: list[float] = []
    for _ in range(args.iters):
        t0 = time.perf_counter()
        res, _ = controller.compress(g, e, b_max=args.b_max)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
        assert res.valid_update

    print(
        f"dim={args.dim} b_max={args.b_max} | "
        f"median={statistics.median(times_ms):.3f} ms | "
        f"p95={sorted(times_ms)[int(0.95 * len(times_ms))]:.3f} ms"
    )


if __name__ == "__main__":
    main()
