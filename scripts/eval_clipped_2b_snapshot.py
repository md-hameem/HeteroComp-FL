"""Local identical-residual snapshot replay: unclipped vs. 99.9%-clipped Dual-Init 2-bit."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from heterocomp.compression.quantizer import (  # noqa: E402
    clipped_symmetric_2bit_quantize_np,
    dual_init_2bit_quantize_np,
)


def _eval_snapshot(
    name: str,
    full_vec: np.ndarray,
    k: int,
    clip_percentile: float = 99.9,
) -> dict[str, Any]:
    abs_full = np.abs(full_vec)
    top_idx = np.argsort(-abs_full, kind="mergesort")[:k]
    vals_k = full_vec[top_idx].astype(np.float32, copy=False)
    denom_k = float(np.dot(vals_k, vals_k)) + 1e-12
    full_clip_a = float(np.quantile(abs_full.astype(np.float64), clip_percentile / 100.0))

    q_unclip, c1_u, c2_u = dual_init_2bit_quantize_np(vals_k)
    q_sub, c1_s, c2_s = clipped_symmetric_2bit_quantize_np(
        vals_k, clip_percentile=clip_percentile
    )
    q_full, c1_f, c2_f = clipped_symmetric_2bit_quantize_np(
        vals_k, clip_percentile=clip_percentile, clip_threshold=full_clip_a
    )

    def _stats(q: np.ndarray) -> dict[str, float]:
        mse = float(np.dot(vals_k - q, vals_k - q))
        return {"mse": mse, "realized_delta": 1.0 - mse / denom_k, "max_abs_diff_vs_unclip": float(np.max(np.abs(q - q_unclip)))}

    s_u = _stats(q_unclip)
    s_s = _stats(q_sub)
    s_f = _stats(q_full)
    return {
        "snapshot": name,
        "d": int(full_vec.size),
        "k": int(k),
        "n_clipped_full_q999": int(np.sum(np.abs(vals_k) > full_clip_a)),
        "full_clip_threshold": full_clip_a,
        "unclipped": {"c1": c1_u, "c2": c2_u, **s_u},
        "subset_linear_q999": {"c1": c1_s, "c2": c2_s, **s_s},
        "full_vector_q999": {"c1": c1_f, "c2": c2_f, **s_f},
        "delta_drop_full_minus_unclip": s_f["realized_delta"] - s_u["realized_delta"],
        "delta_drop_subset_minus_unclip": s_s["realized_delta"] - s_u["realized_delta"],
    }


def main() -> None:
    rng = np.random.default_rng(13)
    d_edge, k_edge = 15247, 305
    d_uci, k_uci = 19238, 385
    d_wisdm, k_wisdm = 11218, 224

    # 1. Single-spike vector (Proposition 1 stress test, k=305)
    single_spike = np.full(d_edge, 0.01, dtype=np.float32)
    single_spike[0] = 100.0

    # 2. Multi-spike heavy-tail (top 20 spikes in d=15247)
    multi_spike = rng.normal(0.0, 0.01, size=d_edge).astype(np.float32)
    multi_spike[:20] = rng.uniform(5.0, 50.0, size=20).astype(np.float32)

    # 3. Student-t(df=2.5) realistic heavy-tailed residual (UCI-HAR & WISDM dims)
    t_uci = rng.standard_t(df=2.5, size=d_uci).astype(np.float32)
    t_wisdm = rng.standard_t(df=2.5, size=d_wisdm).astype(np.float32)

    # 4. Smooth Gaussian residual (control check)
    gauss_edge = rng.normal(0.0, 1.0, size=d_edge).astype(np.float32)

    rows = [
        _eval_snapshot("edge_single_spike_100", single_spike, k_edge),
        _eval_snapshot("edge_multi_spike_20", multi_spike, k_edge),
        _eval_snapshot("uci_student_t_df2p5", t_uci, k_uci),
        _eval_snapshot("wisdm_student_t_df2p5", t_wisdm, k_wisdm),
        _eval_snapshot("edge_gaussian_smooth", gauss_edge, k_edge),
    ]

    md_lines = [
        "# Clipped vs. Unclipped Dual-Init 2-Bit Snapshot Replay",
        "",
        "- Compares unclipped Dual-Init `2-bit` (`M = max(|v|)`) against both subset linear `np.quantile(|vals_k|, 0.999)` and full-vector `np.quantile(|r_np|, 0.999)` (now used by `heterocomp_clipped_2b`) on identical residuals.",
        "- Fixes the prior silent no-op bug where `math.ceil(0.999 * k) == k` whenever `k <= 1000`.",
        "",
        "| Snapshot | `d` | `k` | Clipped (`full q99.9`) | Unclipped `delta` | Subset `q99.9` `delta` | Full-Vec `q99.9` `delta` | Full-Vec `Δdelta` | Max `|Δq|` (Full) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['snapshot']}` | {r['d']} | {r['k']} | {r['n_clipped_full_q999']} | "
            f"{r['unclipped']['realized_delta']:.5f} | {r['subset_linear_q999']['realized_delta']:.5f} | "
            f"{r['full_vector_q999']['realized_delta']:.5f} | {r['delta_drop_full_minus_unclip']:+.5f} | "
            f"{r['full_vector_q999']['max_abs_diff_vs_unclip']:.4f} |"
        )
    md = "\n".join(md_lines) + "\n"
    out_md = ROOT_DIR / "experiments" / "CLIPPED_2B_SNAPSHOT.md"
    out_json = ROOT_DIR / "experiments" / "CLIPPED_2B_SNAPSHOT.json"
    out_md.write_text(md, encoding="utf-8")
    out_json.write_text(json.dumps({"rows": rows}, indent=2), encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
