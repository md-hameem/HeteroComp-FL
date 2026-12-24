"""Exact analytical and empirical wire-overhead audit for Protocol v7.

Zero-training audit covering:

* All ``15`` frozen golden codec vectors in ``tests/golden/codec_goldens.json``
  (frame length, CRC-32, decode round-trip, exact Golomb-Rice vs. bitmask vs.
  explicit uint16 index-bit comparison).
* Representative sparse supports across ``d in {11218, 15247, 19238}`` and
  ``k/d in {0.02, 0.05, 0.10}`` for three deterministic support patterns.
* Exact framing breakdown: 384-bit base header, 32-bit scale for 1b/4b or
  64-bit dual scales for 2b, optional 32-bit guard scale, index + value bits,
  byte-alignment zero padding, CRC-32 inside the 24-byte ``HCP3`` envelope
  header, and the 4-byte big-endian TCP length prefix.

Outputs ``experiments/WIRE_OVERHEAD_REPORT.{md,json}``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from heterocomp.compression.wire_bits import (  # noqa: E402
    GUARD_BITS,
    HEADER_BITS,
    NO_UPDATE_WIRE_BITS,
    SCALE_BITS,
    actual_sparse_wire_bits,
    decode_payload,
    dense_wire_bits,
    golomb_rice_index_bits,
    index_bit_width,
    payload_index_bits,
    total_wire_bits,
)

REPORT_SCHEMA = "wire_overhead_report_v1"
GOLDENS_PATH = ROOT_DIR / "tests" / "golden" / "codec_goldens.json"
OUT_MD = ROOT_DIR / "experiments" / "WIRE_OVERHEAD_REPORT.md"
OUT_JSON = ROOT_DIR / "experiments" / "WIRE_OVERHEAD_REPORT.json"

# Frozen bounded-frame and TCP/HCP3 transport framing constants.
FRAME_HEADER_BYTES = HEADER_BITS // 8  # 48 bytes
HCP3_ENVELOPE_HEADER_BYTES = 24
TCP_LENGTH_PREFIX_BYTES = 4
CRC32_BITS = 32
# HCP3 outer header: magic(4) kind(1) fmt(1) flags(2) round(4) replay(4) len(4) crc(4).
HCP3_ENVELOPE_HEADER_BITS = HCP3_ENVELOPE_HEADER_BYTES * 8
HCP3_ENVELOPE_NON_CRC_BITS = HCP3_ENVELOPE_HEADER_BITS - CRC32_BITS
TCP_LENGTH_PREFIX_BITS = TCP_LENGTH_PREFIX_BYTES * 8

DIMENSIONS: tuple[int, ...] = (11_218, 15_247, 19_238)
SPARSE_RATIOS: tuple[float, ...] = (0.02, 0.05, 0.10)
BIT_WIDTHS: tuple[int, ...] = (1, 2, 4)
SUPPORT_PATTERNS: tuple[str, ...] = ("even_spread", "random_uniform", "clustered_blocks")


def _pct(bits: float, total_bits: float) -> float:
    return 100.0 * float(bits) / float(total_bits) if total_bits > 0 else 0.0


def _support_indices(d: int, k: int, pattern: str) -> np.ndarray:
    """Deterministic sorted unique support indices for one representative pattern."""
    if pattern == "even_spread":
        idx = np.rint(np.linspace(0, d - 1, k)).astype(np.int64)
    elif pattern == "random_uniform":
        rng = np.random.default_rng(13_000 + d * 17 + k)
        idx = np.sort(rng.choice(d, size=k, replace=False)).astype(np.int64)
    elif pattern == "clustered_blocks":
        blocks = 8
        base = k // blocks
        rem = k % blocks
        block_len = base + (1 if rem > 0 else 0)
        starts = np.linspace(16, d - 16 - block_len, blocks).astype(np.int64)
        parts = [
            np.arange(int(start), int(start) + base + (1 if i < rem else 0), dtype=np.int64)
            for i, start in enumerate(starts)
        ]
        idx = np.unique(np.concatenate(parts))
        if idx.size < k:
            candidates = np.setdiff1d(np.arange(d, dtype=np.int64), idx, assume_unique=True)
            extra = candidates[: k - idx.size]
            idx = np.sort(np.concatenate([idx, extra]))
    else:
        raise ValueError(f"unknown support pattern: {pattern}")
    if idx.size != k:
        raise ValueError(f"support size mismatch for {pattern}: {idx.size} != {k}")
    if not bool(np.all(idx[1:] > idx[:-1])):
        raise ValueError(f"support indices not strictly increasing for {pattern}")
    return idx


def _framing_breakdown(
    *,
    wire_bits: int,
    index_bits: int,
    value_bits: int,
    scale_bits: int,
    guard_bits: int,
    no_update_marker_bits: int,
    frame_bytes: int | None = None,
) -> dict[str, Any]:
    """Exact bit/byte framing ledger including TCP-framed HCP3 envelope overhead."""
    fb = int(math.ceil(wire_bits / 8.0)) if frame_bytes is None else int(frame_bytes)
    padding_bits = fb * 8 - int(wire_bits)
    envelope_header_bits = HCP3_ENVELOPE_HEADER_BITS
    tcp_prefix_bits = TCP_LENGTH_PREFIX_BITS
    total_tcp_bits = fb * 8 + envelope_header_bits + tcp_prefix_bits
    total_tcp_bytes = total_tcp_bits // 8
    assert (
        int(HEADER_BITS)
        + int(scale_bits)
        + int(guard_bits)
        + int(no_update_marker_bits)
        + int(index_bits)
        + int(value_bits)
        + int(padding_bits)
        + envelope_header_bits
        + tcp_prefix_bits
        == total_tcp_bits
    )
    return {
        "base_header_bits": int(HEADER_BITS),
        "base_header_bytes": int(FRAME_HEADER_BYTES),
        "scale_bits": int(scale_bits),
        "scale_bytes": int(scale_bits) // 8,
        "guard_bits": int(guard_bits),
        "guard_bytes": int(guard_bits) // 8,
        "no_update_marker_bits": int(no_update_marker_bits),
        "index_bits": int(index_bits),
        "value_bits": int(value_bits),
        "byte_padding_bits": int(padding_bits),
        "wire_bits_logical": int(wire_bits),
        "frame_bytes": int(fb),
        "crc32_bits": int(CRC32_BITS),
        "hcp3_envelope_header_bits": int(envelope_header_bits),
        "hcp3_envelope_non_crc_bits": int(HCP3_ENVELOPE_NON_CRC_BITS),
        "tcp_length_prefix_bits": int(tcp_prefix_bits),
        "hcp3_envelope_overhead_bits": int(envelope_header_bits + tcp_prefix_bits),
        "total_tcp_frame_bits": int(total_tcp_bits),
        "total_tcp_frame_bytes": int(total_tcp_bytes),
        "pct_of_total_tcp_frame": {
            "base_header": _pct(HEADER_BITS, total_tcp_bits),
            "scale": _pct(scale_bits, total_tcp_bits),
            "guard_scale": _pct(guard_bits, total_tcp_bits),
            "no_update_marker": _pct(no_update_marker_bits, total_tcp_bits),
            "index_bits": _pct(index_bits, total_tcp_bits),
            "value_bits": _pct(value_bits, total_tcp_bits),
            "byte_alignment_padding": _pct(padding_bits, total_tcp_bits),
            "crc32": _pct(CRC32_BITS, total_tcp_bits),
            "hcp3_envelope_header_total": _pct(envelope_header_bits, total_tcp_bits),
            "hcp3_envelope_non_crc": _pct(HCP3_ENVELOPE_NON_CRC_BITS, total_tcp_bits),
            "tcp_length_prefix": _pct(tcp_prefix_bits, total_tcp_bits),
            "hcp3_plus_tcp_envelope_total": _pct(
                envelope_header_bits + tcp_prefix_bits, total_tcp_bits
            ),
            "logical_wire_bits": _pct(wire_bits, total_tcp_bits),
        },
    }


def _audit_golden_vectors(goldens_path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    payload = json.loads(goldens_path.read_text(encoding="utf-8"))
    vectors = payload.get("vectors", [])
    if len(vectors) != 15:
        raise ValueError(f"expected 15 golden vectors, found {len(vectors)}")
    rows: list[dict[str, Any]] = []
    checks_passed = 0
    total_checks = 0
    for vec in vectors:
        frame = bytes.fromhex(vec["frame_hex"])
        d = int(vec["d"])
        k = int(vec["k"])
        b = int(vec["bit_width"])
        wire_bits = int(vec["wire_bits"])
        decoded = decode_payload(frame, expected_d=d)
        msg_type = int(decoded.header.message_type.value)
        index_mode = int(decoded.header.index_mode)
        is_no_update = msg_type == 2  # MessageType.NO_UPDATE

        sel_hex = vec.get("selected_indices_hex") or ""
        if sel_hex:
            sel = np.frombuffer(bytes.fromhex(sel_hex), dtype="<i4").astype(np.int64)
        else:
            sel = np.empty(0, dtype=np.int64)

        checks = {
            "frame_len_matches": len(frame) == int(vec["frame_len"]),
            "crc32_matches": (zlib.crc32(frame) & 0xFFFFFFFF) == int(vec["crc32"]),
            "decode_header_wire_bits_matches": int(decoded.header.wire_bits) == wire_bits,
            "frame_len_equals_ceil_wire_bytes": len(frame) == int(math.ceil(wire_bits / 8.0)),
        }
        if is_no_update:
            checks["wire_bits_equals_385"] = wire_bits == NO_UPDATE_WIRE_BITS
            checks["decoded_no_update_has_no_values"] = decoded.values is None
            scale_bits = 0
            guard_bits = 0
            index_bits = 0
            value_bits = 0
            marker_bits = 1
            gr_bits: int | None = None
            mask_bits: int | None = None
            explicit16_bits: int | None = None
            sparse_comparison_applicable = False
        else:
            scale_bits = SCALE_BITS * (2 if b == 2 else 1)
            guard_bits = GUARD_BITS if bool(vec.get("guard_triggered")) else 0
            value_bits = k * b
            index_bits = wire_bits - int(HEADER_BITS) - scale_bits - guard_bits - value_bits
            marker_bits = 0
            checks["index_bits_non_negative"] = index_bits >= 0
            if b == 2:
                checks["dual_scale_present"] = decoded.scale_b is not None
            if b == 1:
                checks["values_length_matches_d"] = (
                    decoded.values is not None and int(decoded.values.size) == d
                )
            sparse_comparison_applicable = 0 < k < d
            if sparse_comparison_applicable:
                checks["selected_indices_match_decoded"] = bool(
                    decoded.selected_indices is not None
                    and np.array_equal(np.asarray(decoded.selected_indices), sel)
                )
                gr_bits = int(golomb_rice_index_bits(sel, d))
                mask_bits = d
                explicit16_bits = 16 * k
                checks["wire_index_bits_match_codec_selection"] = index_bits == int(
                    min(gr_bits, mask_bits)
                )
            else:
                gr_bits = None
                mask_bits = d
                explicit16_bits = 16 * k
                checks["index_bits_zero_for_dense"] = index_bits == 0
        total_checks += len(checks)
        checks_passed += sum(1 for ok in checks.values() if ok)

        framing = _framing_breakdown(
            wire_bits=wire_bits,
            index_bits=index_bits,
            value_bits=value_bits,
            scale_bits=scale_bits,
            guard_bits=guard_bits,
            no_update_marker_bits=marker_bits,
            frame_bytes=len(frame),
        )
        if sparse_comparison_applicable and gr_bits is not None and mask_bits is not None:
            gr_vs_mask_pct = 100.0 * (mask_bits - gr_bits) / mask_bits
            gr_vs_explicit_pct = 100.0 * (16 * k - gr_bits) / (16 * k)
            codec_index_bits = index_bits
        else:
            gr_vs_mask_pct = None
            gr_vs_explicit_pct = None
            codec_index_bits = index_bits
        rows.append(
            {
                "id": str(vec["id"]),
                "kind": str(vec["kind"]),
                "arm_name": str(vec["arm_name"]),
                "message_type": msg_type,
                "bit_width": b,
                "d": d,
                "k": k,
                "guard_triggered": bool(vec.get("guard_triggered", False)),
                "valid_update": bool(vec["valid_update"]),
                "index_mode": index_mode,
                "wire_bits": wire_bits,
                "frame_bytes": len(frame),
                "frame_len_expected": int(vec["frame_len"]),
                "crc32_expected": int(vec["crc32"]),
                "crc32_actual": int(zlib.crc32(frame) & 0xFFFFFFFF),
                "decode_ok": True,
                "sparse_index_comparison_applicable": sparse_comparison_applicable,
                "golomb_rice_index_bits": gr_bits,
                "raw_bitmask_index_bits": mask_bits,
                "explicit_uint16_index_bits": explicit16_bits,
                "codec_selected_index_bits": int(codec_index_bits),
                "codec_selected_index_mode": (
                    "none" if is_no_update else ("dense" if k == d else ("golomb_rice" if index_mode == 1 else "raw_bitmask"))
                ),
                "gr_savings_vs_bitmask_bits": (
                    int(mask_bits - gr_bits)
                    if gr_bits is not None and mask_bits is not None
                    else None
                ),
                "gr_savings_vs_bitmask_pct": gr_vs_mask_pct,
                "gr_savings_vs_explicit_uint16_bits": (
                    int(16 * k - gr_bits) if gr_bits is not None else None
                ),
                "gr_savings_vs_explicit_uint16_pct": gr_vs_explicit_pct,
                "framing": framing,
                "checks": checks,
                "all_checks_passed": bool(all(checks.values())),
            }
        )
    summary = {
        "n_vectors": len(rows),
        "all_vectors_passed": all(r["all_checks_passed"] for r in rows),
        "checks_passed": checks_passed,
        "checks_total": total_checks,
        "sparse_vectors": sum(1 for r in rows if r["sparse_index_comparison_applicable"]),
        "bitmask_crossover_vectors": sum(
            1 for r in rows if r["codec_selected_index_mode"] == "raw_bitmask"
        ),
        "guard_vectors": sum(1 for r in rows if r["guard_triggered"]),
        "dense_vectors": sum(
            1 for r in rows if r["codec_selected_index_mode"] == "dense"
        ),
        "no_update_vectors": sum(
            1 for r in rows if r["codec_selected_index_mode"] == "none"
        ),
        "explicit_uint16_note": "All frozen model dimensions d <= 19238 < 65536, so 16-bit uint16 indices are exact.",
    }
    return rows, summary


def _payload_value_bits(k: int, b: int) -> int:
    return int(k) * int(b)


def _grid_framing_row(
    *, d: int, k: int, b: int, idx: np.ndarray, gr_bits: int, pattern: str, ratio: float
) -> dict[str, Any]:
    mask_bits = d
    explicit16_bits = 16 * k
    selected_idx_bits = int(min(gr_bits, mask_bits))
    extra_scale_bits = 32 if b == 2 else 0
    wire_bits = int(
        actual_sparse_wire_bits(idx, b, d, guard_triggered=False, extra_scale_bits=extra_scale_bits)
    )
    scale_bits = SCALE_BITS * (2 if b == 2 else 1)
    value_bits = _payload_value_bits(k, b)
    index_bits = wire_bits - int(HEADER_BITS) - scale_bits - value_bits
    assert index_bits == selected_idx_bits
    framing = _framing_breakdown(
        wire_bits=wire_bits,
        index_bits=index_bits,
        value_bits=value_bits,
        scale_bits=scale_bits,
        guard_bits=0,
        no_update_marker_bits=0,
    )
    return {
        "d": int(d),
        "k_ratio_requested": float(ratio),
        "k_over_d_actual": float(k) / float(d),
        "k": int(k),
        "support_pattern": pattern,
        "bit_width": int(b),
        "golomb_rice_index_bits": int(gr_bits),
        "raw_bitmask_index_bits": int(mask_bits),
        "explicit_uint16_index_bits": int(explicit16_bits),
        "codec_selected_index_bits": int(selected_idx_bits),
        "codec_selected_index_mode": "golomb_rice" if gr_bits <= mask_bits else "raw_bitmask",
        "gr_savings_vs_bitmask_bits": int(mask_bits - gr_bits),
        "gr_savings_vs_bitmask_pct": 100.0 * (mask_bits - gr_bits) / mask_bits,
        "gr_savings_vs_explicit_uint16_bits": int(explicit16_bits - gr_bits),
        "gr_savings_vs_explicit_uint16_pct": 100.0
        * (explicit16_bits - gr_bits)
        / explicit16_bits,
        "codec_selected_savings_vs_explicit_uint16_bits": int(
            explicit16_bits - selected_idx_bits
        ),
        "codec_selected_savings_vs_explicit_uint16_pct": 100.0
        * (explicit16_bits - selected_idx_bits)
        / explicit16_bits,
        "wire_bits": wire_bits,
        "framing": framing,
    }


def _analytical_grid() -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for d in DIMENSIONS:
        w_idx = int(index_bit_width(d))
        for ratio in SPARSE_RATIOS:
            k = max(1, int(round(ratio * d)))
            for b in BIT_WIDTHS:
                extra_scale_bits = 32 if b == 2 else 0
                # Controller upper-bound accounting: min(k * ceil(log2 d), d) + k*b.
                index_bound_bits = int(
                    payload_index_bits(k, b, d) - k * b
                )
                total_bound_bits = int(
                    total_wire_bits(k, b, d, guard_triggered=False) + extra_scale_bits
                )
                rows.append(
                    {
                        "d": int(d),
                        "index_bit_width_w_idx": w_idx,
                        "k_ratio_requested": float(ratio),
                        "k_over_d_actual": float(k) / float(d),
                        "k": int(k),
                        "bit_width": int(b),
                        "scale_bits": int(SCALE_BITS + extra_scale_bits),
                        "index_bound_bits_min_k_widx_d": index_bound_bits,
                        "value_bits": _payload_value_bits(k, b),
                        "raw_bitmask_bits": int(d),
                        "explicit_uint16_index_bits": int(16 * k),
                        "total_wire_bits_formula_bound": total_bound_bits,
                        "dense_wire_bits_if_applicable": int(
                            dense_wire_bits(b, d, extra_scale_bits=extra_scale_bits)
                        ),
                    }
                )
    return {
        "formulas": {
            "wire_bits_update_general": (
                "384 (header) + 32*(1 + [b==2] + [guard]) + index_bits + k*b; "
                "index_bits = 0 dense, Golomb-Rice delta-index bits if <= bitmask, else d-bit raw bitmask"
            ),
            "controller_index_bound": "min(k * ceil(log2(d)), d) + k*b",
            "golomb_rice_index_bits": (
                "sum(floor(delta_j / 2^p) + 1 + p), deltas=[i0, i1-i0-1, ...], "
                "p=floor(log2(0.69*d/k))"
            ),
            "raw_bitmask_index_bits": "d",
            "explicit_uint16_index_bits": "16*k (exact for d <= 65535)",
            "no_update_wire_bits": "384 + 1 marker bit = 385 (49 bytes with padding)",
            "frame_bytes": "ceil(wire_bits/8) with trailing zero padding",
            "tcp_framed_total_bytes": "4 (BE TCP length prefix) + 24 (HCP3 envelope header incl. CRC-32) + frame_bytes",
        },
        "dimensions": list(DIMENSIONS),
        "sparse_ratios": list(SPARSE_RATIOS),
        "bit_widths": list(BIT_WIDTHS),
        "rows": rows,
    }


def build_wire_overhead_report(goldens_path: Path = GOLDENS_PATH) -> dict[str, Any]:
    golden_rows, golden_summary = _audit_golden_vectors(goldens_path)
    analytical = _analytical_grid()

    representative_rows: list[dict[str, Any]] = []
    grid_rows: list[dict[str, Any]] = []
    for d in DIMENSIONS:
        for ratio in SPARSE_RATIOS:
            k = max(1, int(round(ratio * d)))
            for pattern in SUPPORT_PATTERNS:
                idx = _support_indices(d, k, pattern)
                gr_bits = int(golomb_rice_index_bits(idx, d))
                mask_bits = d
                explicit16_bits = 16 * k
                selected_idx_bits = int(min(gr_bits, mask_bits))
                representative_rows.append(
                    {
                        "d": int(d),
                        "k_ratio_requested": float(ratio),
                        "k_over_d_actual": float(k) / float(d),
                        "k": int(k),
                        "support_pattern": pattern,
                        "golomb_rice_index_bits": gr_bits,
                        "raw_bitmask_index_bits": int(mask_bits),
                        "explicit_uint16_index_bits": int(explicit16_bits),
                        "codec_selected_index_bits": selected_idx_bits,
                        "codec_selected_index_mode": (
                            "golomb_rice" if gr_bits <= mask_bits else "raw_bitmask"
                        ),
                        "gr_savings_vs_bitmask_bits": int(mask_bits - gr_bits),
                        "gr_savings_vs_bitmask_pct": 100.0 * (mask_bits - gr_bits) / mask_bits,
                        "gr_savings_vs_explicit_uint16_bits": int(explicit16_bits - gr_bits),
                        "gr_savings_vs_explicit_uint16_pct": 100.0
                        * (explicit16_bits - gr_bits)
                        / explicit16_bits,
                        "codec_selected_savings_vs_explicit_uint16_bits": int(
                            explicit16_bits - selected_idx_bits
                        ),
                        "codec_selected_savings_vs_explicit_uint16_pct": 100.0
                        * (explicit16_bits - selected_idx_bits)
                        / explicit16_bits,
                    }
                )
                for b in BIT_WIDTHS:
                    row = _grid_framing_row(
                        d=d, k=k, b=b, idx=idx, gr_bits=gr_bits, pattern=pattern, ratio=ratio
                    )
                    row["support_pattern"] = pattern
                    grid_rows.append(row)

    report = {
        "schema": REPORT_SCHEMA,
        "goldens_path": "tests/golden/codec_goldens.json",
        "constants": {
            "base_header_bits": HEADER_BITS,
            "base_header_bytes": FRAME_HEADER_BYTES,
            "scale_bits_1b_4b": SCALE_BITS,
            "dual_scale_bits_2b": 2 * SCALE_BITS,
            "guard_scale_bits": GUARD_BITS,
            "crc32_bits": CRC32_BITS,
            "hcp3_envelope_header_bytes": HCP3_ENVELOPE_HEADER_BYTES,
            "tcp_length_prefix_bytes": TCP_LENGTH_PREFIX_BYTES,
            "no_update_wire_bits": NO_UPDATE_WIRE_BITS,
        },
        "transport_naming_note": (
            "The audit brief refers to the TCP envelope as 'HCP2'; this repository implements the "
            "frozen 24-byte 'HCP3' outer envelope (magic 0x48435033, kind, format, flags, round, "
            "replay, payload_len, CRC-32) behind a 4-byte big-endian TCP length prefix. CRC-32 is "
            "carried inside the 24-byte envelope header (4 bytes), not inside the 48-byte codec header."
        ),
        "golden_vectors": golden_rows,
        "golden_vector_summary": golden_summary,
        "analytical_grid": analytical,
        "representative_supports": representative_rows,
        "representative_support_framing_grid": grid_rows,
        "summary": {
            "golden_vectors_passed": f"{golden_summary['n_vectors']}/{golden_summary['n_vectors']}"
            if golden_summary["all_vectors_passed"]
            else "FAILED",
            "golden_check_assertions": f"{golden_summary['checks_passed']}/{golden_summary['checks_total']}",
            "grid_rows": len(grid_rows),
            "representative_support_rows": len(representative_rows),
            "all_roundtrip_checks_passed": golden_summary["all_vectors_passed"],
            "min_gr_saving_vs_explicit_uint16_pct": min(
                r["gr_savings_vs_explicit_uint16_pct"] for r in representative_rows
            ),
            "max_gr_saving_vs_explicit_uint16_pct": max(
                r["gr_savings_vs_explicit_uint16_pct"] for r in representative_rows
            ),
            "min_gr_saving_vs_bitmask_pct": min(
                r["gr_savings_vs_bitmask_pct"] for r in representative_rows
            ),
            "max_gr_saving_vs_bitmask_pct": max(
                r["gr_savings_vs_bitmask_pct"] for r in representative_rows
            ),
        },
    }
    return report


def render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Protocol v7 Wire Overhead & Golomb-Rice Savings Audit",
        "",
        f"- **Zero-training audit:** {report['summary']['golden_vectors_passed']} frozen golden "
        f"codec vectors verified ({report['summary']['golden_check_assertions']} assertions); "
        f"{len(report['representative_supports'])} representative supports × 3 bit-widths = "
        f"{report['summary']['grid_rows']} exact framing rows.",
        "- **Codec constants:** 384-bit (48 B) base header; 32-bit (4 B) `scale_a` for 1b/4b or "
        "64-bit (8 B) dual scales for 2b; optional 32-bit (4 B) guard scale; CRC-32 inside the "
        "24-byte `HCP3` envelope header; 4-byte big-endian TCP length prefix.",
        "- **Transport naming note:** The audit brief calls the TCP envelope `HCP2`; this repository "
        "implements the frozen 24-byte `HCP3` envelope behind a 4-byte BE TCP length prefix. "
        "CRC-32 is part of the 24-byte `HCP3` envelope header, not the 48-byte codec header.",
        "",
        "## 1. Exact Wire-Bit Formulas",
        "",
        "| Component | Formula |",
        "|---|---|",
    ]
    for name, formula in report["analytical_grid"]["formulas"].items():
        lines.append(f"| `{name}` | {formula} |")

    lines.extend(
        [
            "",
            "## 2. Golden Vector Audit (`15` Frozen Vectors)",
            "",
            "| Vector | Kind / Arm | `b` | `d` | `k` | Mode | Wire bits | Frame B | GR bits | Mask `d` | Explicit `16k` | GR save vs Mask | GR save vs `16k` | TCP total B | Checks |",
            "|---|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for r in report["golden_vectors"]:
        gr = "-" if r["golomb_rice_index_bits"] is None else str(r["golomb_rice_index_bits"])
        mask = "-" if r["raw_bitmask_index_bits"] is None else str(r["raw_bitmask_index_bits"])
        exp = (
            "-"
            if r["explicit_uint16_index_bits"] is None
            else str(r["explicit_uint16_index_bits"])
        )
        gr_mask = (
            "-"
            if r["gr_savings_vs_bitmask_pct"] is None
            else f"{r['gr_savings_vs_bitmask_pct']:+.2f}%"
        )
        gr_exp = (
            "-"
            if r["gr_savings_vs_explicit_uint16_pct"] is None
            else f"{r['gr_savings_vs_explicit_uint16_pct']:+.2f}%"
        )
        ok = "PASS" if r["all_checks_passed"] else "FAIL"
        lines.append(
            f"| `{r['id']}` | {r['kind']} / `{r['arm_name']}` | {r['bit_width']} | {r['d']} | "
            f"{r['k']} | {r['codec_selected_index_mode']} | {r['wire_bits']} | "
            f"{r['frame_bytes']} | {gr} | {mask} | {exp} | {gr_mask} | {gr_exp} | "
            f"{r['framing']['total_tcp_frame_bytes']} | {ok} |"
        )

    lines.extend(
        [
            "",
            "### Golden Vector Framing Breakdown (Exact % of TCP-Framed `HCP3` Total)",
            "",
            "| Vector | Base Header % | Scale % | Guard % | Marker % | Index % | Values % | Padding % | CRC-32 % | Envelope Header % | TCP Prefix % | Envelope Total % | Total TCP B |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in report["golden_vectors"]:
        p = r["framing"]["pct_of_total_tcp_frame"]
        lines.append(
            f"| `{r['id']}` | {p['base_header']:.3f}% | {p['scale']:.3f}% | "
            f"{p['guard_scale']:.3f}% | {p['no_update_marker']:.3f}% | "
            f"{p['index_bits']:.3f}% | {p['value_bits']:.3f}% | "
            f"{p['byte_alignment_padding']:.3f}% | {p['crc32']:.3f}% | "
            f"{p['hcp3_envelope_header_total']:.3f}% | {p['tcp_length_prefix']:.3f}% | "
            f"{p['hcp3_plus_tcp_envelope_total']:.3f}% | "
            f"{r['framing']['total_tcp_frame_bytes']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Representative Sparse Supports: Golomb-Rice vs. Bitmask vs. Explicit `uint16`",
            "",
            "| `d` | `k/d` | Support | `k` | GR index bits | Raw Mask (`d`) | Explicit `16k` | Codec-selected bits | Codec mode | GR save vs Mask | GR save vs `16k` |",
            "|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---:|",
        ]
    )
    for r in report["representative_supports"]:
        lines.append(
            f"| {r['d']} | {r['k_ratio_requested']:.2f} | {r['support_pattern']} | {r['k']} | "
            f"{r['golomb_rice_index_bits']} | {r['raw_bitmask_index_bits']} | "
            f"{r['explicit_uint16_index_bits']} | {r['codec_selected_index_bits']} | "
            f"{r['codec_selected_index_mode']} | {r['gr_savings_vs_bitmask_pct']:+.2f}% | "
            f"{r['gr_savings_vs_explicit_uint16_pct']:+.2f}% |"
        )

    lines.extend(
        [
            "",
            "## 4. Representative Exact Framing Grid (`random_uniform` Supports, All Bit-Widths)",
            "",
            "| `d` | `k/d` | `b` | `k` | Codec index bits | Total wire bits | Frame B | Base Header % | Scale % | Index % | Values % | Padding % | CRC-32 % | Envelope Header % | TCP Prefix % | TCP Total B |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for r in report["representative_support_framing_grid"]:
        if r["support_pattern"] != "random_uniform":
            continue
        p = r["framing"]["pct_of_total_tcp_frame"]
        lines.append(
            f"| {r['d']} | {r['k_ratio_requested']:.2f} | {r['bit_width']} | {r['k']} | "
            f"{r['codec_selected_index_bits']} | {r['wire_bits']} | {r['framing']['frame_bytes']} | "
            f"{p['base_header']:.2f}% | {p['scale']:.2f}% | {p['index_bits']:.2f}% | "
            f"{p['value_bits']:.2f}% | {p['byte_alignment_padding']:.2f}% | {p['crc32']:.2f}% | "
            f"{p['hcp3_envelope_header_total']:.2f}% | {p['tcp_length_prefix']:.2f}% | "
            f"{r['framing']['total_tcp_frame_bytes']} |"
        )

    lines.extend(
        [
            "",
            "### Grid Summary",
            "",
            f"- **Exact rows in JSON:** {report['summary']['grid_rows']} framing rows across "
            f"`3` dimensions × `3` `k/d` ratios × `3` support patterns × `3` bit-widths.",
            f"- **Golomb-Rice saving vs. explicit `uint16` list:** "
            f"`{report['summary']['min_gr_saving_vs_explicit_uint16_pct']:.2f}%` to "
            f"`{report['summary']['max_gr_saving_vs_explicit_uint16_pct']:.2f}%`.",
            f"- **Golomb-Rice saving vs. raw `d`-bit mask:** "
            f"`{report['summary']['min_gr_saving_vs_bitmask_pct']:.2f}%` to "
            f"`{report['summary']['max_gr_saving_vs_bitmask_pct']:.2f}%` "
            "(the codec falls back to the raw `d`-bit mask whenever Golomb-Rice exceeds `d` bits, as exercised by golden vector `v14_wisdm_bitmask_crossover`).",
            "- **Note:** For `2b` frames the exact `scale` column is 8 bytes (dual `scale_a` + `scale_b`); for `1b`/`4b` it is 4 bytes. A triggered `alpha_guard` adds 4 bytes (covered by golden vector `v15_edge_guard_alpha`).",
        ]
    )
    return "\n".join(lines) + "\n"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Exact Protocol v7 wire overhead audit")
    parser.add_argument("--goldens", default=str(GOLDENS_PATH))
    parser.add_argument("--out-md", default=str(OUT_MD))
    parser.add_argument("--out-json", default=str(OUT_JSON))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report = build_wire_overhead_report(Path(args.goldens))
    out_md = Path(args.out_md)
    out_json = Path(args.out_json)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text(render_markdown(report), encoding="utf-8")
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"Wrote {out_md.relative_to(ROOT_DIR) if out_md.is_relative_to(ROOT_DIR) else out_md} "
        f"and {out_json.relative_to(ROOT_DIR) if out_json.is_relative_to(ROOT_DIR) else out_json}"
    )


if __name__ == "__main__":
    main()
