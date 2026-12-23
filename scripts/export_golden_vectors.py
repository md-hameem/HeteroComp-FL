"""Export frozen Stage P1 golden vectors for host Python/C11 parity.

Outputs under ``tests/golden``:
  * ``model_manifests.json``       parameter/shape layouts for both MLPs and DSCNN1D
  * ``codec_goldens.json``         15 bounded codec/controller vectors with hex float32
  * ``c11_codec_manifest.tsv``     flat TSV consumed by ``csrc/tests/test_golden_parity.c``
  * ``mlp_step_goldens.json``      batch-32 single-step SGD fixtures for both MLPs
  * ``c11_mlp_manifest.tsv``       flat TSV consumed by ``csrc/tests/test_golden_parity.c``
  * ``fixtures/*.bin``             little-endian raw fixture bytes

The script is deterministic and safe to rerun from the repository root.
"""

from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from heterocomp.compression.unified import UnifiedRDController  # noqa: E402
from heterocomp.compression.wire_bits import (  # noqa: E402
    actual_sparse_wire_bits,
    decode_payload,
    encode_no_update,
    encode_payload,
    golomb_rice_index_bits,
)
from heterocomp.models.cnn1d import DSCNN1D, count_parameters  # noqa: E402
from heterocomp.models.mlp import EdgeIIoTMLP, UCIHarMLP  # noqa: E402
from heterocomp.types import NoUpdateReason  # noqa: E402

GOLDEN_DIR = ROOT / "tests" / "golden"
FIXTURE_DIR = GOLDEN_DIR / "fixtures"
LAMBDA_RD = 32.0
DELTA_MIN = 0.05
CLIP_PERCENTILE = 99.9
STALENESS_DECAY = 0.9
SPARSE_BITS = (1, 2, 4)
SPARSE_RATIOS = (0.02, 0.05, 0.10, 0.25)
MLP_CONFIG: dict[str, dict[str, Any]] = {
    "uci_har": {
        "model": "UCIHarMLP",
        "input_dim": 561,
        "h1": 32,
        "h2": 32,
        "num_classes": 6,
        "lr": 0.02,
        "momentum": 0.9,
        "weight_decay": 0.0005,
    },
    "edge_iiot": {
        "model": "EdgeIIoTMLP",
        "input_dim": 46,
        "h1": 128,
        "h2": 64,
        "num_classes": 15,
        "lr": 0.05,
        "momentum": 0.9,
        "weight_decay": 0.0005,
    },
}

_CHECK_ONLY = False
_CHECK_MISMATCHES: list[str] = []


def _emit_bytes(path: Path, raw: bytes) -> None:
    if _CHECK_ONLY:
        if not path.is_file() or path.read_bytes() != raw:
            _CHECK_MISMATCHES.append(path.relative_to(ROOT).as_posix())
        return
    path.write_bytes(raw)


def _emit_text(path: Path, text: str) -> None:
    _emit_bytes(path, text.encode("utf-8"))


def _f32(values: Any) -> np.ndarray:
    return np.asarray(values, dtype=np.float32).reshape(-1)


def _write_f32(path: Path, values: np.ndarray) -> str:
    arr = _f32(values)
    raw = arr.astype("<f4", copy=False).tobytes()
    _emit_bytes(path, raw)
    return arr.tobytes().hex()


def _write_i64(path: Path, values: np.ndarray) -> str:
    arr = np.asarray(values, dtype=np.int64).reshape(-1)
    raw = arr.astype("<i8", copy=False).tobytes()
    _emit_bytes(path, raw)
    return arr.tobytes().hex()


def _write_bytes(path: Path, raw: bytes) -> None:
    _emit_bytes(path, raw)


def _manifest_layout(model: nn.Module) -> dict[str, Any]:
    offset = 0
    params: list[dict[str, Any]] = []
    for name, tensor in model.named_parameters():
        n = int(tensor.numel())
        params.append(
            {
                "name": name,
                "shape": [int(v) for v in tensor.shape],
                "offset": offset,
                "numel": n,
            }
        )
        offset += n
    return {"parameter_count": offset, "parameters": params}


def _model_manifests() -> dict[str, Any]:
    uci = _manifest_layout(UCIHarMLP())
    edge = _manifest_layout(EdgeIIoTMLP())
    dscnn = DSCNN1D()
    assert uci["parameter_count"] == 19_238
    assert edge["parameter_count"] == 15_247
    assert count_parameters(dscnn) == 11_218
    return {
        "schema": "heterocomp_model_manifests_v1",
        "uci_har_mlp": {
            "arch": "UCIHarMLP",
            "dims": [561, 32, 32, 6],
            **uci,
        },
        "edge_iiot_mlp": {
            "arch": "EdgeIIoTMLP",
            "dims": [46, 128, 64, 15],
            **edge,
        },
        "wisdm_dscnn1d_codec_only": {
            "arch": "DSCNN1D",
            "parameter_count": 11_218,
            "codec_only": True,
            "note": "Shape manifest only; CNN training is outside Stage P1.",
        },
    }


def _scenario(seed: int, d: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return (
        rng.normal(0.0, 0.02, size=d).astype(np.float32),
        rng.normal(0.0, 0.01, size=d).astype(np.float32),
    )


def _codec_cases() -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []

    def add(
        name: str,
        *,
        d: int,
        g: np.ndarray,
        e: np.ndarray,
        budget: int,
        round_id: int,
        client_id: int,
        samples: int,
        lambda_rd: float = LAMBDA_RD,
        delta_min: float = DELTA_MIN,
        infeasible_reason: NoUpdateReason | None = None,
    ) -> None:
        cases.append(
            {
                "name": name,
                "kind": "controller",
                "d": d,
                "gradient": _f32(g),
                "residual": _f32(e),
                "budget": int(budget),
                "round_id": round_id,
                "client_id": client_id,
                "sample_count": samples,
                "lambda_rd": float(lambda_rd),
                "delta_min": float(delta_min),
                "infeasible_reason": infeasible_reason,
            }
        )

    # 1. Smooth UCI residual under an unrestricted dense budget, high RD penalty.
    d = 19_238
    g, e = _scenario(101, d)
    add("uci_smooth_rd", d=d, g=g, e=e, budget=200_000, round_id=1, client_id=1, samples=32)

    # 2. Flat constant residual with exact sign symmetry.
    g2 = np.full(d, 0.25, dtype=np.float32)
    g2[1::2] = -0.25
    add(
        "uci_flat_sign",
        d=d,
        g=g2,
        e=np.zeros(d, dtype=np.float32),
        budget=100_000,
        round_id=2,
        client_id=2,
        samples=17,
    )

    # 3. Edge heavy-tailed single spike: Dual-Init 2-bit stays unclipped.
    d = 15_247
    g3 = np.full(d, 0.002, dtype=np.float32)
    g3[::3] = -0.002
    g3[7_777] = 95.0
    add(
        "edge_single_spike_2b",
        d=d,
        g=g3,
        e=np.zeros(d, dtype=np.float32),
        budget=200_000,
        round_id=3,
        client_id=3,
        samples=8,
        lambda_rd=0.0,
    )

    # 4. Edge heavy-tailed mixture where 4-bit clipping/calibration is rate-optimal.
    g4, e4 = _scenario(404, d)
    g4[:20] *= 40.0
    g4[10_000:] *= 8.0
    add(
        "edge_heavy_4b",
        d=d,
        g=g4,
        e=e4,
        budget=12_000,
        round_id=4,
        client_id=4,
        samples=64,
    )

    # 5. Deep fade: budget > 416 but no one-coordinate arm fits -> contraction abstain.
    d = 11_218
    g5, e5 = _scenario(505, d)
    add(
        "wisdm_deep_fade_no_update",
        d=d,
        g=g5,
        e=e5,
        budget=420,
        round_id=5,
        client_id=5,
        samples=3,
    )

    # 6. Exact zero residual.
    add(
        "wisdm_zero_residual",
        d=d,
        g=np.zeros(d, dtype=np.float32),
        e=np.zeros(d, dtype=np.float32),
        budget=50_000,
        round_id=6,
        client_id=6,
        samples=0,
    )

    # 7. Subnormal residuals whose squared norm underflows below eps=1e-12.
    g7 = np.full(d, np.float32(1e-25), dtype=np.float32)
    g7[::2] = np.float32(-1e-25)
    e7 = np.full(d, np.float32(1e-39), dtype=np.float32)
    add(
        "wisdm_subnormal_zero_norm",
        d=d,
        g=g7,
        e=e7,
        budget=50_000,
        round_id=7,
        client_id=7,
        samples=1,
    )

    # 8. Tiny but representable residuals (scale > 1e-12) exercising non-zero codes.
    g8 = np.full(d, 1e-7, dtype=np.float32)
    g8[::3] = np.float32(-2e-7)
    g8[::7] = np.float32(5e-7)
    add(
        "wisdm_tiny_values",
        d=d,
        g=g8,
        e=np.zeros(d, dtype=np.float32),
        budget=60_000,
        round_id=8,
        client_id=8,
        samples=2,
        lambda_rd=2.0,
    )

    # 9. Exact magnitude ties: deterministic (|v| desc, index asc) Top-k ordering.
    d = 19_238
    g9 = np.where(np.arange(d) % 2 == 0, 1.0, -1.0).astype(np.float32)
    add(
        "uci_exact_magnitude_ties",
        d=d,
        g=g9,
        e=np.zeros(d, dtype=np.float32),
        budget=8_000,
        round_id=9,
        client_id=9,
        samples=5,
        lambda_rd=8.0,
    )

    # 10. Budget-capped k fallback on UCI (k < 0.02d).
    g10, e10 = _scenario(1010, d)
    g10[::997] *= 12.0
    add(
        "uci_budget_capped_k",
        d=d,
        g=g10,
        e=e10,
        budget=4_000,
        round_id=10,
        client_id=10,
        samples=12,
        lambda_rd=8.0,
    )

    # 11. Sparse 1-bit dominated by a few large coordinates, Golomb-Rice index mode.
    d = 15_247
    g11 = np.zeros(d, dtype=np.float32)
    spread = np.linspace(20, d - 20, 30, dtype=np.int64)
    g11[spread] = np.where(np.arange(spread.size) % 2 == 0, 3.0, -3.0).astype(np.float32)
    add(
        "edge_sparse_spikes_1b",
        d=d,
        g=g11,
        e=np.zeros(d, dtype=np.float32),
        budget=1_250,
        round_id=11,
        client_id=11,
        samples=4,
        lambda_rd=5.0,
    )

    # 12. Dense 2-bit smooth Edge vector (explicit scale_b metadata on the wire).
    g12, e12 = _scenario(1212, d)
    add(
        "edge_smooth_dense_2b",
        d=d,
        g=g12,
        e=e12,
        budget=200_000,
        round_id=12,
        client_id=12,
        samples=16,
        lambda_rd=0.0,
    )

    # 13. Energy-infeasible budget preserves caller's infeasible reason.
    d = 11_218
    g13, e13 = _scenario(1313, d)
    add(
        "wisdm_energy_infeasible",
        d=d,
        g=g13,
        e=e13,
        budget=416,
        round_id=13,
        client_id=13,
        samples=6,
        infeasible_reason=NoUpdateReason.ENERGY_EXCEEDED,
    )

    return cases


def _build_mlp_goldens() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    torch.manual_seed(13)
    torch.use_deterministic_algorithms(True, warn_only=True)
    payload: dict[str, Any] = {"schema": "heterocomp_mlp_step_goldens_v1", "models": {}}
    rows: list[dict[str, Any]] = []
    for idx, (dataset, cfg) in enumerate(MLP_CONFIG.items()):
        model: nn.Module
        if dataset == "uci_har":
            model = UCIHarMLP(in_features=561, num_classes=6, hidden_dims=(32, 32))
        else:
            model = EdgeIIoTMLP(in_features=46, num_classes=15)
        in_dim = int(cfg["input_dim"])
        n_classes = int(cfg["num_classes"])
        batch = 32
        rng = np.random.default_rng(7000 + idx)
        x_np = rng.normal(0.0, 1.0, size=(batch, in_dim)).astype(np.float32)
        y_np = rng.integers(0, n_classes, size=(batch,), dtype=np.int64)
        d = sum(int(p.numel()) for p in model.parameters())
        w_np = rng.normal(0.0, 0.05, size=(d,)).astype(np.float32)
        offset = 0
        with torch.no_grad():
            for p in model.parameters():
                n = int(p.numel())
                p.copy_(torch.from_numpy(w_np[offset : offset + n]).reshape_as(p))
                offset += n
        x_t = torch.from_numpy(x_np)
        y_t = torch.from_numpy(y_np)
        opt = torch.optim.SGD(
            model.parameters(),
            lr=float(cfg["lr"]),
            momentum=float(cfg["momentum"]),
            weight_decay=float(cfg["weight_decay"]),
        )
        opt.zero_grad()
        loss_fn = nn.CrossEntropyLoss()
        loss_t = loss_fn(model(x_t), y_t)
        loss_t.backward()
        grad_parts = []
        for p in model.parameters():
            if p.grad is None:
                raise RuntimeError(f"missing gradient for {dataset}")
            grad_parts.append(
                p.grad.detach().reshape(-1).cpu().numpy().astype(np.float32, copy=True)
            )
        grad_np = np.concatenate(grad_parts).astype(np.float32, copy=False)
        opt.step()
        w_next_np = np.concatenate(
            [p.detach().reshape(-1).cpu().numpy().astype(np.float32, copy=True) for p in model.parameters()]
        ).astype(np.float32, copy=False)
        base = FIXTURE_DIR
        prefix = f"mlp_{dataset}"
        _write_f32(base / f"{prefix}_x.bin", x_np.reshape(-1))
        _write_i64(base / f"{prefix}_y.bin", y_np)
        _write_f32(base / f"{prefix}_w_init.bin", w_np)
        _write_f32(base / f"{prefix}_grad.bin", grad_np)
        _write_f32(base / f"{prefix}_w_next.bin", w_next_np)
        record = {
            "name": f"{dataset}_single_step",
            "dataset": dataset,
            "model": cfg["model"],
            "dims": [in_dim, int(cfg["h1"]), int(cfg["h2"]), n_classes],
            "batch": batch,
            "d": d,
            "lr": float(cfg["lr"]),
            "momentum": float(cfg["momentum"]),
            "weight_decay": float(cfg["weight_decay"]),
            "loss": float(loss_t.item()),
            "w_init_hex": w_np.tobytes().hex(),
            "grad_hex": grad_np.tobytes().hex(),
            "w_next_hex": w_next_np.tobytes().hex(),
            "x_hex": x_np.reshape(-1).tobytes().hex(),
            "y_hex": y_np.astype("<i8", copy=False).tobytes().hex(),
            "fixtures": {
                "x": f"fixtures/{prefix}_x.bin",
                "y": f"fixtures/{prefix}_y.bin",
                "w_init": f"fixtures/{prefix}_w_init.bin",
                "grad": f"fixtures/{prefix}_grad.bin",
                "w_next": f"fixtures/{prefix}_w_next.bin",
            },
        }
        payload["models"][dataset] = record
        rows.append(record)
    return payload, rows

def _codec_direct_case() -> dict[str, Any]:
    """Direct sparse bitmask fixture where Golomb-Rice is larger than d bits."""
    d = 11_218
    k = 3_800
    idx = np.round(np.linspace(0, d - 1, k)).astype(np.int64)
    assert np.all(idx[1:] > idx[:-1])
    gr_bits = golomb_rice_index_bits(idx, d)
    assert gr_bits > d, (gr_bits, d)
    rng = np.random.default_rng(1515)
    vals = np.where(rng.random(k) >= 0.5, 0.75, -0.75).astype(np.float32)
    full = np.zeros(d, dtype=np.float32)
    full[idx] = vals
    return {
        "name": "wisdm_bitmask_crossover",
        "kind": "direct_codec",
        "d": d,
        "gradient": full,
        "residual": np.zeros(d, dtype=np.float32),
        "budget": int(actual_sparse_wire_bits(idx, 1, d)),
        "round_id": 15,
        "client_id": 15,
        "sample_count": 11,
        "arm_name": "sp_1b",
        "bit_width": 1,
        "k": k,
        "wire_bits": int(actual_sparse_wire_bits(idx, 1, d)),
        "scale_a": 0.75,
        "scale_b": None,
        "alpha_guard": None,
        "guard_triggered": False,
        "selected_indices": idx,
        "compressed_delta": full,
        "next_residual": full.astype(np.float32),
        "valid_update": True,
        "reason": None,
        "lambda_rd": LAMBDA_RD,
        "delta_min": DELTA_MIN,
        "infeasible_reason": None,
    }


def _codec_direct_guard_case() -> dict[str, Any]:
    """Direct guarded sparse 1-bit frame exercising alpha scaling on the wire."""
    d = 15_247
    k = 200
    idx = np.round(np.linspace(10, d - 10, k)).astype(np.int64)
    assert np.all(idx[1:] > idx[:-1])
    base = np.where(np.arange(k) % 2 == 0, 1.0, -1.0).astype(np.float32)
    alpha = 0.5
    compressed = np.zeros(d, dtype=np.float32)
    compressed[idx] = (base * np.float32(alpha)).astype(np.float32)
    wire_bits = int(
        actual_sparse_wire_bits(idx, 1, d, guard_triggered=True)
    )
    return {
        "name": "edge_guard_alpha",
        "kind": "direct_codec",
        "d": d,
        "gradient": compressed.copy(),
        "residual": np.zeros(d, dtype=np.float32),
        "budget": wire_bits,
        "round_id": 14,
        "client_id": 14,
        "sample_count": 9,
        "arm_name": "sp_1b",
        "bit_width": 1,
        "k": k,
        "wire_bits": wire_bits,
        "scale_a": 1.0,
        "scale_b": None,
        "alpha_guard": alpha,
        "guard_triggered": True,
        "selected_indices": idx,
        "compressed_delta": compressed,
        "next_residual": np.zeros(d, dtype=np.float32),
        "valid_update": True,
        "reason": None,
        "lambda_rd": LAMBDA_RD,
        "delta_min": DELTA_MIN,
        "infeasible_reason": None,
    }


def _materialize_controller_case(case: dict[str, Any]) -> dict[str, Any]:
    ctrl = UnifiedRDController(
        lambda_rd=float(case["lambda_rd"]),
        delta_min=float(case["delta_min"]),
        sparse_ratios=SPARSE_RATIOS,
        sparse_bits=SPARSE_BITS,
        clipping_percentile=CLIP_PERCENTILE,
        staleness_decay=STALENESS_DECAY,
    )
    g_t = torch.from_numpy(case["gradient"])
    e_t = torch.from_numpy(case["residual"])
    result, next_e = ctrl.compress(
        gradient=g_t,
        residual=e_t,
        total_bit_budget=int(case["budget"]),
        infeasible_reason=case["infeasible_reason"],
    )
    return {
        **case,
        "valid_update": bool(result.valid_update),
        "arm_name": result.arm_name,
        "bit_width": int(result.bit_width or 0),
        "k": int(result.k),
        "wire_bits": int(result.wire_bits),
        "scale_a": float(result.scale_a) if result.valid_update else None,
        "scale_b": float(result.scale_b) if result.scale_b is not None else None,
        "alpha_guard": float(result.alpha_guard) if result.alpha_guard is not None else None,
        "guard_triggered": bool(result.guard_triggered),
        "selected_indices": (
            np.asarray(result.selected_indices, dtype=np.int64).reshape(-1)
            if result.selected_indices is not None
            else None
        ),
        "compressed_delta": (
            _f32(result.compressed_delta.detach().numpy())
            if result.compressed_delta is not None
            else np.zeros(int(case["d"]), dtype=np.float32)
        ),
        "next_residual": _f32(next_e.detach().numpy()),
        "reason": result.reason_code.value if result.reason_code is not None else None,
    }


def _encode_case(item: dict[str, Any]) -> bytes:
    if not item["valid_update"]:
        reason = NoUpdateReason(item["reason"])
        return encode_no_update(
            round_id=int(item["round_id"]),
            client_id=int(item["client_id"]),
            sample_count=int(item["sample_count"]),
            reason=reason,
            d=int(item["d"]),
        )
    selected = item["selected_indices"]
    return encode_payload(
        item["compressed_delta"],
        round_id=int(item["round_id"]),
        client_id=int(item["client_id"]),
        sample_count=int(item["sample_count"]),
        d=int(item["d"]),
        k=int(item["k"]),
        bit_width=int(item["bit_width"]),
        arm_name=str(item["arm_name"]),
        wire_bits=int(item["wire_bits"]),
        scale_a=float(item["scale_a"]),
        scale_b=item["scale_b"],
        alpha_guard=item["alpha_guard"],
        guard_triggered=bool(item["guard_triggered"]),
        selected_indices=selected,
    )


_REASON_CODE = {
    NoUpdateReason.ENERGY_EXCEEDED: 1,
    NoUpdateReason.DEADLINE_EXCEEDED: 2,
    NoUpdateReason.CONTRACTION_INFEASIBLE: 3,
    NoUpdateReason.ZERO_RESIDUAL: 4,
}


def _fmt_float(value: float | None) -> str:
    return "none" if value is None else f"{float(value):.17g}"


def _build_codec_goldens() -> tuple[dict[str, Any], list[str], list[str]]:
    items = [_materialize_controller_case(c) for c in _codec_cases()]
    direct = _codec_direct_case()
    direct["k"] = int(direct["k"])
    direct["bit_width"] = int(direct["bit_width"])
    direct["wire_bits"] = int(direct["wire_bits"])
    direct["guard_triggered"] = bool(direct["guard_triggered"])
    direct["valid_update"] = True
    direct["compressed_delta"] = _f32(direct["compressed_delta"])
    direct["next_residual"] = _f32(direct["next_residual"])
    direct["selected_indices"] = np.asarray(direct["selected_indices"], dtype=np.int64)
    items.append(direct)
    guard_direct = _codec_direct_guard_case()
    guard_direct["compressed_delta"] = _f32(guard_direct["compressed_delta"])
    guard_direct["next_residual"] = _f32(guard_direct["next_residual"])
    guard_direct["selected_indices"] = np.asarray(
        guard_direct["selected_indices"], dtype=np.int64
    )
    items.append(guard_direct)
    assert len(items) == 15

    vectors_json: list[dict[str, Any]] = []
    tsv_rows: list[str] = []
    malformed_json: list[dict[str, Any]] = []
    tsv_malformed: list[str] = []
    coverage: dict[str, Any] = {
        "arms": sorted({str(i["arm_name"]) for i in items}),
        "bit_widths": sorted({int(i["bit_width"]) for i in items}),
        "dimensions": sorted({int(i["d"]) for i in items}),
        "index_modes": [],
        "reasons": sorted({str(i["reason"]) for i in items if i["reason"] is not None}),
    }

    for idx, item in enumerate(items, start=1):
        vec_id = f"v{idx:02d}_{item['name']}"
        d = int(item["d"])
        prefix = vec_id
        _write_f32(FIXTURE_DIR / f"{prefix}_grad.bin", item["gradient"])
        _write_f32(FIXTURE_DIR / f"{prefix}_resid.bin", item["residual"])
        frame = _encode_case(item)
        _write_bytes(FIXTURE_DIR / f"{prefix}_frame.bin", frame)
        crc = int(zlib.crc32(frame) & 0xFFFFFFFF)
        decoded = decode_payload(frame, expected_d=d)
        message_type = int(decoded.header.message_type.value)
        coverage["index_modes"].append(int(decoded.header.index_mode))
        if decoded.values is None:
            reconstructed = np.zeros(d, dtype=np.float32)
            has_values = 0
        else:
            reconstructed = _f32(decoded.values)
            has_values = 1
        _write_f32(FIXTURE_DIR / f"{prefix}_reconstructed.bin", reconstructed)
        _write_f32(FIXTURE_DIR / f"{prefix}_compressed.bin", item["compressed_delta"])
        _write_f32(FIXTURE_DIR / f"{prefix}_next_e.bin", item["next_residual"])
        if item["selected_indices"] is None:
            selected = np.empty(0, dtype=np.int32)
        else:
            selected = np.asarray(item["selected_indices"], dtype=np.int32).reshape(-1)
        _write_bytes(
            FIXTURE_DIR / f"{prefix}_selected.bin",
            selected.astype("<i4", copy=False).tobytes(),
        )
        reason_byte = _REASON_CODE[NoUpdateReason(str(item["reason"]))] if item["reason"] else 0
        vectors_json.append(
            {
                "id": vec_id,
                "name": item["name"],
                "kind": item["kind"],
                "d": d,
                "budget": int(item["budget"]),
                "round_id": int(item["round_id"]),
                "client_id": int(item["client_id"]),
                "sample_count": int(item["sample_count"]),
                "lambda_rd": float(item["lambda_rd"]),
                "delta_min": float(item["delta_min"]),
                "clipping_percentile": CLIP_PERCENTILE,
                "staleness_decay": STALENESS_DECAY,
                "valid_update": bool(item["valid_update"]),
                "arm_name": str(item["arm_name"]),
                "k": int(item["k"]),
                "bit_width": int(item["bit_width"]),
                "wire_bits": int(item["wire_bits"]),
                "scale_a": item["scale_a"],
                "scale_b": item["scale_b"],
                "alpha_guard": item["alpha_guard"],
                "guard_triggered": bool(item["guard_triggered"]),
                "reason": item["reason"],
                "reason_code": reason_byte,
                "message_type": message_type,
                "index_mode": int(decoded.header.index_mode),
                "crc32": crc,
                "frame_len": len(frame),
                "gradient_hex": item["gradient"].tobytes().hex(),
                "residual_hex": item["residual"].tobytes().hex(),
                "compressed_delta_hex": item["compressed_delta"].tobytes().hex(),
                "next_residual_hex": item["next_residual"].tobytes().hex(),
                "reconstructed_hex": reconstructed.tobytes().hex(),
                "selected_indices_hex": selected.astype("<i4", copy=False).tobytes().hex(),
                "frame_hex": frame.hex(),
                "fixtures": {
                    "gradient": f"fixtures/{prefix}_grad.bin",
                    "residual": f"fixtures/{prefix}_resid.bin",
                    "frame": f"fixtures/{prefix}_frame.bin",
                    "reconstructed": f"fixtures/{prefix}_reconstructed.bin",
                    "compressed": f"fixtures/{prefix}_compressed.bin",
                    "next_residual": f"fixtures/{prefix}_next_e.bin",
                    "selected": f"fixtures/{prefix}_selected.bin",
                },
            }
        )
        tsv_rows.append(
            "\t".join(
                [
                    vec_id,
                    str(item["kind"]),
                    str(d),
                    str(int(item["budget"])),
                    f"{float(item['lambda_rd']):.17g}",
                    f"{float(item['delta_min']):.17g}",
                    f"{CLIP_PERCENTILE:.17g}",
                    f"{STALENESS_DECAY:.17g}",
                    str(int(item["round_id"])),
                    str(int(item["client_id"])),
                    str(int(item["sample_count"])),
                    f"fixtures/{prefix}_grad.bin",
                    f"fixtures/{prefix}_resid.bin",
                    f"fixtures/{prefix}_frame.bin",
                    str(crc),
                    str(item["arm_name"]),
                    str(int(item["k"])),
                    str(int(item["bit_width"])),
                    str(int(item["wire_bits"])),
                    "1" if item["guard_triggered"] else "0",
                    _fmt_float(item["scale_a"]),
                    _fmt_float(item["scale_b"]),
                    _fmt_float(item["alpha_guard"]),
                    str(reason_byte),
                    str(message_type),
                    str(len(frame)),
                    str(has_values),
                    str(len(selected)),
                    f"fixtures/{prefix}_selected.bin",
                    f"fixtures/{prefix}_reconstructed.bin",
                    f"fixtures/{prefix}_compressed.bin",
                    f"fixtures/{prefix}_next_e.bin",
                ]
            )
        )

    # Malformed frames: truncated header, truncated payload, non-zero padding, bad CRC.
    base_item = next(i for i in items if i["valid_update"] and int(i["wire_bits"]) % 8 != 0)
    base_frame = _encode_case(base_item)
    base_crc = int(zlib.crc32(base_frame) & 0xFFFFFFFF)
    pad_byte = bytearray(base_frame)
    pad_byte[-1] |= 1
    bad_crc_frame = bytearray(base_frame)
    # Flip a low data byte while keeping all header/padding fields structurally valid.
    bad_crc_frame[-1] = (bad_crc_frame[-1] + 1) & 0xFF
    malformed_specs = [
        ("truncated_header", base_frame[:20], base_crc),
        ("truncated_payload", base_frame[:-1], base_crc),
        ("nonzero_padding", bytes(pad_byte), base_crc),
        ("bad_crc", bytes(bad_crc_frame), base_crc),
    ]
    for mid, (kind, raw, expected_crc) in enumerate(malformed_specs, start=1):
        m_id = f"m{mid:02d}_{kind}"
        _write_bytes(FIXTURE_DIR / f"{m_id}.bin", raw)
        malformed_json.append(
            {
                "id": m_id,
                "kind": kind,
                "frame_hex": raw.hex(),
                "crc32_expected": expected_crc,
                "actual_crc32": int(zlib.crc32(raw) & 0xFFFFFFFF),
                "fixture": f"fixtures/{m_id}.bin",
                "must_reject": True,
            }
        )
        tsv_malformed.append(
            "\t".join(
                [m_id, kind, f"fixtures/{m_id}.bin", str(expected_crc), str(len(raw))]
            )
        )

    coverage["count"] = len(items)
    coverage["valid_bit_exact_required"] = True
    coverage["malformed_count"] = len(malformed_json)
    payload: dict[str, Any] = {
        "schema": "heterocomp_codec_goldens_v1",
        "protocol_version": 1,
        "fixed_header_bits": 384,
        "base_reserve_bits": 416,
        "crc32": "IEEE-802.3 (zlib polynomial 0xEDB88320)",
        "coverage": coverage,
        "vectors": vectors_json,
        "malformed": malformed_json,
    }
    return payload, tsv_rows, tsv_malformed


def main() -> None:
    global _CHECK_ONLY
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="verify existing golden fixtures without overwriting them",
    )
    args = parser.parse_args()
    _CHECK_ONLY = bool(args.check)
    _CHECK_MISMATCHES.clear()
    if not _CHECK_ONLY:
        GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
        FIXTURE_DIR.mkdir(parents=True, exist_ok=True)

    manifests = _model_manifests()
    _emit_text(
        GOLDEN_DIR / "model_manifests.json",
        json.dumps(manifests, indent=2, sort_keys=True) + "\n",
    )

    codec_payload, codec_rows, malformed_rows = _build_codec_goldens()
    _emit_text(
        GOLDEN_DIR / "codec_goldens.json",
        json.dumps(codec_payload, indent=2, sort_keys=True) + "\n",
    )
    _emit_text(
        GOLDEN_DIR / "c11_codec_manifest.tsv",
        "\n".join(codec_rows) + "\n",
    )
    _emit_text(
        GOLDEN_DIR / "c11_malformed_manifest.tsv",
        "\n".join(malformed_rows) + "\n",
    )

    mlp_payload, mlp_rows = _build_mlp_goldens()
    _emit_text(
        GOLDEN_DIR / "mlp_step_goldens.json",
        json.dumps(mlp_payload, indent=2, sort_keys=True) + "\n",
    )
    mlp_tsv: list[str] = []
    for row in mlp_rows:
        dims = [int(v) for v in row["dims"]]
        fixtures = row["fixtures"]
        mlp_tsv.append(
            "\t".join(
                [
                    str(row["dataset"]),
                    str(row["model"]),
                    str(dims[0]),
                    str(dims[1]),
                    str(dims[2]),
                    str(dims[3]),
                    str(row["batch"]),
                    str(row["d"]),
                    f"{row['lr']:.17g}",
                    f"{row['momentum']:.17g}",
                    f"{row['weight_decay']:.17g}",
                    f"{row['loss']:.17g}",
                    str(fixtures["x"]),
                    str(fixtures["y"]),
                    str(fixtures["w_init"]),
                    str(fixtures["grad"]),
                    str(fixtures["w_next"]),
                ]
            )
        )
    _emit_text(
        GOLDEN_DIR / "c11_mlp_manifest.tsv",
        "\n".join(mlp_tsv) + "\n",
    )
    if _CHECK_ONLY and _CHECK_MISMATCHES:
        raise SystemExit(
            "golden fixture check failed; mismatched/missing:\n  "
            + "\n  ".join(_CHECK_MISMATCHES)
        )
    print(
        json.dumps(
            {
                "golden_dir": str(GOLDEN_DIR),
                "codec_vectors": len(codec_rows),
                "malformed_vectors": len(malformed_rows),
                "mlp_models": len(mlp_rows),
                "coverage": codec_payload["coverage"],
                "check_only": _CHECK_ONLY,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
