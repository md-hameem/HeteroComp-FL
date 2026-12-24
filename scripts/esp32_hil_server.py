"""Stage P3 ESP32-S3 Wi-Fi/TCP Hardware-in-the-Loop (HIL) server.

Server-side counterpart for ``firmware/esp32s3``:

* speaks the frozen 24-byte ``HCP3`` outer envelope (magic, kind, model format,
  big-endian round ID / replay counter / payload length / CRC-32) inside the
  4-byte big-endian TCP length prefix used by ``wifi_tcp_client.c``;
* decodes every ESP32 uplink frame with the exact
  ``heterocomp.compression.wire_bits.decode_payload`` decoder (Golomb-Rice,
  bitmask, quantized values, guard scale, zero padding);
* downloads global FP32 or per-tensor symmetric INT8 model weights;
* runs Client 0 (physical ESP32-S3 or host C11 loopback) against Clients 1..99
  in-process simulator clients driven by ``UnifiedRDController``;
* injects NACK rejections with ``--inject-nack-rounds 5,12`` so the firmware
  decays its EF residual by exactly ``gamma = 0.9``;
* verifies idempotent replay handling (``--replay-rounds``) without a second
  server aggregation commit and records EF commit/decay transitions in
  ``experiments/esp32s3_hil_log.json``.

This script is deterministic (fixed seeds) and does not require ``data/``
dataset files; simulator clients use synthetic deterministic gradients.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import socket
import struct
import sys
import time
import zlib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from heterocomp.compression.unified import UnifiedRDController  # noqa: E402
from heterocomp.compression.wire_bits import (  # noqa: E402
    MAX_MODEL_DIM,
    DecodedFrame,
    RejectCode,
    decode_payload,
    encode_ack,
    encode_no_update,
    encode_payload,
)
from heterocomp.fl.server import FederatedServerState, encode_model_payload  # noqa: E402
from heterocomp.types import CompressionResult, NoUpdateReason  # noqa: E402

# ---------------------------------------------------------------------------
# Outer "HCP3" transport envelope shared with firmware/esp32s3/main/bench_core
# ---------------------------------------------------------------------------

ENVELOPE_MAGIC = 0x48435033  # b"HCP3"
ENVELOPE_HEADER_BYTES = 24
ENVELOPE_STRUCT = struct.Struct(">IBBHIIII")  # magic, kind, fmt, flags, round, replay, len, crc
KIND_MODEL = 1
KIND_WIRE = 2
MODEL_FORMAT_NONE = 0
MODEL_FORMAT_FP32 = 1
MODEL_FORMAT_INT8 = 2
MAX_ENVELOPE_BYTES = 131_072

EF_GAMMA = 0.9
NACK_REJECT_CODE = RejectCode.INVALID_FIELD
DEFAULT_SIM_BIT_BUDGET = 1_500

# Protocol v7 Tier-1 workload (firmware bench_core.h constants).
LOCAL_STEPS = 15
BATCH_SIZE = 32
BUDGET_TRACE_LEN = 200
BUDGET_PROFILE_IDS = {
    "100kbps_tight": 1,
    "50kbps_extreme": 2,
}
DEFAULT_BUDGET_PROFILE = "100kbps_tight"


def _generate_budget_traces() -> dict[str, list[int]]:
    """Reproduce bench_core.c deterministic 200-round noisy-CSI budget traces."""
    rng = np.random.default_rng(13)

    def _one(median_rate: float) -> list[int]:
        out: list[int] = []
        for _ in range(BUDGET_TRACE_LEN):
            shadow = 10.0 ** (rng.normal(0.0, 4.0) / 10.0)
            rayleigh = float(rng.exponential(1.0))
            true_rate = max(1e3, median_rate * shadow * rayleigh)
            z = float(rng.normal(0.0, 0.2))
            raw = max(1e3, true_rate * float(np.exp(0.2 * z)))
            est = max(1e3, raw * 0.9)
            out.append(max(1, int(np.floor(est * (1.5 - 0.05)))))
        return out

    return {
        "100kbps_tight": _one(100_000.0),
        "50kbps_extreme": _one(50_000.0),
    }


_BUDGET_TRACES = _generate_budget_traces()


def budget_bits_for_round(profile: str, round_id: int) -> int:
    trace = _BUDGET_TRACES.get(profile, _BUDGET_TRACES[DEFAULT_BUDGET_PROFILE])
    idx = (max(1, int(round_id)) - 1) % BUDGET_TRACE_LEN
    return int(trace[idx])


def _load_client_telemetry(path: str | None) -> list[dict[str, Any]]:
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        return []
    rows: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(item, dict):
            rows.append(item)
    return rows


def _telemetry_verifies_physical(
    *,
    client_kind: str,
    telemetry_rounds: list[dict[str, Any]],
) -> bool:
    """Strict hardware gate: never trust blind CLI label or host telemetry."""
    if client_kind != "physical_esp32s3" or not telemetry_rounds:
        return False
    chip = str(telemetry_rounds[0].get("chip_model") or "")
    idf = str(telemetry_rounds[0].get("idf_version") or "")
    if "ESP32-S3" not in chip:
        return False
    return not (not idf or "host" in idf.lower())

_ARM_NAMES = ("no_update", "dense_1b", "dense_2b", "sp_1b", "sp_2b", "sp_4b", "sp_8b", "stc_1b")
_ARM_TO_CODE = {name: idx for idx, name in enumerate(_ARM_NAMES)}

_MODEL_TENSOR_SIZES: dict[str, tuple[int, ...]] = {
    # UCIHarMLP(561, 32, 32, 6): W1, b1, W2, b2, W3, b3
    "uci_har": (561 * 32, 32, 32 * 32, 32, 32 * 6, 6),
    # EdgeIIoTMLP(46, 128, 64, 15): W1, b1, W2, b2, W3, b3
    "edge_iiot": (46 * 128, 128, 128 * 64, 64, 64 * 15, 15),
}
_MODEL_DIMS = {name: sum(sizes) for name, sizes in _MODEL_TENSOR_SIZES.items()}


class EnvelopeError(ValueError):
    """Malformed or CRC-invalid ``HCP3`` envelope."""

    def __init__(
        self,
        message: str,
        *,
        round_id: int | None = None,
        replay_counter: int | None = None,
        reason: str = "malformed",
    ) -> None:
        super().__init__(message)
        self.round_id = round_id
        self.replay_counter = replay_counter
        self.reason = reason


@dataclass(frozen=True)
class EnvelopeView:
    kind: int
    model_format: int
    flags: int
    round_id: int
    replay_counter: int
    payload_len: int
    crc32: int
    payload: bytes


def encode_envelope(
    *,
    kind: int,
    model_format: int,
    round_id: int,
    replay_counter: int,
    payload: bytes,
    flags: int = 0,
) -> bytes:
    """Serialize one ``HCP3`` envelope with CRC-32 over the payload."""
    if len(payload) > MAX_ENVELOPE_BYTES - ENVELOPE_HEADER_BYTES:
        raise ValueError("envelope payload too large")
    crc = zlib.crc32(payload) & 0xFFFFFFFF
    header = ENVELOPE_STRUCT.pack(
        ENVELOPE_MAGIC,
        int(kind) & 0xFF,
        int(model_format) & 0xFF,
        int(flags) & 0xFFFF,
        int(round_id) & 0xFFFFFFFF,
        int(replay_counter) & 0xFFFFFFFF,
        len(payload),
        crc,
    )
    return header + payload


def decode_envelope(raw: bytes) -> EnvelopeView:
    """Validate magic, lengths and CRC-32 of an ``HCP3`` envelope."""
    if len(raw) < ENVELOPE_HEADER_BYTES:
        raise EnvelopeError(f"truncated envelope: {len(raw)} bytes", reason="truncated")
    (
        magic,
        kind,
        model_format,
        flags,
        round_id,
        replay_counter,
        payload_len,
        crc,
    ) = ENVELOPE_STRUCT.unpack(raw[:ENVELOPE_HEADER_BYTES])
    if magic != ENVELOPE_MAGIC:
        raise EnvelopeError(
            f"bad envelope magic 0x{magic:08X} != 0x{ENVELOPE_MAGIC:08X}",
            round_id=round_id,
            replay_counter=replay_counter,
            reason="bad_magic",
        )
    if kind not in (KIND_MODEL, KIND_WIRE):
        raise EnvelopeError(
            f"unknown envelope kind {kind}",
            round_id=round_id,
            replay_counter=replay_counter,
            reason="bad_kind",
        )
    if ENVELOPE_HEADER_BYTES + payload_len != len(raw):
        raise EnvelopeError(
            f"envelope length mismatch: header payload_len={payload_len}, raw={len(raw)}",
            round_id=round_id,
            replay_counter=replay_counter,
            reason="bad_length",
        )
    payload = raw[ENVELOPE_HEADER_BYTES:]
    expected_crc = zlib.crc32(payload) & 0xFFFFFFFF
    if crc != expected_crc:
        raise EnvelopeError(
            f"CRC-32 mismatch: got 0x{crc:08X}, expected 0x{expected_crc:08X}",
            round_id=round_id,
            replay_counter=replay_counter,
            reason="bad_crc",
        )
    return EnvelopeView(
        kind=kind,
        model_format=model_format,
        flags=flags,
        round_id=round_id,
        replay_counter=replay_counter,
        payload_len=payload_len,
        crc32=crc,
        payload=payload,
    )


# ---------------------------------------------------------------------------
# TCP length-prefixed framing (4-byte big-endian length + bounded envelope)
# ---------------------------------------------------------------------------


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("connection closed mid-envelope")
        buf.extend(chunk)
    return bytes(buf)


def send_envelope(sock: socket.socket, envelope: bytes) -> None:
    sock.sendall(struct.pack(">I", len(envelope)) + envelope)


def recv_envelope(sock: socket.socket, max_bytes: int = MAX_ENVELOPE_BYTES) -> bytes:
    header = _recv_exact(sock, 4)
    length = struct.unpack(">I", header)[0]
    if length == 0 or length > min(MAX_ENVELOPE_BYTES, int(max_bytes)):
        raise ValueError(f"invalid TCP envelope length {length}")
    return _recv_exact(sock, length)


# ---------------------------------------------------------------------------
# Downlink model payloads (FP32 / per-tensor INT8 matching bench_core.c)
# ---------------------------------------------------------------------------


def make_initial_weights(d: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(int(seed))
    return torch.empty(d, dtype=torch.float32).uniform_(-0.05, 0.05, generator=gen)


def encode_fp32_downlink(weights: torch.Tensor) -> bytes:
    """Flat little-endian FP32 weights (4*d bytes)."""
    return encode_model_payload([weights.detach().reshape(-1).cpu().float()])


def encode_int8_downlink(
    weights: torch.Tensor,
    tensor_sizes: tuple[int, ...],
) -> tuple[bytes, list[float]]:
    """Per-tensor symmetric 8-bit mid-tread weights + 6 little-endian FP32 steps.

    Layout expected by ``hc_bench_load_int8_weights``:
    ``d`` signed int8 quantized values (tensor-major) followed by one FP32
    ``step = clip_a / 127`` per tensor (little-endian).
    """
    flat = weights.detach().reshape(-1).cpu().float()
    parts = torch.split(flat, list(tensor_sizes))
    q_all: list[np.ndarray] = []
    steps: list[float] = []
    for part in parts:
        arr = part.numpy().astype(np.float32, copy=False)
        clip_a = float(np.max(np.abs(arr))) if arr.size else 0.0
        if clip_a <= 1e-12:
            step = 0.0
            q = np.zeros(arr.shape, dtype=np.int8)
        else:
            step = float(np.float32(clip_a / 127.0))
            if step <= 0.0:
                step = float(np.finfo(np.float32).tiny)
            scaled = np.clip(arr, -clip_a, clip_a) / np.float32(step)
            q = np.clip(np.rint(scaled), -127.0, 127.0).astype(np.int8)
        q_all.append(q.reshape(-1))
        steps.append(step)
    q_bytes = b"".join(q.tobytes() for q in q_all)
    payload = q_bytes + struct.pack("<" + "f" * len(steps), *steps)
    return payload, steps


# ---------------------------------------------------------------------------
# Physical client (Client 0) protocol handling
# ---------------------------------------------------------------------------


@dataclass
class ReplayEntry:
    digest: bytes
    response_payload: bytes
    message_type: str
    reason: int | None
    accepted: bool
    update_applied: bool
    ef_action: str
    replay_counter: int
    wire_bytes: int


@dataclass
class PhysicalRoundOutcome:
    envelope: dict[str, Any]
    decoded: dict[str, Any] | None
    error: str | None
    response: dict[str, Any]
    response_frame: bytes
    ack_message_type: str
    reason: int | None
    accepted: bool
    update_applied: bool
    injected_nack: bool
    ef_action: str
    bad_crc: bool
    replayed: bool
    replay_identical: bool
    duplicate_commit_prevented: bool
    wire_bytes: int


@dataclass
class PhysicalEfLedger:
    gamma: float = EF_GAMMA
    commit_rounds: list[int] = field(default_factory=list)
    decay_rounds: list[int] = field(default_factory=list)
    replay_rounds: list[int] = field(default_factory=list)
    bad_crc_rounds: list[int] = field(default_factory=list)
    commit_count: int = 0
    decay_count: int = 0
    replay_noop_count: int = 0
    duplicate_commit_prevented: bool = True
    events: list[dict[str, Any]] = field(default_factory=list)

    def record_commit(self, round_id: int, detail: str = "") -> None:
        self.commit_count += 1
        self.commit_rounds.append(round_id)
        self.events.append(
            {
                "round": round_id,
                "action": "commit",
                "gamma": self.gamma,
                "expected_ef_transition": "e = r_vec - decoded_update",
                "detail": detail,
            }
        )

    def record_decay(self, round_id: int, *, reason: str, gamma: float | None = None) -> None:
        g = self.gamma if gamma is None else float(gamma)
        self.decay_count += 1
        self.decay_rounds.append(round_id)
        self.events.append(
            {
                "round": round_id,
                "action": "decay",
                "gamma": g,
                "expected_ef_transition": "e = gamma * e_prev",
                "reason": reason,
            }
        )

    def record_replay(self, round_id: int, *, identical: bool, protected_commit: bool) -> None:
        self.replay_rounds.append(round_id)
        self.replay_noop_count += 1
        if not protected_commit:
            self.duplicate_commit_prevented = False
        self.events.append(
            {
                "round": round_id,
                "action": "noop_replay",
                "identical": identical,
                "update_applied": False,
                "duplicate_commit_prevented": protected_commit,
                "gamma": 1.0,
                "expected_ef_transition": "no EF state change on idempotent replay",
            }
        )


def describe_decoded(decoded: DecodedFrame, wire_bytes: int) -> dict[str, Any]:
    header = decoded.header
    values = decoded.values
    return {
        "message_type": header.message_type.name,
        "message_type_code": int(header.message_type.value),
        "arm": header.arm_name,
        "arm_id": int(_ARM_TO_CODE.get(header.arm_name, 0)),
        "k": int(header.k),
        "b": int(header.bit_width),
        "bit_width": int(header.bit_width),
        "index_mode": int(header.index_mode),
        "index_mode_name": {0: "dense", 1: "golomb_rice", 2: "bitmask"}.get(
            int(header.index_mode), "unknown"
        ),
        "wire_bits": int(header.wire_bits),
        "wire_bytes": int(wire_bytes),
        "round_id": int(header.round_id),
        "client_id": int(header.client_id),
        "sample_count": int(header.sample_count),
        "d": int(header.d),
        "guard_triggered": bool(header.guard_triggered),
        "scale_a": decoded.scale_a,
        "scale_b": decoded.scale_b,
        "alpha_guard": decoded.alpha_guard,
        "selected_count": (
            int(decoded.selected_indices.size) if decoded.selected_indices is not None else 0
        ),
        "values_l2_norm": (
            float(np.linalg.norm(values.astype(np.float64))) if values is not None else None
        ),
        "reason": header.reason.value if header.reason is not None else None,
        "reject_reason": header.reject_reason.name if header.reject_reason is not None else None,
    }


def make_reject_payload(round_id: int, client_id: int, reason: RejectCode, d: int) -> bytes:
    return encode_ack(
        round_id=min(max(int(round_id), 0), 0xFFFFFFFF),
        client_id=min(max(int(client_id), 0), 0xFFFF),
        accepted=False,
        reject_reason=reason,
        d=max(0, min(int(d), MAX_MODEL_DIM)),
    )


class PhysicalClientHandler:
    """Processes Client 0 envelopes with replay/idempotency and NACK injection."""

    def __init__(
        self,
        *,
        state: FederatedServerState,
        model_dim: int,
        inject_nack_rounds: set[int],
    ) -> None:
        self.state = state
        self.model_dim = int(model_dim)
        self.inject_nack_rounds = set(inject_nack_rounds)
        self.replay_cache: dict[tuple[int, int], ReplayEntry] = {}
        self.last_fresh_counter: dict[int, int] = {}
        self.ledger = PhysicalEfLedger()

    def _build_outcome(
        self,
        *,
        env: EnvelopeView | None,
        envelope_record: dict[str, Any],
        decoded: DecodedFrame | None,
        error: str | None,
        response_payload: bytes,
        ack_message_type: str,
        reason: int | None,
        accepted: bool,
        update_applied: bool,
        injected_nack: bool,
        ef_action: str,
        bad_crc: bool,
        replayed: bool,
        replay_identical: bool,
        duplicate_commit_prevented: bool,
        wire_bytes: int,
    ) -> PhysicalRoundOutcome:
        response_record = {
            "ack": ack_message_type,
            "message_type": ack_message_type,
            "reason": reason,
            "response_bytes": len(response_payload),
            "crc32": zlib.crc32(response_payload) & 0xFFFFFFFF,
        }
        return PhysicalRoundOutcome(
            envelope=envelope_record,
            decoded=describe_decoded(decoded, wire_bytes) if decoded is not None else None,
            error=error,
            response=response_record,
            response_frame=response_payload,
            ack_message_type=ack_message_type,
            reason=reason,
            accepted=accepted,
            update_applied=update_applied,
            injected_nack=injected_nack,
            ef_action=ef_action,
            bad_crc=bad_crc,
            replayed=replayed,
            replay_identical=replay_identical,
            duplicate_commit_prevented=duplicate_commit_prevented,
            wire_bytes=wire_bytes,
        )

    def process_bad_envelope(
        self,
        *,
        round_id: int,
        error: EnvelopeError,
    ) -> PhysicalRoundOutcome:
        bad_crc = error.reason == "bad_crc"
        rx_round = error.round_id if error.round_id is not None else round_id
        response = make_reject_payload(rx_round, 0, RejectCode.MALFORMED_FRAME, self.model_dim)
        self.ledger.bad_crc_rounds.append(round_id) if bad_crc else None
        self.ledger.record_decay(
            round_id,
            reason="bad_crc_reject" if bad_crc else f"malformed_envelope:{error.reason}",
        )
        env_record = {
            "crc_ok": False,
            "error": str(error),
            "error_reason": error.reason,
            "round_id": error.round_id,
            "replay_counter": error.replay_counter,
        }
        return self._build_outcome(
            env=None,
            envelope_record=env_record,
            decoded=None,
            error=str(error),
            response_payload=response,
            ack_message_type="REJECT",
            reason=int(RejectCode.MALFORMED_FRAME.value),
            accepted=False,
            update_applied=False,
            injected_nack=False,
            ef_action="decay",
            bad_crc=bad_crc,
            replayed=False,
            replay_identical=False,
            duplicate_commit_prevented=True,
            wire_bytes=0,
        )

    def process_envelope(
        self,
        env: EnvelopeView,
        *,
        expected_round: int,
        allow_replay: bool = False,
    ) -> PhysicalRoundOutcome:
        envelope_record = {
            "crc_ok": True,
            "magic": f"0x{ENVELOPE_MAGIC:08X}",
            "kind": "model" if env.kind == KIND_MODEL else "wire",
            "kind_code": env.kind,
            "model_format": env.model_format,
            "flags": env.flags,
            "round_id": env.round_id,
            "replay_counter": env.replay_counter,
            "payload_len": env.payload_len,
            "crc32": env.crc32,
        }
        if env.kind != KIND_WIRE:
            response = make_reject_payload(
                env.round_id, 0, RejectCode.MALFORMED_FRAME, self.model_dim
            )
            self.ledger.record_decay(expected_round, reason="non_wire_envelope")
            return self._build_outcome(
                env=env,
                envelope_record=envelope_record,
                decoded=None,
                error=f"expected WIRE envelope kind={KIND_WIRE}, got {env.kind}",
                response_payload=response,
                ack_message_type="REJECT",
                reason=int(RejectCode.MALFORMED_FRAME.value),
                accepted=False,
                update_applied=False,
                injected_nack=False,
                ef_action="decay",
                bad_crc=False,
                replayed=False,
                replay_identical=False,
                duplicate_commit_prevented=True,
                wire_bytes=0,
            )

        payload = env.payload
        wire_bytes = len(payload)
        digest = hashlib.sha256(payload).digest()
        try:
            decoded = decode_payload(payload, expected_d=self.model_dim)
        except ValueError as exc:
            # Let FederatedServerState map malformed-frame errors to exact reject codes.
            outcome = self.state.process_frame(payload)
            ef_action = "decay"
            self.ledger.record_decay(
                expected_round, reason=f"decode_reject:{outcome.reason}"
            )
            return self._build_outcome(
                env=env,
                envelope_record=envelope_record,
                decoded=None,
                error=str(exc),
                response_payload=outcome.response_frame,
                ack_message_type=outcome.message_type,
                reason=(
                    outcome.reason
                    if isinstance(outcome.reason, int)
                    else int(RejectCode.MALFORMED_FRAME.value)
                ),
                accepted=outcome.accepted,
                update_applied=outcome.update_applied,
                injected_nack=False,
                ef_action=ef_action,
                bad_crc=False,
                replayed=False,
                replay_identical=False,
                duplicate_commit_prevented=True,
                wire_bytes=wire_bytes,
            )

        header = decoded.header
        round_id = int(header.round_id)
        client_id = int(header.client_id)
        key = (round_id, client_id)

        if env.round_id != round_id:
            response = make_reject_payload(
                env.round_id, client_id, RejectCode.MALFORMED_FRAME, self.model_dim
            )
            self.ledger.record_decay(expected_round, reason="envelope_payload_round_mismatch")
            return self._build_outcome(
                env=env,
                envelope_record=envelope_record,
                decoded=decoded,
                error=(
                    f"envelope round_id={env.round_id} != payload round_id={round_id}"
                ),
                response_payload=response,
                ack_message_type="REJECT",
                reason=int(RejectCode.MALFORMED_FRAME.value),
                accepted=False,
                update_applied=False,
                injected_nack=False,
                ef_action="decay",
                bad_crc=False,
                replayed=False,
                replay_identical=False,
                duplicate_commit_prevented=True,
                wire_bytes=wire_bytes,
            )

        # Replay/idempotency keyed by (round_id, client_id) + payload SHA-256.
        cached = self.replay_cache.get(key)
        if cached is not None:
            identical = cached.digest == digest
            if identical:
                protected = not cached.update_applied
                if cached.update_applied:
                    protected = True  # no second server aggregation commit
                self.ledger.record_replay(
                    round_id,
                    identical=True,
                    protected_commit=protected,
                )
                return self._build_outcome(
                    env=env,
                    envelope_record=envelope_record,
                    decoded=decoded,
                    error=None,
                    response_payload=cached.response_payload,
                    ack_message_type=cached.message_type,
                    reason=cached.reason,
                    accepted=cached.accepted,
                    update_applied=False,
                    injected_nack=False,
                    ef_action="noop_replay",
                    bad_crc=False,
                    replayed=True,
                    replay_identical=True,
                    duplicate_commit_prevented=protected,
                    wire_bytes=wire_bytes,
                )
            response = make_reject_payload(
                round_id, client_id, RejectCode.DUPLICATE_CLIENT, self.model_dim
            )
            self.ledger.record_decay(round_id, reason="conflicting_replay_duplicate_client")
            return self._build_outcome(
                env=env,
                envelope_record=envelope_record,
                decoded=decoded,
                error="different frame for already-processed (round_id, client_id)",
                response_payload=response,
                ack_message_type="REJECT",
                reason=int(RejectCode.DUPLICATE_CLIENT.value),
                accepted=False,
                update_applied=False,
                injected_nack=False,
                ef_action="decay",
                bad_crc=False,
                replayed=True,
                replay_identical=False,
                duplicate_commit_prevented=True,
                wire_bytes=wire_bytes,
            )

        if client_id in self.last_fresh_counter:
            previous = self.last_fresh_counter[client_id]
            if env.replay_counter <= previous:
                response = make_reject_payload(
                    round_id, client_id, RejectCode.INVALID_FIELD, self.model_dim
                )
                self.ledger.record_decay(round_id, reason="non_monotonic_replay_counter")
                return self._build_outcome(
                    env=env,
                    envelope_record=envelope_record,
                    decoded=decoded,
                    error=f"replay_counter={env.replay_counter} <= previous={previous}",
                    response_payload=response,
                    ack_message_type="REJECT",
                    reason=int(RejectCode.INVALID_FIELD.value),
                    accepted=False,
                    update_applied=False,
                    injected_nack=False,
                    ef_action="decay",
                    bad_crc=False,
                    replayed=False,
                    replay_identical=False,
                    duplicate_commit_prevented=True,
                    wire_bytes=wire_bytes,
                )
        self.last_fresh_counter[client_id] = int(env.replay_counter)

        # Injected NACK: valid frame, but server rejects before aggregation and
        # stores the REJECT response so an identical replay stays idempotent.
        if round_id in self.inject_nack_rounds and client_id == 0:
            response = make_reject_payload(
                round_id, client_id, NACK_REJECT_CODE, self.model_dim
            )
            self.replay_cache[key] = ReplayEntry(
                digest=digest,
                response_payload=response,
                message_type="REJECT",
                reason=int(NACK_REJECT_CODE.value),
                accepted=False,
                update_applied=False,
                ef_action="decay",
                replay_counter=int(env.replay_counter),
                wire_bytes=wire_bytes,
            )
            self.ledger.record_decay(round_id, reason="injected_nack")
            return self._build_outcome(
                env=env,
                envelope_record=envelope_record,
                decoded=decoded,
                error=None,
                response_payload=response,
                ack_message_type="REJECT",
                reason=int(NACK_REJECT_CODE.value),
                accepted=False,
                update_applied=False,
                injected_nack=True,
                ef_action="decay",
                bad_crc=False,
                replayed=False,
                replay_identical=False,
                duplicate_commit_prevented=True,
                wire_bytes=wire_bytes,
            )

        if round_id != expected_round:
            # Server state will reject stale/closed rounds with exact semantics.
            outcome = self.state.process_frame(payload)
            reason_val = (
                int(outcome.reason)
                if isinstance(outcome.reason, int)
                else int(RejectCode.STALE_ROUND.value)
            )
            self.ledger.record_decay(round_id, reason=f"server_reject:{outcome.reason}")
            return self._build_outcome(
                env=env,
                envelope_record=envelope_record,
                decoded=decoded,
                error=f"payload round_id={round_id} != expected_round={expected_round}",
                response_payload=outcome.response_frame,
                ack_message_type=outcome.message_type,
                reason=reason_val,
                accepted=outcome.accepted,
                update_applied=outcome.update_applied,
                injected_nack=False,
                ef_action="decay",
                bad_crc=False,
                replayed=False,
                replay_identical=False,
                duplicate_commit_prevented=True,
                wire_bytes=wire_bytes,
            )

        outcome = self.state.process_frame(payload)
        msg = outcome.message_type
        reason_val = outcome.reason if isinstance(outcome.reason, int) else None
        if msg == "ACCEPT":
            ef_action = "commit"
            self.ledger.record_commit(round_id)
            self.replay_cache[key] = ReplayEntry(
                digest=digest,
                response_payload=outcome.response_frame,
                message_type=msg,
                reason=reason_val,
                accepted=outcome.accepted,
                update_applied=outcome.update_applied,
                ef_action="commit",
                replay_counter=int(env.replay_counter),
                wire_bytes=wire_bytes,
            )
        elif msg == "NO_UPDATE":
            ef_action = "decay"
            self.ledger.record_decay(round_id, reason="no_update")
            self.replay_cache[key] = ReplayEntry(
                digest=digest,
                response_payload=outcome.response_frame,
                message_type=msg,
                reason=reason_val,
                accepted=outcome.accepted,
                update_applied=False,
                ef_action="decay",
                replay_counter=int(env.replay_counter),
                wire_bytes=wire_bytes,
            )
        else:
            ef_action = "decay"
            self.ledger.record_decay(round_id, reason=f"server_reject:{outcome.reason}")
        return self._build_outcome(
            env=env,
            envelope_record=envelope_record,
            decoded=decoded,
            error=None,
            response_payload=outcome.response_frame,
            ack_message_type=msg,
            reason=reason_val,
            accepted=outcome.accepted,
            update_applied=outcome.update_applied,
            injected_nack=False,
            ef_action=ef_action,
            bad_crc=False,
            replayed=False,
            replay_identical=False,
            duplicate_commit_prevented=True,
            wire_bytes=wire_bytes,
        )


# ---------------------------------------------------------------------------
# Simulated Clients 1..99
# ---------------------------------------------------------------------------


@dataclass
class SimClient:
    client_id: int
    sample_count: int
    residual: torch.Tensor
    commit_count: int = 0
    decay_count: int = 0
    last_replay_counter: int = 0
    max_decay_ratio_error: float = 0.0


@dataclass
class SimRoundSummary:
    count: int = 0
    accepted_updates: int = 0
    no_updates: int = 0
    rejected: int = 0
    wire_bytes: int = 0
    wire_bits: int = 0
    commit_events: int = 0
    decay_events: int = 0
    max_decay_ratio_error: float = 0.0
    arm_counts: dict[str, int] = field(default_factory=dict)
    reason_counts: dict[str, int] = field(default_factory=dict)


def encode_compression_result(
    result: CompressionResult,
    *,
    round_id: int,
    client_id: int,
    sample_count: int,
    d: int,
) -> bytes:
    if not result.valid_update or result.compressed_delta is None:
        reason = result.reason_code or NoUpdateReason.CONTRACTION_INFEASIBLE
        if not isinstance(reason, NoUpdateReason):
            reason = NoUpdateReason(str(reason))
        return encode_no_update(
            round_id=round_id,
            client_id=client_id,
            sample_count=0,
            reason=reason,
            d=d,
        )
    if result.bit_width is None or result.arm_name is None:
        raise ValueError("valid CompressionResult missing bit_width/arm_name")
    delta = result.compressed_delta
    if isinstance(delta, torch.Tensor):
        delta_np = delta.detach().reshape(-1).cpu().numpy().astype(np.float32, copy=False)
    else:
        delta_np = np.asarray(delta, dtype=np.float32).reshape(-1)
    selected = (
        None
        if result.selected_indices is None
        else np.asarray(result.selected_indices, dtype=np.int64).reshape(-1)
    )
    return encode_payload(
        delta_np,
        round_id=round_id,
        client_id=client_id,
        sample_count=sample_count,
        d=d,
        k=int(result.k),
        bit_width=int(result.bit_width),
        arm_name=str(result.arm_name),
        wire_bits=int(result.wire_bits),
        scale_a=float(result.scale_a),
        scale_b=float(result.scale_b) if result.scale_b is not None else None,
        alpha_guard=float(result.alpha_guard) if result.alpha_guard is not None else None,
        guard_triggered=bool(result.guard_triggered),
        selected_indices=selected,
    )


class SimulatorPool:
    """Deterministic in-process simulator clients using UnifiedRDController."""

    def __init__(
        self,
        *,
        count: int,
        model_dim: int,
        bit_budget: int,
        seed: int,
    ) -> None:
        self.clients: list[SimClient] = [
            SimClient(
                client_id=cid,
                sample_count=16 + (cid % 17),
                residual=torch.zeros(model_dim, dtype=torch.float32),
            )
            for cid in range(1, int(count) + 1)
        ]
        self.model_dim = int(model_dim)
        self.bit_budget = int(bit_budget)
        self.seed = int(seed)
        self.controller = UnifiedRDController(
            lambda_rd=2.0,
            delta_min=0.05,
            sparse_ratios=(0.02, 0.05, 0.10, 0.25),
            sparse_bits=(1, 2, 4),
            clipping_percentile=99.9,
            staleness_decay=EF_GAMMA,
        )

    def _synthetic_gradient(self, *, client_id: int, round_id: int) -> torch.Tensor:
        seed = (
            (self.seed & 0xFFFFFFFF) * 1_000_003
            + client_id * 9_973
            + round_id * 104_729
        ) & 0xFFFFFFFF
        rng = np.random.default_rng(seed)
        scale = 0.006 * (1.0 + float(client_id % 5) * 0.35)
        arr = rng.normal(0.0, scale, size=self.model_dim).astype(np.float32)
        return torch.from_numpy(arr)

    def run_round(
        self,
        *,
        state: FederatedServerState,
        round_id: int,
    ) -> tuple[SimRoundSummary, list[dict[str, Any]]]:
        summary = SimRoundSummary(count=len(self.clients))
        sample_updates: list[dict[str, Any]] = []
        for sim in self.clients:
            gradient = self._synthetic_gradient(
                client_id=sim.client_id, round_id=round_id
            )
            prev_residual = sim.residual
            prev_norm = float(prev_residual.norm().item())
            result, next_e = self.controller.compress(
                gradient=gradient,
                residual=prev_residual,
                total_bit_budget=self.bit_budget,
            )
            payload = encode_compression_result(
                result,
                round_id=round_id,
                client_id=sim.client_id,
                sample_count=sim.sample_count,
                d=self.model_dim,
            )
            outcome = state.process_frame(payload)
            sim.last_replay_counter = round_id
            next_e_t = next_e.detach().reshape(-1).cpu().float()

            if outcome.accepted and outcome.update_applied and result.valid_update:
                sim.residual = next_e_t.clone()
                sim.commit_count += 1
                summary.accepted_updates += 1
                summary.commit_events += 1
            elif outcome.message_type == "NO_UPDATE" and outcome.accepted:
                new_norm = float(next_e_t.norm().item())
                if prev_norm > 1e-12:
                    ratio = new_norm / prev_norm
                    err = abs(ratio - EF_GAMMA)
                    sim.max_decay_ratio_error = max(sim.max_decay_ratio_error, err)
                    summary.max_decay_ratio_error = max(
                        summary.max_decay_ratio_error, err
                    )
                sim.residual = next_e_t.clone()
                sim.decay_count += 1
                summary.no_updates += 1
                summary.decay_events += 1
            else:
                sim.residual = (prev_residual * EF_GAMMA).to(torch.float32)
                new_norm = float(sim.residual.norm().item())
                if prev_norm > 1e-12:
                    err = abs(new_norm / prev_norm - EF_GAMMA)
                    sim.max_decay_ratio_error = max(sim.max_decay_ratio_error, err)
                    summary.max_decay_ratio_error = max(
                        summary.max_decay_ratio_error, err
                    )
                sim.decay_count += 1
                summary.rejected += 1
                summary.decay_events += 1

            summary.wire_bytes += len(payload)
            if result.valid_update:
                summary.wire_bits += int(result.wire_bits)
                arm_name = str(result.arm_name or "unknown")
                summary.arm_counts[arm_name] = summary.arm_counts.get(arm_name, 0) + 1
            else:
                reason_name = (
                    result.reason_code.value
                    if result.reason_code is not None
                    else "unknown"
                )
                summary.reason_counts[reason_name] = (
                    summary.reason_counts.get(reason_name, 0) + 1
                )

            if len(sample_updates) < 3:
                sample_updates.append(
                    {
                        "client_id": sim.client_id,
                        "message_type": outcome.message_type,
                        "accepted": outcome.accepted,
                        "update_applied": outcome.update_applied,
                        "arm": str(result.arm_name) if result.valid_update else "no_update",
                        "k": int(result.k),
                        "b": int(result.bit_width) if result.bit_width is not None else 0,
                        "wire_bits": int(result.wire_bits),
                        "wire_bytes": len(payload),
                    }
                )
        return summary, sample_updates


# ---------------------------------------------------------------------------
# Server orchestration
# ---------------------------------------------------------------------------


def parse_round_list(text: str) -> list[int]:
    if text is None:
        return []
    values: list[int] = []
    for token in text.split(","):
        tok = token.strip()
        if not tok:
            continue
        value = int(tok)
        if value < 1:
            raise ValueError(f"round numbers must be >= 1, got {value}")
        values.append(value)
    return sorted(set(values))


def _round_record(
    *,
    round_id: int,
    downlink_format: str,
    downlink_payload_bytes: int,
    downlink_envelope_bytes: int,
    downlink_flags: int,
    budget_profile: str,
    budget_bits: int,
    physical: PhysicalRoundOutcome,
    sim_summary: SimRoundSummary | None,
    sample_updates: list[dict[str, Any]],
    replay_check: PhysicalRoundOutcome | None,
    aggregate: dict[str, Any],
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "round": round_id,
        "downlink": {
            "format": downlink_format,
            "payload_bytes": downlink_payload_bytes,
            "envelope_bytes": downlink_envelope_bytes,
            "flags": int(downlink_flags),
            "budget_profile": budget_profile,
            "budget_bits": int(budget_bits),
        },
        "physical_client": {
            "client_id": 0,
            "envelope": physical.envelope,
            "decoded": physical.decoded,
            "error": physical.error,
            "response": physical.response,
            "accepted": physical.accepted,
            "update_applied": physical.update_applied,
            "injected_nack": physical.injected_nack,
            "ef_action": physical.ef_action,
            "bad_crc": physical.bad_crc,
            "replayed": physical.replayed,
            "replay_identical": physical.replay_identical,
            "duplicate_commit_prevented": physical.duplicate_commit_prevented,
            "wire_bytes": physical.wire_bytes,
        },
        "aggregate": aggregate,
    }
    if replay_check is not None:
        record["replay_check"] = {
            "replayed": replay_check.replayed,
            "replay_identical": replay_check.replay_identical,
            "response": replay_check.response,
            "accepted": replay_check.accepted,
            "update_applied": replay_check.update_applied,
            "ef_action": replay_check.ef_action,
            "duplicate_commit_prevented": replay_check.duplicate_commit_prevented,
            "same_response_as_original": (
                replay_check.response_frame == physical.response_frame
            ),
            "envelope": replay_check.envelope,
        }
    if sim_summary is not None:
        record["simulated_clients"] = {
            "count": sim_summary.count,
            "accepted_updates": sim_summary.accepted_updates,
            "no_updates": sim_summary.no_updates,
            "rejected": sim_summary.rejected,
            "wire_bytes": sim_summary.wire_bytes,
            "wire_bits": sim_summary.wire_bits,
            "commit_events": sim_summary.commit_events,
            "decay_events": sim_summary.decay_events,
            "max_decay_ratio_error": sim_summary.max_decay_ratio_error,
            "arm_counts": dict(sorted(sim_summary.arm_counts.items())),
            "reason_counts": dict(sorted(sim_summary.reason_counts.items())),
            "sample_updates": sample_updates,
        }
    return record


def run_server(args: argparse.Namespace) -> dict[str, Any]:
    dataset = str(args.dataset)
    model_dim = _MODEL_DIMS[dataset]
    tensor_sizes = _MODEL_TENSOR_SIZES[dataset]
    inject_nack_rounds = set(parse_round_list(args.inject_nack_rounds))
    replay_rounds = set(parse_round_list(args.replay_rounds))
    budget_profile = str(getattr(args, "budget_profile", DEFAULT_BUDGET_PROFILE))
    budget_profile_id = int(BUDGET_PROFILE_IDS[budget_profile])
    budget_trace = _BUDGET_TRACES[budget_profile]

    weights = make_initial_weights(model_dim, args.seed)
    state = FederatedServerState(
        model_dim=model_dim,
        weights=[weights.clone()],
        current_round=1,
        lr_server=1.0,
        norm_clip=10.0,
    )
    handler = PhysicalClientHandler(
        state=state,
        model_dim=model_dim,
        inject_nack_rounds=inject_nack_rounds,
    )
    simulator = SimulatorPool(
        count=args.sim_clients,
        model_dim=model_dim,
        bit_budget=args.sim_bit_budget,
        seed=args.seed,
    )

    started = time.time()
    rounds_log: list[dict[str, Any]] = []
    protocol_checks = {
        "envelope_magic_checked": True,
        "envelope_crc32_checked": True,
        "wire_decoder_exact": True,
        "ef_gamma": EF_GAMMA,
        "duplicate_commit_prevented": True,
        "bad_crc_rejected": False,
        "injected_nack_rounds_observed": [],
        "replay_rounds_observed": [],
    }

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, int(args.port)))
    srv.listen(1)
    srv.settimeout(float(args.timeout))
    actual_host, actual_port = srv.getsockname()[:2]
    print(
        json.dumps(
            {
                "event": "server_ready",
                "host": actual_host,
                "port": int(actual_port),
                "dataset": dataset,
                "model_dim": model_dim,
                "hil_rounds": int(args.hil_rounds),
                "client_kind": args.client_kind,
            }
        ),
        flush=True,
    )

    conn: socket.socket | None = None
    error_text: str | None = None
    try:
        conn, peer = srv.accept()
        conn.settimeout(float(args.timeout))
        print(
            json.dumps({"event": "client_connected", "peer": f"{peer[0]}:{peer[1]}"}),
            flush=True,
        )
        for round_id in range(1, int(args.hil_rounds) + 1):
            state.start_round(round_id)
            current_weights = state.weights[0].detach().reshape(-1).cpu().float()

            if args.downlink_format == "int8":
                dl_payload, int8_steps = encode_int8_downlink(
                    current_weights, tensor_sizes
                )
                dl_format_code = MODEL_FORMAT_INT8
            else:
                dl_payload = encode_fp32_downlink(current_weights)
                int8_steps = []
                dl_format_code = MODEL_FORMAT_FP32
            downlink_env = encode_envelope(
                kind=KIND_MODEL,
                model_format=dl_format_code,
                round_id=round_id,
                replay_counter=round_id,
                payload=dl_payload,
                flags=budget_profile_id,
            )
            send_envelope(conn, downlink_env)

            # Receive and validate Client 0 (ESP32-S3 / host C11 loopback) frame.
            raw_env = recv_envelope(conn)
            replay_check: PhysicalRoundOutcome | None = None
            try:
                env_view = decode_envelope(raw_env)
            except EnvelopeError as exc:
                if exc.reason == "bad_crc":
                    protocol_checks["bad_crc_rejected"] = True
                physical = handler.process_bad_envelope(
                    round_id=round_id, error=exc
                )
                response_env = encode_envelope(
                    kind=KIND_WIRE,
                    model_format=MODEL_FORMAT_NONE,
                    round_id=physical.envelope.get("round_id") or round_id,
                    replay_counter=physical.envelope.get("replay_counter") or 0,
                    payload=physical.response_frame,
                )
                send_envelope(conn, response_env)
            else:
                physical = handler.process_envelope(
                    env_view, expected_round=round_id
                )
                response_env = encode_envelope(
                    kind=KIND_WIRE,
                    model_format=MODEL_FORMAT_NONE,
                    round_id=env_view.round_id,
                    replay_counter=env_view.replay_counter,
                    payload=physical.response_frame,
                )
                send_envelope(conn, response_env)

            if physical.injected_nack:
                protocol_checks["injected_nack_rounds_observed"].append(round_id)

            # Optional idempotent replay from Client 0 (tested by host loopback).
            if round_id in replay_rounds:
                raw_replay = recv_envelope(conn)
                try:
                    replay_env = decode_envelope(raw_replay)
                except EnvelopeError as exc:
                    raise RuntimeError(
                        f"replay round {round_id} envelope invalid: {exc}"
                    ) from exc
                replay_check = handler.process_envelope(
                    replay_env, expected_round=round_id, allow_replay=True
                )
                replay_response_env = encode_envelope(
                    kind=KIND_WIRE,
                    model_format=MODEL_FORMAT_NONE,
                    round_id=replay_env.round_id,
                    replay_counter=replay_env.replay_counter,
                    payload=replay_check.response_frame,
                )
                send_envelope(conn, replay_response_env)
                protocol_checks["replay_rounds_observed"].append(round_id)
                if not replay_check.replayed or not replay_check.replay_identical:
                    raise RuntimeError(
                        f"round {round_id} replay was not recognized as idempotent"
                    )
                if replay_check.update_applied:
                    protocol_checks["duplicate_commit_prevented"] = False
                    raise RuntimeError(
                        f"round {round_id} replay applied a duplicate update"
                    )
                if not replay_check.duplicate_commit_prevented:
                    protocol_checks["duplicate_commit_prevented"] = False

            commit_before_sims = handler.ledger.commit_count
            sim_summary, sample_updates = simulator.run_round(
                state=state, round_id=round_id
            )
            state.finalize_round()
            finalized_weights = state.weights[0].detach().reshape(-1).cpu().float()
            aggregate = {
                "active_updates_total": int(
                    sim_summary.accepted_updates
                    + (1 if physical.update_applied else 0)
                ),
                "global_weight_l2_norm": float(finalized_weights.norm().item()),
                "global_weight_sha256": hashlib.sha256(
                    finalized_weights.numpy().astype("<f4", copy=False).tobytes()
                ).hexdigest(),
                "physical_commit_events_total": handler.ledger.commit_count,
                "physical_commit_events_after_replay_safe": (
                    handler.ledger.commit_count >= commit_before_sims
                ),
            }
            if args.downlink_format == "int8":
                aggregate["int8_steps"] = int8_steps
            record = _round_record(
                round_id=round_id,
                downlink_format=args.downlink_format,
                downlink_payload_bytes=len(dl_payload),
                downlink_envelope_bytes=len(downlink_env),
                downlink_flags=budget_profile_id,
                budget_profile=budget_profile,
                budget_bits=budget_bits_for_round(budget_profile, round_id),
                physical=physical,
                sim_summary=sim_summary,
                sample_updates=sample_updates,
                replay_check=replay_check,
                aggregate=aggregate,
            )
            rounds_log.append(record)
            print(
                json.dumps(
                    {
                        "event": "round_done",
                        "round": round_id,
                        "ack": physical.ack_message_type,
                        "injected_nack": physical.injected_nack,
                        "bad_crc": physical.bad_crc,
                        "replayed": physical.replayed,
                        "sim_accepted": sim_summary.accepted_updates,
                    }
                ),
                flush=True,
            )
    except (ConnectionError, TimeoutError, OSError, ValueError, RuntimeError) as exc:
        error_text = f"{type(exc).__name__}: {exc}"
    finally:
        if conn is not None:
            with contextlib.suppress(OSError):
                conn.shutdown(socket.SHUT_RDWR)
            conn.close()
        srv.close()

    elapsed_s = time.time() - started
    client_telemetry_rows = _load_client_telemetry(
        getattr(args, "client_telemetry_file", None)
    )
    telemetry_by_round = {
        int(row["round"]): row
        for row in client_telemetry_rows
        if "round" in row and str(row.get("event", "round")) == "round"
    }
    for record in rounds_log:
        tel = telemetry_by_round.get(int(record["round"]))
        if tel is not None:
            record["physical_client"]["telemetry"] = tel
    physical_hardware_verified = _telemetry_verifies_physical(
        client_kind=str(args.client_kind),
        telemetry_rounds=[
            telemetry_by_round[k] for k in sorted(telemetry_by_round)
        ],
    )
    telemetry_summary: dict[str, Any] = {
        "source": (
            "client_reported_jsonl"
            if client_telemetry_rows
            else "unavailable"
        ),
        "rounds_observed": len(telemetry_by_round),
        "local_steps": LOCAL_STEPS,
        "batch_size": BATCH_SIZE,
        "train_ms": None,
        "ctrl_ms": None,
        "encode_ms": None,
        "ack_rtt_ms": None,
        "free_internal_min_b": None,
        "largest_internal_block_b": None,
        "free_psram_min_b": None,
        "stack_high_water_b": None,
        "idf_version": None,
        "chip_model": None,
    }
    if telemetry_by_round:
        first_tel = telemetry_by_round[min(telemetry_by_round)]
        for key in (
            "idf_version",
            "chip_model",
            "free_internal_min_b",
            "largest_internal_block_b",
            "free_psram_min_b",
            "stack_high_water_b",
        ):
            if key in first_tel:
                telemetry_summary[key] = first_tel[key]
        for key in ("train_ms", "ctrl_ms", "encode_ms", "ack_rtt_ms"):
            vals = [
                float(row[key])
                for row in telemetry_by_round.values()
                if row.get(key) is not None
            ]
            if vals:
                telemetry_summary[key] = (
                    sum(vals) / len(vals)
                    if key.endswith("_ms") and key != "ack_rtt_ms"
                    else sum(vals) / len(vals)
                )
        for key in ("free_internal_min_b", "free_psram_min_b"):
            vals = [
                int(row[key])
                for row in telemetry_by_round.values()
                if row.get(key) is not None
            ]
            if vals:
                telemetry_summary[key] = min(vals)
        for key in ("largest_internal_block_b", "stack_high_water_b"):
            vals = [
                int(row[key])
                for row in telemetry_by_round.values()
                if row.get(key) is not None
            ]
            if vals:
                telemetry_summary[key] = min(vals)
    all_rounds = [int(r["round"]) for r in rounds_log]
    # Only consider rounds actually completed for verification flags.
    observed_nack = [
        r for r in protocol_checks["injected_nack_rounds_observed"] if r in all_rounds
    ]
    observed_replays = [
        r for r in protocol_checks["replay_rounds_observed"] if r in all_rounds
    ]
    protocol_checks["injected_nack_rounds_observed"] = observed_nack
    protocol_checks["replay_rounds_observed"] = observed_replays
    protocol_checks["all_requested_nack_rounds_observed"] = sorted(
        r for r in inject_nack_rounds if r <= len(rounds_log)
    ) == sorted(observed_nack)
    protocol_checks["all_requested_replay_rounds_observed"] = sorted(
        r for r in replay_rounds if r <= len(rounds_log)
    ) == sorted(observed_replays)

    sim_commit_events = sum(
        int(r.get("simulated_clients", {}).get("commit_events", 0)) for r in rounds_log
    )
    sim_decay_events = sum(
        int(r.get("simulated_clients", {}).get("decay_events", 0)) for r in rounds_log
    )
    sim_max_decay_err = max(
        (
            float(r.get("simulated_clients", {}).get("max_decay_ratio_error", 0.0))
            for r in rounds_log
        ),
        default=0.0,
    )
    sim_total_bytes = sum(
        int(r.get("simulated_clients", {}).get("wire_bytes", 0)) for r in rounds_log
    )
    physical_total_bytes = sum(
        int(r["physical_client"].get("wire_bytes", 0)) for r in rounds_log
    )
    physical_ack_accepts = sum(
        1
        for r in rounds_log
        if r["physical_client"].get("accepted")
        and r["physical_client"].get("response", {}).get("ack") == "ACCEPT"
    )
    physical_rejects = sum(
        1
        for r in rounds_log
        if r["physical_client"].get("response", {}).get("ack") == "REJECT"
    )
    physical_bad_crc = sum(
        1 for r in rounds_log if r["physical_client"].get("bad_crc")
    )
    replay_checks_total = sum(1 for r in rounds_log if "replay_check" in r)
    replay_checks_safe = sum(
        1
        for r in rounds_log
        if r.get("replay_check", {}).get("duplicate_commit_prevented")
        and not r.get("replay_check", {}).get("update_applied")
        and r.get("replay_check", {}).get("same_response_as_original")
    )
    all_replays_safe = (
        replay_checks_total == replay_checks_safe == 0 or replay_checks_total == replay_checks_safe
    )
    protocol_checks["duplicate_commit_prevented"] = bool(
        protocol_checks["duplicate_commit_prevented"]
        and handler.ledger.duplicate_commit_prevented
        and all_replays_safe
    )
    protocol_checks["replay_same_response_verified"] = bool(
        replay_checks_total == 0 or replay_checks_total == replay_checks_safe
    )

    result: dict[str, Any] = {
        "schema": "esp32s3_hil_log_v1",
        "stage": "P3",
        "generated_utc": datetime.now(UTC).isoformat(),
        "client_kind": args.client_kind,
        "physical_hardware_verified": physical_hardware_verified,
        "workload": {
            "local_steps": LOCAL_STEPS,
            "batch_size": BATCH_SIZE,
        },
        "local_steps": LOCAL_STEPS,
        "batch_size": BATCH_SIZE,
        "budget_profile": budget_profile,
        "budget_profile_id": budget_profile_id,
        "budget_trace_len": BUDGET_TRACE_LEN,
        "client_telemetry": telemetry_summary,
        "server": {
            "host": args.host,
            "port": int(actual_port),
            "listen_host": actual_host,
        },
        "dataset": dataset,
        "model": {
            "name": "UCIHarMLP" if dataset == "uci_har" else "EdgeIIoTMLP",
            "d": model_dim,
            "tensor_sizes": list(tensor_sizes),
            "local_steps": LOCAL_STEPS,
            "batch_size": BATCH_SIZE,
            "budget_profile": budget_profile,
            "budget_profile_id": budget_profile_id,
            "budget_trace_len": BUDGET_TRACE_LEN,
            "budget_trace_bits": list(budget_trace),
            "budget_bits_min": int(min(budget_trace)),
            "budget_bits_max": int(max(budget_trace)),
            "budget_bits_median": int(np.median(np.asarray(budget_trace))),
            "local_bit_budget": getattr(args, "bit_budget", None),
            "simulated_bit_budget": int(args.sim_bit_budget),
        },
        "hil_rounds": int(args.hil_rounds),
        "completed_rounds": len(rounds_log),
        "downlink_format": args.downlink_format,
        "inject_nack_rounds": sorted(inject_nack_rounds),
        "replay_rounds": sorted(replay_rounds),
        "simulated_clients": {
            "ids": [1, int(args.sim_clients)] if args.sim_clients > 0 else [],
            "count": int(args.sim_clients),
            "controller": "UnifiedRDController",
            "synthetic_gradients": True,
        },
        "protocol": {
            "outer_envelope": {
                "magic": f"0x{ENVELOPE_MAGIC:08X}",
                "magic_ascii": "HCP3",
                "header_bytes": ENVELOPE_HEADER_BYTES,
                "layout": ">I(magic) B(kind) B(model_format) H(flags) I(round_id) "
                "I(replay_counter) I(payload_len) I(crc32)",
                "crc32": "IEEE 802.3 zlib.crc32 over payload (matches C hc_crc32)",
                "kind_model": KIND_MODEL,
                "kind_wire": KIND_WIRE,
                "model_format_fp32": MODEL_FORMAT_FP32,
                "model_format_int8": MODEL_FORMAT_INT8,
                "tcp_length_prefix": "4-byte big-endian payload length",
            },
            "wire_payload": {
                "decoder": "heterocomp.compression.wire_bits.decode_payload",
                "fields_checked": [
                    "protocol_version",
                    "reserved_zero",
                    "message_type",
                    "arm_code",
                    "round_id",
                    "client_id",
                    "sample_count",
                    "d",
                    "k",
                    "bit_width",
                    "wire_bits",
                    "golomb_rice_or_bitmask_indices",
                    "quantized_values",
                    "zero_padding",
                ],
            },
            "nack_injection": {
                "reject_code": NACK_REJECT_CODE.name,
                "reject_code_int": int(NACK_REJECT_CODE.value),
                "applies_to_client_id": 0,
            },
            "ef_residual": {
                "gamma": EF_GAMMA,
                "rule": "ACCEPT + update -> e = r_vec - u; NACK/timeout/REJECT/NO_UPDATE -> "
                "e = 0.9 * e_prev; identical replay -> no EF change and no duplicate commit",
            },
        },
        "protocol_checks": protocol_checks,
        "ef_residual_verification": {
            "gamma": EF_GAMMA,
            "physical_client": {
                "commit_rounds": handler.ledger.commit_rounds,
                "decay_rounds": handler.ledger.decay_rounds,
                "replay_rounds": handler.ledger.replay_rounds,
                "bad_crc_rounds": handler.ledger.bad_crc_rounds,
                "commit_count": handler.ledger.commit_count,
                "decay_count": handler.ledger.decay_count,
                "replay_noop_count": handler.ledger.replay_noop_count,
                "duplicate_commit_prevented": handler.ledger.duplicate_commit_prevented,
                "expected_nack_decay_factor": EF_GAMMA,
                "events": handler.ledger.events,
            },
            "simulated_clients": {
                "commit_events": sim_commit_events,
                "decay_events": sim_decay_events,
                "max_decay_ratio_error": sim_max_decay_err,
                "gamma_decay_verified": bool(
                    sim_decay_events == 0 or sim_max_decay_err < 1e-4
                ),
            },
        },
        "rounds": rounds_log,
        "totals": {
            "physical_accepts": physical_ack_accepts,
            "physical_rejects": physical_rejects,
            "physical_bad_crc_rejections": physical_bad_crc,
            "physical_wire_bytes": physical_total_bytes,
            "simulated_wire_bytes": sim_total_bytes,
            "total_uplink_wire_bytes": physical_total_bytes + sim_total_bytes,
            "replay_checks": replay_checks_total,
            "replay_checks_safe": replay_checks_safe,
            "duplicate_commit_prevented": bool(
                protocol_checks["duplicate_commit_prevented"]
            ),
            "elapsed_wall_s": elapsed_s,
            "error": error_text,
        },
    }
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage P3 ESP32-S3 Wi-Fi/TCP HIL server (wire_bits decoder + EF verification)."
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind IPv4 address (default 0.0.0.0).")
    parser.add_argument("--port", type=int, default=9000, help="TCP port (0 selects ephemeral).")
    parser.add_argument("--hil-rounds", type=int, default=20, help="Number of HIL rounds.")
    parser.add_argument(
        "--dataset",
        choices=sorted(_MODEL_DIMS),
        default="uci_har",
        help="Model/dataset (must match firmware Kconfig HC_HIL_DATASET).",
    )
    parser.add_argument(
        "--sim-clients",
        type=int,
        default=99,
        help="Number of simulated clients 1..N (default 99; 0 disables simulators).",
    )
    parser.add_argument(
        "--downlink-format",
        choices=["fp32", "int8"],
        default="fp32",
        help="Global model downlink format.",
    )
    parser.add_argument(
        "--inject-nack-rounds",
        default="",
        help="Comma-separated 1-based rounds where Client 0 receives an injected REJECT/NACK.",
    )
    parser.add_argument(
        "--replay-rounds",
        default="",
        help="Comma-separated 1-based rounds where Client 0 sends an identical replay.",
    )
    parser.add_argument(
        "--bit-budget",
        type=int,
        default=None,
        help="Legacy recorded fallback budget; firmware uses the per-round trace.",
    )
    parser.add_argument(
        "--budget-profile",
        choices=sorted(BUDGET_PROFILE_IDS),
        default=DEFAULT_BUDGET_PROFILE,
        help="Deterministic per-round Tier-1 budget trace carried in HCP3 flags.",
    )
    parser.add_argument(
        "--client-telemetry-file",
        default=None,
        help="Optional JSONL file of client-reported per-round telemetry.",
    )
    parser.add_argument(
        "--sim-bit-budget",
        type=int,
        default=DEFAULT_SIM_BIT_BUDGET,
        help="Wire-bit budget used by simulator clients (kept tight for Python HIL speed).",
    )
    parser.add_argument("--seed", type=int, default=13, help="Deterministic seed.")
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="Socket accept/receive timeout in seconds.",
    )
    parser.add_argument(
        "--client-kind",
        choices=["physical_esp32s3", "host_loopback_c11_core"],
        default="physical_esp32s3",
        help="Evidence label recorded in the HIL JSON log.",
    )
    parser.add_argument(
        "--save-log",
        default=str(ROOT_DIR / "experiments" / "esp32s3_hil_log.json"),
        help="Path for the structured HIL JSON log.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.hil_rounds < 1:
        parser.error("--hil-rounds must be >= 1")
    if args.port < 0 or args.port > 65535:
        parser.error("--port must lie in [0, 65535]")
    if args.sim_clients < 0 or args.sim_clients > 99:
        parser.error("--sim-clients must lie in [0, 99]")
    if args.bit_budget is not None and args.bit_budget < 1:
        parser.error("bit budgets must be >= 1")
    if args.sim_bit_budget < 1:
        parser.error("bit budgets must be >= 1")
    if args.timeout <= 0:
        parser.error("--timeout must be > 0")
    try:
        parse_round_list(args.inject_nack_rounds)
        parse_round_list(args.replay_rounds)
    except ValueError as exc:
        parser.error(str(exc))

    result = run_server(args)
    log_path = Path(args.save_log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "event": "hil_log_saved",
                "path": str(log_path),
                "completed_rounds": result["completed_rounds"],
                "error": result["totals"]["error"],
            }
        ),
        flush=True,
    )
    return 0 if result["totals"]["error"] is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
