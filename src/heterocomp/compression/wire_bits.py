"""Exact wire-bit accounting, bitmask crossover, and lossless Golomb-Rice index codec."""

from __future__ import annotations

import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import torch

from heterocomp.types import NoUpdateReason

HEADER_BITS = 48 * 8  # 384 bits
SCALE_BITS = 32
GUARD_BITS = 32
NO_UPDATE_WIRE_BITS = HEADER_BITS + 1  # 385 bits


def index_bit_width(d: int) -> int:
    """Bit width per coordinate index: ceil(log2(d))."""
    if d <= 1:
        return 1
    return math.ceil(math.log2(d))


def payload_index_bits(k: int, b: int, d: int) -> int:
    """N_i^idx(k, b) = min(k * w_idx, d) + k * b."""
    if k <= 0:
        return 0
    w_idx = index_bit_width(d)
    return min(k * w_idx, d) + k * b


def total_wire_bits(k: int, b: int, d: int, guard_triggered: bool = False) -> int:
    """Total transmitted bits including header, scale A_i, and optional scalar guard."""
    return (
        payload_index_bits(k, b, d)
        + HEADER_BITS
        + SCALE_BITS
        + (GUARD_BITS if guard_triggered else 0)
    )


def max_feasible_k(b_max: int, b: int, d: int) -> int:
    """Exact maximum feasible Top-k coordinates for bit width b under payload budget B_i^max."""
    if b_max <= 0 or d <= 0 or b <= 0:
        return 0

    w_idx = index_bit_width(d)
    k_list = min(d // w_idx, b_max // (w_idx + b))
    k_mask = min(d, (b_max - d) // b) if b_max > d else 0
    return max(k_list, k_mask)


def golomb_rice_param_p(k: int, d: int) -> int:
    """Optimal Golomb-Rice power p such that m = 2^floor(log2(0.69 * d / k))."""
    if k <= 0 or d <= 0:
        return 0
    ratio = max(1.0, (0.69 * float(d)) / float(k))
    return max(0, int(math.floor(math.log2(ratio))))


def _normalize_sorted_indices(sorted_idx: np.ndarray | Sequence[int], d: int) -> np.ndarray:
    arr = np.asarray(sorted_idx, dtype=np.int64).reshape(-1)
    if arr.size == 0:
        return arr
    if arr.size > 1 and bool(np.any(arr[1:] <= arr[:-1])):
        arr = np.unique(arr)
    if arr[0] < 0 or arr[-1] >= d:
        raise ValueError(f"Indices out of range [0, {d}): min={arr[0]}, max={arr[-1]}")
    return arr


def _index_deltas(sorted_arr: np.ndarray) -> np.ndarray:
    deltas = np.empty_like(sorted_arr, dtype=np.int64)
    deltas[0] = sorted_arr[0]
    if sorted_arr.size > 1:
        deltas[1:] = sorted_arr[1:] - sorted_arr[:-1] - 1
    return deltas


def golomb_rice_index_bits(sorted_idx: np.ndarray | Sequence[int], d: int) -> int:
    """Exact Golomb-Rice bit count for sorted gap deltas with m = 2^floor(log2(0.69 * d / k))."""
    arr = _normalize_sorted_indices(sorted_idx, d)
    k = int(arr.size)
    if k <= 0 or k >= d:
        return 0
    p = golomb_rice_param_p(k, d)
    deltas = _index_deltas(arr)
    quotients = deltas >> p
    return int(np.sum(quotients) + k * (p + 1))


def golomb_rice_encode_indices(sorted_idx: np.ndarray | Sequence[int], d: int) -> tuple[bytes, int]:
    """Losslessly pack sorted coordinate indices into a Golomb-Rice bitstream (bytes, n_bits)."""
    arr = _normalize_sorted_indices(sorted_idx, d)
    k = int(arr.size)
    if k <= 0 or k >= d:
        return b"", 0
    p = golomb_rice_param_p(k, d)
    mask = (1 << p) - 1
    deltas = _index_deltas(arr)

    buf = bytearray()
    cur_byte = 0
    cur_bits = 0
    total_bits = 0

    def _push_bit(bit: int) -> None:
        nonlocal cur_byte, cur_bits, total_bits
        cur_byte = (cur_byte << 1) | (bit & 1)
        cur_bits += 1
        total_bits += 1
        if cur_bits == 8:
            buf.append(cur_byte)
            cur_byte = 0
            cur_bits = 0

    for delta_val in deltas.tolist():
        q = delta_val >> p
        r = delta_val & mask
        for _ in range(q):
            _push_bit(1)
        _push_bit(0)
        for shift in range(p - 1, -1, -1):
            _push_bit((r >> shift) & 1)

    if cur_bits > 0:
        buf.append(cur_byte << (8 - cur_bits))
    return bytes(buf), total_bits


def golomb_rice_decode_indices(payload: bytes, k: int, d: int) -> np.ndarray:
    """Decode exact ascending coordinate indices from a Golomb-Rice bitstream."""
    if k <= 0:
        return np.empty(0, dtype=np.int64)
    if k >= d:
        return np.arange(d, dtype=np.int64)
    p = golomb_rice_param_p(k, d)
    total_avail_bits = len(payload) * 8
    bit_pos = 0

    def _pop_bit() -> int:
        nonlocal bit_pos
        if bit_pos >= total_avail_bits:
            raise ValueError("Truncated Golomb-Rice bitstream")
        b = (payload[bit_pos >> 3] >> (7 - (bit_pos & 7))) & 1
        bit_pos += 1
        return b

    out = np.empty(k, dtype=np.int64)
    prev = -1
    for j in range(k):
        q = 0
        while _pop_bit() == 1:
            q += 1
        r = 0
        for _ in range(p):
            r = (r << 1) | _pop_bit()
        delta_val = (q << p) | r
        idx_val = delta_val if j == 0 else prev + 1 + delta_val
        out[j] = idx_val
        prev = idx_val
    return out


def actual_sparse_wire_bits(
    sorted_idx: np.ndarray | Sequence[int],
    b: int,
    d: int,
    guard_triggered: bool = False,
    extra_scale_bits: int = 0,
    precomputed_gr_bits: int | None = None,
) -> int:
    """Exact total wire bits for sparse indices using min(golomb_bits, d_bitmask) + values + headers."""
    k = len(sorted_idx)
    if k <= 0:
        return NO_UPDATE_WIRE_BITS
    if k >= d:
        idx_bits = 0
    else:
        gr_bits = (
            precomputed_gr_bits
            if precomputed_gr_bits is not None
            else golomb_rice_index_bits(sorted_idx, d)
        )
        idx_bits = min(gr_bits, d)
    return (
        idx_bits
        + k * b
        + HEADER_BITS
        + SCALE_BITS
        + extra_scale_bits
        + (GUARD_BITS if guard_triggered else 0)
    )


def dense_wire_bits(
    b: int,
    d: int,
    guard_triggered: bool = False,
    extra_scale_bits: int = 0,
) -> int:
    """Exact total wire bits for dense d-coordinate quantization + header + scales + guard."""
    return (
        d * b
        + HEADER_BITS
        + SCALE_BITS
        + extra_scale_bits
        + (GUARD_BITS if guard_triggered else 0)
    )


# ---------------------------------------------------------------------------
# Bounded binary payload protocol (D3.1 / Decision 5)
# ---------------------------------------------------------------------------

PROTOCOL_VERSION = 1
FRAME_HEADER_BITS = HEADER_BITS  # 384 bits = 48 bytes
FRAME_HEADER_BYTES = FRAME_HEADER_BITS // 8
MAX_MODEL_DIM = 65_535  # indices fit in uint16; frozen models are <=25,000 params
MAX_FRAME_BITS = 262_144  # 32 KiB hard upper bound per frame
MAX_FRAME_BYTES = MAX_FRAME_BITS // 8
ACK_WIRE_BITS = HEADER_BITS
SUPPORTED_WIRE_BIT_WIDTHS = (1, 2, 4, 8)  # 8-bit retained only for legacy baseline fixtures
_HEADER_STRUCT = struct.Struct(">BBHBBBBIHIIII18s")
_ARM_TO_CODE = {
    "no_update": 0,
    "dense_1b": 1,
    "dense_2b": 2,
    "sp_1b": 3,
    "sp_2b": 4,
    "sp_4b": 5,
    "sp_8b": 6,
    "stc_1b": 7,
}
_CODE_TO_ARM = {v: k for k, v in _ARM_TO_CODE.items()}
_NO_UPDATE_REASON_TO_BYTE = {
    NoUpdateReason.ENERGY_EXCEEDED: 1,
    NoUpdateReason.DEADLINE_EXCEEDED: 2,
    NoUpdateReason.CONTRACTION_INFEASIBLE: 3,
    NoUpdateReason.ZERO_RESIDUAL: 4,
}
_BYTE_TO_NO_UPDATE_REASON = {v: k for k, v in _NO_UPDATE_REASON_TO_BYTE.items()}


class MessageType(IntEnum):
    """Wire message types for the bounded native binary protocol."""

    UPDATE = 1
    NO_UPDATE = 2
    ACCEPT = 3
    REJECT = 4


class RejectCode(IntEnum):
    """Server-side reject reason codes carried in a ``REJECT`` header."""

    MALFORMED_FRAME = 1
    OVERSIZED_FRAME = 2
    DIMENSION_MISMATCH = 3
    STALE_ROUND = 4
    DUPLICATE_CLIENT = 5
    INVALID_WIRE_BITS = 6
    INVALID_FIELD = 7
    ROUND_CLOSED = 8


_REJECT_TO_BYTE = {code: 32 + int(code) for code in RejectCode}
_BYTE_TO_REJECT = {v: k for k, v in _REJECT_TO_BYTE.items()}


@dataclass(frozen=True)
class FrameHeader:
    """Validated fixed 384-bit header for an UPDATE/NO_UPDATE/ACCEPT/REJECT frame."""

    version: int
    message_type: MessageType
    guard_triggered: bool
    reason: NoUpdateReason | None
    reject_reason: RejectCode | None
    arm_name: str
    bit_width: int
    index_mode: int  # 0=dense/no-index, 1=Golomb-Rice, 2=bitmask
    round_id: int
    client_id: int
    sample_count: int
    d: int
    k: int
    wire_bits: int


@dataclass(frozen=True)
class DecodedFrame:
    """Decoded frame with reconstruction metadata and dequantized update (if any)."""

    header: FrameHeader
    scale_a: float | None = None
    scale_b: float | None = None
    alpha_guard: float | None = None
    selected_indices: np.ndarray | None = None
    values: np.ndarray | None = None


class _BitWriter:
    """MSB-first bit writer with a frozen zero-padding rule at finish()."""

    def __init__(self, header: bytes | None = None) -> None:
        self._buf = bytearray(header) if header is not None else bytearray()
        self._cur = 0
        self._nbits_cur = 0
        self.nbits = len(header) * 8 if header is not None else 0

    def write_bit(self, bit: int) -> None:
        self._cur = (self._cur << 1) | (int(bit) & 1)
        self._nbits_cur += 1
        self.nbits += 1
        if self._nbits_cur == 8:
            self._buf.append(self._cur)
            self._cur = 0
            self._nbits_cur = 0

    def write_bits(self, value: int, nbits: int) -> None:
        if nbits < 0:
            raise ValueError("negative bit count")
        for shift in range(nbits - 1, -1, -1):
            self.write_bit((value >> shift) & 1)

    def write_bytes_bits(self, data: bytes, nbits: int) -> None:
        if nbits < 0 or nbits > len(data) * 8:
            raise ValueError("bit count exceeds byte buffer")
        for pos in range(nbits):
            self.write_bit((data[pos >> 3] >> (7 - (pos & 7))) & 1)

    def finish(self) -> bytes:
        if self._nbits_cur:
            self._buf.append(self._cur << (8 - self._nbits_cur))
            self._cur = 0
            self._nbits_cur = 0
        return bytes(self._buf)


class _BitReader:
    """MSB-first bounded bit reader."""

    def __init__(self, data: bytes, start_bit: int = 0) -> None:
        self._data = data
        self._pos = start_bit
        self._total = len(data) * 8

    @property
    def pos(self) -> int:
        return self._pos

    def read_bit(self) -> int:
        if self._pos >= self._total:
            raise ValueError("truncated frame bitstream")
        bit = (self._data[self._pos >> 3] >> (7 - (self._pos & 7))) & 1
        self._pos += 1
        return int(bit)

    def read_bits(self, nbits: int) -> int:
        if nbits < 0 or self._pos + nbits > self._total:
            raise ValueError("truncated frame bitstream")
        out = 0
        for _ in range(nbits):
            out = (out << 1) | self.read_bit()
        return out

    def read_bytes_bits(self, nbits: int) -> bytes:
        if nbits < 0 or self._pos + nbits > self._total:
            raise ValueError("truncated frame bitstream")
        out = bytearray()
        cur = 0
        n = 0
        for _ in range(nbits):
            cur = (cur << 1) | self.read_bit()
            n += 1
            if n == 8:
                out.append(cur)
                cur = 0
                n = 0
        if n:
            out.append(cur << (8 - n))
        return bytes(out)

    def assert_zero_padding(self) -> None:
        while self._pos < self._total:
            if self.read_bit() != 0:
                raise ValueError("non-zero padding bits after wire_bits")


def _float_to_u32(value: float, field: str) -> int:
    if not math.isfinite(float(value)):
        raise ValueError(f"{field} must be finite, got {value!r}")
    return int(struct.unpack(">I", struct.pack(">f", float(value)))[0])


def _u32_to_float(value: int, field: str) -> float:
    out = float(struct.unpack(">f", struct.pack(">I", value))[0])
    if not math.isfinite(out):
        raise ValueError(f"{field} must be finite")
    return out


def _validate_header_ids(round_id: int, client_id: int, sample_count: int) -> None:
    if not (0 <= int(round_id) <= 0xFFFFFFFF):
        raise ValueError(f"round_id out of range: {round_id!r}")
    if not (0 <= int(client_id) <= 0xFFFF):
        raise ValueError(f"client_id out of range: {client_id!r}")
    if not (0 <= int(sample_count) <= 0xFFFFFFFF):
        raise ValueError(f"sample_count out of range: {sample_count!r}")


def _pack_header(
    *,
    message_type: MessageType,
    guard_triggered: bool,
    reason: NoUpdateReason | None,
    reject_reason: RejectCode | None,
    arm_name: str,
    bit_width: int,
    index_mode: int,
    round_id: int,
    client_id: int,
    sample_count: int,
    d: int,
    k: int,
    wire_bits: int,
) -> bytes:
    _validate_header_ids(round_id, client_id, sample_count)
    if arm_name not in _ARM_TO_CODE:
        raise ValueError(f"unknown arm_name: {arm_name!r}")
    arm_code = _ARM_TO_CODE[arm_name]
    if message_type == MessageType.NO_UPDATE:
        if reason is None or reject_reason is not None:
            raise ValueError("NO_UPDATE requires a NoUpdateReason and no reject reason")
        reason_byte = _NO_UPDATE_REASON_TO_BYTE[reason]
    elif message_type == MessageType.REJECT:
        if reject_reason is None or reason is not None:
            raise ValueError("REJECT requires a RejectCode and no client reason")
        reason_byte = _REJECT_TO_BYTE[reject_reason]
    elif message_type == MessageType.ACCEPT:
        if reason is not None or reject_reason is not None:
            raise ValueError("ACCEPT carries no reason code")
        reason_byte = 0
    elif message_type == MessageType.UPDATE:
        if reason is not None or reject_reason is not None:
            raise ValueError("UPDATE carries no reject/no_update reason")
        reason_byte = 0
    else:
        raise ValueError(f"unsupported message type: {message_type!r}")
    if not (0 <= int(bit_width) <= 255 and 0 <= int(index_mode) <= 255):
        raise ValueError("bit_width/index_mode out of byte range")
    if not (0 <= int(d) <= 0xFFFFFFFF and 0 <= int(k) <= 0xFFFFFFFF):
        raise ValueError("d/k out of uint32 range")
    if not (0 <= int(wire_bits) <= 0xFFFFFFFF):
        raise ValueError("wire_bits out of uint32 range")
    flags = 0
    if guard_triggered:
        flags |= 0x0001
    if message_type == MessageType.UPDATE and int(bit_width) == 2:
        flags |= 0x0002  # explicit second 32-bit Dual-Init centroid present
    return _HEADER_STRUCT.pack(
        PROTOCOL_VERSION,
        int(message_type),
        flags,
        reason_byte,
        arm_code,
        int(bit_width),
        int(index_mode),
        int(round_id),
        int(client_id),
        int(sample_count),
        int(d),
        int(k),
        int(wire_bits),
        b"\x00" * 18,
    )


def _validate_indices(selected: np.ndarray, k: int, d: int) -> np.ndarray:
    arr = np.asarray(selected, dtype=np.int64).reshape(-1)
    if arr.size != k:
        raise ValueError(f"selected_indices length {arr.size} != k={k}")
    if arr.size:
        if int(arr[0]) < 0 or int(arr[-1]) >= d:
            raise ValueError("selected_indices out of range")
        if arr.size > 1 and bool(np.any(arr[1:] <= arr[:-1])):
            raise ValueError("selected_indices must be strictly ascending and unique")
    return arr


def _index_bits_for(sorted_idx: np.ndarray, d: int) -> tuple[int, int]:
    """Return (index_mode, exact_index_bits) matching actual_sparse_wire_bits."""
    k = int(sorted_idx.size)
    if k >= d:
        return 0, 0
    gr_bits = golomb_rice_index_bits(sorted_idx, d)
    if gr_bits <= d:
        return 1, gr_bits
    return 2, d


def _value_code(value: float, b: int, scale_a: float, scale_b: float | None) -> int:
    if b == 1:
        return 1 if value < 0.0 else 0
    if b == 2:
        if scale_b is None:
            raise ValueError("2-bit Dual-Init requires both centroids (scale_a, scale_b)")
        c1, c2 = float(scale_a), float(scale_b)
        levels = ((-c2, 0), (-c1, 1), (c1, 2), (c2, 3))
        return int(min(levels, key=lambda item: (abs(float(value) - item[0]), item[1]))[1])
    half_levels = float((1 << (b - 1)) - 1)
    if scale_a <= 1e-12:
        return int(half_levels)
    step = scale_a / half_levels
    q_int = int(np.rint(float(value) / step))
    q_int = max(-int(half_levels), min(int(half_levels), q_int))
    return q_int + int(half_levels)


def _dequantize_code(code: int, b: int, scale_a: float, scale_b: float | None) -> float:
    if b == 1:
        return float(scale_a) if code == 0 else -float(scale_a)
    if b == 2:
        if scale_b is None:
            raise ValueError("2-bit Dual-Init requires both centroids")
        c1, c2 = float(scale_a), float(scale_b)
        levels = (-c2, -c1, c1, c2)
        return float(levels[code])
    half_int = (1 << (b - 1)) - 1
    if code < 0 or code > 2 * half_int:
        raise ValueError(f"invalid {b}-bit value code {code}")
    if scale_a <= 1e-12:
        return 0.0
    step = float(scale_a) / float(half_int)
    return float(code - half_int) * step


def peek_frame_ids(payload: bytes) -> tuple[int, int] | None:
    """Extract (round_id, client_id) from a raw header for bounded reject replies."""
    if len(payload) < 48:
        return None
    round_id = int(struct.unpack_from(">I", payload, 8)[0])
    client_id = int(struct.unpack_from(">H", payload, 12)[0])
    return round_id, client_id


def encode_payload(
    compressed_delta: np.ndarray | Sequence[float] | torch.Tensor,
    *,
    round_id: int,
    client_id: int,
    sample_count: int,
    d: int,
    k: int,
    bit_width: int,
    arm_name: str,
    wire_bits: int,
    scale_a: float,
    selected_indices: np.ndarray | Sequence[int] | None = None,
    scale_b: float | None = None,
    alpha_guard: float | None = None,
    guard_triggered: bool = False,
) -> bytes:
    """Serialize one bounded UPDATE frame with exact ``wire_bits`` and zero padding.

    Layout: 384-bit header, 32-bit ``scale_a`` (``c1`` for 2-bit Dual-Init), an
    explicit second 32-bit ``scale_b`` (``c2``) when ``bit_width == 2``, an
    optional 32-bit ``alpha_guard`` when ``guard_triggered``, then index bits
    (Golomb-Rice or dense bitmask; zero for dense) and ``k * b`` value codes.
    Bytes on the wire are ``ceil(wire_bits / 8)`` with trailing zero bits.
    """
    if isinstance(compressed_delta, torch.Tensor):
        vec = compressed_delta.detach().reshape(-1).cpu().numpy().astype(np.float32, copy=False)
    else:
        vec = np.asarray(compressed_delta, dtype=np.float32).reshape(-1)
    if vec.size != d:
        raise ValueError(f"compressed_delta length {vec.size} != d={d}")
    if not (1 <= int(d) <= MAX_MODEL_DIM):
        raise ValueError(f"d must lie in [1, {MAX_MODEL_DIM}], got {d}")
    if int(bit_width) not in SUPPORTED_WIRE_BIT_WIDTHS:
        raise ValueError(
            f"unsupported bit_width {bit_width!r}; allowed {SUPPORTED_WIRE_BIT_WIDTHS}"
        )
    b = int(bit_width)
    if arm_name not in _ARM_TO_CODE or arm_name == "no_update":
        raise ValueError(f"invalid UPDATE arm_name: {arm_name!r}")
    expected_b_suffix = f"_{b}b"
    if arm_name.startswith(("dense_", "sp_")) and not arm_name.endswith(expected_b_suffix):
        raise ValueError(f"arm {arm_name!r} inconsistent with bit_width={b}")
    if not math.isfinite(float(scale_a)) or float(scale_a) < 0.0:
        raise ValueError("scale_a must be finite and non-negative")
    if b == 2:
        if scale_b is None or not math.isfinite(float(scale_b)) or float(scale_b) < 0.0:
            raise ValueError("2-bit Dual-Init requires finite non-negative scale_b (c2)")
    elif scale_b is not None:
        raise ValueError("scale_b is only valid for bit_width=2")
    if guard_triggered:
        if alpha_guard is None or not math.isfinite(float(alpha_guard)):
            raise ValueError("guard_triggered requires finite alpha_guard")
        if not (0.0 <= float(alpha_guard) <= 1.0):
            raise ValueError("alpha_guard must lie in [0, 1]")
    elif alpha_guard is not None:
        raise ValueError("alpha_guard supplied without guard_triggered")
    if not (1 <= int(k) <= int(d)):
        raise ValueError(f"k must lie in [1, d={d}], got {k}")
    if not (1 <= int(sample_count) <= 0xFFFFFFFF):
        raise ValueError(f"UPDATE requires sample_count >= 1, got {sample_count}")
    if arm_name.startswith("dense_") and int(k) != int(d):
        raise ValueError("dense arms require k == d")
    if int(k) == int(d):
        if (
            selected_indices is not None
            and len(np.asarray(selected_indices).reshape(-1)) != d
        ):
            raise ValueError("dense frame cannot carry a partial selected_indices list")
        sorted_idx = np.arange(d, dtype=np.int64)
        index_mode = 0
        idx_bits = 0
    else:
        if selected_indices is None:
            raise ValueError("sparse frame requires sorted selected_indices")
        sorted_idx = _validate_indices(np.asarray(selected_indices), int(k), d)
        if arm_name.startswith("dense_"):
            raise ValueError("dense arm with k < d")
        index_mode, idx_bits = _index_bits_for(sorted_idx, d)

    meta_extra_bits = 32 if b == 2 else 0
    guard_bits = GUARD_BITS if guard_triggered else 0
    expected_wire = (
        HEADER_BITS
        + SCALE_BITS
        + meta_extra_bits
        + guard_bits
        + idx_bits
        + int(k) * b
    )
    if int(wire_bits) != expected_wire:
        raise ValueError(f"wire_bits={wire_bits} does not match exact accounting {expected_wire}")
    if expected_wire > MAX_FRAME_BITS:
        raise ValueError(f"frame exceeds MAX_FRAME_BITS={MAX_FRAME_BITS}")

    selected_mask = np.zeros(d, dtype=bool)
    if int(k) == int(d):
        selected_mask[:] = True
    else:
        selected_mask[sorted_idx] = True
        unselected = vec[~selected_mask]
        if unselected.size and float(np.max(np.abs(unselected))) > 1e-6:
            raise ValueError("sparse frame carries non-zero values at unselected coordinates")
    vals = vec[sorted_idx]
    if guard_triggered:
        a = float(alpha_guard if alpha_guard is not None else 0.0)
        base_vals = vals / np.float32(a) if a > 1e-30 else np.zeros_like(vals)
    else:
        base_vals = vals

    header = _pack_header(
        message_type=MessageType.UPDATE,
        guard_triggered=bool(guard_triggered),
        reason=None,
        reject_reason=None,
        arm_name=arm_name,
        bit_width=b,
        index_mode=index_mode,
        round_id=round_id,
        client_id=client_id,
        sample_count=sample_count,
        d=d,
        k=k,
        wire_bits=wire_bits,
    )
    writer = _BitWriter(header)
    writer.write_bits(_float_to_u32(float(scale_a), "scale_a"), SCALE_BITS)
    if b == 2:
        assert scale_b is not None
        writer.write_bits(_float_to_u32(float(scale_b), "scale_b"), SCALE_BITS)
    if guard_triggered:
        assert alpha_guard is not None
        writer.write_bits(_float_to_u32(float(alpha_guard), "alpha_guard"), GUARD_BITS)
    if index_mode == 1:
        gr_payload, gr_nbits = golomb_rice_encode_indices(sorted_idx, d)
        if gr_nbits != idx_bits:
            raise ValueError("Golomb-Rice bit count mismatch")
        writer.write_bytes_bits(gr_payload, gr_nbits)
    elif index_mode == 2:
        selected_set = set(sorted_idx.tolist())
        for i in range(d):
            writer.write_bit(1 if i in selected_set else 0)
    for value in base_vals.tolist():
        code = _value_code(float(value), b, float(scale_a), scale_b)
        writer.write_bits(code, b)
    out = writer.finish()
    if writer.nbits != expected_wire:
        raise ValueError(f"serialized bit count {writer.nbits} != wire_bits {expected_wire}")
    if len(out) != (expected_wire + 7) // 8:
        raise ValueError("padded frame byte length mismatch")
    return out


def encode_no_update(
    *,
    round_id: int,
    client_id: int,
    sample_count: int,
    reason: NoUpdateReason,
    d: int = 0,
) -> bytes:
    """Serialize an explicit 385-bit NO_UPDATE frame with reason code and zero padding."""
    if not (0 <= int(d) <= MAX_MODEL_DIM):
        raise ValueError(f"d out of range: {d!r}")
    header = _pack_header(
        message_type=MessageType.NO_UPDATE,
        guard_triggered=False,
        reason=reason,
        reject_reason=None,
        arm_name="no_update",
        bit_width=0,
        index_mode=0,
        round_id=round_id,
        client_id=client_id,
        sample_count=sample_count,
        d=d,
        k=0,
        wire_bits=NO_UPDATE_WIRE_BITS,
    )
    writer = _BitWriter(header)
    writer.write_bit(1)  # explicit no_update marker (384 + 1 = 385 logical bits)
    out = writer.finish()
    if len(out) != (NO_UPDATE_WIRE_BITS + 7) // 8:
        raise ValueError("no_update padded length mismatch")
    return out


def encode_ack(
    *,
    round_id: int,
    client_id: int,
    accepted: bool,
    reject_reason: RejectCode | None = None,
    d: int = 0,
    sample_count: int = 0,
) -> bytes:
    """Serialize a server ACCEPT/REJECT acknowledgment frame (384 logical bits)."""
    if accepted and reject_reason is not None:
        raise ValueError("ACCEPT must not carry a reject_reason")
    if not accepted and reject_reason is None:
        raise ValueError("REJECT requires a reject_reason")
    header = _pack_header(
        message_type=MessageType.ACCEPT if accepted else MessageType.REJECT,
        guard_triggered=False,
        reason=None,
        reject_reason=reject_reason,
        arm_name="no_update",
        bit_width=0,
        index_mode=0,
        round_id=round_id,
        client_id=client_id,
        sample_count=sample_count,
        d=d,
        k=0,
        wire_bits=ACK_WIRE_BITS,
    )
    return header


def decode_payload(
    payload: bytes,
    *,
    expected_d: int | None = None,
    max_frame_bits: int = MAX_FRAME_BITS,
) -> DecodedFrame:
    """Decode and validate a bounded frame; raises ValueError on malformed input."""
    if not isinstance(payload, (bytes, bytearray, memoryview)):
        raise ValueError("payload must be bytes")
    raw = bytes(payload)
    if len(raw) < FRAME_HEADER_BYTES:
        raise ValueError("truncated frame header")
    if len(raw) > min(MAX_FRAME_BYTES, (max_frame_bits + 7) // 8):
        raise ValueError("oversized frame")
    fields = _HEADER_STRUCT.unpack(raw[:FRAME_HEADER_BYTES])
    (
        version,
        mt_int,
        flags,
        reason_byte,
        arm_code,
        bit_width,
        index_mode,
        round_id,
        client_id,
        sample_count,
        d,
        k,
        wire_bits,
        reserved,
    ) = fields
    if version != PROTOCOL_VERSION:
        raise ValueError(f"unsupported protocol version {version}")
    if reserved != b"\x00" * 18:
        raise ValueError("reserved header bits must be zero")
    if flags & ~0x0003:
        raise ValueError(f"unknown header flags {flags:#x}")
    try:
        message_type = MessageType(mt_int)
    except ValueError as exc:
        raise ValueError(f"unknown message type {mt_int}") from exc
    if arm_code not in _CODE_TO_ARM:
        raise ValueError(f"unknown arm code {arm_code}")
    arm_name = _CODE_TO_ARM[arm_code]
    if not (0 <= d <= MAX_MODEL_DIM):
        raise ValueError(f"d out of range: {d}")
    if wire_bits < HEADER_BITS or wire_bits > min(MAX_FRAME_BITS, max_frame_bits):
        raise ValueError(f"wire_bits out of bounds: {wire_bits}")
    if wire_bits > len(raw) * 8 or len(raw) != (wire_bits + 7) // 8:
        raise ValueError("frame length does not match ceil(wire_bits / 8)")
    guard_triggered = bool(flags & 0x0001)
    has_scale_b = bool(flags & 0x0002)
    reason: NoUpdateReason | None = None
    reject_reason: RejectCode | None = None
    if message_type == MessageType.NO_UPDATE:
        if reason_byte not in _BYTE_TO_NO_UPDATE_REASON:
            raise ValueError("NO_UPDATE requires a valid reason code")
        reason = _BYTE_TO_NO_UPDATE_REASON[reason_byte]
    elif message_type == MessageType.REJECT:
        if reason_byte not in _BYTE_TO_REJECT:
            raise ValueError("REJECT requires a valid reject code")
        reject_reason = _BYTE_TO_REJECT[reason_byte]
    elif reason_byte != 0:
        raise ValueError("unexpected reason code on UPDATE/ACCEPT")
    if expected_d is not None and d != int(expected_d):
        raise ValueError(f"dimension mismatch: frame d={d}, expected {expected_d}")

    header = FrameHeader(
        version=version,
        message_type=message_type,
        guard_triggered=guard_triggered,
        reason=reason,
        reject_reason=reject_reason,
        arm_name=arm_name,
        bit_width=bit_width,
        index_mode=index_mode,
        round_id=round_id,
        client_id=client_id,
        sample_count=sample_count,
        d=d,
        k=k,
        wire_bits=wire_bits,
    )

    if message_type == MessageType.NO_UPDATE:
        if wire_bits != NO_UPDATE_WIRE_BITS or arm_name != "no_update":
            raise ValueError("invalid NO_UPDATE header")
        if k != 0 or bit_width != 0 or index_mode != 0 or guard_triggered or has_scale_b:
            raise ValueError("NO_UPDATE header fields must be zero")
        reader = _BitReader(raw, start_bit=FRAME_HEADER_BITS)
        if reader.read_bit() != 1:
            raise ValueError("NO_UPDATE explicit marker bit missing")
        reader.assert_zero_padding()
        return DecodedFrame(header=header)

    if message_type in (MessageType.ACCEPT, MessageType.REJECT):
        if wire_bits != ACK_WIRE_BITS or arm_name != "no_update":
            raise ValueError("invalid ACK header")
        if k != 0 or bit_width != 0 or index_mode != 0 or guard_triggered or has_scale_b:
            raise ValueError("ACK header fields must be zero")
        if message_type == MessageType.ACCEPT and reject_reason is not None:
            raise ValueError("ACCEPT must not carry reject reason")
        if message_type == MessageType.REJECT and reject_reason is None:
            raise ValueError("REJECT missing reason")
        return DecodedFrame(header=header)

    # UPDATE validation
    if arm_name == "no_update":
        raise ValueError("UPDATE cannot use no_update arm")
    if sample_count < 1:
        raise ValueError("UPDATE requires sample_count >= 1")
    if d < 1 or d > MAX_MODEL_DIM:
        raise ValueError(f"d out of bounds: {d}")
    if k < 1 or k > d:
        raise ValueError(f"k out of bounds: {k}")
    if bit_width not in SUPPORTED_WIRE_BIT_WIDTHS:
        raise ValueError(f"unsupported bit_width {bit_width}")
    if has_scale_b != (bit_width == 2):
        raise ValueError("has_scale_b flag inconsistent with bit_width")
    if arm_name.endswith(f"_{bit_width}b") is False:
        raise ValueError("arm and bit_width inconsistent")
    if arm_name.startswith("dense_") and k != d:
        raise ValueError("dense arm requires k == d")
    if k == d:
        if index_mode != 0:
            raise ValueError("dense update must use index_mode=0")
    elif index_mode not in (1, 2):
        raise ValueError("sparse update requires Golomb-Rice (1) or bitmask (2) indices")
    if wire_bits < HEADER_BITS + SCALE_BITS + (32 if bit_width == 2 else 0) + (GUARD_BITS if guard_triggered else 0) + k * bit_width:
        raise ValueError("wire_bits too small for declared payload")

    reader = _BitReader(raw, start_bit=FRAME_HEADER_BITS)
    scale_a = _u32_to_float(reader.read_bits(SCALE_BITS), "scale_a")
    if scale_a < 0.0:
        raise ValueError("scale_a must be non-negative")
    scale_b: float | None = None
    if bit_width == 2:
        scale_b = _u32_to_float(reader.read_bits(SCALE_BITS), "scale_b")
        if scale_b < 0.0:
            raise ValueError("scale_b must be non-negative")
    alpha_guard: float | None = None
    if guard_triggered:
        alpha_guard = _u32_to_float(reader.read_bits(GUARD_BITS), "alpha_guard")
        if not (0.0 <= alpha_guard <= 1.0):
            raise ValueError("alpha_guard out of [0,1]")

    values_bits = int(k) * bit_width
    index_bits = int(wire_bits) - (
        HEADER_BITS + SCALE_BITS + (32 if bit_width == 2 else 0) + (GUARD_BITS if guard_triggered else 0) + values_bits
    )
    selected_indices: np.ndarray | None = None
    if k == d:
        if index_bits != 0:
            raise ValueError("dense update has non-zero index bits")
        if bit_width == 2 and (scale_b is None):
            raise ValueError("missing 2-bit centroid")
        selected_idx = np.arange(d, dtype=np.int64)
        selected_indices = None
    else:
        if index_mode == 0:
            raise ValueError("sparse update missing index mode")
        if index_mode == 1:
            if index_bits <= 0 or index_bits > d:
                raise ValueError("invalid Golomb-Rice index bit count")
            extracted = reader.read_bytes_bits(index_bits)
            decoded = golomb_rice_decode_indices(extracted, k, d)
            decoded = _validate_indices(decoded, k, d)
            re_payload, re_bits = golomb_rice_encode_indices(decoded, d)
            if re_bits != index_bits:
                raise ValueError("non-canonical Golomb-Rice index bit count")
            if re_payload[: (index_bits + 7) // 8] != extracted[: (index_bits + 7) // 8]:
                raise ValueError("non-canonical Golomb-Rice bitstream")
            selected_idx = decoded
        else:
            if index_bits != d:
                raise ValueError("bitmask index bits must equal d")
            ones = [i for i in range(d) if reader.read_bit()]
            if len(ones) != k:
                raise ValueError("bitmask popcount does not match k")
            selected_idx = np.asarray(ones, dtype=np.int64)
        selected_indices = selected_idx
        gr_bits = golomb_rice_index_bits(selected_idx, d) if k < d else 0
        if index_mode == 1 and gr_bits > d:
            raise ValueError("Golomb-Rice mode chosen when bitmask is smaller")
        if index_mode == 2 and d >= gr_bits:
            raise ValueError("bitmask mode chosen when Golomb-Rice is no larger")

    codes = np.empty(k, dtype=np.int64)
    for j in range(k):
        raw_code = reader.read_bits(bit_width)
        if bit_width in (4, 8) and raw_code > 2 * ((1 << (bit_width - 1)) - 1):
            raise ValueError(f"invalid {bit_width}-bit value code {raw_code}")
        codes[j] = raw_code
    if reader.pos != wire_bits:
        raise ValueError(f"decoded {reader.pos} bits != wire_bits {wire_bits}")
    reader.assert_zero_padding()

    base_vals = np.array(
        [_dequantize_code(int(code), bit_width, scale_a, scale_b) for code in codes],
        dtype=np.float32,
    )
    mult = float(alpha_guard) if guard_triggered and alpha_guard is not None else 1.0
    decoded_vals = (base_vals * np.float32(mult)).astype(np.float32, copy=False)
    full = np.zeros(d, dtype=np.float32)
    if k == d:
        full[:] = decoded_vals
    else:
        full[selected_idx] = decoded_vals
    return DecodedFrame(
        header=header,
        scale_a=scale_a,
        scale_b=scale_b,
        alpha_guard=alpha_guard,
        selected_indices=selected_indices,
        values=full,
    )


# Common aliases used by the network/architecture documentation and C reference.
encode_update_payload = encode_payload
decode_update_payload = decode_payload
