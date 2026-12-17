"""Active-set server aggregation, native protocol validation, and ACK frames (Spec v3.0)."""

from __future__ import annotations

import contextlib
import hashlib
import socket
import struct
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from heterocomp.compression.wire_bits import (
    MAX_FRAME_BITS,
    MAX_FRAME_BYTES,
    DecodedFrame,
    MessageType,
    RejectCode,
    decode_payload,
    encode_ack,
    encode_no_update,
    peek_frame_ids,
)
from heterocomp.types import NoUpdateReason


def aggregate_active_updates(
    global_weights: list[torch.Tensor],
    active_deltas: list[list[torch.Tensor]],
    active_sample_counts: list[int],
    lr_server: float = 1.0,
    norm_clip: float = 10.0,
    eps: float = 1e-8,
) -> list[torch.Tensor]:
    """Aggregate valid client updates by active sample counts; keep w^t if |S_t| == 0."""
    if not active_deltas:
        return [w.clone() for w in global_weights]

    total_samples = float(sum(active_sample_counts)) + eps
    agg = [torch.zeros_like(w) for w in global_weights]
    for delta, n_i in zip(active_deltas, active_sample_counts, strict=True):
        weight = n_i / total_samples
        for idx, d_tensor in enumerate(delta):
            agg[idx] = agg[idx] + weight * d_tensor

    flat_norm = torch.sqrt(sum((g.pow(2).sum() for g in agg), torch.tensor(0.0)))
    clip_scale = min(1.0, norm_clip / (float(flat_norm.item()) + eps))

    return [w - lr_server * clip_scale * g for w, g in zip(global_weights, agg, strict=True)]


# ---------------------------------------------------------------------------
# D3.1 / Decision 5 bounded protocol server and TCP framing
# ---------------------------------------------------------------------------


def _as_flat_weights(weights: torch.Tensor | Sequence[torch.Tensor]) -> list[torch.Tensor]:
    if isinstance(weights, torch.Tensor):
        return [weights.detach().reshape(-1).cpu().float()]
    if not weights:
        return []
    return [w.detach().cpu().float() for w in weights]


def encode_model_payload(weights: torch.Tensor | Sequence[torch.Tensor]) -> bytes:
    """Frozen downlink payload: flat float32 little-endian weights (4*d bytes)."""
    flat = torch.cat([w.detach().reshape(-1).cpu().float() for w in _as_flat_weights(weights)])
    return flat.numpy().astype("<f4", copy=False).tobytes()


def decode_model_payload(payload: bytes, d: int) -> torch.Tensor:
    """Decode frozen flat float32 little-endian model weights with length validation."""
    if d <= 0 or d > 0xFFFFFFFF:
        raise ValueError(f"invalid model dimension {d}")
    expected = int(d) * 4
    if len(payload) != expected:
        raise ValueError(f"model payload length {len(payload)} != {expected} bytes")
    arr = np.frombuffer(payload, dtype="<f4").astype(np.float32, copy=True)
    if not np.isfinite(arr).all():
        raise ValueError("model payload contains non-finite weights")
    return torch.from_numpy(arr)


def commit_or_decay_residual(
    r_vec: torch.Tensor,
    e_prev: torch.Tensor,
    accepted_update: torch.Tensor | None,
    ack: DecodedFrame | None,
    staleness_decay: float = 0.9,
) -> torch.Tensor:
    """EF commit rule: commit only on ACCEPT of an UPDATE; else decay old residual."""
    if (
        accepted_update is not None
        and ack is not None
        and ack.header.message_type == MessageType.ACCEPT
    ):
        return r_vec - accepted_update
    return float(staleness_decay) * e_prev


@dataclass
class ProtocolOutcome:
    """Server-side decision for one received client frame."""

    response_frame: bytes
    accepted: bool
    update_applied: bool
    message_type: str
    reason: str | int | None = None
    detail: str = ""


@dataclass(frozen=True)
class _ReplayEntry:
    """Stored response for an already-processed (round_id, client_id) key."""

    frame_digest: bytes
    outcome: ProtocolOutcome


@dataclass
class FederatedServerState:
    """Stateful validated server for one or more clients over bounded frames.

    The server accepts at most one frame per client per round, validates header
    bounds/dimension/round/duplicates/closed-round state, aggregates accepted
    UPDATE vectors with ``aggregate_active_updates``, and logs NO_UPDATE/reject
    reasons separately. A bounded replay cache keyed by (round_id, client_id)
    returns the stored response for an identical retransmission (including after
    the round closes) without re-aggregating; a different frame for the same key
    is rejected as a duplicate.
    """

    model_dim: int
    weights: torch.Tensor | Sequence[torch.Tensor]
    current_round: int = 1
    lr_server: float = 1.0
    norm_clip: float = 10.0
    eps: float = 1e-8
    max_frame_bits: int = MAX_FRAME_BITS
    max_frame_bytes: int = MAX_FRAME_BYTES
    max_replay_entries: int = 1024
    _seen_clients: set[int] = field(default_factory=set, init=False)
    _active_deltas: list[list[torch.Tensor]] = field(default_factory=list, init=False)
    _active_counts: list[int] = field(default_factory=list, init=False)
    _param_shapes: list[torch.Size] = field(default_factory=list, init=False)
    _param_numels: list[int] = field(default_factory=list, init=False)
    _used_rounds: set[int] = field(default_factory=set, init=False)
    _closed_rounds: set[int] = field(default_factory=set, init=False)
    _replay_cache: OrderedDict[tuple[int, int], _ReplayEntry] = field(
        default_factory=OrderedDict, init=False
    )
    events: list[dict[str, Any]] = field(default_factory=list, init=False)

    def __post_init__(self) -> None:
        if self.model_dim <= 0:
            raise ValueError("model_dim must be positive")
        if self.max_replay_entries <= 0:
            raise ValueError("max_replay_entries must be positive")
        if isinstance(self.weights, torch.Tensor):
            self.weights = _as_flat_weights(self.weights)
            if sum(w.numel() for w in self.weights) != self.model_dim:
                raise ValueError("weights length does not match model_dim")
        else:
            self.weights = _as_flat_weights(self.weights)
        if sum(w.numel() for w in self.weights) != self.model_dim:
            raise ValueError("weights length does not match model_dim")
        self._param_shapes = [w.shape for w in self.weights]
        self._param_numels = [w.numel() for w in self.weights]
        if self.max_frame_bytes > MAX_FRAME_BYTES or self.max_frame_bits > MAX_FRAME_BITS:
            raise ValueError("max_frame bounds cannot exceed hard protocol maximum")

    def _flatten_active(self) -> list[list[torch.Tensor]]:
        out: list[list[torch.Tensor]] = []
        for delta in self._active_deltas:
            flat = torch.cat([part.reshape(-1) for part in delta])
            out.append([part.reshape(shape) for part, shape in zip(
                torch.split(flat, self._param_numels), self._param_shapes, strict=True
            )])
        return out

    def start_round(self, round_id: int) -> None:
        rid = int(round_id)
        if not (0 <= rid <= 0xFFFFFFFF):
            raise ValueError("round_id out of uint32 range")
        if rid < int(self.current_round):
            raise ValueError("round_id must not move backwards")
        if rid in self._used_rounds or rid in self._closed_rounds:
            raise ValueError(f"round {rid} is already used or closed and cannot be reopened")
        self.current_round = rid
        self._used_rounds.add(rid)
        self._seen_clients = set()
        self._active_deltas = []
        self._active_counts = []

    def _remember_replay(
        self,
        round_id: int,
        client_id: int,
        digest: bytes,
        outcome: ProtocolOutcome,
    ) -> None:
        key = (int(round_id), int(client_id))
        self._replay_cache[key] = _ReplayEntry(frame_digest=digest, outcome=outcome)
        self._replay_cache.move_to_end(key)
        while len(self._replay_cache) > self.max_replay_entries:
            self._replay_cache.popitem(last=False)

    def _record(
        self,
        *,
        round_id: int,
        client_id: int,
        outcome: ProtocolOutcome,
    ) -> ProtocolOutcome:
        self.events.append(
            {
                "round_id": round_id,
                "client_id": client_id,
                "accepted": outcome.accepted,
                "update_applied": outcome.update_applied,
                "message_type": outcome.message_type,
                "reason": outcome.reason,
                "detail": outcome.detail,
            }
        )
        return outcome

    def _reject(
        self,
        *,
        round_id: int,
        client_id: int,
        reason: RejectCode,
        detail: str = "",
    ) -> ProtocolOutcome:
        r_id = min(max(int(round_id), 0), 0xFFFFFFFF)
        c_id = min(max(int(client_id), 0), 0xFFFF)
        frame = encode_ack(
            round_id=r_id,
            client_id=c_id,
            accepted=False,
            reject_reason=reason,
            d=self.model_dim,
        )
        return self._record(
            round_id=r_id,
            client_id=c_id,
            outcome=ProtocolOutcome(
                response_frame=frame,
                accepted=False,
                update_applied=False,
                message_type="REJECT",
                reason=reason.value,
                detail=detail,
            ),
        )

    def process_frame(self, frame: bytes) -> ProtocolOutcome:
        """Validate/decode one client frame and return the explicit ACK/NO_UPDATE response."""
        if not isinstance(frame, (bytes, bytearray, memoryview)):
            return self._reject(
                round_id=self.current_round,
                client_id=0,
                reason=RejectCode.MALFORMED_FRAME,
                detail="non-bytes frame",
            )
        raw = bytes(frame)
        ids = peek_frame_ids(raw)
        fallback_round = ids[0] if ids is not None else self.current_round
        fallback_client = ids[1] if ids is not None else 0
        if len(raw) > min(self.max_frame_bytes, (self.max_frame_bits + 7) // 8):
            return self._reject(
                round_id=fallback_round,
                client_id=fallback_client,
                reason=RejectCode.OVERSIZED_FRAME,
                detail=f"frame bytes={len(raw)}",
            )
        try:
            decoded = decode_payload(
                raw, expected_d=None, max_frame_bits=self.max_frame_bits
            )
        except ValueError as exc:
            msg = str(exc)
            if "dimension mismatch" in msg:
                reject_reason = RejectCode.DIMENSION_MISMATCH
            elif "wire_bits" in msg or "frame length" in msg:
                reject_reason = RejectCode.INVALID_WIRE_BITS
            elif "oversized" in msg:
                reject_reason = RejectCode.OVERSIZED_FRAME
            else:
                reject_reason = RejectCode.MALFORMED_FRAME
            return self._reject(
                round_id=fallback_round,
                client_id=fallback_client,
                reason=reject_reason,
                detail=msg,
            )

        header = decoded.header
        round_id = int(header.round_id)
        client_id = int(header.client_id)
        if header.d != self.model_dim:
            return self._reject(
                round_id=round_id,
                client_id=client_id,
                reason=RejectCode.DIMENSION_MISMATCH,
                detail=f"frame d={header.d}, expected {self.model_dim}",
            )
        digest = hashlib.sha256(raw).digest()
        key = (round_id, client_id)
        cached = self._replay_cache.get(key)
        if cached is not None:
            self._replay_cache.move_to_end(key)
            if cached.frame_digest == digest:
                prior = cached.outcome
                return self._record(
                    round_id=round_id,
                    client_id=client_id,
                    outcome=ProtocolOutcome(
                        response_frame=prior.response_frame,
                        accepted=prior.accepted,
                        update_applied=False,
                        message_type=prior.message_type,
                        reason=prior.reason,
                        detail="idempotent replay of stored response",
                    ),
                )
            return self._reject(
                round_id=round_id,
                client_id=client_id,
                reason=RejectCode.DUPLICATE_CLIENT,
                detail=(
                    f"different frame for already-processed key "
                    f"round={round_id} client_id={client_id}"
                ),
            )
        if round_id in self._closed_rounds:
            return self._reject(
                round_id=round_id,
                client_id=client_id,
                reason=RejectCode.ROUND_CLOSED,
                detail=f"round {round_id} is closed",
            )
        if round_id != self.current_round:
            return self._reject(
                round_id=round_id,
                client_id=client_id,
                reason=RejectCode.STALE_ROUND,
                detail=f"frame round={round_id}, current={self.current_round}",
            )
        self._used_rounds.add(round_id)
        if client_id in self._seen_clients:
            return self._reject(
                round_id=round_id,
                client_id=client_id,
                reason=RejectCode.DUPLICATE_CLIENT,
                detail=f"duplicate client_id={client_id} in round {round_id}",
            )
        if header.message_type in (MessageType.ACCEPT, MessageType.REJECT):
            return self._reject(
                round_id=round_id,
                client_id=client_id,
                reason=RejectCode.INVALID_FIELD,
                detail="client frame cannot be ACK/REJECT",
            )
        if header.message_type == MessageType.NO_UPDATE:
            self._seen_clients.add(client_id)
            no_update_reason = header.reason or NoUpdateReason.DEADLINE_EXCEEDED
            frame_ack = encode_no_update(
                round_id=self.current_round,
                client_id=client_id,
                sample_count=0,
                reason=no_update_reason,
                d=self.model_dim,
            )
            outcome = ProtocolOutcome(
                response_frame=frame_ack,
                accepted=True,
                update_applied=False,
                message_type="NO_UPDATE",
                reason=no_update_reason.value,
            )
            self._remember_replay(round_id, client_id, digest, outcome)
            return self._record(
                round_id=round_id,
                client_id=client_id,
                outcome=outcome,
            )

        # Valid UPDATE
        if decoded.values is None:
            return self._reject(
                round_id=round_id,
                client_id=client_id,
                reason=RejectCode.MALFORMED_FRAME,
                detail="UPDATE missing reconstructed values",
            )
        self._seen_clients.add(client_id)
        delta_flat = torch.from_numpy(decoded.values.copy())
        delta_parts = [
            part.reshape(shape)
            for part, shape in zip(
                torch.split(delta_flat, self._param_numels),
                self._param_shapes,
                strict=True,
            )
        ]
        self._active_deltas.append(delta_parts)
        self._active_counts.append(int(header.sample_count))
        ack = encode_ack(
            round_id=round_id,
            client_id=client_id,
            accepted=True,
            d=self.model_dim,
            sample_count=header.sample_count,
        )
        outcome = ProtocolOutcome(
            response_frame=ack,
            accepted=True,
            update_applied=True,
            message_type="ACCEPT",
        )
        self._remember_replay(round_id, client_id, digest, outcome)
        return self._record(
            round_id=round_id,
            client_id=client_id,
            outcome=outcome,
        )

    def finalize_round(self) -> torch.Tensor | list[torch.Tensor]:
        """Aggregate accepted updates, close the round, and clear pending updates.

        Calling this again for an already-closed round is an idempotent no-op that
        returns the current weights without applying updates again.
        """
        if self.current_round in self._closed_rounds:
            assert isinstance(self.weights, list)
            return [w.detach().clone() for w in self.weights]
        current = [w.detach().clone() for w in self.weights]
        next_weights = aggregate_active_updates(
            current,
            self._flatten_active(),
            self._active_counts,
            lr_server=self.lr_server,
            norm_clip=self.norm_clip,
            eps=self.eps,
        )
        if isinstance(self.weights, list):
            self.weights = [w.detach().clone() for w in next_weights]
            result: torch.Tensor | list[torch.Tensor] = self.weights
        else:
            self.weights = next_weights
            result = next_weights
        self._closed_rounds.add(self.current_round)
        self._used_rounds.add(self.current_round)
        self._seen_clients = set()
        self._active_deltas = []
        self._active_counts = []
        return result

    def model_payload(self) -> bytes:
        """Flat little-endian float32 downlink payload for the current global model."""
        assert not isinstance(self.weights, torch.Tensor)
        return encode_model_payload(self.weights)


# ---------------------------------------------------------------------------
# Length-prefixed TCP helpers (4-byte big-endian length + bounded payload)
# ---------------------------------------------------------------------------


def send_frame(sock: socket.socket, payload: bytes) -> None:
    if len(payload) > MAX_FRAME_BYTES:
        raise ValueError("frame exceeds MAX_FRAME_BYTES")
    sock.sendall(struct.pack(">I", len(payload)) + payload)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError("connection closed mid-frame")
        buf.extend(chunk)
    return bytes(buf)


def recv_frame(
    sock: socket.socket,
    *,
    max_frame_bytes: int = MAX_FRAME_BYTES,
) -> bytes:
    header = _recv_exact(sock, 4)
    length = struct.unpack(">I", header)[0]
    if length > min(MAX_FRAME_BYTES, int(max_frame_bytes)):
        raise ValueError(f"oversized TCP frame length {length}")
    return _recv_exact(sock, length)


class ProtocolTCPServer:
    """Minimal bounded length-prefixed TCP server wrapping FederatedServerState."""

    def __init__(
        self,
        state: FederatedServerState,
        host: str = "127.0.0.1",
        port: int = 9000,
    ) -> None:
        self.state = state
        self.host = host
        self.port = port
        self._sock: socket.socket | None = None
        self._stop = False

    def handle_connection(self, conn: socket.socket) -> None:
        with conn:
            while not self._stop:
                try:
                    frame = recv_frame(conn, max_frame_bytes=self.state.max_frame_bytes)
                except (ConnectionError, OSError):
                    return
                except ValueError:
                    return
                outcome = self.state.process_frame(frame)
                try:
                    send_frame(conn, outcome.response_frame)
                except OSError:
                    return

    def serve_forever(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as srv:
            srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            srv.bind((self.host, self.port))
            srv.listen(8)
            self._sock = srv
            self._stop = False
            while not self._stop:
                try:
                    conn, _ = srv.accept()
                except OSError:
                    break
                self.handle_connection(conn)

    def shutdown(self) -> None:
        self._stop = True
        if self._sock is not None:
            with contextlib.suppress(OSError):
                self._sock.close()
