"""Regression tests for D3.1 budget/menu/residual rules and the bounded wire protocol."""

from __future__ import annotations

import copy
import json
import socket
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from heterocomp.compression.quantizer import dual_init_2bit_quantize_np
from heterocomp.compression.unified import UnifiedRDController, _deterministic_topk_desc_idx
from heterocomp.compression.wire_bits import (
    FRAME_HEADER_BYTES,
    MAX_MODEL_DIM,
    NO_UPDATE_WIRE_BITS,
    MessageType,
    RejectCode,
    actual_sparse_wire_bits,
    decode_payload,
    dense_wire_bits,
    encode_ack,
    encode_no_update,
    encode_payload,
    golomb_rice_index_bits,
    peek_frame_ids,
)
from heterocomp.config import load_config
from heterocomp.data.loaders import DatasetBundle
from heterocomp.eval.plotting import aggregate_summary_table, summarize_runs
from heterocomp.fl.runner import _true_channel_check, run_fl_experiment
from heterocomp.fl.server import (
    FederatedServerState,
    aggregate_active_updates,
    commit_or_decay_residual,
    decode_model_payload,
    encode_model_payload,
    recv_frame,
    send_frame,
)
from heterocomp.repro import protocol_sha256
from heterocomp.systems.budget import (
    compute_client_budget,
    compute_max_payload_bits,
)
from heterocomp.types import ChannelSample, HardwareTier, NoUpdateReason

ROOT_DIR = Path(__file__).resolve().parents[1]


def _tier(
    *,
    effective_flops: float = 50e6,
    active_power_w: float = 0.5,
    max_energy_j: float = 3.0,
) -> HardwareTier:
    return HardwareTier(
        name="tier1_esp32s3",
        device="ESP32-S3",
        effective_flops=effective_flops,
        active_power_w=active_power_w,
        max_energy_j=max_energy_j,
    )


def _synthetic_bundle() -> DatasetBundle:
    rng = np.random.default_rng(13)
    clients_x = [rng.normal(size=(24, 46)).astype(np.float32) for _ in range(5)]
    clients_y = [rng.integers(0, 15, size=(24,), dtype=np.int64) for _ in range(5)]
    return DatasetBundle(
        name="edge_iiot",
        train_clients_x=clients_x,
        train_clients_y=clients_y,
        val_x=rng.normal(size=(24, 46)).astype(np.float32),
        val_y=rng.integers(0, 15, size=(24,), dtype=np.int64),
        test_x=rng.normal(size=(12, 46)).astype(np.float32),
        test_y=rng.integers(0, 15, size=(12,), dtype=np.int64),
        num_classes=15,
        metric_name="macro_f1",
    )


def _run_cfg(rounds: int = 1) -> dict:
    cfg = load_config(ROOT_DIR / "configs" / "base.yaml")
    cfg["federated"]["server_rounds"] = rounds
    cfg["federated"]["local_steps_S"] = 1
    cfg["federated"]["batch_size"] = 8
    return cfg


def _update_frame(
    *,
    round_id: int,
    client_id: int,
    sample_count: int,
    d: int,
    bit_width: int = 1,
    values: np.ndarray | None = None,
) -> bytes:
    if values is None:
        values = np.ones(d, dtype=np.float32)
        values[::2] = -1.0
    if bit_width == 1:
        scale_a = 1.0
        scale_b = None
        arm_name = "dense_1b"
        wire_bits = dense_wire_bits(1, d)
    elif bit_width == 2:
        scale_a = 0.5
        scale_b = 2.0
        arm_name = "dense_2b"
        wire_bits = dense_wire_bits(2, d, extra_scale_bits=32)
    else:
        raise ValueError(bit_width)
    return encode_payload(
        values,
        round_id=round_id,
        client_id=client_id,
        sample_count=sample_count,
        d=d,
        k=d,
        bit_width=bit_width,
        arm_name=arm_name,
        wire_bits=wire_bits,
        scale_a=scale_a,
        scale_b=scale_b,
    )


class TestGrossBudgetContract(unittest.TestCase):
    def test_single_gross_ledger_matches_wrapper_without_reserve(self) -> None:
        tier = _tier(max_energy_j=1_000.0)
        channel = ChannelSample(rate_bps=500_000.0, access_delay_s=0.1, deadline_s=1.1)
        budget = compute_client_budget(tier, channel, comp_time_s=0.05)
        self.assertIsNone(budget.infeasible_reason)
        self.assertTrue(budget.feasible)
        self.assertFalse(budget.energy_binding)
        self.assertEqual(budget.total_bits, int(500_000.0 * 1.0))
        b_max, reason = compute_max_payload_bits(tier, channel, comp_time_s=0.05)
        self.assertEqual(b_max, budget.total_bits)
        self.assertIsNone(reason)

    def test_energy_and_deadline_infeasible_paths(self) -> None:
        channel = ChannelSample(rate_bps=500_000.0, access_delay_s=0.1, deadline_s=1.1)
        hungry = compute_client_budget(_tier(max_energy_j=0.01), channel, comp_time_s=1.0)
        self.assertEqual(hungry.total_bits, 0)
        self.assertEqual(hungry.infeasible_reason, NoUpdateReason.ENERGY_EXCEEDED)
        self.assertTrue(hungry.energy_binding)
        self.assertFalse(hungry.feasible)

        late_channel = ChannelSample(rate_bps=500_000.0, access_delay_s=1.0, deadline_s=1.0)
        late = compute_client_budget(_tier(), late_channel, comp_time_s=0.05)
        self.assertEqual(late.total_bits, 0)
        self.assertEqual(late.infeasible_reason, NoUpdateReason.DEADLINE_EXCEEDED)
        self.assertFalse(late.feasible)


class TestWireProtocolContract(unittest.TestCase):
    def _assert_wire_layout(self, raw: bytes, wire_bits: int) -> None:
        self.assertEqual(len(raw), (wire_bits + 7) // 8)
        rem = wire_bits % 8
        if rem:
            pad = 8 - rem
            self.assertEqual(raw[-1] & ((1 << pad) - 1), 0)

    def test_dense_and_sparse_roundtrips_with_padding_and_2bit_metadata(self) -> None:
        # Dense 1-bit
        d = 65
        vals = np.where(np.arange(d) % 2 == 0, 0.5, -0.5).astype(np.float32)
        wire = dense_wire_bits(1, d)
        raw = encode_payload(
            vals, round_id=7, client_id=3, sample_count=11, d=d, k=d,
            bit_width=1, arm_name="dense_1b", wire_bits=wire, scale_a=0.5,
        )
        self._assert_wire_layout(raw, wire)
        self.assertEqual(peek_frame_ids(raw), (7, 3))
        dec = decode_payload(raw, expected_d=d)
        self.assertEqual(dec.header.message_type, MessageType.UPDATE)
        self.assertEqual(dec.header.arm_name, "dense_1b")
        self.assertEqual(dec.header.bit_width, 1)
        self.assertEqual(dec.header.index_mode, 0)
        self.assertEqual(dec.header.wire_bits, wire)
        self.assertAlmostEqual(dec.scale_a or 0.0, 0.5)
        self.assertIsNone(dec.scale_b)
        self.assertIsNone(dec.selected_indices)
        np.testing.assert_allclose(dec.values, vals)

        # Dense 2-bit Dual-Init (both c1/c2 carried explicitly)
        d2 = 64
        vals2 = np.tile(np.array([0.5, -0.5, 2.0, -2.0], dtype=np.float32), d2 // 4)
        wire2 = dense_wire_bits(2, d2, extra_scale_bits=32)
        raw2 = encode_payload(
            vals2, round_id=8, client_id=4, sample_count=9, d=d2, k=d2,
            bit_width=2, arm_name="dense_2b", wire_bits=wire2,
            scale_a=0.5, scale_b=2.0,
        )
        self._assert_wire_layout(raw2, wire2)
        self.assertEqual(len(raw2), 48 + 4 + 4 + d2 * 2 // 8)
        dec2 = decode_payload(raw2, expected_d=d2)
        self.assertAlmostEqual(dec2.scale_a or 0.0, 0.5)
        self.assertAlmostEqual(dec2.scale_b or 0.0, 2.0)
        np.testing.assert_allclose(dec2.values, vals2)

        # Sparse 1-bit with non-byte-aligned Golomb-Rice indices and zero padding
        ds = 1000
        idx = np.array([1, 17, 18, 200, 401, 777], dtype=np.int64)
        k = len(idx)
        sc = np.zeros(ds, dtype=np.float32)
        sc[idx] = np.where(np.arange(k) % 2 == 0, 0.75, -0.75)
        wires = actual_sparse_wire_bits(idx, 1, ds)
        self.assertNotEqual(wires % 8, 0)
        raws = encode_payload(
            sc, round_id=9, client_id=5, sample_count=2, d=ds, k=k,
            bit_width=1, arm_name="sp_1b", wire_bits=wires, scale_a=0.75,
            selected_indices=idx,
        )
        self._assert_wire_layout(raws, wires)
        decs = decode_payload(raws, expected_d=ds)
        self.assertEqual(decs.header.index_mode, 1)
        self.assertIsNotNone(decs.selected_indices)
        np.testing.assert_array_equal(decs.selected_indices, idx)
        np.testing.assert_allclose(decs.values, sc)

        # Sparse 2-bit with Golomb-Rice indices and both centroids
        sc2 = np.zeros(ds, dtype=np.float32)
        sc2[idx] = np.array([0.5, -0.5, 2.0, -2.0, 0.5, -0.5], dtype=np.float32)
        wire2s = actual_sparse_wire_bits(idx, 2, ds, extra_scale_bits=32)
        raw2s = encode_payload(
            sc2, round_id=10, client_id=6, sample_count=3, d=ds, k=k,
            bit_width=2, arm_name="sp_2b", wire_bits=wire2s,
            scale_a=0.5, scale_b=2.0, selected_indices=idx,
        )
        self._assert_wire_layout(raw2s, wire2s)
        dec2s = decode_payload(raw2s, expected_d=ds)
        self.assertAlmostEqual(dec2s.scale_b or 0.0, 2.0)
        np.testing.assert_allclose(dec2s.values, sc2)

        # Sparse 4-bit using bitmask index mode (dense bitmask cheaper than Golomb-Rice)
        db = 128
        idxb = np.round(np.linspace(0, db - 1, 44)).astype(np.int64)
        kb = len(idxb)
        self.assertGreater(golomb_rice_index_bits(idxb, db), db)
        valsb = np.zeros(db, dtype=np.float32)
        levels = np.arange(-7, 8, dtype=np.float32) / 7.0
        valsb[idxb] = np.resize(levels, kb)
        wireb = actual_sparse_wire_bits(idxb, 4, db)
        rawb = encode_payload(
            valsb, round_id=11, client_id=7, sample_count=4, d=db, k=kb,
            bit_width=4, arm_name="sp_4b", wire_bits=wireb, scale_a=1.0,
            selected_indices=idxb,
        )
        self._assert_wire_layout(rawb, wireb)
        decb = decode_payload(rawb, expected_d=db)
        self.assertEqual(decb.header.index_mode, 2)
        np.testing.assert_array_equal(decb.selected_indices, idxb)
        np.testing.assert_allclose(decb.values, valsb, atol=1e-6)

    def test_guard_roundtrip_and_no_update_ack_reject(self) -> None:
        d = 33
        vals = np.where(np.arange(d) % 2 == 0, 0.25, -0.25).astype(np.float32)
        wire = dense_wire_bits(1, d, guard_triggered=True)
        raw = encode_payload(
            vals, round_id=1, client_id=2, sample_count=5, d=d, k=d,
            bit_width=1, arm_name="dense_1b", wire_bits=wire,
            scale_a=0.5, alpha_guard=0.5, guard_triggered=True,
        )
        self._assert_wire_layout(raw, wire)
        dec = decode_payload(raw, expected_d=d)
        self.assertTrue(dec.header.guard_triggered)
        self.assertAlmostEqual(dec.alpha_guard or 0.0, 0.5)
        np.testing.assert_allclose(dec.values, vals)

        nun = encode_no_update(
            round_id=2, client_id=9, sample_count=0,
            reason=NoUpdateReason.ENERGY_EXCEEDED, d=d,
        )
        self._assert_wire_layout(nun, NO_UPDATE_WIRE_BITS)
        self.assertEqual(len(nun), 49)
        dn = decode_payload(nun, expected_d=d)
        self.assertEqual(dn.header.message_type, MessageType.NO_UPDATE)
        self.assertEqual(dn.header.reason, NoUpdateReason.ENERGY_EXCEEDED)
        self.assertIsNone(dn.values)

        ack = encode_ack(round_id=2, client_id=9, accepted=True, d=d, sample_count=5)
        da = decode_payload(ack, expected_d=d)
        self.assertEqual(da.header.message_type, MessageType.ACCEPT)
        self.assertIsNone(da.header.reject_reason)

        rej = encode_ack(
            round_id=2, client_id=9, accepted=False,
            reject_reason=RejectCode.DUPLICATE_CLIENT, d=d,
        )
        dr = decode_payload(rej, expected_d=d)
        self.assertEqual(dr.header.message_type, MessageType.REJECT)
        self.assertEqual(dr.header.reject_reason, RejectCode.DUPLICATE_CLIENT)

    def test_decoder_rejects_malformed_oversized_bounds_and_padding(self) -> None:
        d = 1000
        idx = np.array([1, 17, 18, 200, 401, 777], dtype=np.int64)
        sc = np.zeros(d, dtype=np.float32)
        sc[idx] = np.array([0.5, -0.5, 0.5, -0.5, 0.5, -0.5], dtype=np.float32)
        wire = actual_sparse_wire_bits(idx, 1, d)
        raw = encode_payload(
            sc, round_id=1, client_id=1, sample_count=1, d=d, k=len(idx),
            bit_width=1, arm_name="sp_1b", wire_bits=wire, scale_a=0.5,
            selected_indices=idx,
        )
        cases: list[tuple[bytes, dict]] = [
            (b"", {}),
            (raw[:10], {}),
            (raw + b"\x00" * ((d + 7) // 8 + 70000), {}),
            (raw[:-1], {}),
            ("not-bytes", {}),  # type: ignore[list-item]
            (b"\x02" + raw[1:], {"expected_d": d}),  # version mutation
            (raw[:1] + bytes([99]) + raw[2:], {"expected_d": d}),  # unknown message type
        ]
        for payload, kwargs in cases:
            with self.assertRaises(ValueError):
                decode_payload(payload, **kwargs)

        # Non-zero reserved bits
        bad_reserved = bytearray(raw)
        bad_reserved[30] = 1
        with self.assertRaises(ValueError):
            decode_payload(bytes(bad_reserved), expected_d=d)

        # Unknown flags bit
        bad_flags = bytearray(raw)
        flags = struct.unpack_from(">H", bad_flags, 2)[0] | 0x0004
        struct.pack_into(">H", bad_flags, 2, flags)
        with self.assertRaises(ValueError):
            decode_payload(bytes(bad_flags), expected_d=d)

        # Header wire_bits mismatch vs actual frame length
        bad_wire = bytearray(raw)
        old_wire = struct.unpack_from(">I", bad_wire, 26)[0]
        struct.pack_into(">I", bad_wire, 26, old_wire + 8)
        with self.assertRaises(ValueError):
            decode_payload(bytes(bad_wire), expected_d=d)

        # Non-zero padding bit after logical wire_bits
        bad_pad = bytearray(raw)
        if wire % 8:
            bad_pad[-1] |= 1
            with self.assertRaises(ValueError):
                decode_payload(bytes(bad_pad), expected_d=d)

        # Unexpected dimension mismatch
        with self.assertRaises(ValueError):
            decode_payload(raw, expected_d=d + 1)

        # Non-finite scale / invalid 2-bit missing scale_b / noncanonical index mode
        bad_scale = bytearray(_update_frame(round_id=1, client_id=1, sample_count=1, d=16))
        struct.pack_into(">I", bad_scale, FRAME_HEADER_BYTES, 0x7FC00000)  # NaN
        with self.assertRaises(ValueError):
            decode_payload(bytes(bad_scale), expected_d=16)

        two_bit = bytearray(
            encode_payload(
                np.tile(np.array([0.5, -0.5, 2.0, -2.0], dtype=np.float32), 4),
                round_id=1, client_id=1, sample_count=1, d=16, k=16,
                bit_width=2, arm_name="dense_2b",
                wire_bits=dense_wire_bits(2, 16, extra_scale_bits=32),
                scale_a=0.5, scale_b=2.0,
            )
        )
        struct.pack_into(">H", two_bit, 2, struct.unpack_from(">H", two_bit, 2)[0] & ~0x0002)
        with self.assertRaises(ValueError):
            decode_payload(bytes(two_bit), expected_d=16)

    def test_encoder_rejects_invalid_arguments(self) -> None:
        d = 16
        vals = np.zeros(d, dtype=np.float32)
        common = dict(
            round_id=1, client_id=1, sample_count=1, d=d, k=d,
            bit_width=1, arm_name="dense_1b",
            wire_bits=dense_wire_bits(1, d), scale_a=0.5,
        )
        bad_kwargs: list[dict] = [
            {**common, "d": MAX_MODEL_DIM + 1, "k": 1},
            {**common, "sample_count": 0},
            {**common, "bit_width": 3},
            {**common, "arm_name": "no_update"},
            {**common, "wire_bits": common["wire_bits"] + 1},
            {**common, "scale_a": float("nan")},
            {**common, "scale_a": -0.5},
            {**common, "scale_b": 1.0},
            {**common, "guard_triggered": True},
            {**common, "alpha_guard": 0.5},
            {**common, "k": d - 1, "arm_name": "sp_1b"},
        ]
        for kwargs in bad_kwargs:
            with self.assertRaises(ValueError):
                encode_payload(vals, **kwargs)

        # 2-bit requires both centroids and matching flags
        with self.assertRaises(ValueError):
            encode_payload(
                vals, round_id=1, client_id=1, sample_count=1, d=d, k=d,
                bit_width=2, arm_name="dense_2b",
                wire_bits=dense_wire_bits(2, d, extra_scale_bits=32),
                scale_a=0.5, scale_b=None,
            )
        # Sparse requires sorted ascending in-range indices and zero elsewhere
        sparse_vals = np.zeros(d, dtype=np.float32)
        sparse_vals[[2, 5]] = 0.5
        wire = actual_sparse_wire_bits(np.array([2, 5]), 1, d)
        with self.assertRaises(ValueError):
            encode_payload(
                sparse_vals, round_id=1, client_id=1, sample_count=1, d=d, k=2,
                bit_width=1, arm_name="sp_1b", wire_bits=wire, scale_a=0.5,
                selected_indices=np.array([5, 2]),
            )
        sparse_vals[3] = 0.5  # non-zero unselected coordinate
        with self.assertRaises(ValueError):
            encode_payload(
                sparse_vals, round_id=1, client_id=1, sample_count=1, d=d, k=2,
                bit_width=1, arm_name="sp_1b", wire_bits=wire, scale_a=0.5,
                selected_indices=np.array([2, 5]),
            )
        # Guard needs finite alpha in [0,1]; ACK/REJECT combinations are validated
        with self.assertRaises(ValueError):
            encode_payload(
                vals, round_id=1, client_id=1, sample_count=1, d=d, k=d,
                bit_width=1, arm_name="dense_1b",
                wire_bits=dense_wire_bits(1, d, guard_triggered=True),
                scale_a=0.5, guard_triggered=True, alpha_guard=1.5,
            )
        with self.assertRaises(ValueError):
            encode_ack(round_id=1, client_id=1, accepted=True, reject_reason=RejectCode.STALE_ROUND)
        with self.assertRaises(ValueError):
            encode_ack(round_id=1, client_id=1, accepted=False)


class TestProtocolServer(unittest.TestCase):
    def _state(self) -> FederatedServerState:
        weights = [torch.zeros(4), torch.zeros(3)]
        return FederatedServerState(model_dim=7, weights=weights, current_round=1)

    def test_accept_reject_duplicate_stale_dimension_and_no_update(self) -> None:
        state = self._state()
        delta = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float32)
        frame = _update_frame(round_id=1, client_id=0, sample_count=5, d=7, values=delta)
        out = state.process_frame(frame)
        self.assertTrue(out.accepted)
        self.assertTrue(out.update_applied)
        self.assertEqual(out.message_type, "ACCEPT")
        ack = decode_payload(out.response_frame, expected_d=7)
        self.assertEqual(ack.header.message_type, MessageType.ACCEPT)
        self.assertEqual((ack.header.round_id, ack.header.client_id), (1, 0))

        # Identical retransmission (lost ACK) replays the stored ACK and does not re-aggregate
        replay = state.process_frame(frame)
        self.assertTrue(replay.accepted)
        self.assertFalse(replay.update_applied)
        self.assertEqual(replay.message_type, "ACCEPT")
        self.assertEqual(replay.response_frame, out.response_frame)
        self.assertEqual(len(state._active_deltas), 1)

        # A different frame for the same key is still rejected as a duplicate
        dup = state.process_frame(
            _update_frame(round_id=1, client_id=0, sample_count=6, d=7, values=delta)
        )
        self.assertFalse(dup.accepted)
        self.assertEqual(dup.message_type, "REJECT")
        self.assertEqual(dup.reason, int(RejectCode.DUPLICATE_CLIENT.value))
        dup_resp = decode_payload(dup.response_frame, expected_d=7)
        self.assertEqual(dup_resp.header.reject_reason, RejectCode.DUPLICATE_CLIENT)

        # Stale/future round is rejected for a frame/key not in the replay cache
        state.start_round(2)
        stale = state.process_frame(
            _update_frame(round_id=1, client_id=5, sample_count=5, d=7, values=delta)
        )
        self.assertFalse(stale.accepted)
        self.assertEqual(stale.reason, int(RejectCode.STALE_ROUND.value))
        # Previous round client IDs are reset by start_round
        ok2 = state.process_frame(
            _update_frame(round_id=2, client_id=0, sample_count=5, d=7, values=delta)
        )
        self.assertTrue(ok2.accepted)
        with self.assertRaises(ValueError):
            state.start_round(1)

        # Dimension mismatch is rejected
        bad_d = _update_frame(round_id=2, client_id=1, sample_count=5, d=6, values=delta[:6])
        dim_out = state.process_frame(bad_d)
        self.assertFalse(dim_out.accepted)
        self.assertEqual(dim_out.reason, int(RejectCode.DIMENSION_MISMATCH.value))

        # NO_UPDATE is acknowledged with explicit reason and never aggregated
        nun = encode_no_update(
            round_id=2, client_id=2, sample_count=0,
            reason=NoUpdateReason.DEADLINE_EXCEEDED, d=7,
        )
        no_out = state.process_frame(nun)
        self.assertTrue(no_out.accepted)
        self.assertFalse(no_out.update_applied)
        self.assertEqual(no_out.message_type, "NO_UPDATE")
        self.assertEqual(no_out.reason, NoUpdateReason.DEADLINE_EXCEEDED.value)
        nun_resp = decode_payload(no_out.response_frame, expected_d=7)
        self.assertEqual(nun_resp.header.message_type, MessageType.NO_UPDATE)
        self.assertEqual(nun_resp.header.reason, NoUpdateReason.DEADLINE_EXCEEDED)

        # Malformed and oversized frames get explicit REJECT replies and events
        malformed = state.process_frame(b"\x00" * 48)
        self.assertFalse(malformed.accepted)
        self.assertEqual(malformed.reason, int(RejectCode.MALFORMED_FRAME.value))
        oversized = state.process_frame(b"\x00" * (state.max_frame_bytes + 1))
        self.assertFalse(oversized.accepted)
        self.assertEqual(oversized.reason, int(RejectCode.OVERSIZED_FRAME.value))
        client_ack = encode_ack(round_id=2, client_id=3, accepted=True, d=7)
        ack_as_request = state.process_frame(client_ack)
        self.assertFalse(ack_as_request.accepted)
        self.assertEqual(ack_as_request.reason, int(RejectCode.INVALID_FIELD.value))
        self.assertTrue(all("round_id" in e and "message_type" in e for e in state.events))

    def test_lost_ack_replay_after_round_close_and_bounded_cache(self) -> None:
        state = self._state()
        delta = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float32)
        frame = _update_frame(round_id=1, client_id=0, sample_count=5, d=7, values=delta)
        out = state.process_frame(frame)
        self.assertTrue(out.accepted)
        nun = encode_no_update(
            round_id=1, client_id=1, sample_count=0,
            reason=NoUpdateReason.DEADLINE_EXCEEDED, d=7,
        )
        nun_out = state.process_frame(nun)
        self.assertTrue(nun_out.accepted)
        state.finalize_round()
        weights_after_close = [w.clone() for w in state.weights]

        # Identical retransmissions still get the stored response after round close
        replay = state.process_frame(frame)
        self.assertTrue(replay.accepted)
        self.assertFalse(replay.update_applied)
        self.assertEqual(replay.message_type, "ACCEPT")
        self.assertEqual(replay.response_frame, out.response_frame)
        nun_replay = state.process_frame(nun)
        self.assertTrue(nun_replay.accepted)
        self.assertFalse(nun_replay.update_applied)
        self.assertEqual(nun_replay.message_type, "NO_UPDATE")
        self.assertEqual(nun_replay.response_frame, nun_out.response_frame)
        # Replaying after close did not re-queue updates; another finalize is a no-op
        state.finalize_round()
        for got, exp in zip(state.weights, weights_after_close, strict=True):
            torch.testing.assert_close(got, exp)

        # Different frame for an already-processed key is rejected even after close
        dup = state.process_frame(
            _update_frame(round_id=1, client_id=0, sample_count=6, d=7, values=delta)
        )
        self.assertFalse(dup.accepted)
        self.assertEqual(dup.reason, int(RejectCode.DUPLICATE_CLIENT.value))
        dup_resp = decode_payload(dup.response_frame, expected_d=7)
        self.assertEqual(dup_resp.header.reject_reason, RejectCode.DUPLICATE_CLIENT)

        # A new key for the closed round is rejected as ROUND_CLOSED
        closed = state.process_frame(
            _update_frame(round_id=1, client_id=2, sample_count=5, d=7, values=delta)
        )
        self.assertFalse(closed.accepted)
        self.assertEqual(closed.reason, int(RejectCode.ROUND_CLOSED.value))
        closed_resp = decode_payload(closed.response_frame, expected_d=7)
        self.assertEqual(closed_resp.header.reject_reason, RejectCode.ROUND_CLOSED)

        # The replay store is bounded; oldest keys are evicted.
        bounded = FederatedServerState(
            model_dim=7,
            weights=[torch.zeros(4), torch.zeros(3)],
            current_round=1,
            max_replay_entries=2,
        )
        for cid in range(3):
            accepted = bounded.process_frame(
                _update_frame(round_id=1, client_id=cid, sample_count=5, d=7, values=delta)
            )
            self.assertTrue(accepted.accepted)
        self.assertEqual(len(bounded._replay_cache), 2)
        self.assertEqual(list(bounded._replay_cache.keys()), [(1, 1), (1, 2)])

    def test_round_lifecycle_finalize_closes_and_no_reopen(self) -> None:
        state = self._state()
        delta = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float32)
        out = state.process_frame(
            _update_frame(round_id=1, client_id=0, sample_count=5, d=7, values=delta)
        )
        self.assertTrue(out.accepted)
        # Processing a frame in the current round marks it used for start_round purposes
        with self.assertRaises(ValueError):
            state.start_round(1)
        first = state.finalize_round()
        assert isinstance(first, list)
        first_snapshot = [w.clone() for w in state.weights]
        self.assertEqual(state._active_deltas, [])
        # A second finalize on the same closed round is a no-op and does not reapply updates
        second = state.finalize_round()
        assert isinstance(second, list)
        for got, exp in zip(second, first_snapshot, strict=True):
            torch.testing.assert_close(got, exp)
        with self.assertRaises(ValueError):
            state.start_round(1)

        state.start_round(2)
        with self.assertRaises(ValueError):
            state.start_round(2)
        out2 = state.process_frame(
            _update_frame(round_id=2, client_id=0, sample_count=5, d=7, values=delta)
        )
        self.assertTrue(out2.accepted)
        with self.assertRaises(ValueError):
            state.start_round(2)
        state.finalize_round()
        with self.assertRaises(ValueError):
            state.start_round(2)

    def test_aggregation_only_accepted_updates_and_empty_active_set(self) -> None:
        state = self._state()
        delta0 = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0], dtype=np.float32)
        out = state.process_frame(
            _update_frame(round_id=1, client_id=0, sample_count=3, d=7, values=delta0)
        )
        self.assertTrue(out.accepted)
        state.process_frame(encode_no_update(
            round_id=1, client_id=1, sample_count=0,
            reason=NoUpdateReason.ZERO_RESIDUAL, d=7,
        ))
        next_weights = state.finalize_round()
        expected = aggregate_active_updates(
            [torch.zeros(4), torch.zeros(3)],
            [[torch.from_numpy(delta0[:4]), torch.from_numpy(delta0[4:])]],
            [3],
        )
        assert isinstance(next_weights, list)
        self.assertEqual(len(next_weights), 2)
        for got, exp in zip(next_weights, expected, strict=True):
            torch.testing.assert_close(got, exp)

        # Empty active set keeps previous global weights exactly
        state.start_round(2)
        prev = [w.clone() for w in state.weights]
        unchanged = state.finalize_round()
        assert isinstance(unchanged, list)
        for got, old in zip(unchanged, prev, strict=True):
            torch.testing.assert_close(got, old)

    def test_commit_or_decay_residual_only_on_accept_and_no_cap(self) -> None:
        state = self._state()
        delta = np.ones(7, dtype=np.float32)
        frame = _update_frame(round_id=1, client_id=0, sample_count=2, d=7, values=delta)
        out = state.process_frame(frame)
        ack = decode_payload(out.response_frame, expected_d=7)
        r_vec = torch.full((7,), 3.0)
        e_prev = torch.full((7,), 1000.0)
        decoded_update = torch.from_numpy(delta)
        committed = commit_or_decay_residual(
            r_vec, e_prev, accepted_update=decoded_update, ack=ack, staleness_decay=0.9
        )
        torch.testing.assert_close(committed, r_vec - decoded_update)
        # Reject/no-update/timeout paths decay old residual by exactly 0.9 with no norm cap.
        rejected = decode_payload(
            encode_ack(
                round_id=1, client_id=0, accepted=False,
                reject_reason=RejectCode.STALE_ROUND, d=7,
            ),
            expected_d=7,
        )
        decayed = commit_or_decay_residual(
            r_vec, e_prev, accepted_update=decoded_update, ack=rejected, staleness_decay=0.9
        )
        torch.testing.assert_close(decayed, 0.9 * e_prev)
        timeout = commit_or_decay_residual(
            r_vec, e_prev, accepted_update=None, ack=None, staleness_decay=0.9
        )
        torch.testing.assert_close(timeout, 0.9 * e_prev)

        # Direct unified controller infeasible path also decays without any residual cap.
        controller = UnifiedRDController()
        _, next_e = controller.compress(
            torch.ones(10),
            torch.full((10,), 1000.0),
            total_bit_budget=0,
            infeasible_reason=NoUpdateReason.ENERGY_EXCEEDED,
        )
        torch.testing.assert_close(next_e, torch.full((10,), 900.0))

    def test_model_payload_and_tcp_framing(self) -> None:
        weights = [torch.tensor([1.0, -2.0, 3.5]), torch.tensor([0.0, 4.0])]
        blob = encode_model_payload(weights)
        self.assertEqual(len(blob), 5 * 4)
        decoded = decode_model_payload(blob, d=5)
        torch.testing.assert_close(decoded, torch.tensor([1.0, -2.0, 3.5, 0.0, 4.0]))
        with self.assertRaises(ValueError):
            decode_model_payload(blob[:-1], d=5)
        with self.assertRaises(ValueError):
            decode_model_payload(struct.pack("<f", float("nan")) * 5, d=5)
        with self.assertRaises(ValueError):
            decode_model_payload(blob, d=0)

        a, b = socket.socketpair()
        try:
            payload = _update_frame(round_id=1, client_id=0, sample_count=1, d=8)
            send_frame(a, payload)
            self.assertEqual(recv_frame(b), payload)
            a.sendall(struct.pack(">I", 5))
            with self.assertRaises(ValueError):
                recv_frame(b, max_frame_bytes=4)
            # connection closed mid-frame maps to ConnectionError
            a.sendall(struct.pack(">I", 10) + b"abc")
            a.close()
            with self.assertRaises(ConnectionError):
                recv_frame(b)
        finally:
            a.close()
            b.close()


class TestUnifiedRunnerAndMenu(unittest.TestCase):
    def test_heterocomp_matches_unified_bakeoff_and_downlink_accounting(self) -> None:
        bundle = _synthetic_bundle()
        with tempfile.TemporaryDirectory() as tmp:
            runs: dict[str, dict] = {}
            for method in ("heterocomp", "unified_rd_controller"):
                run_dir = Path(tmp) / method
                runs[method] = run_fl_experiment(
                    cfg=_run_cfg(rounds=2),
                    bundle=bundle,
                    track="track_a",
                    method=method,
                    seed=13,
                    run_dir=run_dir,
                    radio_speed="100kbps_tight",
                    lambda_rd=2.5,
                    skip_test_eval=True,
                )
                round_rows = [
                    json.loads(line)
                    for line in (run_dir / "round_metrics.jsonl").read_text().splitlines()
                    if line
                ]
                summary = runs[method]
                self.assertEqual(summary["bytes_to_target_accounting"], "uplink_only")
                self.assertFalse(summary["downlink_included_in_bytes_to_target"])
                self.assertEqual(
                    summary["total_sim_downlink_bytes"],
                    15247 * 4 * 2,
                )
                self.assertEqual(
                    summary["total_sim_downlink_bytes"],
                    sum(int(r["sim_round_downlink_bytes"]) for r in round_rows),
                )
                self.assertEqual(
                    summary["total_sim_bytes"],
                    sum(int(r["sim_round_bytes"]) for r in round_rows),
                )
                self.assertEqual(
                    int(round_rows[-1]["sim_cum_downlink_bytes"]),
                    summary["total_sim_downlink_bytes"],
                )
            keys = (
                "total_sim_bytes",
                "no_update_reason_counts",
                "final_val_score",
                "min_realized_delta",
                "bit_1_pct",
                "bit_2_pct",
                "bit_4_pct",
                "no_update_pct",
                "arm_dense_1b_pct",
                "arm_dense_2b_pct",
                "arm_sp_1b_pct",
                "arm_sp_2b_pct",
                "arm_sp_4b_pct",
                "arm_sp_8b_pct",
                "total_sim_downlink_bytes",
            )
            for key in keys:
                self.assertEqual(runs["heterocomp"][key], runs["unified_rd_controller"][key], msg=key)
            self.assertEqual(runs["heterocomp"]["arm_sp_8b_pct"], 0.0)

    def test_plotting_menu_tables_and_summary_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "runs" / "run_a"
            run_dir.mkdir(parents=True)
            summary = {
                "track": "track_a",
                "radio_speed": "100kbps_tight",
                "dataset": "edge_iiot",
                "method": "heterocomp",
                "seed": 13,
                "alpha": 0.5,
                "lr": 0.05,
                "final_val_score": 0.5,
                "final_test_score": 0.4,
                "total_sim_bytes": 1000,
                "deadline_miss_rate": 0.2,
                "guard_trigger_rate": 0.0,
                "bit_1_pct": 10.0,
                "bit_2_pct": 20.0,
                "bit_4_pct": 50.0,
                "no_update_pct": 20.0,
                "median_host_ctrl_ms": 0.5,
                "mean_sim_energy_j": 0.1,
                "reached_target": False,
            }
            (run_dir / "summary.json").write_text(json.dumps(summary))
            (run_dir / "round_metrics.jsonl").write_text(
                json.dumps({"round_idx": 1, "ema_score": 0.5, "sim_cum_bytes": 1000}) + "\n"
            )
            (run_dir / "client_metrics.jsonl").write_text(
                "\n".join(
                    [
                        json.dumps({"valid_update": True, "bit_width": 1}),
                        json.dumps({"valid_update": True, "bit_width": 2}),
                        json.dumps({"valid_update": True, "bit_width": 4}),
                        json.dumps({"valid_update": False, "bit_width": 0}),
                    ]
                )
                + "\n"
            )
            df = summarize_runs(Path(tmp) / "runs")
            self.assertEqual(len(df), 1)
            agg = aggregate_summary_table(df)
            self.assertIn("bits_1_2_4_no", agg.columns)
            self.assertIn("bits_2_4_8_no", agg.columns)
            self.assertEqual(agg["bits_1_2_4_no"].iloc[0], "10.0/20.0/50.0/20.0")

    def test_profile_sbc_v1_schema_and_iteration_floor(self) -> None:
        cmd = [
            sys.executable,
            str(ROOT_DIR / "scripts" / "profile_sbc.py"),
            "--iters",
            "50",
            "--warmups",
            "0",
            "--dim",
            "500",
            "--b-max",
            "20000",
            "--threads",
            "1",
            "--label",
            "x86",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT_DIR)
        data = json.loads(proc.stdout)
        self.assertEqual(data["schema"], "profile_sbc_v1")
        self.assertEqual(data["controller"], "UnifiedRDController")
        self.assertEqual(data["iters"], 50)
        self.assertEqual(data["dim"], 500)
        self.assertEqual(data["torch_threads"], 1)
        self.assertEqual(data["label"], "x86")
        self.assertEqual(data["sparse_bits"], [1, 2, 4])
        self.assertGreater(data["median_ms"], 0.0)
        self.assertGreaterEqual(data["p95_ms"], data["min_ms"])
        self.assertGreater(data["peak_rss_mb"], 0.0)
        self.assertGreater(data["current_rss_mb"], 0.0)
        self.assertIn("board_model", data["device"])
        self.assertIn("valid_updates", data)
        bad_cmd = [str(item) for item in cmd]
        bad_cmd[bad_cmd.index("50")] = "49"
        bad = subprocess.run(
            bad_cmd,
            capture_output=True,
            text=True,
            cwd=ROOT_DIR,
        )
        self.assertNotEqual(bad.returncode, 0)

    def test_protocol_hash_tracks_menu_and_budget_contract(self) -> None:
        cfg = _run_cfg()
        base_hash = protocol_sha256(cfg)
        changed_menu = copy.deepcopy(cfg)
        changed_menu["compression"]["bit_set"] = [1, 2]
        self.assertNotEqual(protocol_sha256(changed_menu), base_hash)
        changed_sparse = copy.deepcopy(cfg)
        changed_sparse["compression"]["unified"]["sparse_bits"] = [2, 4]
        self.assertNotEqual(protocol_sha256(changed_sparse), base_hash)
        changed_flops = copy.deepcopy(cfg)
        changed_flops["models"]["uci_har"]["flops_per_sample_mflops"] = 5.0
        self.assertNotEqual(protocol_sha256(changed_flops), base_hash)

    def test_enforce_energy_cap_flag_in_budget_and_channel_check(self) -> None:
        tier = _tier(effective_flops=50e6, active_power_w=0.5, max_energy_j=3.0)
        channel = ChannelSample(rate_bps=100_000.0, access_delay_s=0.05, deadline_s=1.5)
        comp_time_s = 169.2672

        capped = compute_client_budget(tier, channel, comp_time_s, enforce_energy_cap=True)
        self.assertEqual(capped.infeasible_reason, NoUpdateReason.ENERGY_EXCEEDED)
        self.assertTrue(capped.energy_binding)
        self.assertEqual(capped.total_bits, 0)
        self.assertEqual(
            _true_channel_check(
                32_000,
                channel.rate_bps,
                channel.access_delay_s,
                channel.deadline_s,
                tier,
                comp_time_s,
                enforce_energy_cap=True,
            ),
            NoUpdateReason.ENERGY_EXCEEDED,
        )

        uncapped = compute_client_budget(tier, channel, comp_time_s, enforce_energy_cap=False)
        self.assertIsNone(uncapped.infeasible_reason)
        self.assertFalse(uncapped.energy_binding)
        self.assertEqual(uncapped.total_bits, 145_000)
        self.assertIsNone(
            _true_channel_check(
                32_000,
                channel.rate_bps,
                channel.access_delay_s,
                channel.deadline_s,
                tier,
                comp_time_s,
                enforce_energy_cap=False,
            )
        )

    def test_runner_enforce_energy_cap_false_unblocks_tier1_and_logs_energy(self) -> None:
        bundle = _synthetic_bundle()
        with tempfile.TemporaryDirectory() as tmp:
            cfg_on = _run_cfg(rounds=3)
            cfg_on["models"]["edge_iiot"]["flops_per_sample_mflops"] = 50.0
            cfg_on["deadlines"]["enforce_energy_cap"] = True
            summary_on = run_fl_experiment(
                cfg=cfg_on,
                bundle=bundle,
                track="track_a",
                method="heterocomp",
                seed=13,
                run_dir=Path(tmp) / "cap_on",
                radio_speed="100kbps_tight",
                skip_test_eval=True,
            )
            self.assertGreater(summary_on["energy_exceeded_rate"], 0.0)

            cfg_off = _run_cfg(rounds=3)
            cfg_off["models"]["edge_iiot"]["flops_per_sample_mflops"] = 50.0
            self.assertFalse(cfg_off["deadlines"]["enforce_energy_cap"])
            run_off_dir = Path(tmp) / "cap_off"
            summary_off = run_fl_experiment(
                cfg=cfg_off,
                bundle=bundle,
                track="track_a",
                method="heterocomp",
                seed=13,
                run_dir=run_off_dir,
                radio_speed="100kbps_tight",
                skip_test_eval=True,
            )
            self.assertFalse(summary_off["enforce_energy_cap"])
            self.assertEqual(summary_off["energy_exceeded_rate"], 0.0)
            records = [
                json.loads(line)
                for line in (run_off_dir / "client_metrics.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            tier1_accepted = [
                rec
                for rec in records
                if rec.get("tier") == "tier1_esp32s3" and rec.get("valid_update") is True
            ]
            self.assertGreater(len(tier1_accepted), 0)
            self.assertTrue(any(rec["sim_energy_j"] > 3.0 for rec in tier1_accepted))

    def test_dual_init_2bit_single_spike_proposition1_no_clipping(self) -> None:
        # Both n=1000 and n=2000 previously suffered from 99.9th percentile clipping on single spikes
        for n in (1000, 2000, 5000):
            for sign in (1.0, -1.0):
                vec = np.full(n, 0.01, dtype=np.float32)
                vec[0] = sign * 100.0
                q_out, c1, c2 = dual_init_2bit_quantize_np(vec)
                mse = float(np.sum((vec - q_out) ** 2))
                norm_sq = float(np.sum(vec**2))
                realized_delta = 1.0 - mse / norm_sq
                self.assertGreaterEqual(c2, 99.9)
                self.assertGreater(c1, 0.0)
                self.assertGreaterEqual(realized_delta, 0.99)

        # Property check over randomized single-spike vectors
        rng = np.random.default_rng(101)
        for _ in range(50):
            n = int(rng.integers(50, 3000))
            base = rng.uniform(-0.02, 0.02, size=n).astype(np.float32)
            idx = int(rng.integers(0, n))
            base[idx] = float(rng.choice([-1.0, 1.0]) * rng.uniform(50.0, 200.0))
            q_out, _, _ = dual_init_2bit_quantize_np(base)
            realized_delta = 1.0 - float(np.sum((base - q_out) ** 2)) / float(np.sum(base**2))
            self.assertGreaterEqual(realized_delta, 0.99)

    def test_deterministic_topk_tie_breaking_oracle_property(self) -> None:
        rng = np.random.default_rng(2026)
        # Constant vector tie-breaker must strictly select lowest indices ascending
        const = np.full(50, 3.5, dtype=np.float32)
        np.testing.assert_array_equal(_deterministic_topk_desc_idx(const, 12), np.arange(12))

        # Property oracle across 100 random tie-heavy nonnegative arrays
        for _ in range(100):
            d = int(rng.integers(10, 400))
            k = int(rng.integers(1, d + 1))
            # Quantized discrete levels guarantee heavy multi-way ties across Top-k cutoff
            levels = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 5.0], dtype=np.float32)
            abs_v = rng.choice(levels, size=d)
            oracle = np.lexsort((np.arange(d, dtype=np.int64), -abs_v))[:k]
            got = _deterministic_topk_desc_idx(abs_v, k)
            np.testing.assert_array_equal(got, oracle)

    def test_runner_supports_topk2_capped_gr_05_and_stc_capped_gr_10(self) -> None:
        bundle = _synthetic_bundle()
        with tempfile.TemporaryDirectory() as tmp:
            cfg = _run_cfg(rounds=2)
            for method, expected_b in (("topk2_capped_gr_05", 2), ("stc_capped_gr_10", 1)):
                s = run_fl_experiment(
                    cfg=cfg,
                    bundle=bundle,
                    track="track_a",
                    method=method,
                    seed=13,
                    run_dir=Path(tmp) / method,
                    radio_speed="100kbps_tight",
                    skip_test_eval=True,
                )
                self.assertEqual(s["method"], method)
                rows = [
                    json.loads(line)
                    for line in (Path(tmp) / method / "client_metrics.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                    if line.strip()
                ]
                active_bits = {int(r["bit_width"]) for r in rows if r["valid_update"]}
                self.assertEqual(active_bits, {expected_b})


if __name__ == "__main__":
    unittest.main()
