"""Stage P3 host-loopback E2E verification for the ESP32-S3 Wi-Fi/TCP protocol.

The C client in ``firmware/esp32s3/host/loopback_tcp_client.c`` links the same
portable ``bench_core.c`` + ``csrc/`` C11 core used by the ESP32-S3 firmware
and talks to ``scripts/esp32_hil_server.py`` over ``127.0.0.1``.  These tests
cover ACK, injected NACK, bad-CRC rejection, idempotent replay, EF residual
decay ``gamma = 0.9``, FP32/INT8 downlink, and the 1..99 simulator pool.
"""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
SERVER_SCRIPT = ROOT / "scripts" / "esp32_hil_server.py"
FIRMWARE_MAIN = ROOT / "firmware" / "esp32s3" / "main"
CLIENT_SRC = ROOT / "firmware" / "esp32s3" / "host" / "loopback_tcp_client.c"
CORE_SRC = FIRMWARE_MAIN / "bench_core.c"
CSRC_INCLUDE = ROOT / "csrc" / "include"
CSRC_SRCS = [
    ROOT / "csrc" / "src" / name
    for name in (
        "hc_arena.c",
        "hc_codec.c",
        "hc_controller.c",
        "hc_mlp.c",
        "hc_wire.c",
    )
]

EF_GAMMA = 0.9
UCI_HAR_D = 19238
EDGE_IIOT_D = 15247


def _find_c_compiler() -> str | None:
    candidates = [
        os.environ.get("CC"),
        shutil.which("gcc"),
        shutil.which("cc"),
        r"C:\Strawberry\c\bin\gcc.exe",
    ]
    for candidate in candidates:
        if candidate and Path(candidate).exists():
            return candidate
    return None


@pytest.fixture(scope="session")
def host_loopback_binary(tmp_path_factory: pytest.TempPathFactory) -> Path:
    compiler = _find_c_compiler()
    if compiler is None:
        pytest.skip("No host C compiler (gcc/cc) available for C11 loopback client")

    out_dir = tmp_path_factory.mktemp("esp32s3_host_loopback")
    binary = out_dir / ("loopback_tcp_client.exe" if os.name == "nt" else "loopback_tcp_client")
    cmd = [
        compiler,
        "-std=c11",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-I",
        str(FIRMWARE_MAIN),
        "-I",
        str(CSRC_INCLUDE),
        str(CLIENT_SRC),
        str(CORE_SRC),
        *[str(path) for path in CSRC_SRCS],
        "-o",
        str(binary),
    ]
    cmd.extend(["-lws2_32", "-lm"] if os.name == "nt" else ["-lm"])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    assert proc.returncode == 0, (
        f"C11 host loopback client build failed (rc={proc.returncode})\n"
        f"cmd: {cmd}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    )
    return binary


def _parse_json_lines(text: str) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("{"):
            events.append(json.loads(line))
    return events


def _run_hil(
    binary: Path,
    tmp_path: Path,
    *,
    rounds: int,
    dataset: str,
    client_args: list[str],
    server_args: list[str] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any], str]:
    log_path = tmp_path / f"esp32s3_hil_log_{dataset}_{rounds}.json"
    telemetry_path = tmp_path / f"esp32s3_hil_telemetry_{dataset}_{rounds}.jsonl"
    server_cmd = [
        sys.executable,
        "-u",
        str(SERVER_SCRIPT),
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--hil-rounds",
        str(rounds),
        "--dataset",
        dataset,
        "--client-kind",
        "host_loopback_c11_core",
        "--client-telemetry-file",
        str(telemetry_path),
        "--timeout",
        "20",
        "--save-log",
        str(log_path),
        *(server_args or []),
    ]
    server = subprocess.Popen(
        server_cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        assert server.stdout is not None
        ready_line = server.stdout.readline()
        assert ready_line.strip(), (
            "server exited before server_ready: "
            f"rc={server.poll()} stderr={server.stderr.read() if server.stderr else ''}"
        )
        ready = json.loads(ready_line)
        assert ready["event"] == "server_ready"
        assert ready["host"] == "127.0.0.1"
        port = int(ready["port"])
        assert port > 0

        client_cmd = [
            str(binary),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--dataset",
            dataset,
            "--timeout-ms",
            "15000",
            "--telemetry-file",
            str(telemetry_path),
            *client_args,
        ]
        client = subprocess.run(
            client_cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
            timeout=120,
        )
        assert client.returncode == 0, (
            f"host loopback client failed (rc={client.returncode})\n"
            f"stdout:\n{client.stdout}\nstderr:\n{client.stderr}"
        )
        client_events = _parse_json_lines(client.stdout)
        rounds_events = [e for e in client_events if e.get("event") == "round"]
        done_events = [e for e in client_events if e.get("event") == "done"]
        assert len(done_events) == 1, client.stdout
        assert done_events[0]["rounds_done"] == rounds, client.stdout
        assert len(rounds_events) == rounds, client.stdout

        try:
            server_stdout, server_stderr = server.communicate(timeout=120)
        except subprocess.TimeoutExpired:
            server.kill()
            server_stdout, server_stderr = server.communicate(timeout=30)
            pytest.fail(f"server did not exit\nstdout:\n{server_stdout}\nstderr:\n{server_stderr}")
        assert server.returncode == 0, (
            f"server failed (rc={server.returncode})\n"
            f"stdout:\n{server_stdout}\nstderr:\n{server_stderr}"
        )
        assert log_path.exists(), f"missing HIL log {log_path}"
        server_log = json.loads(log_path.read_text(encoding="utf-8"))
        return server_log, rounds_events, done_events[0], server_stdout + server_stderr
    finally:
        if server.poll() is None:
            server.kill()
            server.wait(timeout=30)


def test_loopback_ack_nack_bad_crc_replay_and_ef_residual(
    host_loopback_binary: Path,
    tmp_path: Path,
) -> None:
    server_log, rounds, done, _ = _run_hil(
        host_loopback_binary,
        tmp_path,
        rounds=5,
        dataset="uci_har",
        client_args=["--replay-round", "2", "--bad-crc-round", "1"],
        server_args=[
            "--inject-nack-rounds",
            "4",
            "--replay-rounds",
            "2",
            "--sim-clients",
            "99",
        ],
    )

    by_round = {int(item["round"]): item for item in rounds}
    assert sorted(by_round) == [1, 2, 3, 4, 5]
    assert done["dataset"] == "uci_har"

    # Round 1: corrupted outer CRC must be rejected without applying an update.
    r1 = by_round[1]
    assert r1["ack"] == "REJECT"
    assert r1["ack_valid"] == 1
    assert r1["ack_reason"] == 33  # 32 + RejectCode.MALFORMED_FRAME(1)
    assert r1["bad_crc_injected"] == 1
    assert r1["ef_norm_after"] == pytest.approx(0.0, abs=1e-12)

    # Round 2: ACCEPT, then identical replay returns the same ACK without a
    # second EF commit (client residual norm is unchanged by the replay).
    r2 = by_round[2]
    assert r2["ack"] == "ACCEPT"
    assert r2["replay_attempted"] == 1
    assert r2["replay_ack_same"] == 1
    assert r2["replay_ack_valid"] == 1
    assert r2["ef_norm_after"] > 0.0

    # Round 3: normal ACCEPT advances from the committed residual.
    r3 = by_round[3]
    assert r3["ack"] == "ACCEPT"
    assert r3["ef_norm_before"] == pytest.approx(r2["ef_norm_after"], rel=1e-9, abs=1e-12)
    assert r3["ef_norm_after"] > 0.0

    # Round 4: injected NACK (REJECT INVALID_FIELD=7 -> wire reason byte 39)
    # must decay the prior residual by exactly gamma = 0.9, not commit.
    r4 = by_round[4]
    assert r4["ack"] == "REJECT"
    assert r4["ack_valid"] == 1
    assert r4["ack_reason"] == 39  # 32 + RejectCode.INVALID_FIELD(7)
    assert r4["bad_crc_injected"] == 0
    assert r4["ef_norm_before"] == pytest.approx(r3["ef_norm_after"], rel=1e-9, abs=1e-12)
    assert r4["ef_norm_before"] > 0.0
    assert r4["ef_norm_after"] == pytest.approx(
        EF_GAMMA * r4["ef_norm_before"], rel=1e-4, abs=1e-9
    )

    # Round 5: subsequent ACCEPT commits a fresh residual after the decay.
    r5 = by_round[5]
    assert r5["ack"] == "ACCEPT"
    assert r5["ef_norm_after"] > 0.0

    # Server-side log: envelope, CRC, exact wire decoder, replay and EF ledger.
    assert server_log["schema"] == "esp32s3_hil_log_v1"
    assert server_log["client_kind"] == "host_loopback_c11_core"
    assert server_log["physical_hardware_verified"] is False
    assert server_log["workload"] == {"local_steps": 15, "batch_size": 32}
    assert server_log["budget_profile"] == "100kbps_tight"
    assert server_log["model"]["budget_trace_len"] == 200
    assert server_log["client_telemetry"]["chip_model"] == "host_loopback_c11_core"
    assert server_log["completed_rounds"] == 5
    assert server_log["totals"]["error"] is None
    assert server_log["totals"]["physical_accepts"] == 3
    assert server_log["totals"]["physical_rejects"] == 2
    assert server_log["totals"]["physical_bad_crc_rejections"] == 1
    assert server_log["totals"]["duplicate_commit_prevented"] is True

    checks = server_log["protocol_checks"]
    assert checks["envelope_magic_checked"] is True
    assert checks["envelope_crc32_checked"] is True
    assert checks["wire_decoder_exact"] is True
    assert checks["bad_crc_rejected"] is True
    assert checks["injected_nack_rounds_observed"] == [4]
    assert checks["replay_rounds_observed"] == [2]
    assert checks["all_requested_nack_rounds_observed"] is True
    assert checks["all_requested_replay_rounds_observed"] is True
    assert checks["replay_same_response_verified"] is True
    assert checks["duplicate_commit_prevented"] is True

    ef_verification = server_log["ef_residual_verification"]
    assert ef_verification["gamma"] == pytest.approx(EF_GAMMA)
    ledger = ef_verification["physical_client"]
    assert ledger["commit_rounds"] == [2, 3, 5]
    assert ledger["decay_rounds"] == [1, 4]
    assert ledger["replay_rounds"] == [2]
    assert ledger["bad_crc_rounds"] == [1]
    assert ledger["commit_count"] == 3
    assert ledger["decay_count"] == 2
    assert ledger["replay_noop_count"] == 1
    assert ledger["duplicate_commit_prevented"] is True

    sim_ef = server_log["ef_residual_verification"]["simulated_clients"]
    assert sim_ef["gamma_decay_verified"] is True
    assert sim_ef["max_decay_ratio_error"] < 1e-4
    assert sim_ef["commit_events"] > 0
    assert sim_ef["decay_events"] > 0

    rounds_log = {int(item["round"]): item for item in server_log["rounds"]}
    assert len(rounds_log) == 5
    for round_id, record in rounds_log.items():
        phys = record["physical_client"]
        assert phys["client_id"] == 0
        decoded = phys["decoded"]
        assert record["simulated_clients"]["count"] == 99
        assert record["downlink"]["format"] == "fp32"
        assert record["downlink"]["payload_bytes"] == UCI_HAR_D * 4
        assert record["downlink"]["flags"] == 1
        assert record["downlink"]["budget_profile"] == "100kbps_tight"
        assert record["downlink"]["budget_bits"] == int(
            server_log["model"]["budget_trace_bits"][round_id - 1]
        )
        telemetry = record["physical_client"]["telemetry"]
        assert telemetry["local_steps"] == 15
        assert telemetry["batch_size"] == 32
        assert telemetry["ack_rtt_ms"] >= 0.0
        if round_id == 1:
            assert decoded is None
        else:
            assert decoded is not None
            assert decoded["client_id"] == 0
            assert decoded["d"] == UCI_HAR_D
            assert decoded["round_id"] == round_id
            assert decoded["sample_count"] == 32
            assert decoded["wire_bits"] >= 384
            assert decoded["wire_bytes"] == (decoded["wire_bits"] + 7) // 8
            assert phys["wire_bytes"] == decoded["wire_bytes"]

    bad_round = rounds_log[1]["physical_client"]
    assert bad_round["bad_crc"] is True
    assert bad_round["decoded"] is None
    assert bad_round["envelope"]["crc_ok"] is False
    assert bad_round["envelope"]["error_reason"] == "bad_crc"
    assert "CRC-32" in bad_round["error"]
    assert bad_round["ef_action"] == "decay"

    replay_round = rounds_log[2]
    replay_phys = replay_round["physical_client"]
    replay_check = replay_round["replay_check"]
    assert replay_phys["accepted"] is True
    assert replay_phys["update_applied"] is True
    assert replay_phys["ef_action"] == "commit"
    assert replay_check["replayed"] is True
    assert replay_check["replay_identical"] is True
    assert replay_check["accepted"] is True
    assert replay_check["update_applied"] is False
    assert replay_check["ef_action"] == "noop_replay"
    assert replay_check["duplicate_commit_prevented"] is True
    assert replay_check["same_response_as_original"] is True
    assert replay_check["response"] == replay_phys["response"]
    assert replay_round["aggregate"]["physical_commit_events_total"] == 1

    nack_round = rounds_log[4]
    assert nack_round["physical_client"]["injected_nack"] is True
    assert nack_round["physical_client"]["accepted"] is False
    assert nack_round["physical_client"]["update_applied"] is False
    assert nack_round["physical_client"]["ef_action"] == "decay"
    assert nack_round["physical_client"]["response"]["ack"] == "REJECT"
    # Server log stores RejectCode.INVALID_FIELD's enum value (7); the wire
    # byte decoded by the firmware client is 32 + 7 = 39.
    assert nack_round["physical_client"]["response"]["reason"] == 7
    assert nack_round["aggregate"]["physical_commit_events_total"] == 2


def test_loopback_edge_iiot_int8_downlink(
    host_loopback_binary: Path,
    tmp_path: Path,
) -> None:
    server_log, rounds, done, _ = _run_hil(
        host_loopback_binary,
        tmp_path,
        rounds=2,
        dataset="edge_iiot",
        client_args=[],
        server_args=[
            "--downlink-format",
            "int8",
            "--sim-clients",
            "2",
            "--bit-budget",
            "8000",
            "--sim-bit-budget",
            "2000",
        ],
    )

    assert done["dataset"] == "edge_iiot"
    assert server_log["downlink_format"] == "int8"
    assert server_log["completed_rounds"] == 2
    assert server_log["totals"]["error"] is None
    assert server_log["physical_hardware_verified"] is False

    expected_payload = EDGE_IIOT_D + 6 * 4  # d int8 values + 6 FP32 tensor steps
    for record in server_log["rounds"]:
        assert record["downlink"]["format"] == "int8"
        assert record["downlink"]["payload_bytes"] == expected_payload
        assert record["downlink"]["envelope_bytes"] == 24 + expected_payload
        assert len(record["aggregate"]["int8_steps"]) == 6
        assert all(step >= 0.0 and np.isfinite(step) for step in record["aggregate"]["int8_steps"])
        decoded = record["physical_client"]["decoded"]
        assert decoded is not None
        assert decoded["d"] == EDGE_IIOT_D
        assert decoded["client_id"] == 0
        assert decoded["message_type"] in ("UPDATE", "NO_UPDATE")
        assert record["simulated_clients"]["count"] == 2

    by_round = {int(item["round"]): item for item in rounds}
    assert by_round[1]["downlink_format"] == "int8"
    assert by_round[1]["downlink_bytes"] == expected_payload
    assert by_round[1]["ack_valid"] == 1
    assert by_round[1]["ack"] in ("ACCEPT", "NO_UPDATE")
    assert by_round[2]["ack"] in ("ACCEPT", "NO_UPDATE")
    assert any(record["physical_client"]["accepted"] for record in server_log["rounds"])


def test_envelope_and_int8_downlink_contract() -> None:
    spec = importlib.util.spec_from_file_location("esp32_hil_server", SERVER_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(spec.name, None)
    assert isinstance(module, types.ModuleType)

    payload = np.arange(64, dtype=np.int8).tobytes() + bytes(8)
    envelope = module.encode_envelope(
        kind=module.KIND_WIRE,
        model_format=module.MODEL_FORMAT_FP32,
        round_id=7,
        replay_counter=3,
        payload=payload,
        flags=0x1234,
    )
    view = module.decode_envelope(envelope)
    assert view.kind == module.KIND_WIRE
    assert view.round_id == 7
    assert view.replay_counter == 3
    assert view.flags == 0x1234
    assert view.payload == payload
    assert view.crc32 == module.zlib.crc32(payload) & 0xFFFFFFFF

    corrupted = bytearray(envelope)
    corrupted[24 + 5] ^= 0x01
    with pytest.raises(module.EnvelopeError) as excinfo:
        module.decode_envelope(bytes(corrupted))
    assert excinfo.value.reason == "bad_crc"

    import torch

    weights = torch.linspace(-0.25, 0.25, steps=EDGE_IIOT_D, dtype=torch.float32)
    int8_payload, steps = module.encode_int8_downlink(
        weights, (46 * 128, 128, 128 * 64, 64, 64 * 15, 15)
    )
    assert len(int8_payload) == EDGE_IIOT_D + 24
    assert len(steps) == 6
    raw_q = np.frombuffer(int8_payload[:EDGE_IIOT_D], dtype=np.int8)
    assert raw_q.size == EDGE_IIOT_D
    reconstructed = np.empty(EDGE_IIOT_D, dtype=np.float32)
    offset = 0
    for size, step in zip((46 * 128, 128, 128 * 64, 64, 64 * 15, 15), steps, strict=True):
        reconstructed[offset : offset + size] = (
            raw_q[offset : offset + size].astype(np.float32) * np.float32(step)
        )
        offset += size
    assert offset == EDGE_IIOT_D
    err = np.abs(reconstructed - weights.numpy())
    assert float(err.max()) <= 0.25 / 127.0 + 1e-5
