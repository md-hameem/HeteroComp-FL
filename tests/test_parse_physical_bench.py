"""Unit tests for scripts/parse_physical_bench.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from parse_physical_bench import (  # noqa: E402
    build_report,
    parse_idf_size_json,
    parse_json_lines,
    summarize_ina226,
    summarize_s3_timings,
)


def test_parse_json_lines_ignores_esp_idf_noise(tmp_path: Path) -> None:
    log = tmp_path / "s3.log"
    log.write_text(
        "\n".join([
            "I (123) HC_APP: boot",
            "not json {broken",
            json.dumps({"mode": "standalone", "dataset": "uci_har", "train_ms": 10.5}),
            "[1, 2, 3]",
            "E (456) WIFI: noise",
        ]),
        encoding="utf-8",
    )
    rows = parse_json_lines(log)
    assert len(rows) == 1
    assert rows[0]["dataset"] == "uci_har"


def test_summarize_s3_timings_warmup_percentiles_memory_and_parity() -> None:
    records = [
        {
            "type": "parity_check",
            "dataset": "uci_har",
            "d": 19238,
            "seed": 123,
            "w_crc32_step1": "0x11111111",
            "w_crc32_step15": "0x22222222",
            "w_l2_norm_step15": 1.2345,
        },
        # Warmup row must be discarded
        {
            "mode": "standalone",
            "dataset": "uci_har",
            "warmup": True,
            "train_ms": 999.0,
            "ctrl_ms": 99.0,
            "encode_ms": 1.0,
            "full_round_ms": 1099.0,
            "free_internal_min_b": 50000,
            "largest_internal_block_b": 30000,
            "free_psram_min_b": 4000000,
            "stack_high_water_b": 8192,
        },
        *[
            {
                "mode": "standalone",
                "dataset": "uci_har",
                "warmup": False,
                "train_ms": float(v),
                "ctrl_ms": 2.0,
                "encode_ms": 1.0,
                "full_round_ms": float(v + 3),
                "free_internal_min_b": 45000 - i * 100,
                "largest_internal_block_b": 28000 - i * 100,
                "free_psram_min_b": 3900000,
                "stack_high_water_b": 7000 - i * 50,
            }
            for i, v in enumerate([10, 20, 30, 40, 50])
        ],
    ]
    timings, mem, parity = summarize_s3_timings(records)
    assert timings["uci_har"]["train_ms"]["n"] == 5
    assert timings["uci_har"]["train_ms"]["median"] == pytest.approx(30.0)
    assert timings["uci_har"]["train_ms"]["p95"] == pytest.approx(48.0)
    assert timings["uci_har"]["ctrl_encode_ms"]["median"] == pytest.approx(3.0)
    assert mem["free_internal_min_b"] == 44600
    assert mem["largest_internal_block_b"] == 27600
    assert mem["stack_high_water_b"] == 6800
    assert parity["uci_har"]["w_crc32_step15"] == "0x22222222"
    assert parity["uci_har"]["matched_host_c11"] is False

    # Confirm exact built-in golden match passes automatically
    _, _, parity_ok = summarize_s3_timings([
        {
            "type": "parity_check",
            "dataset": "uci_har",
            "d": 19238,
            "seed": 3237998080,
            "w_crc32_step1": "0x2128F00C",
            "w_crc32_step15": "0xB5113727",
            "w_l2_norm_step15": 4.01734801,
        }
    ])
    assert parity_ok["uci_har"]["matched_host_c11"] is True


def test_summarize_ina226_first_sample_zero_bias_and_phase_energy() -> None:
    samples = [
        {"mode": "ina226_logger", "uptime_ms": 0, "phase": 0, "power_mw": 100.0},
        {"mode": "ina226_logger", "uptime_ms": 1000, "phase": 0, "power_mw": 100.0},
        {"mode": "ina226_logger", "uptime_ms": 2000, "phase": 1, "power_mw": 300.0},
        {"mode": "ina226_logger", "uptime_ms": 3000, "phase": 2, "power_mw": 200.0},
        {"mode": "ina226_logger", "uptime_ms": 4000, "phase": 3, "power_mw": 400.0},
    ]
    out = summarize_ina226(samples)
    # Intervals: [0..1]: 100 mJ idle; [1..2]: 200 mJ train; [2..3]: 250 mJ ctrl_encode; [3..4]: 300 mJ tx_ack
    assert out["total_energy_mj"] == pytest.approx(850.0, abs=1e-3)
    assert out["idle_baseline_mw"] == pytest.approx(100.0, abs=1e-3)
    assert out["phases"]["idle"]["gross_energy_mj"] == pytest.approx(100.0, abs=1e-3)
    assert out["phases"]["train"]["gross_energy_mj"] == pytest.approx(200.0, abs=1e-3)
    assert out["phases"]["train"]["net_energy_mj"] == pytest.approx(100.0, abs=1e-3)
    assert out["phases"]["ctrl_encode"]["gross_energy_mj"] == pytest.approx(250.0, abs=1e-3)
    assert out["phases"]["tx_ack"]["gross_energy_mj"] == pytest.approx(300.0, abs=1e-3)


def test_parse_idf_size_json_and_build_report(tmp_path: Path) -> None:
    size_p = tmp_path / "size.json"
    size_p.write_text(
        json.dumps({
            "dram_data": 0,
            "dram_bss": 0,
            "used_dram": 0,
            "diram_data": 18936,
            "diram_bss": 16368,
            "used_diram": 35304,
            "used_iram": 88050,
            "flash_code": 576835,
            "flash_rodata": 138972,
            "total_size": 823049,
        }),
        encoding="utf-8",
    )
    parsed = parse_idf_size_json(size_p)
    assert parsed["static_dram_b"] == 35304
    assert parsed["dram_data_b"] == 18936
    assert parsed["dram_bss_b"] == 16368
    assert parsed["static_iram_b"] == 88050
    assert parsed["total_image_b"] == 823049

    rep = build_report(size_json=size_p, physical_verified=False)
    assert rep["physical_hardware_verified"] is False
    assert rep["percentile_method"] == "linear_interpolation_numpy"
    assert rep["idf_size"]["static_dram_b"] == 35304
