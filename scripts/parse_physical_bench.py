"""Parse ESP32-S3 + ESP32-C3 INA226 serial logs into a reproducible JSON benchmark summary.

Ignores non-JSON ESP-IDF boot/log lines safely, discards warmup rounds, reports
median/p95 timings (numpy linear interpolation), heap low-water marks, split
DRAM/IRAM sizes from ``idf.py size --format json``, per-phase trapezoidal
energy (gross + idle-subtracted net mJ), and 15-step parity checks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

PHASE_NAMES: tuple[str, ...] = ("idle", "train", "ctrl_encode", "tx_ack")
TIMING_KEYS: tuple[str, ...] = (
    "train_ms",
    "ctrl_ms",
    "encode_ms",
    "ctrl_encode_ms",
    "ack_rtt_ms",
    "full_round_ms",
)

# Verified host C11 golden parity references (GCC -std=c11 -O2 -fno-fast-math -ffp-contract=off).
DEFAULT_PARITY_REFS: dict[str, dict[str, Any]] = {
    "uci_har": {
        "d": 19238,
        "seed": 3237998080,
        "w_crc32_step1": "0x2128F00C",
        "w_crc32_step15": "0xB5113727",
        "w_l2_norm_step15": 4.01734801,
    },
    "edge_iiot": {
        "d": 15247,
        "seed": 3237998083,
        "w_crc32_step1": "0x4A17A2B8",
        "w_crc32_step15": "0xFEB9E648",
        "w_l2_norm_step15": 3.55809333,
    },
}


def parse_json_lines(path: Path) -> list[dict[str, Any]]:
    """Extract valid JSON objects from a raw serial capture, ignoring log noise."""
    out: list[dict[str, Any]] = []
    for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = raw.strip()
        if not line.startswith("{") or not line.endswith("}"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def _stat_summary(vals: list[float]) -> dict[str, Any] | None:
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": round(float(arr.mean()), 4),
        "median": round(float(np.percentile(arr, 50, method="linear")), 4),
        "p95": round(float(np.percentile(arr, 95, method="linear")), 4),
        "min": round(float(arr.min()), 4),
        "max": round(float(arr.max()), 4),
    }


def summarize_s3_timings(
    records: list[dict[str, Any]],
    *,
    drop_warmup: int = 0,
) -> tuple[dict[str, dict[str, Any]], dict[str, int | None], dict[str, dict[str, Any]]]:
    """Summarize timings per dataset, memory low-water marks, and parity checks."""
    by_ds: dict[str, list[dict[str, Any]]] = {}
    parity: dict[str, dict[str, Any]] = {}
    min_free_int: int | None = None
    min_largest_int: int | None = None
    min_free_psram: int | None = None
    min_stack_hwm: int | None = None

    for rec in records:
        if rec.get("type") == "parity_check":
            ds = str(rec.get("dataset", "unknown"))
            entry: dict[str, Any] = {
                "d": rec.get("d"),
                "seed": rec.get("seed"),
                "w_crc32_step1": rec.get("w_crc32_step1"),
                "w_crc32_step15": rec.get("w_crc32_step15"),
                "w_l2_norm_step15": rec.get("w_l2_norm_step15"),
            }
            ref = DEFAULT_PARITY_REFS.get(ds)
            if ref is not None:
                c1_ok = str(entry["w_crc32_step1"]).upper() == str(ref["w_crc32_step1"]).upper()
                c15_ok = str(entry["w_crc32_step15"]).upper() == str(ref["w_crc32_step15"]).upper()
                norm_val = entry["w_l2_norm_step15"]
                n_ok = isinstance(norm_val, (int, float)) and abs(float(norm_val) - float(ref["w_l2_norm_step15"])) <= 1e-5
                entry["expected"] = ref
                entry["matched_host_c11"] = bool(c1_ok and c15_ok and n_ok)
            parity[ds] = entry
            continue
        if "dataset" not in rec or "train_ms" not in rec:
            continue

        for key, cur_val in (
            ("free_internal_min_b", min_free_int),
            ("largest_internal_block_b", min_largest_int),
            ("free_psram_min_b", min_free_psram),
            ("stack_high_water_b", min_stack_hwm),
        ):
            v = rec.get(key)
            if isinstance(v, (int, float)):
                iv = int(v)
                nxt = iv if cur_val is None else min(cur_val, iv)
                if key == "free_internal_min_b":
                    min_free_int = nxt
                elif key == "largest_internal_block_b":
                    min_largest_int = nxt
                elif key == "free_psram_min_b":
                    min_free_psram = nxt
                else:
                    min_stack_hwm = nxt

        if rec.get("warmup") is True:
            continue
        ds = str(rec["dataset"])
        by_ds.setdefault(ds, []).append(rec)

    timings: dict[str, dict[str, Any]] = {}
    for ds, rows in sorted(by_ds.items()):
        rows_used = rows[drop_warmup:] if drop_warmup > 0 else rows
        ds_stats: dict[str, Any] = {}
        for key in TIMING_KEYS:
            vals: list[float] = []
            for r in rows_used:
                if key in r and isinstance(r[key], (int, float)):
                    vals.append(float(r[key]))
                elif (
                    key == "ctrl_encode_ms"
                    and isinstance(r.get("ctrl_ms"), (int, float))
                    and isinstance(r.get("encode_ms"), (int, float))
                ):
                    vals.append(float(r["ctrl_ms"]) + float(r["encode_ms"]))
            s = _stat_summary(vals)
            if s is not None:
                ds_stats[key] = s
        timings[ds] = ds_stats

    mem = {
        "free_internal_min_b": min_free_int,
        "largest_internal_block_b": min_largest_int,
        "free_psram_min_b": min_free_psram,
        "stack_high_water_b": min_stack_hwm,
    }
    return timings, mem, parity


def summarize_ina226(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Trapezoidal energy integration per phase with first-sample zero-bias seed."""
    samples = [
        r
        for r in records
        if r.get("mode") == "ina226_logger"
        and isinstance(r.get("uptime_ms"), (int, float))
        and isinstance(r.get("power_mw"), (int, float))
    ]
    samples.sort(key=lambda r: float(r["uptime_ms"]))
    phase_energy_mj = {name: 0.0 for name in PHASE_NAMES}
    phase_time_s = {name: 0.0 for name in PHASE_NAMES}
    phase_powers: dict[str, list[float]] = {name: [] for name in PHASE_NAMES}
    total_energy_mj = 0.0
    total_time_s = 0.0

    for idx, cur in enumerate(samples):
        p_idx = int(cur.get("phase", 0)) & 0x3
        p_name = PHASE_NAMES[p_idx]
        cur_p = float(cur["power_mw"])
        phase_powers[p_name].append(cur_p)
        if idx == 0:
            # First sample seeds the trapezoid with 0.0 mJ.
            continue
        prev = samples[idx - 1]
        dt_s = (float(cur["uptime_ms"]) - float(prev["uptime_ms"])) / 1000.0
        if dt_s <= 0.0:
            continue
        prev_p = float(prev["power_mw"])
        d_mj = 0.5 * (prev_p + cur_p) * dt_s
        total_energy_mj += d_mj
        total_time_s += dt_s
        phase_energy_mj[p_name] += d_mj
        phase_time_s[p_name] += dt_s

    idle_mean_mw = float(np.mean(phase_powers["idle"])) if phase_powers["idle"] else 0.0
    per_phase: dict[str, dict[str, Any]] = {}
    for name in PHASE_NAMES:
        pw = phase_powers[name]
        gross = phase_energy_mj[name]
        dur = phase_time_s[name]
        net = gross - idle_mean_mw * dur if name != "idle" else 0.0
        per_phase[name] = {
            "samples": len(pw),
            "duration_s": round(dur, 4),
            "mean_power_mw": round(float(np.mean(pw)), 3) if pw else None,
            "gross_energy_mj": round(gross, 4),
            "net_energy_mj": round(net, 4),
        }
    return {
        "n_samples": len(samples),
        "total_duration_s": round(total_time_s, 4),
        "total_energy_mj": round(total_energy_mj, 4),
        "idle_baseline_mw": round(idle_mean_mw, 3),
        "phases": per_phase,
    }


def parse_idf_size_json(path: Path) -> dict[str, Any]:
    """Extract split DRAM (.data+.bss), IRAM (.text), flash, and binary size."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    # Handle ESP-IDF v5.2.2 `diram_*` (ESP32-S3/C3) and legacy `dram_*` JSON keys.
    dram_data = int(raw.get("dram_data") or raw.get("used_data") or raw.get("diram_data") or 0)
    dram_bss = int(raw.get("dram_bss") or raw.get("used_bss") or raw.get("diram_bss") or 0)
    used_dram = int(raw.get("used_dram") or (dram_data + dram_bss))
    used_iram = int(raw.get("used_iram") or raw.get("iram_text") or raw.get("diram_text") or 0)
    flash_code = int(raw.get("flash_code") or 0)
    flash_rodata = int(raw.get("flash_rodata") or 0)
    total_size = int(raw.get("total_size") or 0)
    return {
        "static_dram_b": used_dram,
        "dram_data_b": dram_data,
        "dram_bss_b": dram_bss,
        "static_iram_b": used_iram,
        "flash_code_b": flash_code,
        "flash_rodata_b": flash_rodata,
        "total_image_b": total_size,
    }


def build_report(
    *,
    s3_standalone: Path | None = None,
    s3_wifi: Path | None = None,
    ina226_log: Path | None = None,
    size_json: Path | None = None,
    drop_warmup: int = 0,
    physical_verified: bool = False,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema": "esp32s3_physical_bench_v1",
        "physical_hardware_verified": bool(physical_verified),
        "percentile_method": "linear_interpolation_numpy",
        "drop_warmup_arg": int(drop_warmup),
    }
    if s3_standalone is not None:
        t, m, p = summarize_s3_timings(parse_json_lines(s3_standalone), drop_warmup=drop_warmup)
        report["standalone"] = {"timings_ms": t, "memory": m, "parity_check": p}
    if s3_wifi is not None:
        t, m, p = summarize_s3_timings(parse_json_lines(s3_wifi), drop_warmup=drop_warmup)
        report["wifi_tcp"] = {"timings_ms": t, "memory": m, "parity_check": p}
    if ina226_log is not None:
        report["ina226"] = summarize_ina226(parse_json_lines(ina226_log))
    if size_json is not None:
        report["idf_size"] = parse_idf_size_json(size_json)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse ESP32-S3 + INA226 physical bench logs.")
    parser.add_argument("--s3-standalone", type=Path, default=None)
    parser.add_argument("--s3-wifi", type=Path, default=None)
    parser.add_argument("--ina226-log", type=Path, default=None)
    parser.add_argument("--size-json", type=Path, default=None)
    parser.add_argument("--drop-warmup", type=int, default=0)
    parser.add_argument("--physical-verified", action="store_true", default=False)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    report = build_report(
        s3_standalone=args.s3_standalone,
        s3_wifi=args.s3_wifi,
        ina226_log=args.ina226_log,
        size_json=args.size_json,
        drop_warmup=args.drop_warmup,
        physical_verified=args.physical_verified,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
