# Reproducibility & Artifact Evaluation Checklist

This document summarizes the experimental guarantees enforced by `HeteroComp-FL` (Spec v3.0+ Hardened) in alignment with IEEE artifact evaluation and open-science standards.

## 1. Software & Determinism
- **FL Simulation Framework:** Native PyTorch (`framework: native-pytorch`; `flwr` removed)
- **Tensor Precision:** `torch.float32` (`project.deterministic: true`)
- **Fixed Seeds:** `[13, 29, 47, 71, 101]` across all main comparisons (`seed=13` for Validation-only bake-offs)
- **Config Validation & Pre-Registered Freeze (`F6`):** `src/heterocomp/config.py` validates `spec_version == "v3.0"`, $\le 25,000$ compact ESP32-S3-feasible model parameters (`19,238` `UCIHarMLP` / `11,218` `DSCNN1D+GN+Stats` / `15,247` `EdgeIIoTMLP`, measured fwd+bwd FLOPs `0.079 / 0.581 / 0.078` MFLOPs/sample), `tier_mixture` sum $= 1.0$, `delta_min` $\in (0, 1)$, boolean `deadlines.enforce_energy_cap`, and separate `sim_*` / `host_*` logging (verified by **`101 passed`** in `pytest -q`, including Stage P1 C11 parity and Stage P3 host-loopback HIL). All compression hyperparameters (`lambda_rd = 32.0`, menu `{sp_1b, sp_2b, sp_4b}`, `csi_backoff_factor=0.90` in Protocol v7) are frozen via **Validation-only SHA-256 config hash** (`d0663caeb4aee9a23982cb3d7ec6705d1b1023ed4f60bb03eea9378e827f7f3d`) before any Test-split sweep runs ([`docs/PROTOCOL_V7.md`](PROTOCOL_V7.md)).
- **P2 Provenance (three commits, six blocks):** The six archived Protocol v7 P2 blocks (`main`, `radios`, `alpha05`, `rc_non_iid`, `ablations`, `int8_dl`; `633` Test runs) were produced across three git commits (`c12301b`, `c558292`, `ad5cd1b`), with identical frozen `protocol_sha256` values across the cross-regime blocks: `11ac165f8d7a...` (`90` runs) and `d46bd7ba09c4...` (`489` runs, including `9` `ablations` runs).
- **P2 Provenance Scope:** Commit metadata differs only by block; block-specific `protocol_sha256` entries for the remaining ablation/downlink variants reflect their distinct frozen configs, and no archived `765/765` Protocol v7 P2 result was rewritten during Phase 20 audit remediation.

## 2. Telemetry Separation (`sim_*` vs. `host_*`)
Simulated IoT hardware/network costs and host PyTorch runtime overheads are never conflated:
- **Simulated IoT Metrics (`sim_*`):** `sim_comp_time_s`, `sim_tx_time_s`, `sim_energy_j`, `sim_tx_bytes`, `sim_deadline_miss` (with `total_sim_downlink_bytes` logged separately and `bytes_to_target` strictly `uplink_only`)
- **Host Execution Metrics (`host_*`):** `host_controller_time_ms`, `host_topk_time_ms`, `host_round_wall_clock_s`
- **Joint Deadline + Energy Enforcement (Protocol v7):** While `configs/base.yaml` defaults to `deadlines.enforce_energy_cap: false` for backward compatibility, all 3 compact models fit inside Tier-1's `3.0 J` cap (`0.380 J` `UCIHarMLP`, `2.789 J` `DSCNN1D+GN+Stats`, `0.377 J` `EdgeIIoTMLP`), so [`configs/p2_evidence.yaml`](../configs/p2_evidence.yaml) locks **`deadlines.enforce_energy_cap: true`**, enforcing `B_i^max = min(b_time, b_energy)` while logging full compute + TX `sim_energy_j` (`765/765` runs complete, [`experiments/P2_MASTER_SUMMARY.md`](../experiments/P2_MASTER_SUMMARY.md)).

## 3. Hardware Tiers, CSI Backoff & Wire Codec
All clients train identical $\le 25\text{k}$-parameter models (`local_steps_S = 15`, `batch_size = 32`) across a fixed mixture:
- **60% Tier 1 (ESP32-S3-DevKitC-1 N8R8, 8 MB PSRAM):** 50 MFLOP/s, 0.5 W active power, `T_max = 1.5s` (`100kbps_tight`) / `0.8s` (`500kbps_tight`), `515.12 KB` SRAM peak excl. activations. Primary physical `F10` target profiles `UnifiedRDController` + shared Linear+ReLU MLP kernels on **2-of-3 MLP (`EdgeIIoTMLP` + `UCIHarMLP`)** and **3-of-3 compact `< 3.0 J` models** (`DSCNN1D` compute/energy remain simulated).
- **30% Tier 2 (Raspberry Pi Zero 2 W, 512 MB RAM):** 1.5 GFLOP/s, 1.2 W active power, `T_max = 2.0s` / `1.0s`; simulated in FL sweeps, with borrowed hardware **optional** for separately labeled Python parity (`scripts/profile_sbc.py`) only.
- **10% Tier 3 (Jetson-Class Gateway, 8 GB RAM):** 10 GFLOP/s, 8.0 W active power, `T_max = 2.0s` / `1.0s`.

Radio links model log-normal shadowing + Rayleigh/Rician fading updated every 100 ms across NB-IoT, LTE-M, and Wi-Fi HaLow. Under imperfect CSI (`±15%` rate estimation noise, `F11`), `csi_backoff_factor = 0.85` preserves `0.00%` deadline misses. Every sparse method uses the identical lossless **Golomb-Rice delta-index + bitmask** wire codec (`min(golomb_bits(sorted_idx, d), d) + k*b + header + scale/centroid bits`, optimal $m = 2^{\lfloor \log_2(0.69 \cdot d / k) \rfloor}$, `+32` centroid bits for Dual-Init 2-bit).

## 4. Target Score, Contraction Guard & Right-Censoring Policy
- **Target Score $\tau_{d,\alpha}$:** Anchored strictly on Validation from a dedicated zero-miss **`fedavg_ref`** run, requiring two consecutive smoothed evaluations (EMA $\rho = 0.7$) $\ge \tau_{d,\alpha}$.
- **Contraction Telemetry:** Client logs (`client_metrics.jsonl`) record `(k_i, b_i)`, `reason_code`, `min_realized_delta` (runtime check enforcing $\delta_{\min} = 0.05$ with no active residual norm cap), and `alpha_guard` when triggered.
- **Right-Censoring:** Seeds failing to reach $\tau_{d,\alpha}$ within max rounds are **never** dropped or extrapolated; they report `bytes_to_target` censored-LB Median [IQR].

## 5. Physical Edge Verification (`F10`) & Stage P1/P3 Host Evidence

Per Decision #2 ([`docs/network_arch/NOTE.md`](network_arch/NOTE.md)) and the compact-model reset, the primary physical `F10` target is **1× `ESP32-S3-DevKitC-1 N8R8`** profiling `UnifiedRDController` + shared Linear+ReLU MLP kernels on **2-of-3 MLP (`EdgeIIoTMLP` + `UCIHarMLP`)** and **3-of-3 compact `< 3.0 J` models** (`DSCNN1D`). A borrowed Raspberry Pi Zero 2 W is optional for separately labeled Python parity via:

```bash
python scripts/profile_sbc.py --dim 15247 --b-max 40000 --iters 50
```

Host single-process verification measured `0.380 ms` on a trained `CNN1DTwoBlock` gradient (`0.548 ms` `b-max 40000` / `0.723 ms` `b-max 800000` Gaussian worst case). **Verified host evidence:** Stage P1 zero-`malloc` C11 golden parity (GCC 13.2.0, `-std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`: `15/15` bit-exact codec/wire, `4/4` malformed frames rejected, `2/2` MLP single-step parity within `rtol=1e-5, atol=1e-6`, peak Internal SRAM `134,672` B / `180 KiB` budget, PSRAM `3,833,904` B; [`csrc/README.md`](../csrc/README.md)) and Stage P3 `HCP3` TCP HIL over host loopback (`99` simulator clients, injected NACK rounds `5,12`, replay round `9`, bad-CRC round `3`; [`experiments/esp32s3_hil_log.json`](../experiments/esp32s3_hil_log.json), explicitly `client_kind: "host_loopback_c11_core"`, `physical_hardware_verified: false`). **Compile-only CI builds verified; physical flash pending:** GitHub Actions CI (`.github/workflows/esp_idf_build.yml`, `espressif/idf:v5.2.2`, run `51808744192`, 0 errors) builds all 3 targets with exact split DRAM/IRAM: `esp32s3` `WIFI_TCP` (`823,049 B` / `0xc8f70`, `46%` free, Static DRAM **`35,304 B`** [`.data 18,936 + .bss 16,368`], Static IRAM **`88,050 B`** [`.text 87,023 + .vectors 1,027`], Flash `.text 576,835 B` / `.rodata 138,972 B`), `esp32s3` `STANDALONE` (`292,685 B` / `0x477c0`, `81%` free, Static DRAM **`14,116 B`**, Static IRAM **`64,002 B`**; [`firmware/esp32s3/README.md`](../firmware/esp32s3/README.md)), and `esp32c3_ina226` (`185,286 B` / `0x2d430`, `82%` free, Static DRAM **`8,340 B`**, Static IRAM **`44,610 B`**; safe pins `SDA=4, SCL=5, PHASE=6/7`; [`firmware/esp32c3_ina226/README.md`](../firmware/esp32c3_ina226/README.md)). Built-in host C11 golden parity CRCs (`uci_har`: `0x2128F00C / 0xB5113727`; `edge_iiot`: `0x4A17A2B8 / 0xFEB9E648`) and log parsing are handled by `scripts/parse_physical_bench.py`. No board was flashed; `physical_hardware_verified` remains `false`.

## 6. Baseline Parity & Falsification Audit (`G001`)
Per [`docs/LITERATURE_EVIDENCE_REVIEW.md`](LITERATURE_EVIDENCE_REVIEW.md) (including Section 7 External Audit Addendum):
- Both original `11` registered baselines (`fedavg`, `fedprox`, `scaffold`, `topk`, `qsgd`, `fedsparq`, `adamc`, `topk4_fixed`, `topk4_capped`, `fl_cate`, `fedadaptq`) and the Golomb-Rice bake-off competitors (`stc_golomb_ef`, `stc_capped_gr`, `topk2_capped_gr`, `topk4_capped_gr`, `dense_sign_ef`, `dense_2bit_ef`, `sparse_02_8b_ef`, `anycost_rate_map`, `fedavg_ref`) are evaluated under identical deadline rules and exact lossless wire byte accounting on `UCI-HAR`, `WISDM-W`, and leak-free `Edge-IIoTset` (`F5`).

## 7. Cloud Execution Environment (Kaggle `GPU T4 x2`)
Simulation sweeps executed on Kaggle inherit all Spec v3.0 invariants via [`configs/kaggle.yaml`](../configs/kaggle.yaml) (overriding only directory paths and runtime worker/session caps: `max_workers: 4`, `session_budget_hours: 11.5`, `auto_resume: true`). Dual-GPU sharding (`shard_jobs`) and `TimeBudgetGuard` ensure deterministic, non-overlapping coverage across `CUDA_VISIBLE_DEVICES=0` and `1` without modifying seeds or hyperparameters. See [`docs/KAGGLE_GUIDE.md`](KAGGLE_GUIDE.md) and our chronological experiment logs in [`docs/RESEARCH_LOG.md`](RESEARCH_LOG.md).

## 8. Stage P1 C11 Core & Stage P3 ESP32-S3 Firmware / HIL Commands

```bash
# Stage P1: deterministic golden vectors/fixtures and host C11 golden parity
python scripts/export_golden_vectors.py --check
python -m pytest tests/test_c11_parity.py -q

# Stage P1 direct GCC harness (strict non-contracted IEEE-754 flags)
gcc -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -Icsrc/include csrc/src/hc_arena.c csrc/src/hc_codec.c csrc/src/hc_wire.c \
  csrc/src/hc_controller.c csrc/src/hc_mlp.c csrc/tests/test_golden_parity.c \
  -o hc_parity.exe -lm
./hc_parity.exe tests/golden

# Stage P3: host TCP HIL loopback (20 rounds, 99 simulator clients, NACKs rounds 5,12,
# replay round 9, bad-CRC round 3; log explicitly marks host_loopback_c11_core / false)
python scripts/esp32_hil_server.py --host 0.0.0.0 --port 9000 --hil-rounds 20 \
  --dataset uci_har --inject-nack-rounds 5,12 --replay-rounds 9 --sim-clients 99 \
  --save-log experiments/esp32s3_hil_log.json
python -m pytest tests/test_esp32_tcp_protocol.py -q

# Stage P3 compile-only ESP-IDF v5.x builds (no board attached, no flash)
export IDF_SKIP_CHECK_SUBMODULES=1
. /home/bsh/esp-idf/export.sh
(cd firmware/esp32s3 && idf.py set-target esp32s3 && idf.py build && idf.py size)
(cd firmware/esp32c3_ina226 && idf.py set-target esp32c3 && idf.py build && idf.py size)

# Stage P3 physical target (NOT yet run here: requires ESP32-S3-DevKitC-1 N8R8 + board access)
# idf.py -p COMx flash monitor   # after menuconfig host/Wi-Fi credentials
```

Stage P1 details (arena budget `180 KiB` Internal SRAM, peak `134,672` B; PSRAM `3,833,904` B; `15/15` bit-exact, `4/4` malformed rejected, `2/2` MLP parity within `rtol=1e-5, atol=1e-6`) are documented in [`csrc/README.md`](../csrc/README.md); Stage P3 `HCP3` framing, build/flash steps, and honest hardware scope (`physical_hardware_verified: false` for the host loopback log) are in [`firmware/esp32s3/README.md`](../firmware/esp32s3/README.md).
