# Stage P3 — ESP32-S3-DevKitC-1 (N8R8) Wi-Fi/TCP Firmware

ESP-IDF v5.x firmware for the physical HeteroComp-FL client (Client 0) and its
host-side HIL server (`scripts/esp32_hil_server.py`). The firmware links the
frozen C11 `csrc/` core directly (`hc_arena.c`, `hc_codec.c`,
`hc_controller.c`, `hc_mlp.c`, `hc_wire.c`) with `-O2 -fno-fast-math
-ffp-contract=off`; no Python or dynamic allocation is used in hot paths.

## Layout

| Path | Purpose |
| --- | --- |
| `CMakeLists.txt` | ESP-IDF v5.x top-level project (`heterocomp_esp32s3`) |
| `sdkconfig.defaults` | 240 MHz CPU, octal PSRAM @ 80 MHz, 8 MB flash, 8 KB main stack |
| `main/Kconfig.projbuild` | Benchmark mode, dataset, Wi-Fi SSID/password, server host/port |
| `main/CMakeLists.txt` | Component registration + direct `csrc/src/*.c` link |
| `main/app_main.c` | Boot arena allocation (`heap_caps_malloc`), heap telemetry, Core-1 worker task |
| `main/bench_runner.c` | Standalone 50-round microbenchmark and Wi-Fi/TCP HIL client loop |
| `main/bench_core.c/.h` | Portable zero-malloc model/controller/wire/envelope core (also used on host) |
| `main/wifi_tcp_client.c/.h` | Wi-Fi STA connect + `TCP_NODELAY` length-prefixed TCP transport |
| `host/loopback_tcp_client.c` | Host C11 TCP client wrapping the same `bench_core.c`/`csrc/` core |

## Memory and CPU Configuration

From `sdkconfig.defaults` and `main/app_main.c`:

* `CONFIG_ESP_DEFAULT_CPU_FREQ_MHZ_240=y`
* `CONFIG_SPIRAM=y`, `CONFIG_SPIRAM_MODE_OCT=y`, `CONFIG_SPIRAM_SPEED_80M=y`
  (ESP32-S3-DevKitC-1 **N8R8**: 8 MB flash + 8 MB octal PSRAM)
* `CONFIG_ESP_MAIN_TASK_STACK_SIZE=8192`
* Boot-time arena allocation:
  * `internal_arena`: `HC_INTERNAL_ARENA_BYTES = 184,320` B via
    `heap_caps_malloc(..., MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT)`
  * `psram_arena`: `HC_PSRAM_ARENA_BYTES = 3,833,904` B via
    `heap_caps_malloc(..., MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT)`
* Worker task `hc_bench` runs on **Core 1** with a dedicated **16,384-byte**
  stack via `xTaskCreatePinnedToCore(..., 1)`; Wi-Fi, lwIP and the default
  event loop remain on Core 0.
* Heap logs call both `heap_caps_get_free_size` and
  `heap_caps_get_minimum_free_size` for `MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT`
  and `MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT` at boot (`boot`, `arena_alloc`),
  after Wi-Fi connect (`wifi_connected`), after the first/peak training+encode
  round (`standalone_peak_training_encode`, `wifi_tcp_peak_training_encode`),
  and at dataset/loop end.

## Benchmark Modes (menuconfig)

`idf.py menuconfig` → **HeteroComp Stage P3 ESP32-S3 HIL**:

1. **Standalone timed microbenchmark** (`CONFIG_HC_BENCH_MODE_STANDALONE`):
   runs 50 timed rounds each of `UCIHarMLP(19,238)` and
   `EdgeIIoTMLP(15,247)`. Each round is timed with `esp_timer_get_time()` and
   emits one JSON line with `train_ms`, `ctrl_ms`, `encode_ms`, `wire_bytes`,
   `arm_id`, `k`, `b`, `free_internal_min_b`, `free_psram_min_b` (plus
   `free_internal_b`, `free_psram_b`, `wire_bits`, `arm`, `loss`).
2. **Wi-Fi STA + TCP HIL client** (`CONFIG_HC_BENCH_MODE_WIFI_TCP`, default):
   connects to the host HIL server, receives global FP32 or per-tensor INT8
   weights, runs local SGD + `UnifiedRDController` equivalent C11 compression
   and Golomb-Rice/bitmask wire encoding on Core 1, sends the exact binary
   update frame inside the `HCP3` envelope, waits for `ACCEPT`/`REJECT`/
   `NO_UPDATE`, and applies the EF rule: commit
   `e = r_vec - decoded_update` on `ACCEPT` with an update, otherwise decay
   `e = 0.9 * e_prev` on `NACK`/`REJECT`/timeout/bad CRC. Per-round JSON
   records `rtt_ms`, `train_ms`, `ctrl_ms`, `encode_ms`, `wire_bytes`,
   `arm_id`, `k`, `b`, `ack`, `ack_reason`, `ef_norm`, and heap fields.

Dataset selectable in menuconfig: `HC_HIL_DATASET_UCI_HAR` (`d = 19,238`) or
`HC_HIL_DATASET_EDGE_IIOT` (`d = 15,247`). The choice must match the server's
`--dataset`.

## Wire Protocol

TCP carries a 4-byte big-endian length prefix followed by one `HCP3` envelope:

| Offset | Size | Field |
| --- | --- | --- |
| 0 | 4 | Magic `0x48435033` (`"HCP3"`), big-endian |
| 4 | 1 | Kind: `1 = MODEL` downlink, `2 = WIRE` uplink |
| 5 | 1 | Model format: `0 = NONE`, `1 = FP32`, `2 = INT8` |
| 6 | 2 | Flags (big-endian) |
| 8 | 4 | Round ID (big-endian) |
| 12 | 4 | Replay counter (big-endian, strictly increasing per client) |
| 16 | 4 | Payload length in bytes (big-endian) |
| 20 | 4 | CRC-32 over payload (big-endian IEEE 802.3, matches `hc_crc32`) |
| 24 | N | Payload |

* **Downlink MODEL FP32**: `4 * d` little-endian float32 weights.
* **Downlink MODEL INT8**: `d` signed int8 quantized weights + 6 little-endian
  float32 per-tensor steps (`d + 24` bytes); firmware reconstructs
  `w = q * step`.
* **Uplink WIRE payload**: exact `heterocomp.compression.wire_bits` frame
  (384-bit header with version/flags/reason/arm/bit_width/index_mode/round_id/
  client_id/sample_count/d/k/wire_bits, scale/guard, Golomb-Rice or bitmask
  indices, quantized values, zero padding). The Python server decodes it with
  the frozen `decode_payload` decoder.
* **Server ACK/REJECT/NO_UPDATE payload**: 48-byte `wire_bits` ACK/REJECT frame
  (`ACK_WIRE_BITS=384`), wrapped in a `WIRE` envelope.

Idempotent replays with the same `(round_id, client_id)` and byte-identical
payload return the stored response without a second aggregation/EF commit;
conflicting payloads are rejected with `DUPLICATE_CLIENT`.

## Windows ESP-IDF v5.x Install, Build, Flash, Monitor

`idf.py` and `C:\Espressif` are not installed on the machine used to prepare
this stage, so the Xtensa binary was **not** built locally. On a Windows host
with Git and Python 3.11+ (the ESP-IDF installer provides its own toolchain),
run these five PowerShell lines:

```powershell
git clone -b v5.2.2 --recursive https://github.com/espressif/esp-idf.git C:\Espressif\esp-idf
cd C:\Espressif\esp-idf; .\install.ps1 esp32s3
. C:\Espressif\esp-idf\export.ps1
cd E:\HeteroComp-FL\firmware\esp32s3; idf.py set-target esp32s3
idf.py menuconfig; idf.py -p COMx flash monitor
```

Before flashing, open `idf.py menuconfig` → **HeteroComp Stage P3 ESP32-S3
HIL** and set `HC_SERVER_HOST` to the PC's LAN IPv4 address, `HC_SERVER_PORT` /
`HC_WIFI_SSID` / `HC_WIFI_PASSWORD`, dataset, and mode. Replace `COMx` with the
DevKitC-1 USB serial port (e.g. `COM5`). To check the built image after
`idf.py build`, run `idf.py size` (app partition size + static DRAM/IRAM/PSRAM
usage). The top-level `sdkconfig.defaults` already sets the target to
`esp32s3`; `idf.py set-target esp32s3` creates the generated `sdkconfig`.

## Host HIL Server and Loopback Verification

Run the server from the repository root with the project virtualenv:

```powershell
.venv\Scripts\python.exe scripts\esp32_hil_server.py `
  --host 0.0.0.0 --port 9000 --hil-rounds 20 --dataset uci_har `
  --inject-nack-rounds 5,12 --replay-rounds 9 --sim-clients 99 `
  --save-log experiments\esp32s3_hil_log.json
```

On a physical run add `--client-kind physical_esp32s3` (the default) so the
log records `physical_hardware_verified: true`, and omit `--replay-rounds`
(the firmware sends one update per round; replay injection is exercised by the
host loopback client). Clients 1–99 are deterministic in-process simulator
clients using `UnifiedRDController` with synthetic gradient batches; no
UCI-HAR file is needed for the protocol/HIL loop.

Host loopback E2E tests compile `firmware/esp32s3/host/loopback_tcp_client.c`
together with `bench_core.c` and `csrc/src/*.c` using host GCC and run it
against the server over `127.0.0.1`:

```powershell
.venv\Scripts\python.exe -m pytest tests\test_esp32_tcp_protocol.py -q
```

Coverage: `ACK`, injected `NACK` (`--inject-nack-rounds`), bad-CRC envelope
rejection, identical replay idempotency/no duplicate commit, EF residual
commit/decay (`gamma = 0.9` verified on the C client residual norms and on the
simulator clients), FP32 and INT8 downlinks, and both models.

## Verification Status (Honest Scope)

* **Host C11 core compile**: `bench_core.c` + `csrc/src/*.c` compile cleanly
  with GCC 13.2.0 using
  `-std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.
* **Host loopback E2E**: all tests in `tests/test_esp32_tcp_protocol.py` pass
  over `127.0.0.1`.
* **HIL log**: `experiments/esp32s3_hil_log.json` contains 20 UCI-HAR rounds
  with 99 simulator clients, injected NACK rounds 5 and 12, replay round 9,
  and bad-CRC round 3. Because no physical ESP32-S3 board or local UCI-HAR
  dataset is present in this workspace, that log is explicitly labeled
  `client_kind: "host_loopback_c11_core"` and
  `physical_hardware_verified: false`; the host loopback client runs the same
  portable C11 protocol/controller core as the firmware rather than Xtensa
  hardware.
* **ESP-IDF Xtensa build / flash**: **not run** in this environment
  (`idf.py` absent, `IDF_PATH` unset, no `C:\Espressif` toolchain), so binary
  size, static RAM, and on-device Wi-Fi/TCP timing remain unverified until the
  five-line install/build above is run on a machine with ESP-IDF v5.x and a
  board.
