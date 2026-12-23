# Stage P1 — Portable C11 Host Core

Zero-allocation C11 implementation of the frozen HeteroComp-FL model/controller/wire codec (`UCIHarMLP`, `EdgeIIoTMLP`, `DSCNN1D`, Golomb-Rice + bitmask framing, and `UnifiedRDController`) used for host golden parity and linked directly by the Stage P3 ESP32-S3 firmware.

## Layout

| Path | Purpose |
| --- | --- |
| `include/hc_arena.h` | Caller-supplied static arena contract and capacity macros |
| `include/hc_codec.h` | Sparse/dense codec arm definitions and encode/decode API |
| `include/hc_controller.h` | Online (`k, b`) rate-distortion controller interface |
| `include/hc_mlp.h` | Compact MLP forward/backward/SGD kernels |
| `include/hc_wire.h` | Lossless `wire_bits` frame encoder/decoder and CRC-32 |
| `src/hc_arena.c` | Bump arena with mark/restore and peak tracking |
| `src/hc_codec.c` | Golomb-Rice/bitmask codec and Dual-Init 2-bit quantizer |
| `src/hc_controller.c` | Online arm selection, `delta_min` guard, staleness decay |
| `src/hc_mlp.c` | `UCIHarMLP` / `EdgeIIoTMLP` kernels |
| `src/hc_wire.c` | Wire frame, envelope/ACK helpers, `hc_crc32` |
| `tests/test_golden_parity.c` | Host golden parity harness (15 codec vectors, 4 malformed fixtures, 2 MLP parity cases, reuse/EF checks) |

## Zero-`malloc` Arena Contract

* **No heap allocation in the core:** `csrc/src/*.c` and `include/*.h` contain no `malloc`/`calloc`/`realloc`/`free` (and no RTOS `pvPortMalloc`); all working memory comes from caller-provided `hc_arena` buffers. `tests/test_c11_parity.py` enforces this by symbol scan.
* **Internal SRAM arena:** static budget `HC_INTERNAL_ARENA_BYTES = 180 KiB` (`184,320` B). Verified host/GCC peak high-water mark is **`134,672` B** (`73.1%` of budget); the parity harness asserts peak `<= 180 KiB`.
* **PSRAM arena:** static budget **`3,833,904` B** (`w_ref` + EF residual for `d <= 19,238` + one `20,000 x 46` float32 `Edge-IIoTset` shard); the parity harness asserts exact peak `3,833,904` B.

## Build Flags & Parity Verification

The frozen wire/controller behavior is compiled with strict IEEE-754 non-contracted flags so results match the Python reference on x86_64 hosts and remain reproducible in firmware:

```bash
gcc -std=c11 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  -Icsrc/include \
  csrc/src/hc_arena.c csrc/src/hc_codec.c csrc/src/hc_wire.c \
  csrc/src/hc_controller.c csrc/src/hc_mlp.c \
  csrc/tests/test_golden_parity.c -o hc_parity -lm
./hc_parity tests/golden
```

Or via the Python test wrapper (compiles the harness with GCC/Clang/MSVC and parses the markers):

```bash
python -m pytest tests/test_c11_parity.py -q
```

Verified results (GCC 13.2.0, host):

* **Golden codec/wire parity:** `15/15` vectors bit-exact; `4/4` malformed frames rejected.
* **MLP single-step parity:** `2/2` models pass within `rtol = 1e-5`, `atol = 1e-6` (max absolute/relative errors below).
* **Reuse/EF checks:** `replay_cache_checks = pass`, `ef_commit_checks = pass`, `replay_ef_checks = 2`.

| Model | Loss max abs / rel | Grad max abs / rel | `w_next` max abs / rel |
| --- | --- | --- | --- |
| `UCIHarMLP` (`561->32->32->6`, `19,238` params) | `0` / `0` | `1.304e-8` / `1.117e-3` | `7.451e-9` / `7.947e-7` |
| `EdgeIIoTMLP` (`46->128->64->15`, `15,247` params) | `2.384e-7` / `8.806e-8` | `1.118e-8` / `4.482e-3` | `7.451e-9` / `6.914e-7` |

> **Scope:** this README covers Stage P1 host C11 verification only. Physical ESP32-S3 Wi-Fi/TCP firmware build, flash, and on-device timing remain pending ESP-IDF v5.x and board access; see [`firmware/esp32s3/README.md`](../firmware/esp32s3/README.md).
