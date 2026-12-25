# ESP32-C3 INA226 I2C Power Logger (Pre-Hardware, Compile-Only)

Minimal ESP-IDF v5.x project for an ESP32-C3 reading a TI INA226
current/power monitor over I2C and printing newline-delimited JSON telemetry
to the USB Serial/JTAG console. This is a compile-only artifact for the
pre-hardware stage: no ESP32-C3 board or INA226 breakout was attached and no
flash/monitor session was run (`physical_hardware_verified` remains `false`).

## Layout

| Path | Purpose |
| --- | --- |
| `CMakeLists.txt` | ESP-IDF v5.x top-level project (`heterocomp_ina226_logger`) |
| `sdkconfig.defaults` | `esp32c3` target, 160 MHz CPU, USB Serial/JTAG console, 4 KB main stack |
| `main/Kconfig.projbuild` | I2C pins/frequency/address, shunt resistor, max current, polling period |
| `main/ina226_logger.c` | INA226 probe (manufacturer/die ID), calibration, JSON-line sampling + mJ energy integration |
| `main/CMakeLists.txt` | Component registration (`driver`, `esp_timer`, `esp_system`) |

## Configuration (`idf.py menuconfig`)

Defaults live in `main/Kconfig.projbuild` under **HeteroComp ESP32-C3 INA226
Logger**:

* `HC_INA226_I2C_SDA_GPIO` = `8`, `HC_INA226_I2C_SCL_GPIO` = `9`
* `HC_INA226_I2C_FREQ_HZ` = `100000`
* `HC_INA226_I2C_ADDR` = `0x40` (7-bit address; solder-jumper `A0/A1` selects `0x40..0x4F`)
* `HC_INA226_SHUNT_OHM_MILLI` = `100` (0.1 Ω)
* `HC_INA226_MAX_CURRENT_MA` = `2000` (2 A)
* `HC_INA226_POLL_MS` = `1000`

The driver sets averaging = 16, conversion time = 1.1 ms, continuous
shunt+bus mode (`CONFIG = 0x4527`) and computes the calibration register as
`0.00512 / (current_lsb_A * R_shunt_ohm)` with
`current_lsb_A = max_current_A / 2^15`. Bus voltage uses the INA226 1.25 mV
LSB, shunt voltage uses the 2.5 µV LSB, and power uses 25 × current LSB.

## Hardware to Buy and Measurement Wiring

The logger requires an ESP32-C3 development board, an INA226 breakout with a
shunt rated for the measured current, and USB data cables for the C3 and S3.
The HeteroComp physical target is an **ESP32-S3-DevKitC-1 N8R8**. Check that
the selected C3 board exposes the configured I2C pins (default GPIO 8/9) and
change them in menuconfig if that board uses those pins for another function.

For an S3 supply measurement, place the INA226 shunt in the positive supply
path: source `+` → INA226 `VIN+`, INA226 `VIN−` → S3 supply input; connect the
INA226 logic supply to 3.3 V, and connect C3 SDA/SCL to INA226 SDA/SCL with a
common ground. Verify the breakout’s pin labels, voltage range, shunt rating,
and the exact DevKitC power path before applying power. During measurement,
avoid powering the S3 through a second path that bypasses the shunt or can
backfeed the source. These connections remain unverified until checked on the
chosen boards.

## Build (compile only; do not flash)

```bash
export IDF_SKIP_CHECK_SUBMODULES=1
# Source the export script from your ESP-IDF installation.
. /path/to/esp-idf/export.sh
cd firmware/esp32c3_ina226
idf.py set-target esp32c3
idf.py build
idf.py size
```

Sample output format from the firmware (one JSON object per poll):

```json
{"mode":"ina226_logger","sample":0,"uptime_ms":1234,"bus_v":3.3000,"shunt_v":0.000125,"current_ma":125.000,"power_mw":412.500,"energy_mj":0.0000}
```

## Verification Status (Honest Scope)

* **ESP-IDF compile:** **verified locally** with ESP-IDF **v5.2.2**
  (`idf.py set-target esp32c3`, `idf.py build`;
  `IDF_SKIP_CHECK_SUBMODULES=1` skipped the git submodule re-check in this
  offline environment). The build produced
  `build/heterocomp_ina226_logger.bin` at **`0x2d220` B (184,864 B)** against
  the `0x100000` B app partition (**82% free**). `idf.py size` reported static
  D/IRAM **52,950 B** (`268,346` B remaining, `16.5%`), flash **135,580 B**,
  and total image **184,762 B**. This is a compile-only check; no C3 firmware
  was flashed.
* **Hardware:** **not flashed, not wired, not measured on silicon**.
  `physical_hardware_verified` remains `false`; I2C wiring/address and
  calibration must be validated on a physical ESP32-C3 + INA226 setup.
