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

* `HC_INA226_I2C_SDA_GPIO` = `4`, `HC_INA226_I2C_SCL_GPIO` = `5` (safe non-strapping pins; avoids ESP32-C3 boot pins GPIO8/9 and USB Serial/JTAG GPIO18/19)
* `HC_INA226_I2C_FREQ_HZ` = `100000`
* `HC_INA226_I2C_ADDR` = `0x40` (7-bit address; solder-jumper `A0/A1` selects `0x40..0x4F`)
* `HC_INA226_SHUNT_OHM_MILLI` = `100` (0.1 Ω; caps shunt ceiling at **`819.2 mA`**, use `20–50 mΩ` for `> 800 mA`)
* `HC_INA226_MAX_CURRENT_MA` = `800` (matches the `100 mΩ` shunt ceiling)
* `HC_INA226_AVG_MODE` = `AVG=4` (`CONFIG=0x4327`, `8.8 ms` window; options: `AVG=1` `0x4127` / `2.2 ms`, `AVG=16` `0x4527` / `35.2 ms`)
* `HC_INA226_POLL_MS` = `20` (range `5..600000`; use `1000` for steady-state logging)
* `HC_INA226_PHASE_BIT0_GPIO` = `6`, `HC_INA226_PHASE_BIT1_GPIO` = `7` (`-1` to disable; internal pull-downs default to `00` = `idle`)

The driver computes `CAL = trunc(0.00512 / (current_lsb_A * R_shunt_ohm))`
per TI SBOS547 with `current_lsb_A = max_current_A / 2^15`, reads Bus Voltage
(`0x02`) as unsigned `uint16_t` (1.25 mV LSB), Shunt (`0x01`, 2.5 µV LSB) and
Current (`0x04`) as signed `int16_t`, and Power (`0x03`) as unsigned
`25 × current_lsb`. Sample 0 seeds the trapezoidal integrator with `0.0 mJ`.

### Dual-Board Phase-Marker Wiring (ESP32-S3 → ESP32-C3)

| Signal | ESP32-S3 Output | ESP32-C3 Input | Encoding (`bit1 bit0`) |
| --- | --- | --- | --- |
| Phase Bit 0 | `GPIO10` | `GPIO6` | `00` = `idle`, `01` = `train` |
| Phase Bit 1 | `GPIO11` | `GPIO7` | `10` = `ctrl_encode`, `11` = `tx_ack` |
| Reference | `GND` | `GND` | Common ground required |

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
