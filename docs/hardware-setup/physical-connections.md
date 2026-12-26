# Physical Circuit, Bench Architecture, and Bring-Up

One ESP32-S3 HIL client (`S3-1`) with an ESP32-C3 + INA226 power logger. Prices
and sourcing are in [`hardware-inventory.md`](hardware-inventory.md). This is a
pre-hardware runbook: the wiring, I2C probe, flash, and measurements below have
**not** been verified on a physical board (`physical_hardware_verified: false`).

## 1. Bench Architecture and Data Flow

```mermaid
flowchart LR
  Host["Host PC<br/>Python HIL server :9000<br/>serial logs + build"] <-->|"2.4 GHz Wi-Fi<br/>HCP3 TCP"| S3["ESP32-S3-DevKitC-1 N8R8<br/>S3-1, physical client id 0"]
  C3["ESP32-C3<br/>INA226 logger"] -->|"USB Serial/JTAG<br/>JSON telemetry"| Host
  Host -->|"USB data only<br/>no VBUS during measured run"| S3

  PSU["5 V >= 2 A regulated supply"] -->|"+ rail"| INP["INA226 IN+"]
  INP --> INM["INA226 IN-<br/>(load side)"]
  INM -->|"measured 5 V"| S3
  VBS["INA226 VBS"] -.->|"bus-voltage sense<br/>tie to IN- / load side"| INM
  PSU -->|"- rail / common GND"| GND["Common GND<br/>PSU, S3, C3, INA226"]
  S3 --- GND
  C3 --- GND

  C3 -->|"3V3 + GND"| INA["INA226 logic"]
  C3 <-->|"I2C: GPIO4 SDA<br/>GPIO5 SCL"| INA
  S3 -->|"GPIO10 phase0<br/>GPIO11 phase1<br/>3.3 V logic"| C3

```

* The INA226 is in **series with the positive 5 V supply** (high-side sensing).
It measures the S3 supply rail only; C3 and INA226 self-consumption are not
included.
* `VBS` is a separate pin on CJMCU-226-style breakouts. Tie it to the **load
side** (`IN−`) or bus voltage/power will be wrong.
* The optional second S3 board is not a concurrent HIL client: current firmware
sends physical `client_id: 0` and `scripts/esp32_hil_server.py` accepts one
socket (`listen(1)`). Measure one S3 at a time.
* Host ↔ S3: the server creates a seeded synthetic model, the S3 joins the
configured 2.4 GHz Wi-Fi network, receives the model, runs 15 local SGD steps
per round with batch size 32, compresses/encodes an `HCP3` update, and waits
for ACK/NACK/replay/bad-CRC handling. The documented run is one physical
client plus 99 in-process simulator clients. Selectable datasets/models are
`uci_har`/`UCIHarMLP` (`d = 19,238`) and `edge_iiot`/`EdgeIIoTMLP`
(`d = 15,247`); `DSCNN1D` is not selectable in this firmware.
* Host ↔ C3: C3 polls the INA226 over I2C and emits newline-delimited JSON over
USB Serial/JTAG: `bus_v`, `shunt_v`, `current_ma`, `power_mw`, `energy_mj`,
and `phase`. C3 and S3 clocks are independent; correlate telemetry with S3
logs using phase edges and host receive timestamps, not shared timestamps.
* Standalone mode (`HC_BENCH_MODE_STANDALONE`) runs 50 timed rounds per model;
Wi-Fi/TCP HIL mode (`HC_BENCH_MODE_WIFI_TCP`, default) runs the server's HIL
round count (default 20).

## 2. Wiring Tables (Power Off While Changing Wires)

### A. ESP32-C3 logic, I2C, and phase markers

| From | To | Notes |
| --- | --- | --- |
| C3 `3V3` | INA226 `VCC` | Power INA226 logic at **3.3 V** only. This keeps I2C pull-ups at 3.3 V. |
| C3 `GND` | INA226 `GND` | Common logic ground. |
| C3 `GPIO4` | INA226 `SDA` | Default I2C data; 100 kHz. Verify the board actually exposes GPIO4. |
| C3 `GPIO5` | INA226 `SCL` | Default I2C clock. |
| S3 `GPIO10` | C3 `GPIO6` | Phase bit 0, 3.3 V logic. |
| S3 `GPIO11` | C3 `GPIO7` | Phase bit 1, 3.3 V logic. |
| S3 `GND` | C3 `GND` | Common reference for phase inputs. |
| INA226 `ALE`/`ALERT` | Not connected | Optional alert output; leave open. |
| INA226 `A0`, `A1` | GND (module default) | Address `0x40`; software default is `HC_INA226_I2C_ADDR=0x40`. |

If the C3 board uses different pins, change the corresponding C3 menuconfig
values as well as the wiring. C3 phase inputs use internal pull-downs, so
unwired or idle S3 outputs read `00` (`idle`).

Phase encoding (`GPIO7` = bit 1, `GPIO6` = bit 0):

| Phase | `bit1 bit0` | Meaning |
| --- | --- | --- |
| 0 | `00` | `idle` |
| 1 | `01` | `train` |
| 2 | `10` | `ctrl_encode` |
| 3 | `11` | `tx_ack` |

### B. S3-1 power and INA226 high-side shunt path

| From | To | Notes |
| --- | --- | --- |
| 5 V PSU `+` | INA226 `IN+` | High-side supply input. |
| INA226 `IN−` | S3 `5V` input | Measured 5 V rail feeding the S3 board. |
| INA226 `VBS` | INA226 `IN−` / S3 `5V` input | Required on breakouts with a separate `VBS` pin so bus voltage and power are measured at the load side. |
| 5 V PSU `−` | INA226 `GND`, S3 `GND`, C3 `GND` | Single common ground reference. |
| S3 `GND` | PSU `−` / C3 `GND` | Do not break the ground return path. |

Use a regulated **5 V, ≥ 2 A** supply. The S3 USB connection to the host is for
data/flashing only during measured runs: **its VBUS must not feed the S3 in
parallel with the INA226 path.** Use a verified data-only cable (VBUS open) or
power blocker/isolator, or power the S3 from the host USB 5 V through the INA226
with a proper USB-C interposer. Never connect external 5 V and USB VBUS to the
S3 simultaneously.

## 3. Shunt Selection and Electrical Limits

Firmware defaults (`firmware/esp32c3_ina226/main/Kconfig.projbuild`):

| Parameter | Default | Rule |
| --- | --- | --- |
| `HC_INA226_SHUNT_OHM_MILLI` | `100` | Shunt resistor in mΩ. |
| `HC_INA226_MAX_CURRENT_MA` | `800` | `max_current_mA × shunt_mΩ ≤ 81,920` (INA226 ±81.92 mV full-scale shunt input). |
| `HC_INA226_I2C_ADDR` | `0x40` | 7-bit address; verify A0/A1 straps on the module. |
| `HC_INA226_AVG_MODE` | `AVG=4` | 8.8 ms conversion window; poll default `20 ms`. |

Current ceiling examples (choose a shunt rated for the expected current and
check resistor wattage `P = I²R`):

| Shunt | Shunt voltage ceiling | Max measurable current |
| --- | --- | --- |
| `100 mΩ` (default) | `81.92 mV` | `819.2 mA` |
| `50 mΩ` | `81.92 mV` | `1.6384 A` |
| `20 mΩ` | `81.92 mV` | `4.096 A` |

Recommended for ESP32-S3 Wi-Fi peaks: **50 mΩ, 1%, ≥ 0.5 W** with
`HC_INA226_SHUNT_OHM_MILLI=50` and `HC_INA226_MAX_CURRENT_MA=1600`; or verify
the actual onboard shunt and rating on a CJMCU-226-style module and use the
default `100 mΩ / 800 mA` only if measured peak current stays below `819 mA`.
Generic modules may ship with `R100` (100 mΩ) or `R010` (10 mΩ): read the
silkscreen/markings or measure the shunt before configuring the firmware, and
desolder any existing onboard shunt before fitting a replacement resistor.

Safety checks:

* **High-side only:** INA226 is in the positive rail. Do not break the ground
path to insert the shunt.
* **No parallel power path:** USB VBUS, a second USB cable, or another 5 V
source must not bypass the shunt. Avoid backfeeding the host USB port.
* **3.3 V logic only:** do not connect 5 V to S3/C3 GPIOs or INA226 I2C pins.
* **Common ground required** across PSU, S3, C3, and INA226.
* **One S3 at a time:** never tie two S3 phase outputs together or put two S3
boards behind one shunt if per-board energy is needed. Move the shunt and
phase wires to S3-2 for a separate run.
* Verify the specific DevKitC-1 power path and pinout before applying power;
board clones and silkscreens vary. Power off before rewiring.

## 4. Bring-Up Sequence

1. **Inspect and label** boards on an insulated surface: `S3-1` (required),
`S3-2` (optional), C3, INA226. Confirm pins, module shunt value, and board
power path with power disconnected.
2. **Build before wiring.** Both ESP-IDF projects compile without a board:
* S3: `cd firmware/esp32s3 && idf.py set-target esp32s3 && idf.py build`
* C3: `cd firmware/esp32c3_ina226 && idf.py set-target esp32c3 && idf.py build`


3. **Configure S3 (`idf.py menuconfig` → HeteroComp Stage P3):** 2.4 GHz Wi-Fi
SSID/password (do not commit real credentials), host PC LAN IPv4, TCP port
`9000`, dataset matching the server, and phase outputs `GPIO10`/`GPIO11`.
Review defaults: `HC_BENCH_MODE_WIFI_TCP`, `HC_HIL_DATASET_UCI_HAR`,
server host `192.168.50.10`, SSID `HeteroComp-Lab`.
4. **Configure C3 (`idf.py menuconfig` → HeteroComp ESP32-C3 INA226 Logger):**
I2C `GPIO4`/`GPIO5`, address `0x40`, shunt mΩ, max current mA, averaging and
polling period, phase inputs `GPIO6`/`GPIO7`. Configure the shunt and max
current to match the resistor actually installed.
5. **Start the host server** from the repository root, matching dataset/port:
`python scripts/esp32_hil_server.py --host 0.0.0.0 --port 9000 --hil-rounds 20 --dataset uci_har --sim-clients 99`.
Allow TCP `9000` through the host firewall on the private LAN. Host and S3
must be on the same reachable 2.4 GHz network.
6. **Power and verify in stages:** connect C3 USB and confirm the INA226 probe
succeeds and JSON fields update; verify the phase labels change across
`idle`/`train`/`ctrl_encode`/`tx_ack` before collecting a run. Flash the S3
over a normal USB data cable first (with external 5 V disconnected), then
switch to the data-only cable / power blocker and connect the measured S3
supply (via INA226) before starting the HIL run. Verify USB serial
enumeration still works with VBUS blocked.
7. **For a physical HIL evidence log:** use the server's
`--client-kind physical_esp32s3` (default) only when the S3 is actually a
physical board; the server still requires physical telemetry before setting
`physical_hardware_verified: true`. Host-loopback logs must remain labeled
`client_kind: host_loopback_c11_core` and `physical_hardware_verified: false`.

## 5. Troubleshooting

| Symptom | Check |
| --- | --- |
| INA226 probe fails | Common GND; INA226 `VCC` at 3.3 V; SDA/SCL not swapped; address `0x40`; module A0/A1 straps; C3 GPIO4/5. |
| Current reads zero or wrong | Current must flow `IN+ → IN−`; verify shunt value matches menuconfig; ensure no parallel S3 power path; check INA226 `VBS` connection for bus voltage/power. |
| Implausible or saturated current | Peak current exceeded `81.92 mV / R_shunt`; use lower shunt and update `HC_INA226_SHUNT_OHM_MILLI` and `HC_INA226_MAX_CURRENT_MA`; check shunt wattage. |
| Phase never changes | S3 `GPIO10/11` → C3 `GPIO6/7`; common GND; matching pin configuration in both menuconfigs; confirm S3 is running the expected mode. |
| No HIL connection | Server IP/port, host firewall, 2.4 GHz SSID/password, and matching `--dataset`; S3 and host on the same LAN. |
| S3 resets or browns out under Wi-Fi | Supply wiring/ground, 5 V supply current capability (≥ 2 A), USB VBUS backfeed/parallel path, and INA226 shunt burden. |
| USB port or board damaged risk | Power off before rewiring; never connect external 5 V and USB VBUS together; never apply 5 V to GPIO; use only 3.3 V logic for phase/I2C signals. |

Implementation references:
- [firmware/esp32s3/README.md](../../firmware/esp32s3/README.md)
- [firmware/esp32c3_ina226/README.md](../../firmware/esp32c3_ina226/README.md)
- [`hardware-inventory.md`](hardware-inventory.md)
- TI INA226 datasheet (SBOS547).