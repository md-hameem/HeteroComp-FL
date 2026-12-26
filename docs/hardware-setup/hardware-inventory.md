# Hardware Inventory and China Mainland Pricing

Pre-hardware BOM for the ESP32-S3 HIL client and ESP32-C3 INA226 power logger.
Circuit wiring and bring-up are in
[`physical-connections.md`](physical-connections.md).

**Currency and market:** all prices are mainland China retail estimates in
**CNY (¥)** as of December 2026, excluding shipping. Pinduoduo/Taobao generic
boards are cheaper; JD/Tmall listings are usually faster but cost more. Prices
fluctuate by seller, board revision, and whether headers are pre-soldered.

## 1. Main Board — ESP32-S3-DevKitC-1 N8R8

| Item | Suggested China model | Qty | Est. price (CNY) | Where to search / official docs |
| --- | --- | ---: | ---: | --- |
| **ESP32-S3 main board** | **ESP32-S3-DevKitC-1 N8R8** or compatible board with **8 MB flash + 8 MB octal PSRAM** | **1 required + 1 optional** | Generic/compatible: **¥30–¥50 each** (Pinduoduo/Taobao); Espressif DevKitC-1: **¥70–¥110 each** (JD/Tmall) | Pinduoduo/Taobao search: `ESP32-S3 N8R8 开发板`; JD search: `ESP32-S3-DevKitC-1 N8R8`; [Espressif ESP32-S3-DevKitC-1 docs](https://docs.espressif.com/projects/esp-dev-kits/en/latest/esp32s3/esp32-s3-devkitc-1/user_guide.html) |

**Notes:** Confirm **N8R8** (8 MB flash + 8 MB octal PSRAM, not N8R2/N16R8) and
that GPIO10/11 plus a usable 5 V input are exposed. The second S3 is optional
for standalone comparison or future two-client work; current firmware/server
supports **one physical HIL client at a time**.

## 2. Energy Monitor — INA226 Module + Shunt

| Item | Suggested China model | Qty | Est. price (CNY) | Where to search / official docs |
| --- | --- | ---: | ---: | --- |
| **INA226 current/voltage monitor** | **CJMCU-226 / INA226 breakout** with `IN+`, `IN−`, `VBS`, `VCC`, `GND`, `SDA`, `SCL` exposed | **1** | **¥6–¥15** (Pinduoduo/Taobao); **¥15–¥25** (JD) | Pinduoduo/Taobao search: `INA226 模块 电流传感器`; JD search: `CJMCU-226 INA226`; [TI INA226 datasheet](https://www.ti.com/lit/ds/symlink/ina226.pdf) |
| **Shunt resistor (recommended spare/upgrade)** | **50 mΩ, 1%, ≥ 0.5 W** (or 20–50 mΩ, 1%, ≥ 1 W) through-hole or 2512 | **1–2** | **¥2–¥5** | Taobao/Pinduoduo search: `50mR 1% 1W 采样电阻` / `0.05R 2512 采样电阻` |

**Notes:** Generic CJMCU-226 modules commonly fit a **100 mΩ (`R100`)** onboard
shunt; some variants use **10 mΩ (`R010`)**. Read the resistor marking or
measure the shunt before configuring firmware. If replacing an onboard CJMCU-226
shunt, **desolder the original resistor first** (do not solder a replacement
in parallel without recalculating equivalent resistance). With 100 mΩ the INA226
`±81.92 mV` shunt input limits measurable current to **819.2 mA**, so the
firmware default is `100 mΩ / 800 mA`. A **50 mΩ** shunt supports **1.6384 A**
and is the safer choice for ESP32-S3 Wi-Fi peaks; set
`HC_INA226_SHUNT_OHM_MILLI=50` and `HC_INA226_MAX_CURRENT_MA=1600` in the C3
logger menuconfig and check shunt wattage (1.6 A through 50 mΩ is ~0.13 W).
The INA226 must be wired **high-side** on the 5 V positive rail. On breakouts
with a separate `VBS` pin, connect `VBS` to the load side (`IN−` / S3 5 V
input).

## 3. Logger Board — ESP32-C3

| Item | Suggested China model | Qty | Est. price (CNY) | Where to search / official docs |
| --- | --- | ---: | ---: | --- |
| **ESP32-C3 logger** | **ESP32-C3 SuperMini** or **ESP32-C3 DevKitM-1-compatible** board with native USB Serial/JTAG | **1** | **¥6–¥20** (Pinduoduo/Taobao); **¥25–¥35** (JD) | Pinduoduo/Taobao search: `ESP32-C3 SuperMini 开发板`; JD search: `ESP32-C3 开发板 SuperMini`; [Espressif ESP32-C3 docs](https://docs.espressif.com/projects/esp-idf/en/latest/esp32c3/) |

**Notes:** Verify the board exposes **GPIO4/5 for I2C** and **GPIO6/7 for the
S3 phase inputs**; if silkscreen/pinout differs, update both the wiring and C3
menuconfig. Prefer a board whose USB connector is wired to the ESP32-C3 native
USB Serial/JTAG (GPIO18/19), matching the logger's console configuration.

## 4. Power, USB, and Wiring Accessories

| Item | Suggested China listing | Qty | Est. price (CNY) | Search keywords |
| --- | --- | ---: | ---: | --- |
| **USB-C data cable** | Data-capable cable (not charge-only) | **2–3** | **¥5–¥15 each** | `USB-C 数据线 支持数据传输` |
| **USB data-only cable / USB power blocker** | Verified VBUS-open cable or USB-A/C power blocker for measured S3 run | **1** | **¥5–¥20** | `USB 电源阻断器 防倒灌` / `仅数据 USB线` |
| **Regulated 5 V supply** | 5 V output, **≥ 2 A**, USB-C or terminal output | **1** | **¥20–¥40** | `5V 2A 电源适配器` / `5V2A 开关电源` |
| **USB-C 5 V breakout** | USB-C to 5 V/GND terminal block (verify CC resistors/output) | **1** | **¥6–¥15** | `USB-C 5V 取电板 接线端子` |
| **Jumper wires** | Female-to-female, 3.3 V logic | **1 set** | **¥5–¥12** | `杜邦线 母对母` |
| **Breadboard** | 400–830 tie points | **1** | **¥3–¥8** | `面包板 400孔` |
| **Multimeter (optional)** | Basic DC voltage/current | **1** | **¥30–¥70** | `万用表 基础型`; only if not already owned |
| **Soldering iron + solder (optional)** | Only if boards ship with un-soldered headers or you swap the shunt | **1** | **¥25–¥80** | `电烙铁 套装 焊锡` |

## Cost Estimate (CNY)

| Configuration | Includes | Est. total |
| --- | --- | ---: |
| **Minimum working kit** | 1× S3 compatible + 1× C3 + 1× INA226 + 50 mΩ shunt + 5 V ≥2 A supply + 2 data cables + data-only cable/blocker + USB-C 5 V breakout + jumpers + breadboard | **≈ ¥95–¥225** |
| **Recommended full kit** | 2× S3 compatible + 1× C3 + 1× INA226 + 50 mΩ shunt + 5 V ≥2 A supply + 3 data cables + data-only cable/blocker + USB-C 5 V breakout + jumpers + breadboard | **≈ ¥130–¥280** |
| **Official-board upgrade** | Replace each compatible S3 board with exact Espressif ESP32-S3-DevKitC-1 N8R8 | Add **≈ ¥40–¥60 per board** |

The optional multimeter and soldering kit are excluded. Pinduoduo/Taobao
generic boards account for the lower bound; exact Espressif boards and
JD/Tmall sellers account for the higher bound.

## Circuit-Critical Wiring Summary

Full wiring, phase encoding, shunt limits, and bring-up steps are in
[`physical-connections.md`](physical-connections.md).

| Signal | Direction / level | Connects to | Purpose |
| --- | --- | --- | --- |
| S3 GPIO10 | S3 output, 3.3 V | C3 GPIO6 | Phase bit 0 |
| S3 GPIO11 | S3 output, 3.3 V | C3 GPIO7 | Phase bit 1 |
| C3 GPIO4 / GPIO5 | 3.3 V I2C SDA / SCL | INA226 SDA / SCL | Sensor reads |
| C3 3V3 / GND | 3.3 V logic supply | INA226 VCC / GND | INA226 logic supply (use 3.3 V, not 5 V) |
| INA226 IN+ | High-side shunt input | 5 V PSU `+` | Supply side of shunt |
| INA226 IN− | High-side shunt output | S3 5 V input | Load side / measured rail |
| INA226 VBS | Bus-voltage sense | INA226 IN− / S3 5 V input | Bus voltage and power (required if separate pin) |
| Common GND | 0 V reference | PSU `−`, S3 GND, C3 GND, INA226 GND | Single common ground |
| C3 USB | Native USB Serial/JTAG | Host PC | JSON telemetry stream |
| S3 USB | Data-only during measured runs (VBUS isolated) | Host PC | Flash and serial logs |

**Key cautions:**

- **High-side only:** keep the shunt in the positive 5 V rail; do not break
  the ground return path.
- **VBS connection:** if the INA226 breakout has a separate `VBS` pin, tie it
  to `IN−` (load side), not `IN+`; otherwise `bus_v`, `power_mw`, and energy
  are wrong.
- **No parallel VBUS:** never connect external 5 V and USB VBUS to the S3 at
  the same time. Use a verified data-only cable/power blocker during measured
  runs and avoid backfeeding the host USB port.
- **3.3 V logic only:** do not connect 5 V to any GPIO or to INA226 I2C pins;
  power INA226 `VCC` from C3 `3V3`.
- **Shunt selection:** default `100 mΩ` caps measurement at `819.2 mA`; use
  `50 mΩ` (1.6384 A) for ESP32-S3 Wi-Fi peaks and update both the C3 menuconfig
  shunt value and max current. Desolder any conflicting onboard shunt first and
  verify shunt wattage.
- **Pin verification:** generic ESP32-S3/C3 boards vary; confirm GPIO4/5,
  GPIO6/7, GPIO10/11, and the 5 V input before wiring.
- **One physical HIL client / one measured S3:** measure S3 boards one at a
  time with one INA226 channel. The second S3 is for standalone comparison or
  future two-client support, not concurrent HIL.