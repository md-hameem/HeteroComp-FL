/*
 * ESP32-C3 INA226 I2C power logger (compile-only pre-hardware artifact).
 *
 * Reads bus voltage, shunt voltage, current and power from a TI INA226
 * high-side/low-side current/power monitor and prints one JSON object per
 * sample over the console. Configure pins, I2C address, shunt value and
 * sampling period with `idf.py menuconfig` -> "HeteroComp ESP32-C3 INA226
 * Logger". No board is flashed or claimed verified by this repository.
 */

#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#include "driver/i2c_master.h"
#include "esp_err.h"
#include "esp_log.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"

static const char *TAG = "HC_INA226";

/* INA226 register map (datasheet SBOS547). */
#define INA226_REG_CONFIG 0x00u
#define INA226_REG_SHUNT_VOLTAGE 0x01u
#define INA226_REG_BUS_VOLTAGE 0x02u
#define INA226_REG_POWER 0x03u
#define INA226_REG_CURRENT 0x04u
#define INA226_REG_CALIBRATION 0x05u
#define INA226_REG_MANUFACTURER_ID 0xFEu
#define INA226_REG_DIE_ID 0xFFu

#define INA226_MANUFACTURER_ID 0x5449u /* "TI" */
#define INA226_DIE_ID 0x2260u

/* Conversion time = 1.1 ms, averaging = 16 samples, continuous shunt+bus. */
#define INA226_CONFIG_CONTINUOUS_AVG16 0x4527u

/* Fixed-point scaling of the INA226 bus/shunt voltage LSBs. */
#define INA226_BUS_LSB_UV 1250.0f   /* 1.25 mV */
#define INA226_SHUNT_LSB_UV 2.5f    /* 2.5 uV */
#define INA226_CAL_COEFFICIENT 0.00512f

static i2c_master_bus_handle_t s_bus;
static i2c_master_dev_handle_t s_ina226;
static float s_current_lsb_ma;

static esp_err_t ina226_write_reg(uint8_t reg, uint16_t value)
{
    uint8_t tx[3] = {
        reg,
        (uint8_t)(value >> 8),
        (uint8_t)(value & 0xFFu),
    };
    return i2c_master_transmit(s_ina226, tx, sizeof(tx), 100);
}

static esp_err_t ina226_read_reg(uint8_t reg, uint16_t *out)
{
    uint8_t rx[2] = {0, 0};
    esp_err_t err = i2c_master_transmit_receive(
        s_ina226, &reg, 1, rx, sizeof(rx), 100);
    if (err != ESP_OK) {
        return err;
    }
    *out = (uint16_t)(((uint16_t)rx[0] << 8) | rx[1]);
    return ESP_OK;
}

static esp_err_t ina226_init(void)
{
    uint16_t manufacturer = 0;
    uint16_t die = 0;
    uint16_t cal;

    esp_err_t err = ina226_read_reg(INA226_REG_MANUFACTURER_ID, &manufacturer);
    if (err != ESP_OK) {
        return err;
    }
    err = ina226_read_reg(INA226_REG_DIE_ID, &die);
    if (err != ESP_OK) {
        return err;
    }
    if (manufacturer != INA226_MANUFACTURER_ID || (die & 0xFFF0u) != INA226_DIE_ID) {
        ESP_LOGE(TAG,
                 "unexpected INA226 IDs manufacturer=0x%04X die=0x%04X",
                 (unsigned)manufacturer, (unsigned)die);
        return ESP_ERR_NOT_FOUND;
    }

    /*
     * Calibration = 0.00512 / (current_lsb_A * R_shunt_ohm), with
     * current_lsb_A = max_current_A / 2^15. Power LSB is 25 * current_lsb.
     */
    float max_current_a = (float)CONFIG_HC_INA226_MAX_CURRENT_MA / 1000.0f;
    float shunt_ohm = (float)CONFIG_HC_INA226_SHUNT_OHM_MILLI / 1000.0f;
    float current_lsb_a = max_current_a / 32768.0f;
    float cal_f = INA226_CAL_COEFFICIENT / (current_lsb_a * shunt_ohm);
    if (cal_f < 1.0f) {
        ESP_LOGW(TAG, "calibration underflows (%.3f); clamping to 1", (double)cal_f);
        cal_f = 1.0f;
    }
    if (cal_f > 65535.0f) {
        ESP_LOGW(TAG, "calibration overflows (%.3f); clamping to 65535", (double)cal_f);
        cal_f = 65535.0f;
    }
    cal = (uint16_t)(cal_f + 0.5f);
    s_current_lsb_ma = current_lsb_a * 1000.0f;

    err = ina226_write_reg(INA226_REG_CONFIG, INA226_CONFIG_CONTINUOUS_AVG16);
    if (err != ESP_OK) {
        return err;
    }
    return ina226_write_reg(INA226_REG_CALIBRATION, cal);
}

static bool ina226_read_sample(float *bus_v, float *shunt_v, float *current_ma, float *power_mw)
{
    uint16_t raw_bus = 0;
    uint16_t raw_shunt = 0;
    uint16_t raw_current = 0;
    uint16_t raw_power = 0;

    if (ina226_read_reg(INA226_REG_BUS_VOLTAGE, &raw_bus) != ESP_OK ||
        ina226_read_reg(INA226_REG_SHUNT_VOLTAGE, &raw_shunt) != ESP_OK ||
        ina226_read_reg(INA226_REG_CURRENT, &raw_current) != ESP_OK ||
        ina226_read_reg(INA226_REG_POWER, &raw_power) != ESP_OK) {
        return false;
    }

    *bus_v = ((float)(int16_t)raw_bus) * (INA226_BUS_LSB_UV / 1.0e6f);
    *shunt_v = ((float)(int16_t)raw_shunt) * (INA226_SHUNT_LSB_UV / 1.0e6f);
    *current_ma = ((float)(int16_t)raw_current) * s_current_lsb_ma;
    *power_mw = ((float)raw_power) * (25.0f * s_current_lsb_ma);
    return true;
}

void app_main(void)
{
    i2c_master_bus_config_t bus_cfg = {
        .i2c_port = I2C_NUM_0,
        .sda_io_num = CONFIG_HC_INA226_I2C_SDA_GPIO,
        .scl_io_num = CONFIG_HC_INA226_I2C_SCL_GPIO,
        .clk_source = I2C_CLK_SRC_DEFAULT,
        .glitch_ignore_cnt = 7,
        .flags.enable_internal_pullup = true,
    };
    esp_err_t err = i2c_new_master_bus(&bus_cfg, &s_bus);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "i2c_new_master_bus failed: %s", esp_err_to_name(err));
        return;
    }

    i2c_device_config_t dev_cfg = {
        .dev_addr_length = I2C_ADDR_BIT_LEN_7,
        .device_address = CONFIG_HC_INA226_I2C_ADDR,
        .scl_speed_hz = CONFIG_HC_INA226_I2C_FREQ_HZ,
    };
    err = i2c_master_bus_add_device(s_bus, &dev_cfg, &s_ina226);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "i2c_master_bus_add_device failed: %s", esp_err_to_name(err));
        return;
    }

    if (ina226_init() != ESP_OK) {
        ESP_LOGE(TAG, "INA226 init/probe failed at address 0x%02X",
                 (unsigned)CONFIG_HC_INA226_I2C_ADDR);
        return;
    }
    ESP_LOGI(TAG,
             "INA226 ready: SDA=GPIO%d SCL=GPIO%d addr=0x%02X shunt=%dmOhm "
             "max_current=%dmA current_lsb=%.3fmA poll=%dms",
             CONFIG_HC_INA226_I2C_SDA_GPIO,
             CONFIG_HC_INA226_I2C_SCL_GPIO,
             (unsigned)CONFIG_HC_INA226_I2C_ADDR,
             CONFIG_HC_INA226_SHUNT_OHM_MILLI,
             CONFIG_HC_INA226_MAX_CURRENT_MA,
             (double)s_current_lsb_ma,
             CONFIG_HC_INA226_POLL_MS);

    uint64_t sample_index = 0;
    double energy_mj = 0.0;
    int64_t prev_t_us = esp_timer_get_time();
    float prev_power_mw = 0.0f;

    while (true) {
        float bus_v = 0.0f;
        float shunt_v = 0.0f;
        float current_ma = 0.0f;
        float power_mw = 0.0f;
        if (!ina226_read_sample(&bus_v, &shunt_v, &current_ma, &power_mw)) {
            ESP_LOGW(TAG, "INA226 read failed; retrying");
            vTaskDelay(pdMS_TO_TICKS(CONFIG_HC_INA226_POLL_MS));
            continue;
        }

        int64_t now_us = esp_timer_get_time();
        double dt_s = (double)(now_us - prev_t_us) / 1.0e6;
        if (dt_s > 0.0) {
            /* Trapezoidal integration of power over the sampling interval. */
            energy_mj += 0.5 * (double)(prev_power_mw + power_mw) * dt_s;
        }
        prev_t_us = now_us;
        prev_power_mw = power_mw;

        printf("{\"mode\":\"ina226_logger\",\"sample\":%" PRIu64
               ",\"uptime_ms\":%" PRIu64
               ",\"bus_v\":%.4f,\"shunt_v\":%.6f,\"current_ma\":%.3f"
               ",\"power_mw\":%.3f,\"energy_mj\":%.4f}\n",
               sample_index,
               (uint64_t)(now_us / 1000),
               (double)bus_v,
               (double)shunt_v,
               (double)current_ma,
               (double)power_mw,
               energy_mj);
        ++sample_index;

        vTaskDelay(pdMS_TO_TICKS(CONFIG_HC_INA226_POLL_MS));
    }
}
