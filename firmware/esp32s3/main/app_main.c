#include <stdint.h>
#include <stdlib.h>

#include "bench_runner.h"
#include "esp_err.h"
#include "esp_heap_caps.h"
#include "esp_log.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "hc_arena.h"
#include "nvs_flash.h"
#include "sdkconfig.h"
#include "wifi_tcp_client.h"

static const char *TAG = "HC_APP";
static hc_bench_worker_args s_worker_args;

#define HC_WORKER_TASK_STACK_BYTES 16384u
#define HC_WORKER_TASK_PRIORITY 5u

void app_main(void)
{
    void *internal_mem = NULL;
    void *psram_mem = NULL;
    esp_err_t err;
    BaseType_t ok;

    hc_bench_log_heap_stats("boot");

    err = nvs_flash_init();
    if (err == ESP_ERR_NVS_NO_FREE_PAGES ||
        err == ESP_ERR_NVS_NEW_VERSION_FOUND) {
        ESP_ERROR_CHECK(nvs_flash_erase());
        err = nvs_flash_init();
    }
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "nvs_flash_init failed: %s", esp_err_to_name(err));
    }

    internal_mem = heap_caps_malloc(
        HC_INTERNAL_ARENA_BYTES, MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    if (internal_mem == NULL) {
        ESP_LOGE(TAG, "internal arena allocation failed (%u bytes)",
                 (unsigned)HC_INTERNAL_ARENA_BYTES);
        return;
    }
    psram_mem = heap_caps_malloc(
        HC_PSRAM_ARENA_BYTES, MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    if (psram_mem == NULL) {
        ESP_LOGE(TAG, "PSRAM arena allocation failed (%u bytes)",
                 (unsigned)HC_PSRAM_ARENA_BYTES);
        free(internal_mem);
        return;
    }
    ESP_LOGI(TAG, "arena boot allocation: internal=%u B psram=%u B",
             (unsigned)HC_INTERNAL_ARENA_BYTES,
             (unsigned)HC_PSRAM_ARENA_BYTES);
    hc_arena_init(&s_worker_args.internal, internal_mem, HC_INTERNAL_ARENA_BYTES);
    hc_arena_init(&s_worker_args.psram, psram_mem, HC_PSRAM_ARENA_BYTES);

#if defined(CONFIG_HC_HIL_DATASET_EDGE_IIOT)
    s_worker_args.dataset = HC_BENCH_DATASET_EDGE_IIOT;
#else
    s_worker_args.dataset = HC_BENCH_DATASET_UCI_HAR;
#endif
    s_worker_args.host = CONFIG_HC_SERVER_HOST;
    s_worker_args.port = (uint16_t)CONFIG_HC_SERVER_PORT;
    hc_bench_log_heap_stats("arena_alloc");

#if defined(CONFIG_HC_BENCH_MODE_WIFI_TCP)
    if (hc_wifi_sta_connect(
            CONFIG_HC_WIFI_SSID,
            CONFIG_HC_WIFI_PASSWORD,
            30000) != 0) {
        ESP_LOGE(TAG, "Wi-Fi connect failed; worker will still start and TCP connect will retry");
    }
    hc_bench_log_heap_stats("wifi_connected");
#endif

    ok = xTaskCreatePinnedToCore(
        hc_bench_worker_task,
        "hc_bench",
        HC_WORKER_TASK_STACK_BYTES,
        &s_worker_args,
        HC_WORKER_TASK_PRIORITY,
        NULL,
        1);
    if (ok != pdPASS) {
        ESP_LOGE(TAG, "failed to create Core-1 worker task");
        return;
    }
    ESP_LOGI(TAG,
             "Core-1 worker task created (stack=%u B); Wi-Fi/lwIP remain on Core 0",
             (unsigned)HC_WORKER_TASK_STACK_BYTES);
}
