#include "bench_runner.h"

#include <inttypes.h>
#include <math.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>

#include "driver/gpio.h"
#include "hc_wire.h"
#include "esp_chip_info.h"
#include "esp_heap_caps.h"
#include "esp_idf_version.h"
#include "esp_log.h"
#include "esp_system.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "sdkconfig.h"
#include "wifi_tcp_client.h"

static const char *TAG = "HC_BENCH";

#define HC_STANDALONE_ROUNDS 50
#define HC_WIFI_RECV_TIMEOUT_MS 30000
#define HC_ACK_TIMEOUT_MS 5000

#define HC_PHASE_IDLE 0u
#define HC_PHASE_TRAIN 1u
#define HC_PHASE_CTRL_ENCODE 2u
#define HC_PHASE_TX_ACK 3u

#ifndef CONFIG_HC_BENCH_WARMUP_ROUNDS
#define CONFIG_HC_BENCH_WARMUP_ROUNDS 5
#endif
#ifndef CONFIG_HC_BENCH_PHASE_BIT0_GPIO
#define CONFIG_HC_BENCH_PHASE_BIT0_GPIO 10
#endif
#ifndef CONFIG_HC_BENCH_PHASE_BIT1_GPIO
#define CONFIG_HC_BENCH_PHASE_BIT1_GPIO 11
#endif

static void hc_phase_gpio_init(void)
{
    uint64_t mask = 0ULL;
#if CONFIG_HC_BENCH_PHASE_BIT0_GPIO >= 0
    mask |= (1ULL << CONFIG_HC_BENCH_PHASE_BIT0_GPIO);
#endif
#if CONFIG_HC_BENCH_PHASE_BIT1_GPIO >= 0
    mask |= (1ULL << CONFIG_HC_BENCH_PHASE_BIT1_GPIO);
#endif
    if (mask == 0ULL) {
        return;
    }
    gpio_config_t io_cfg = {
        .pin_bit_mask = mask,
        .mode = GPIO_MODE_OUTPUT,
        .pull_up_en = GPIO_PULLUP_DISABLE,
        .pull_down_en = GPIO_PULLDOWN_DISABLE,
        .intr_type = GPIO_INTR_DISABLE,
    };
    esp_err_t err = gpio_config(&io_cfg);
    if (err != ESP_OK) {
        ESP_LOGW(TAG, "phase output GPIO init failed: %s", esp_err_to_name(err));
    }
}

static inline void hc_set_phase(uint8_t phase)
{
#if CONFIG_HC_BENCH_PHASE_BIT0_GPIO >= 0
    (void)gpio_set_level(CONFIG_HC_BENCH_PHASE_BIT0_GPIO, (phase & 1u) ? 1 : 0);
#endif
#if CONFIG_HC_BENCH_PHASE_BIT1_GPIO >= 0
    (void)gpio_set_level(CONFIG_HC_BENCH_PHASE_BIT1_GPIO, (phase & 2u) ? 1 : 0);
#endif
}

static const char *hc_bench_chip_model_name(void)
{
    esp_chip_info_t chip;
    memset(&chip, 0, sizeof(chip));
    esp_chip_info(&chip);
    if (chip.model == CHIP_ESP32S3) {
        return "ESP32-S3";
    }
    if (chip.model == CHIP_ESP32) {
        return "ESP32";
    }
    if (chip.model == CHIP_ESP32S2) {
        return "ESP32-S2";
    }
    if (chip.model == CHIP_ESP32C3) {
        return "ESP32-C3";
    }
    return "ESP32-unknown";
}

static size_t hc_bench_stack_high_water_bytes(void)
{
    return (size_t)uxTaskGetStackHighWaterMark(NULL) * sizeof(StackType_t);
}

void hc_bench_log_heap_stats(const char *tag)
{
    size_t free_internal = heap_caps_get_free_size(
        MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    size_t min_internal = heap_caps_get_minimum_free_size(
        MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
    size_t free_psram = heap_caps_get_free_size(
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    size_t min_psram = heap_caps_get_minimum_free_size(
        MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
    ESP_LOGI(TAG,
             "HEAP[%s] free_internal_b=%u free_internal_min_b=%u "
             "free_psram_b=%u free_psram_min_b=%u",
             tag ? tag : "unknown",
             (unsigned)free_internal,
             (unsigned)min_internal,
             (unsigned)free_psram,
             (unsigned)min_psram);
}

#if defined(CONFIG_HC_BENCH_MODE_STANDALONE)
static void run_parity_check(
    hc_bench_context *ctx,
    const hc_bench_model_info *info,
    uint32_t parity_seed)
{
    int d = ctx->model->d;
    uint32_t crc_step1 = 0u;
    uint32_t crc_step15 = 0u;
    double norm_sq = 0.0;
    int step;
    int i;
    uint32_t base_seed = (parity_seed == 0u) ? 0x2468ACE1u : parity_seed;

    memcpy(ctx->local_w, ctx->w_ref, (size_t)d * sizeof(float));
    memset(ctx->momentum, 0, (size_t)d * sizeof(float));
    for (step = 0; step < (int)HC_BENCH_LOCAL_STEPS; ++step) {
        uint32_t step_seed = base_seed ^ ((uint32_t)(step + 1) * 0x9E3779B9u);
        float loss = 0.0f;
        if (hc_bench_generate_batch(ctx, step_seed) != HC_OK ||
            hc_mlp_loss_and_grad(
                &ctx->model->shape,
                ctx->x,
                ctx->y,
                ctx->local_w,
                ctx->grad,
                ctx->internal,
                &loss) != HC_OK ||
            hc_sgd_step(
                ctx->local_w,
                ctx->grad,
                ctx->momentum,
                d,
                ctx->model->lr,
                HC_BENCH_MOMENTUM,
                HC_BENCH_WEIGHT_DECAY) != HC_OK) {
            ESP_LOGE(TAG, "parity_check failed for %s step=%d", info->name, step + 1);
            return;
        }
        if (step == 0) {
            crc_step1 = hc_crc32((const uint8_t *)ctx->local_w, (size_t)d * sizeof(float));
        }
    }
    crc_step15 = hc_crc32((const uint8_t *)ctx->local_w, (size_t)d * sizeof(float));
    for (i = 0; i < d; ++i) {
        double v = (double)ctx->local_w[i];
        norm_sq += v * v;
    }
    printf("{\"type\":\"parity_check\",\"mode\":\"standalone\",\"dataset\":\"%s\","
           "\"d\":%d,\"seed\":%" PRIu32 ",\"w_crc32_step1\":\"0x%08" PRIX32 "\","
           "\"w_crc32_step15\":\"0x%08" PRIX32 "\",\"w_l2_norm_step15\":%.8f,"
           "\"idf_version\":\"%s\",\"chip_model\":\"%s\"}\n",
           info->name, d, base_seed, crc_step1, crc_step15, sqrt(norm_sq),
           esp_get_idf_version(), hc_bench_chip_model_name());
    fflush(stdout);
}

static void run_standalone_dataset(
    hc_arena *internal,
    hc_arena *psram,
    hc_bench_dataset dataset)
{
    hc_bench_context ctx;
    hc_bench_update_result compressed;
    hc_bench_update_result encoded;
    const hc_bench_model_info *info = hc_bench_model_get(dataset);
    int total_rounds = CONFIG_HC_BENCH_WARMUP_ROUNDS + HC_STANDALONE_ROUNDS;
    int status;
    int r;

    if (info == NULL) {
        ESP_LOGE(TAG, "unknown standalone dataset");
        return;
    }
    hc_arena_reset(internal);
    hc_arena_reset(psram);
    status = hc_bench_init_context(
        &ctx, internal, psram, dataset, 0u);
    if (status != HC_OK) {
        ESP_LOGE(TAG, "init_context failed for %s: %d", info->name, status);
        return;
    }
    status = hc_bench_fill_default_weights(
        &ctx, 0x9E3779B9u ^ (uint32_t)(dataset + 1));
    if (status != HC_OK) {
        ESP_LOGE(TAG, "fill_default_weights failed: %d", status);
        return;
    }
    run_parity_check(&ctx, info, 0xC0FFEE01u ^ (uint32_t)(dataset + 1));

    for (r = 1; r <= total_rounds; ++r) {
        uint32_t seed = 0x9E3779B9u * (uint32_t)(r + (int)dataset * 100);
        bool is_warmup = (r <= CONFIG_HC_BENCH_WARMUP_ROUNDS);
        int64_t t0;
        int64_t t1;
        int64_t t2;
        int64_t t3;
        int64_t t4;
        double train_ms;
        double ctrl_ms;
        double encode_ms;
        double full_round_ms;
        size_t fi;
        size_t fim;
        size_t fp;
        size_t fpm;

        seed ^= 0xA5A55A5Au;
        if (seed == 0u) {
            seed = (uint32_t)r;
        }
        hc_bench_set_round_budget(
            &ctx, (uint16_t)HC_BENCH_BUDGET_PROFILE_TIGHT_100, (uint32_t)r);
        hc_set_phase(HC_PHASE_TRAIN);
        t0 = esp_timer_get_time();
        status = hc_bench_local_sgd(&ctx, seed);
        t1 = esp_timer_get_time();
        if (status != HC_OK) {
            hc_set_phase(HC_PHASE_IDLE);
            ESP_LOGE(TAG, "local_sgd failed at %s round %d: %d",
                     info->name, r, status);
            break;
        }
        hc_set_phase(HC_PHASE_CTRL_ENCODE);
        status = hc_bench_compress(
            &ctx, (uint32_t)r, 0u, ctx.model->shape.batch > 0
                ? (uint32_t)ctx.model->shape.batch : 32u, &compressed);
        t2 = esp_timer_get_time();
        if (status != HC_OK) {
            hc_set_phase(HC_PHASE_IDLE);
            ESP_LOGE(TAG, "compress failed at %s round %d: %d",
                     info->name, r, status);
            break;
        }
        status = hc_bench_encode_update(&ctx, &compressed, &encoded);
        t3 = esp_timer_get_time();
        if (status != HC_OK) {
            hc_set_phase(HC_PHASE_IDLE);
            ESP_LOGE(TAG, "encode failed at %s round %d: %d",
                     info->name, r, status);
            break;
        }
        hc_set_phase(HC_PHASE_IDLE);
        status = hc_bench_apply_ack(&ctx, &encoded, HC_MSG_ACCEPT);
        t4 = esp_timer_get_time();
        if (status != HC_OK) {
            ESP_LOGE(TAG, "ef commit failed at %s round %d: %d",
                     info->name, r, status);
            break;
        }
        train_ms = (double)(t1 - t0) / 1000.0;
        ctrl_ms = (double)(t2 - t1) / 1000.0;
        encode_ms = (double)(t3 - t2) / 1000.0;
        full_round_ms = (double)(t4 - t0) / 1000.0;
        fi = heap_caps_get_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        fim = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
        fp = heap_caps_get_free_size(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        fpm = heap_caps_get_minimum_free_size(MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
        {
            size_t largest_internal = heap_caps_get_largest_free_block(
                MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
            size_t stack_hwm = hc_bench_stack_high_water_bytes();
            printf("{\"mode\":\"standalone\",\"dataset\":\"%s\",\"round\":%d,"
                   "\"warmup\":%s,"
                   "\"local_steps\":%u,\"batch_size\":%u,"
                   "\"train_ms\":%.3f,\"ctrl_ms\":%.3f,\"encode_ms\":%.3f,"
                   "\"ctrl_encode_ms\":%.3f,\"ack_rtt_ms\":0.000,"
                   "\"full_round_ms\":%.3f,"
                   "\"wire_bytes\":%" PRIu32 ",\"wire_bits\":%" PRIu32 ","
                   "\"arm_id\":%u,\"arm\":\"%s\",\"k\":%d,\"b\":%d,"
                   "\"loss\":%.6f,\"budget_profile\":\"%s\","
                   "\"local_budget_bits\":%" PRIu32 ","
                   "\"free_internal_b\":%u,"
                   "\"free_internal_min_b\":%u,"
                   "\"largest_internal_block_b\":%u,"
                   "\"free_psram_b\":%u,\"free_psram_min_b\":%u,"
                   "\"stack_high_water_b\":%u,"
                   "\"idf_version\":\"%s\",\"chip_model\":\"%s\"}\n",
                   info->name, r,
                   is_warmup ? "true" : "false",
                   (unsigned)HC_BENCH_LOCAL_STEPS,
                   (unsigned)HC_BENCH_BATCH_SIZE,
                   train_ms, ctrl_ms, encode_ms,
                   ctrl_ms + encode_ms, full_round_ms,
                   (uint32_t)encoded.frame_len, (uint32_t)encoded.wire_bits,
                   (unsigned)encoded.arm_id, encoded.arm_name,
                   encoded.k, encoded.bit_width, (double)ctx.last_loss,
                   hc_bench_profile_name(ctx.active_budget_profile),
                   ctx.total_bit_budget,
                   (unsigned)fi, (unsigned)fim,
                   (unsigned)largest_internal,
                   (unsigned)fp, (unsigned)fpm, (unsigned)stack_hwm,
                   esp_get_idf_version(), hc_bench_chip_model_name());
        }
        fflush(stdout);
        if (r == CONFIG_HC_BENCH_WARMUP_ROUNDS + 1) {
            hc_bench_log_heap_stats("standalone_peak_training_encode");
        }
    }
    hc_bench_log_heap_stats("standalone_dataset_end");
}
#endif /* CONFIG_HC_BENCH_MODE_STANDALONE */

#if defined(CONFIG_HC_BENCH_MODE_WIFI_TCP)
static void run_wifi_tcp_loop(
    hc_arena *internal,
    hc_arena *psram,
    const char *host,
    uint16_t port)
{
    hc_bench_context ctx;
    hc_bench_update_result compressed;
    hc_bench_update_result encoded;
    hc_bench_envelope_view downlink;
    hc_bench_dataset dataset;
    const hc_bench_model_info *info;
    int fd = -1;
    int status;
    int attempt;
    uint32_t replay_counter = 0u;
    uint32_t rounds_done = 0u;

#if defined(CONFIG_HC_HIL_DATASET_EDGE_IIOT)
    dataset = HC_BENCH_DATASET_EDGE_IIOT;
#else
    dataset = HC_BENCH_DATASET_UCI_HAR;
#endif
    info = hc_bench_model_get(dataset);
    if (info == NULL) {
        ESP_LOGE(TAG, "invalid HIL dataset config");
        return;
    }
    hc_arena_reset(internal);
    hc_arena_reset(psram);
    status = hc_bench_init_context(
        &ctx, internal, psram, dataset, 0u);
    if (status != HC_OK) {
        ESP_LOGE(TAG, "init_context failed: %d", status);
        return;
    }
    (void)hc_bench_fill_default_weights(&ctx, 0xC0FFEE01u);

    for (attempt = 0; attempt < 20; ++attempt) {
        fd = hc_tcp_client_connect(host, port, 5000);
        if (fd >= 0) {
            break;
        }
        ESP_LOGW(TAG, "TCP connect to %s:%u failed, retry %d/20",
                 host, (unsigned)port, attempt + 1);
        vTaskDelay(pdMS_TO_TICKS(1000));
    }
    if (fd < 0) {
        ESP_LOGE(TAG, "TCP connect failed; exiting HIL worker");
        return;
    }

    for (;;) {
        uint32_t rx_len = 0u;
        uint32_t round_id;
        uint32_t downlink_bytes;
        uint32_t tx_len = 0u;
        uint32_t ack_len = 0u;
        uint32_t seed;
        const char *downlink_fmt = "unknown";
        const char *ack_str = "TIMEOUT";
        uint8_t ack_type = 0u;
        uint8_t ack_reason = 0u;
        int rc;
        int64_t round_t0;
        int64_t t0;
        int64_t t1;
        int64_t t2;
        int64_t t3;
        int64_t t_tx0;
        int64_t t_tx1;
        int64_t round_t1;
        double train_ms;
        double ctrl_ms;
        double encode_ms;
        double rtt_ms;
        double full_round_ms;

        hc_set_phase(HC_PHASE_IDLE);
        round_t0 = esp_timer_get_time();
        rc = hc_tcp_recv_frame(
            fd,
            ctx.downlink_envelope,
            ctx.downlink_envelope_capacity,
            &rx_len,
            HC_WIFI_RECV_TIMEOUT_MS);
        if (rc == HC_TCP_CLOSED) {
            ESP_LOGI(TAG, "server closed TCP connection after %u rounds",
                     (unsigned)rounds_done);
            break;
        }
        if (rc != HC_TCP_OK) {
            ESP_LOGE(TAG, "downlink recv failed (%d), rounds=%u",
                     rc, (unsigned)rounds_done);
            break;
        }
        status = hc_bench_envelope_decode(
            ctx.downlink_envelope, rx_len, &downlink);
        if (status != HC_OK || downlink.kind != HC_BENCH_KIND_MODEL) {
            ESP_LOGE(TAG, "bad downlink envelope (status=%d kind=%u)",
                     status, (unsigned)downlink.kind);
            break;
        }
        round_id = downlink.round_id;
        downlink_bytes = downlink.payload_len;
        if (downlink.model_format == HC_BENCH_MODEL_FP32) {
            downlink_fmt = "fp32";
            status = hc_bench_load_fp32_weights(
                &ctx, downlink.payload, downlink.payload_len);
        } else if (downlink.model_format == HC_BENCH_MODEL_INT8) {
            downlink_fmt = "int8";
            status = hc_bench_load_int8_weights(
                &ctx, downlink.payload, downlink.payload_len);
        } else {
            status = HC_ERR_INVALID;
        }
        if (status != HC_OK) {
            ESP_LOGE(TAG, "downlink model load failed round=%u status=%d fmt=%s",
                     (unsigned)round_id, status, downlink_fmt);
            break;
        }

        seed = (round_id * 0x9E3779B9u) ^ 0xA5A55A5Au;
        if (seed == 0u) {
            seed = round_id + 1u;
        }
        hc_bench_set_round_budget(&ctx, downlink.flags, round_id);
        hc_set_phase(HC_PHASE_TRAIN);
        t0 = esp_timer_get_time();
        status = hc_bench_local_sgd(&ctx, seed);
        t1 = esp_timer_get_time();
        if (status != HC_OK) {
            hc_set_phase(HC_PHASE_IDLE);
            ESP_LOGE(TAG, "local_sgd failed round=%u status=%d",
                     (unsigned)round_id, status);
            break;
        }
        hc_set_phase(HC_PHASE_CTRL_ENCODE);
        status = hc_bench_compress(
            &ctx, round_id, 0u, (uint32_t)ctx.model->shape.batch,
            &compressed);
        t2 = esp_timer_get_time();
        if (status != HC_OK) {
            hc_set_phase(HC_PHASE_IDLE);
            ESP_LOGE(TAG, "compress failed round=%u status=%d",
                     (unsigned)round_id, status);
            break;
        }
        status = hc_bench_encode_update(&ctx, &compressed, &encoded);
        t3 = esp_timer_get_time();
        if (status != HC_OK) {
            hc_set_phase(HC_PHASE_IDLE);
            ESP_LOGE(TAG, "wire encode failed round=%u status=%d",
                     (unsigned)round_id, status);
            break;
        }
        train_ms = (double)(t1 - t0) / 1000.0;
        ctrl_ms = (double)(t2 - t1) / 1000.0;
        encode_ms = (double)(t3 - t2) / 1000.0;

        ++replay_counter;
        status = hc_bench_envelope_encode(
            ctx.tx_envelope,
            ctx.tx_envelope_capacity,
            HC_BENCH_KIND_WIRE,
            0u,
            (uint16_t)(ctx.active_budget_profile & 0x00FFu),
            round_id,
            replay_counter,
            ctx.wire_frame,
            (uint32_t)encoded.frame_len,
            &tx_len);
        if (status != HC_OK) {
            ESP_LOGE(TAG, "tx envelope encode failed round=%u status=%d",
                     (unsigned)round_id, status);
            break;
        }

        hc_set_phase(HC_PHASE_TX_ACK);
        t_tx0 = esp_timer_get_time();
        status = hc_tcp_send_frame(fd, ctx.tx_envelope, tx_len);
        if (status != HC_TCP_OK) {
            hc_set_phase(HC_PHASE_IDLE);
            ESP_LOGE(TAG, "uplink send failed round=%u status=%d",
                     (unsigned)round_id, status);
            (void)hc_bench_apply_ack(&ctx, &encoded, 0u);
            break;
        }
        rc = hc_tcp_recv_frame(
            fd,
            ctx.ack_envelope,
            ctx.ack_envelope_capacity,
            &ack_len,
            HC_ACK_TIMEOUT_MS);
        t_tx1 = esp_timer_get_time();
        hc_set_phase(HC_PHASE_IDLE);
        rtt_ms = (double)(t_tx1 - t_tx0) / 1000.0;

        if (rc == HC_TCP_OK) {
            status = hc_bench_decode_ack_frame(
                ctx.ack_envelope, ack_len, round_id, 0u,
                &ack_type, &ack_reason);
            if (status != HC_OK) {
                ESP_LOGW(TAG, "bad ACK envelope round=%u status=%d; decay EF",
                         (unsigned)round_id, status);
                ack_type = HC_MSG_REJECT;
                ack_reason = 0u;
                ack_str = "REJECT";
            } else if (ack_type == HC_MSG_ACCEPT) {
                ack_str = "ACCEPT";
            } else if (ack_type == HC_MSG_REJECT) {
                ack_str = "REJECT";
            } else {
                ack_str = "NO_UPDATE";
            }
        } else {
            ack_type = 0u;
            ack_reason = 0u;
            ack_str = (rc == HC_TCP_CLOSED) ? "CLOSED" : "TIMEOUT";
        }

        status = hc_bench_apply_ack(&ctx, &encoded, ack_type);
        round_t1 = esp_timer_get_time();
        full_round_ms = (double)(round_t1 - round_t0) / 1000.0;
        if (status != HC_OK) {
            ESP_LOGE(TAG, "ef commit/decay failed round=%u status=%d",
                     (unsigned)round_id, status);
            break;
        }
        {
            double ef_norm = hc_bench_residual_norm(&ctx);
            size_t fi = heap_caps_get_free_size(
                MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
            size_t fim = heap_caps_get_minimum_free_size(
                MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
            size_t fp = heap_caps_get_free_size(
                MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
            size_t fpm = heap_caps_get_minimum_free_size(
                MALLOC_CAP_SPIRAM | MALLOC_CAP_8BIT);
            size_t stack_hwm = hc_bench_stack_high_water_bytes();
            size_t largest_internal = heap_caps_get_largest_free_block(
                MALLOC_CAP_INTERNAL | MALLOC_CAP_8BIT);
            printf("{\"mode\":\"wifi_tcp\",\"dataset\":\"%s\","
                   "\"round\":%" PRIu32 ",\"client_id\":0,"
                   "\"tx_replay_counter\":%" PRIu32 ","
                   "\"local_steps\":%u,\"batch_size\":%u,"
                   "\"train_ms\":%.3f,\"ctrl_ms\":%.3f,\"encode_ms\":%.3f,"
                   "\"ctrl_encode_ms\":%.3f,"
                   "\"ack_rtt_ms\":%.3f,\"rtt_ms\":%.3f,"
                   "\"full_round_ms\":%.3f,"
                   "\"wire_bytes\":%" PRIu32 ","
                   "\"wire_bits\":%" PRIu32 ",\"frame_bytes\":%u,"
                   "\"arm_id\":%u,\"arm\":\"%s\",\"k\":%d,\"b\":%d,"
                   "\"downlink_format\":\"%s\",\"downlink_bytes\":%" PRIu32 ","
                   "\"budget_profile\":\"%s\",\"local_budget_bits\":%" PRIu32 ","
                   "\"ack\":\"%s\",\"ack_reason\":%u,\"ef_norm\":%.6f,"
                   "\"free_internal_b\":%u,\"free_internal_min_b\":%u,"
                   "\"largest_internal_block_b\":%u,"
                   "\"free_psram_b\":%u,\"free_psram_min_b\":%u,"
                   "\"stack_high_water_b\":%u,"
                   "\"idf_version\":\"%s\",\"chip_model\":\"%s\"}\n",
                   info->name, round_id, replay_counter,
                   (unsigned)HC_BENCH_LOCAL_STEPS,
                   (unsigned)HC_BENCH_BATCH_SIZE,
                   train_ms, ctrl_ms, encode_ms,
                   ctrl_ms + encode_ms, rtt_ms, rtt_ms, full_round_ms,
                   (uint32_t)encoded.frame_len, (uint32_t)encoded.wire_bits,
                   (unsigned)tx_len, (unsigned)encoded.arm_id,
                   encoded.arm_name, encoded.k, encoded.bit_width,
                   downlink_fmt, downlink_bytes,
                   hc_bench_profile_name(ctx.active_budget_profile),
                   ctx.total_bit_budget,
                   ack_str,
                   (unsigned)ack_reason, ef_norm,
                   (unsigned)fi, (unsigned)fim, (unsigned)largest_internal,
                   (unsigned)fp, (unsigned)fpm, (unsigned)stack_hwm,
                   esp_get_idf_version(), hc_bench_chip_model_name());
            fflush(stdout);
        }
        if (rounds_done == 0u) {
            hc_bench_log_heap_stats("wifi_tcp_peak_training_encode");
        }
        ++rounds_done;
        if (rc != HC_TCP_OK) {
            break;
        }
    }
    hc_bench_log_heap_stats("wifi_tcp_end");
    hc_tcp_client_close(fd);
}
#endif /* CONFIG_HC_BENCH_MODE_WIFI_TCP */

void hc_bench_worker_task(void *arg)
{
    hc_bench_worker_args *args = (hc_bench_worker_args *)arg;
    if (args == NULL) {
        vTaskDelete(NULL);
        return;
    }
    hc_phase_gpio_init();
    hc_set_phase(HC_PHASE_IDLE);
    ESP_LOGI(TAG, "worker running on core %d (Wi-Fi/lwIP on core 0)",
             (int)xPortGetCoreID());
#if defined(CONFIG_HC_BENCH_MODE_WIFI_TCP)
    run_wifi_tcp_loop(&args->internal, &args->psram, args->host, args->port);
#else
    run_standalone_dataset(&args->internal, &args->psram, HC_BENCH_DATASET_UCI_HAR);
    run_standalone_dataset(&args->internal, &args->psram, HC_BENCH_DATASET_EDGE_IIOT);
    hc_bench_log_heap_stats("standalone_all_done");
#endif
    vTaskDelete(NULL);
}
