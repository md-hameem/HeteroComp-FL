#ifndef BENCH_CORE_H
#define BENCH_CORE_H

#include <stddef.h>
#include <stdint.h>

#include "hc_arena.h"
#include "hc_controller.h"
#include "hc_mlp.h"
#include "hc_wire.h"

/*
 * Portable Stage P3 benchmark/protocol core shared by ESP32-S3 firmware and
 * the host loopback TCP client.  This module has no ESP-IDF dependency and
 * performs no dynamic allocation: every working buffer is carved from the
 * caller-supplied arenas during hc_bench_init_context().
 */

#define HC_BENCH_ENVELOPE_MAGIC 0x48435033u /* "HCP3" */
#define HC_BENCH_ENVELOPE_HEADER_BYTES 24u
#define HC_BENCH_KIND_MODEL 1u
#define HC_BENCH_KIND_WIRE 2u
#define HC_BENCH_MODEL_NONE 0u
#define HC_BENCH_MODEL_FP32 1u
#define HC_BENCH_MODEL_INT8 2u
#define HC_BENCH_NUM_TENSORS 6u
#define HC_BENCH_STALENESS_DECAY 0.9f
#define HC_BENCH_MOMENTUM 0.9f
#define HC_BENCH_WEIGHT_DECAY 0.0005f
/* Protocol v7 Tier-1 workload: local_steps_S=15, batch_size=32. */
#define HC_BENCH_LOCAL_STEPS 15u
#define HC_BENCH_BATCH_SIZE 32u

/*
 * Deterministic representative per-round Tier-1 gross wire-bit budget trace
 * (Protocol v7 P2: noisy CSI gaussian_log_normal sigma=0.20, backoff=0.90,
 * Rayleigh + 4 dB shadowing, deadline=1.5 s, access delay=0.05 s,
 * enforce_energy_cap=true).  For both `100kbps_tight` and `50kbps_extreme`
 * the Tier-1 energy slack (3.0 J - 0.5 W * ~0.75 s) keeps b_time binding, so
 * each entry is floor(est_rate_bps * (deadline - access_delay)).
 *
 * Profile IDs are carried in the low byte of the HCP3 round header `flags`
 * (downlink MODEL envelope) so firmware, host loopback client, and the Python
 * HIL server select the exact same 200-round trace.
 */
#define HC_BENCH_BUDGET_TRACE_LEN 200u
#define HC_BENCH_BUDGET_PROFILE_TIGHT_100 1u
#define HC_BENCH_BUDGET_PROFILE_EXTREME_50 2u
#define HC_BENCH_BUDGET_PROFILE_MASK 0x00FFu

typedef enum {
    HC_BENCH_DATASET_UCI_HAR = 0,
    HC_BENCH_DATASET_EDGE_IIOT = 1
} hc_bench_dataset;

typedef struct {
    const char *name;
    hc_mlp_shape shape;
    int d;
    float lr;
    int tensor_sizes[HC_BENCH_NUM_TENSORS];
} hc_bench_model_info;

typedef struct {
    uint8_t kind;
    uint8_t model_format;
    uint16_t flags;
    uint32_t round_id;
    uint32_t replay_counter;
    uint32_t payload_len;
    uint32_t crc32;
    const uint8_t *payload;
} hc_bench_envelope_view;

typedef struct {
    uint8_t valid_update;
    char arm_name[16];
    uint8_t arm_id;
    int k;
    int bit_width;
    uint32_t wire_bits;
    uint32_t frame_len;
    uint32_t frame_crc32;
    uint8_t guard_triggered;
    uint8_t reason_byte;
    double scale_a;
    double scale_b;
    double alpha_guard;
    int selected_count;
    uint32_t round_id;
    uint16_t client_id;
    uint32_t sample_count;
} hc_bench_update_result;

typedef struct {
    const hc_bench_model_info *model;
    hc_arena *internal;
    hc_arena *psram;
    uint32_t total_bit_budget;
    float *w_ref;
    float *ef_residual;
    float *local_w;
    float *grad;
    float *momentum;
    float *compressed;
    float *next_residual;
    float *r_vec;
    float *x;
    int64_t *y;
    uint16_t *selected;
    uint8_t *wire_frame;
    uint8_t *downlink_envelope;
    size_t downlink_envelope_capacity;
    uint8_t *tx_envelope;
    size_t tx_envelope_capacity;
    uint8_t *ack_envelope;
    size_t ack_envelope_capacity;
    float last_loss;
    uint16_t active_flags;
    uint32_t active_budget_profile;
    hc_controller_params params;
} hc_bench_context;

void hc_bench_default_params(hc_controller_params *params);
const hc_bench_model_info *hc_bench_model_get(hc_bench_dataset dataset);
int hc_bench_model_from_name(const char *name, hc_bench_dataset *out_dataset);

uint32_t hc_bench_profile_from_flags(uint16_t flags);
const char *hc_bench_profile_name(uint32_t profile_id);
uint32_t hc_bench_budget_bits_for_round(uint16_t flags, uint32_t round_id);
void hc_bench_set_round_budget(
    hc_bench_context *ctx,
    uint16_t flags,
    uint32_t round_id);

int hc_bench_init_context(
    hc_bench_context *ctx,
    hc_arena *internal,
    hc_arena *psram,
    hc_bench_dataset dataset,
    uint32_t total_bit_budget);

int hc_bench_fill_default_weights(hc_bench_context *ctx, uint32_t seed);
int hc_bench_load_fp32_weights(
    hc_bench_context *ctx,
    const uint8_t *payload,
    size_t payload_len);
int hc_bench_load_int8_weights(
    hc_bench_context *ctx,
    const uint8_t *payload,
    size_t payload_len);

int hc_bench_generate_batch(hc_bench_context *ctx, uint32_t seed);
int hc_bench_local_sgd(hc_bench_context *ctx, uint32_t seed);
int hc_bench_compress(
    hc_bench_context *ctx,
    uint32_t round_id,
    uint16_t client_id,
    uint32_t sample_count,
    hc_bench_update_result *out_result);
int hc_bench_encode_update(
    hc_bench_context *ctx,
    const hc_bench_update_result *compressed,
    hc_bench_update_result *out_result);
int hc_bench_compress_and_encode(
    hc_bench_context *ctx,
    uint32_t round_id,
    uint16_t client_id,
    uint32_t sample_count,
    hc_bench_update_result *out_result);
int hc_bench_apply_ack(
    hc_bench_context *ctx,
    const hc_bench_update_result *result,
    uint8_t ack_message_type);
double hc_bench_residual_norm(const hc_bench_context *ctx);

int hc_bench_decode_ack_frame(
    const uint8_t *envelope_frame,
    size_t envelope_len,
    uint32_t expected_round_id,
    uint16_t expected_client_id,
    uint8_t *out_message_type,
    uint8_t *out_reason_byte);

int hc_bench_envelope_encode(
    uint8_t *out_frame,
    size_t out_capacity,
    uint8_t kind,
    uint8_t model_format,
    uint16_t flags,
    uint32_t round_id,
    uint32_t replay_counter,
    const uint8_t *payload,
    uint32_t payload_len,
    uint32_t *out_len);
int hc_bench_envelope_decode(
    const uint8_t *raw_frame,
    size_t raw_len,
    hc_bench_envelope_view *out_view);

#endif /* BENCH_CORE_H */
