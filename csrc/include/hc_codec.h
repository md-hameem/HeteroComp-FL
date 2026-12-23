#ifndef HC_CODEC_H
#define HC_CODEC_H

#include <stddef.h>
#include <stdint.h>

/* Exact frozen wire overhead constants. */
#define HC_PROTOCOL_VERSION 1u
#define HC_HEADER_BITS 384u
#define HC_SCALE_BITS 32u
#define HC_GUARD_BITS 32u
#define HC_BASE_RESERVE_BITS (HC_HEADER_BITS + HC_SCALE_BITS) /* 416 bits */
#define HC_NO_UPDATE_WIRE_BITS (HC_HEADER_BITS + 1u)          /* 385 bits */
#define HC_ACK_WIRE_BITS HC_HEADER_BITS                       /* 384 bits */
#define HC_MAX_MODEL_DIM 65535u
#define HC_MAX_FRAME_BITS 262144u
#define HC_MAX_FRAME_BYTES (HC_MAX_FRAME_BITS / 8u)

/* Message type and no-update reason codes frozen by wire_bits.py. */
#define HC_MSG_UPDATE 1
#define HC_MSG_NO_UPDATE 2
#define HC_MSG_ACCEPT 3
#define HC_MSG_REJECT 4

#define HC_REASON_ENERGY_EXCEEDED 1
#define HC_REASON_DEADLINE_EXCEEDED 2
#define HC_REASON_CONTRACTION_INFEASIBLE 3
#define HC_REASON_ZERO_RESIDUAL 4

typedef enum {
    HC_OK = 0,
    HC_ERR_ARGUMENT = -1,
    HC_ERR_NOMEM = -2,
    HC_ERR_TRUNCATED = -3,
    HC_ERR_INVALID = -4,
    HC_ERR_CRC = -5
} hc_status;

float hc_abs_bits_value(float value);
uint32_t hc_float_abs_u32(float value);
float hc_pairwise_sum_f32(const float *values, int n);
float hc_mean_f32(const float *values, int n);
float hc_std_f32(const float *values, int n);

/* Scaled-sign 1-bit, Dual-Init 2-bit (unclipped), and mid-tread percentile clip. */
void hc_quantize_1bit(const float *values, int n, float *out, float *scale_a);
void hc_quantize_2bit(const float *values, int n, float *out, float *scale_a, float *scale_b);
void hc_quantize_4bit(
    const float *values,
    int n,
    double clip_percentile,
    float *out,
    float *scale_a);

/* Deterministic Top-k: |v| uint32 bit pattern descending, coordinate index ascending. */
int hc_topk_desc_indices(const float *values, int d, int k, uint16_t *out_indices);
void hc_sort_indices_ascending(uint16_t *indices, int n);

int hc_golomb_rice_param_p(int k, int d);
uint64_t hc_golomb_rice_index_bits(const uint16_t *sorted_indices, int k, int d);
int hc_golomb_rice_encode(
    const uint16_t *sorted_indices,
    int k,
    int d,
    uint8_t *out,
    size_t out_capacity,
    uint64_t *out_bits);
int hc_golomb_rice_decode(
    const uint8_t *data,
    size_t data_bits,
    int k,
    int d,
    uint16_t *out_indices,
    uint64_t *out_consumed_bits);

#endif /* HC_CODEC_H */
