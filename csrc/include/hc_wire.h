#ifndef HC_WIRE_H
#define HC_WIRE_H

#include <stddef.h>
#include <stdint.h>

#include "hc_arena.h"
#include "hc_codec.h"

typedef struct {
    uint8_t protocol_version;
    uint8_t message_type;
    uint16_t flags;
    uint8_t reason_byte;
    uint8_t arm_code;
    uint8_t bit_width;
    uint8_t index_mode;
    uint32_t round_id;
    uint16_t client_id;
    uint32_t sample_count;
    uint32_t d;
    uint32_t k;
    uint32_t wire_bits;
} hc_frame_header;

typedef struct {
    hc_frame_header header;
    int has_scale_a;
    int has_scale_b;
    int has_alpha_guard;
    float scale_a;
    float scale_b;
    float alpha_guard;
    int selected_count;
    uint16_t *selected_indices; /* caller buffer >= k */
    float *values;              /* caller buffer >= d, full reconstructed vector */
    uint8_t bit_width;
    uint8_t index_mode;
    uint8_t guard_triggered;
} hc_decoded_frame;

typedef struct {
    uint32_t round_id;
    uint16_t client_id;
    uint32_t sample_count;
    uint32_t d;
    uint16_t k;
    uint8_t bit_width;
    uint8_t index_mode;
    uint8_t flags;
    const char *arm_name;
    uint32_t wire_bits;
    double scale_a;
    double scale_b;
    double alpha_guard;
    int guard_triggered;
    const uint16_t *selected_indices;
    const float *compressed_delta;
} hc_update_spec;

typedef struct {
    uint32_t crc32;
    size_t frame_len;
} hc_frame_tag;

uint32_t hc_crc32(const uint8_t *data, size_t len);

const char *hc_arm_name_from_code(uint8_t code);
int hc_arm_code_from_name(const char *arm_name);

int hc_wire_encode_update(
    const hc_update_spec *spec,
    uint8_t *out_frame,
    size_t out_capacity,
    size_t *out_len,
    hc_frame_tag *out_tag);
int hc_wire_encode_no_update(
    uint32_t round_id,
    uint16_t client_id,
    uint32_t sample_count,
    uint8_t reason_byte,
    uint32_t d,
    uint8_t *out_frame,
    size_t out_capacity,
    size_t *out_len,
    hc_frame_tag *out_tag);
int hc_wire_encode_ack(
    uint32_t round_id,
    uint16_t client_id,
    int accepted,
    uint8_t reject_reason_code,
    uint32_t d,
    uint32_t sample_count,
    uint8_t *out_frame,
    size_t out_capacity,
    size_t *out_len,
    hc_frame_tag *out_tag);

/*
 * Decode a bounded frame. ``scratch`` supplies temporary Golomb-Rice canonical
 * comparison bytes and is restored before return. ``out->values`` must point to
 * at least d floats for UPDATE frames; ``out->selected_indices`` must point to at
 * least k uint16_t entries for sparse UPDATE frames.
 */
int hc_wire_decode(
    const uint8_t *frame,
    size_t frame_len,
    int expected_d,
    hc_arena *scratch,
    hc_decoded_frame *out);
int hc_wire_verify_crc(const uint8_t *frame, size_t frame_len, uint32_t expected_crc32);

/* Bounded replay metadata cache (caller-supplied fixed storage). */
typedef struct {
    uint32_t round_id;
    uint16_t client_id;
    uint16_t reserved;
    uint32_t frame_crc32;
    uint32_t frame_len;
    uint32_t response_crc32;
    uint32_t response_len;
    uint8_t accepted;
    uint8_t update_applied;
    uint8_t message_type;
    uint8_t valid;
} hc_replay_entry;

typedef struct {
    hc_replay_entry *entries;
    int capacity;
    int count;
    int next_slot;
} hc_replay_cache;

typedef struct {
    int status; /* 0=new, 1=identical replay, 2=same key different frame */
    int should_apply;
    hc_replay_entry *entry;
} hc_replay_result;

void hc_replay_init(hc_replay_cache *cache, hc_replay_entry *entries, int capacity);
int hc_replay_begin(
    hc_replay_cache *cache,
    uint32_t round_id,
    uint16_t client_id,
    const uint8_t *frame,
    size_t frame_len,
    hc_replay_result *out);
void hc_replay_store_response(
    hc_replay_result *result,
    int accepted,
    int update_applied,
    uint8_t message_type,
    const uint8_t *response,
    size_t response_len);

/* ACK-gated error-feedback commit: ACCEPT + update -> r-u; else decay*e_prev. */
typedef struct {
    float *r_vec;
    float *e_prev;
    float *accepted_update;
    int has_update;
    uint8_t ack_message_type;
    float staleness_decay;
    int n;
    float *out;
} hc_ef_commit;

int hc_ef_commit_or_decay(const hc_ef_commit *args);

#endif /* HC_WIRE_H */
