#include "hc_wire.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    uint8_t *data;
    size_t capacity_bits;
    size_t pos;
    int error;
} hc_bw;

typedef struct {
    const uint8_t *data;
    size_t total_bits;
    size_t pos;
} hc_br;

static uint16_t rd_be16(const uint8_t *p)
{
    return (uint16_t)(((uint16_t)p[0] << 8) | (uint16_t)p[1]);
}

static uint32_t rd_be32(const uint8_t *p)
{
    return ((uint32_t)p[0] << 24)
        | ((uint32_t)p[1] << 16)
        | ((uint32_t)p[2] << 8)
        | (uint32_t)p[3];
}

static void wr_be16(uint8_t *p, uint16_t value)
{
    p[0] = (uint8_t)(value >> 8);
    p[1] = (uint8_t)(value & 0xFFu);
}

static void wr_be32(uint8_t *p, uint32_t value)
{
    p[0] = (uint8_t)(value >> 24);
    p[1] = (uint8_t)((value >> 16) & 0xFFu);
    p[2] = (uint8_t)((value >> 8) & 0xFFu);
    p[3] = (uint8_t)(value & 0xFFu);
}

static uint32_t float_to_u32(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits;
}

static float u32_to_float(uint32_t bits)
{
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static void bw_init(hc_bw *bw, uint8_t *data, size_t capacity_bits)
{
    bw->data = data;
    bw->capacity_bits = capacity_bits;
    bw->pos = 0u;
    bw->error = 0;
}

static void bw_write_bit(hc_bw *bw, int bit)
{
    if (bw->pos >= bw->capacity_bits) {
        bw->error = 1;
        return;
    }
    if ((bit & 1) != 0) {
        bw->data[bw->pos >> 3] |= (uint8_t)(1u << (7u - (bw->pos & 7u)));
    }
    ++bw->pos;
}

static void bw_write_bits(hc_bw *bw, uint32_t value, int nbits)
{
    int shift;
    for (shift = nbits - 1; shift >= 0; --shift) {
        bw_write_bit(bw, (int)((value >> shift) & 1u));
    }
}

static void br_init(hc_br *br, const uint8_t *data, size_t total_bits, size_t start_bit)
{
    br->data = data;
    br->total_bits = total_bits;
    br->pos = start_bit;
}

static int br_read_bit(hc_br *br)
{
    int bit;
    if (br->pos >= br->total_bits) {
        return -1;
    }
    bit = (br->data[br->pos >> 3] >> (7u - (br->pos & 7u))) & 1;
    ++br->pos;
    return bit;
}

static int br_read_bits(hc_br *br, int nbits, uint32_t *out)
{
    uint32_t value = 0u;
    int i;
    if (nbits < 0 || nbits > 32) {
        return HC_ERR_ARGUMENT;
    }
    if (br->pos + (size_t)nbits > br->total_bits) {
        return HC_ERR_TRUNCATED;
    }
    for (i = 0; i < nbits; ++i) {
        int bit = br_read_bit(br);
        if (bit < 0) {
            return HC_ERR_TRUNCATED;
        }
        value = (value << 1) | (uint32_t)bit;
    }
    *out = value;
    return HC_OK;
}

static int br_zero_padding(const hc_br *br)
{
    size_t pos;
    for (pos = br->pos; pos < br->total_bits; ++pos) {
        int bit = (br->data[pos >> 3] >> (7u - (pos & 7u))) & 1;
        if (bit != 0) {
            return HC_ERR_INVALID;
        }
    }
    return HC_OK;
}

uint32_t hc_crc32(const uint8_t *data, size_t len)
{
    uint32_t crc = 0xFFFFFFFFu;
    size_t i;
    for (i = 0; i < len; ++i) {
        int bit;
        crc ^= (uint32_t)data[i];
        for (bit = 0; bit < 8; ++bit) {
            if ((crc & 1u) != 0u) {
                crc = 0xEDB88320u ^ (crc >> 1);
            } else {
                crc >>= 1;
            }
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

static const char *const HC_ARM_NAMES[8] = {
    "no_update",
    "dense_1b",
    "dense_2b",
    "sp_1b",
    "sp_2b",
    "sp_4b",
    "sp_8b",
    "stc_1b"
};

const char *hc_arm_name_from_code(uint8_t code)
{
    if (code > 7u) {
        return NULL;
    }
    return HC_ARM_NAMES[code];
}

int hc_arm_code_from_name(const char *arm_name)
{
    int i;
    if (arm_name == NULL) {
        return -1;
    }
    for (i = 0; i < 8; ++i) {
        if (strcmp(arm_name, HC_ARM_NAMES[i]) == 0) {
            return i;
        }
    }
    return -1;
}

static int valid_reject_reason_byte(uint8_t reason_byte)
{
    return reason_byte >= 33u && reason_byte <= 40u;
}

static int arm_matches_bit_width(const char *arm_name, int bit_width)
{
    char suffix[8];
    size_t arm_len;
    size_t suffix_len;
    if (arm_name == NULL) {
        return 0;
    }
    snprintf(suffix, sizeof(suffix), "_%db", bit_width);
    arm_len = strlen(arm_name);
    suffix_len = strlen(suffix);
    if (arm_len < suffix_len) {
        return 0;
    }
    return strcmp(arm_name + arm_len - suffix_len, suffix) == 0;
}

static void pack_header_update(
    uint8_t *out,
    const hc_update_spec *spec,
    uint8_t arm_code,
    int index_mode)
{
    uint16_t flags = 0u;
    if (spec->guard_triggered) {
        flags |= 0x0001u;
    }
    if (spec->bit_width == 2u) {
        flags |= 0x0002u;
    }
    out[0] = HC_PROTOCOL_VERSION;
    out[1] = HC_MSG_UPDATE;
    wr_be16(out + 2, flags);
    out[4] = 0u;
    out[5] = arm_code;
    out[6] = spec->bit_width;
    out[7] = (uint8_t)index_mode;
    wr_be32(out + 8, spec->round_id);
    wr_be16(out + 12, spec->client_id);
    wr_be32(out + 14, spec->sample_count);
    wr_be32(out + 18, spec->d);
    wr_be32(out + 22, (uint32_t)spec->k);
    wr_be32(out + 26, spec->wire_bits);
    memset(out + 30, 0, 18u);
}

int hc_wire_encode_update(
    const hc_update_spec *spec,
    uint8_t *out_frame,
    size_t out_capacity,
    size_t *out_len,
    hc_frame_tag *out_tag)
{
    int arm_code;
    int b;
    int k;
    int d;
    int index_mode;
    uint64_t idx_bits;
    uint64_t expected_wire;
    uint64_t base_bits;
    size_t needed;
    hc_bw bw;
    int i;
    int j;
    int selected_pos = 0;
    double alpha;
    float alpha_f;

    if (out_len != NULL) {
        *out_len = 0u;
    }
    if (spec == NULL || out_frame == NULL || out_len == NULL ||
        spec->compressed_delta == NULL) {
        return HC_ERR_ARGUMENT;
    }
    if (spec->d < 1u || spec->d > HC_MAX_MODEL_DIM) {
        return HC_ERR_ARGUMENT;
    }
    d = (int)spec->d;
    k = (int)spec->k;
    b = (int)spec->bit_width;
    if (k < 1 || k > d) {
        return HC_ERR_ARGUMENT;
    }
    if (spec->sample_count < 1u) {
        return HC_ERR_ARGUMENT;
    }
    if (b != 1 && b != 2 && b != 4 && b != 8) {
        return HC_ERR_ARGUMENT;
    }
    arm_code = hc_arm_code_from_name(spec->arm_name);
    if (arm_code <= 0) {
        return HC_ERR_ARGUMENT;
    }
    if ((strncmp(spec->arm_name, "dense_", 6u) == 0 ||
         strncmp(spec->arm_name, "sp_", 3u) == 0) &&
        !arm_matches_bit_width(spec->arm_name, b)) {
        return HC_ERR_ARGUMENT;
    }
    if (!isfinite(spec->scale_a) || spec->scale_a < 0.0) {
        return HC_ERR_ARGUMENT;
    }
    if ((float)spec->scale_a != (float)spec->scale_a) {
        return HC_ERR_ARGUMENT;
    }
    if (b == 2) {
        if (!isfinite(spec->scale_b) || spec->scale_b < 0.0) {
            return HC_ERR_ARGUMENT;
        }
        if ((float)spec->scale_b != (float)spec->scale_b) {
            return HC_ERR_ARGUMENT;
        }
    }
    if (spec->guard_triggered) {
        if (!isfinite(spec->alpha_guard) ||
            spec->alpha_guard < 0.0 || spec->alpha_guard > 1.0) {
            return HC_ERR_ARGUMENT;
        }
    }
    if (strncmp(spec->arm_name, "dense_", 6u) == 0 && k != d) {
        return HC_ERR_ARGUMENT;
    }
    if (k == d) {
        index_mode = 0;
        idx_bits = 0u;
    } else {
        if (strncmp(spec->arm_name, "dense_", 6u) == 0) {
            return HC_ERR_ARGUMENT;
        }
        if (spec->selected_indices == NULL) {
            return HC_ERR_ARGUMENT;
        }
        for (j = 0; j < k; ++j) {
            uint16_t idx = spec->selected_indices[j];
            if ((int)idx >= d) {
                return HC_ERR_ARGUMENT;
            }
            if (j > 0 && idx <= spec->selected_indices[j - 1]) {
                return HC_ERR_ARGUMENT;
            }
        }
        {
            uint64_t gr_bits = hc_golomb_rice_index_bits(spec->selected_indices, k, d);
            if (gr_bits <= (uint64_t)d) {
                index_mode = 1;
                idx_bits = gr_bits;
            } else {
                index_mode = 2;
                idx_bits = (uint64_t)d;
            }
        }
    }
    base_bits = (uint64_t)HC_HEADER_BITS + (uint64_t)HC_SCALE_BITS;
    if (b == 2) {
        base_bits += 32u;
    }
    if (spec->guard_triggered) {
        base_bits += (uint64_t)HC_GUARD_BITS;
    }
    expected_wire = base_bits + idx_bits + (uint64_t)k * (uint64_t)b;
    if (expected_wire != (uint64_t)spec->wire_bits) {
        return HC_ERR_ARGUMENT;
    }
    if (expected_wire > (uint64_t)HC_MAX_FRAME_BITS) {
        return HC_ERR_ARGUMENT;
    }
    if (k < d) {
        int pos = 0;
        for (i = 0; i < d; ++i) {
            if (pos < k && (int)spec->selected_indices[pos] == i) {
                ++pos;
            } else {
                float v = spec->compressed_delta[i];
                if (fabsf(v) > 1e-6f) {
                    return HC_ERR_ARGUMENT;
                }
            }
        }
    }
    needed = (size_t)((expected_wire + 7u) / 8u);
    if (needed > out_capacity) {
        return HC_ERR_NOMEM;
    }
    memset(out_frame, 0, needed);
    pack_header_update(out_frame, spec, (uint8_t)arm_code, index_mode);
    bw_init(&bw, out_frame, needed * 8u);
    bw.pos = HC_HEADER_BITS;
    bw_write_bits(&bw, float_to_u32((float)spec->scale_a), 32);
    if (b == 2) {
        bw_write_bits(&bw, float_to_u32((float)spec->scale_b), 32);
    }
    if (spec->guard_triggered) {
        bw_write_bits(&bw, float_to_u32((float)spec->alpha_guard), HC_GUARD_BITS);
    }
    if (k < d) {
        if (index_mode == 1) {
            int p = hc_golomb_rice_param_p(k, d);
            uint32_t prev = 0u;
            for (j = 0; j < k; ++j) {
                uint32_t idx = spec->selected_indices[j];
                uint32_t delta = (j == 0) ? idx : (idx - prev - 1u);
                uint32_t q = delta >> p;
                uint32_t r = delta & (((uint32_t)1u << p) - 1u);
                uint32_t c;
                for (c = 0; c < q; ++c) {
                    bw_write_bit(&bw, 1);
                }
                bw_write_bit(&bw, 0);
                bw_write_bits(&bw, r, p);
                prev = idx;
            }
        } else {
            selected_pos = 0;
            for (i = 0; i < d; ++i) {
                int bit = 0;
                if (selected_pos < k &&
                    (int)spec->selected_indices[selected_pos] == i) {
                    bit = 1;
                    ++selected_pos;
                }
                bw_write_bit(&bw, bit);
            }
        }
    }
    alpha = spec->alpha_guard;
    alpha_f = (float)alpha;
    if (k == d) {
        for (j = 0; j < d; ++j) {
            float value = spec->compressed_delta[j];
            float base;
            int code;
            if (spec->guard_triggered) {
                base = (alpha > 1e-30) ? (value / alpha_f) : 0.0f;
            } else {
                base = value;
            }
            if (b == 1) {
                code = (base < 0.0f) ? 1 : 0;
            } else if (b == 2) {
                double v = (double)base;
                double c1 = spec->scale_a;
                double c2 = spec->scale_b;
                double levels[4] = { -c2, -c1, c1, c2 };
                int best_code = 0;
                double best_key = fabs(v - levels[0]);
                int c;
                for (c = 1; c < 4; ++c) {
                    double key = fabs(v - levels[c]);
                    if (key < best_key) {
                        best_key = key;
                        best_code = c;
                    }
                }
                code = best_code;
            } else {
                int half = (1 << (b - 1)) - 1;
                if (spec->scale_a <= 1e-12) {
                    code = half;
                } else {
                    double step = spec->scale_a / (double)half;
                    double qd = rint((double)base / step);
                    if (qd < -(double)half) {
                        qd = -(double)half;
                    }
                    if (qd > (double)half) {
                        qd = (double)half;
                    }
                    code = (int)qd + half;
                }
            }
            bw_write_bits(&bw, (uint32_t)code, b);
        }
    } else {
        for (j = 0; j < k; ++j) {
            float value = spec->compressed_delta[spec->selected_indices[j]];
            float base;
            int code;
            if (spec->guard_triggered) {
                base = (alpha > 1e-30) ? (value / alpha_f) : 0.0f;
            } else {
                base = value;
            }
            if (b == 1) {
                code = (base < 0.0f) ? 1 : 0;
            } else if (b == 2) {
                double v = (double)base;
                double c1 = spec->scale_a;
                double c2 = spec->scale_b;
                double levels[4] = { -c2, -c1, c1, c2 };
                int best_code = 0;
                double best_key = fabs(v - levels[0]);
                int c;
                for (c = 1; c < 4; ++c) {
                    double key = fabs(v - levels[c]);
                    if (key < best_key) {
                        best_key = key;
                        best_code = c;
                    }
                }
                code = best_code;
            } else {
                int half = (1 << (b - 1)) - 1;
                if (spec->scale_a <= 1e-12) {
                    code = half;
                } else {
                    double step = spec->scale_a / (double)half;
                    double qd = rint((double)base / step);
                    if (qd < -(double)half) {
                        qd = -(double)half;
                    }
                    if (qd > (double)half) {
                        qd = (double)half;
                    }
                    code = (int)qd + half;
                }
            }
            bw_write_bits(&bw, (uint32_t)code, b);
        }
    }
    if (bw.error != 0 || (uint64_t)bw.pos != expected_wire) {
        return HC_ERR_INVALID;
    }
    *out_len = needed;
    if (out_tag != NULL) {
        out_tag->crc32 = hc_crc32(out_frame, needed);
        out_tag->frame_len = needed;
    }
    return HC_OK;
}

int hc_wire_encode_no_update(
    uint32_t round_id,
    uint16_t client_id,
    uint32_t sample_count,
    uint8_t reason_byte,
    uint32_t d,
    uint8_t *out_frame,
    size_t out_capacity,
    size_t *out_len,
    hc_frame_tag *out_tag)
{
    size_t needed = (HC_NO_UPDATE_WIRE_BITS + 7u) / 8u;
    if (out_len != NULL) {
        *out_len = 0u;
    }
    if (out_frame == NULL || out_len == NULL) {
        return HC_ERR_ARGUMENT;
    }
    if (reason_byte < 1u || reason_byte > 4u) {
        return HC_ERR_ARGUMENT;
    }
    if (d > HC_MAX_MODEL_DIM) {
        return HC_ERR_ARGUMENT;
    }
    if (needed > out_capacity) {
        return HC_ERR_NOMEM;
    }
    memset(out_frame, 0, needed);
    out_frame[0] = HC_PROTOCOL_VERSION;
    out_frame[1] = HC_MSG_NO_UPDATE;
    wr_be16(out_frame + 2, 0u);
    out_frame[4] = reason_byte;
    out_frame[5] = 0u;
    out_frame[6] = 0u;
    out_frame[7] = 0u;
    wr_be32(out_frame + 8, round_id);
    wr_be16(out_frame + 12, client_id);
    wr_be32(out_frame + 14, sample_count);
    wr_be32(out_frame + 18, d);
    wr_be32(out_frame + 22, 0u);
    wr_be32(out_frame + 26, HC_NO_UPDATE_WIRE_BITS);
    memset(out_frame + 30, 0, 18u);
    out_frame[48] |= 0x80u;
    *out_len = needed;
    if (out_tag != NULL) {
        out_tag->crc32 = hc_crc32(out_frame, needed);
        out_tag->frame_len = needed;
    }
    return HC_OK;
}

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
    hc_frame_tag *out_tag)
{
    size_t needed = 48u;
    uint8_t reason_byte = 0u;
    if (out_len != NULL) {
        *out_len = 0u;
    }
    if (out_frame == NULL || out_len == NULL) {
        return HC_ERR_ARGUMENT;
    }
    if (d > HC_MAX_MODEL_DIM) {
        return HC_ERR_ARGUMENT;
    }
    if (accepted) {
        if (reject_reason_code != 0u) {
            return HC_ERR_ARGUMENT;
        }
    } else {
        if (reject_reason_code < 1u || reject_reason_code > 8u) {
            return HC_ERR_ARGUMENT;
        }
        reason_byte = (uint8_t)(32u + (uint32_t)reject_reason_code);
    }
    if (needed > out_capacity) {
        return HC_ERR_NOMEM;
    }
    memset(out_frame, 0, needed);
    out_frame[0] = HC_PROTOCOL_VERSION;
    out_frame[1] = accepted ? HC_MSG_ACCEPT : HC_MSG_REJECT;
    wr_be16(out_frame + 2, 0u);
    out_frame[4] = reason_byte;
    out_frame[5] = 0u;
    out_frame[6] = 0u;
    out_frame[7] = 0u;
    wr_be32(out_frame + 8, round_id);
    wr_be16(out_frame + 12, client_id);
    wr_be32(out_frame + 14, sample_count);
    wr_be32(out_frame + 18, d);
    wr_be32(out_frame + 22, 0u);
    wr_be32(out_frame + 26, HC_ACK_WIRE_BITS);
    memset(out_frame + 30, 0, 18u);
    *out_len = needed;
    if (out_tag != NULL) {
        out_tag->crc32 = hc_crc32(out_frame, needed);
        out_tag->frame_len = needed;
    }
    return HC_OK;
}

int hc_wire_verify_crc(const uint8_t *frame, size_t frame_len, uint32_t expected_crc32)
{
    if (frame == NULL) {
        return HC_ERR_ARGUMENT;
    }
    return (hc_crc32(frame, frame_len) == expected_crc32) ? HC_OK : HC_ERR_CRC;
}

static int decode_value_code(
    uint8_t code,
    int bit_width,
    float scale_a,
    float scale_b,
    int has_scale_b,
    float *out_value)
{
    if (bit_width == 1) {
        *out_value = (code == 0u) ? scale_a : -scale_a;
        return HC_OK;
    }
    if (bit_width == 2) {
        float c1;
        float c2;
        if (!has_scale_b) {
            return HC_ERR_INVALID;
        }
        c1 = scale_a;
        c2 = scale_b;
        switch (code) {
        case 0:
            *out_value = -c2;
            return HC_OK;
        case 1:
            *out_value = -c1;
            return HC_OK;
        case 2:
            *out_value = c1;
            return HC_OK;
        case 3:
            *out_value = c2;
            return HC_OK;
        default:
            return HC_ERR_INVALID;
        }
    }
    {
        int half = (1 << (bit_width - 1)) - 1;
        double step;
        double value;
        if ((int)code > 2 * half) {
            return HC_ERR_INVALID;
        }
        if ((double)scale_a <= 1e-12) {
            *out_value = 0.0f;
            return HC_OK;
        }
        step = (double)scale_a / (double)half;
        value = (double)((int)code - half) * step;
        *out_value = (float)value;
        return HC_OK;
    }
}

int hc_wire_decode(
    const uint8_t *frame,
    size_t frame_len,
    int expected_d,
    hc_arena *scratch,
    hc_decoded_frame *out)
{
    size_t mark = 0u;
    int scratch_used = 0;
    uint16_t *sel_buf;
    float *val_buf;
    hc_frame_header hdr;
    uint32_t wire_bits;
    uint32_t d;
    uint32_t k;
    int b;
    int guard;
    int has_scale_b;
    int status = HC_OK;
    float scale_a = 0.0f;
    float scale_b = 0.0f;
    float alpha_guard = 0.0f;
    hc_br br;

    if (out == NULL) {
        return HC_ERR_ARGUMENT;
    }
    sel_buf = out->selected_indices;
    val_buf = out->values;
    memset(out, 0, sizeof(*out));
    out->selected_indices = sel_buf;
    out->values = val_buf;
    if (frame == NULL) {
        return HC_ERR_ARGUMENT;
    }
    if (frame_len < 48u) {
        return HC_ERR_TRUNCATED;
    }
    if (frame_len > HC_MAX_FRAME_BYTES) {
        return HC_ERR_INVALID;
    }
    memset(&hdr, 0, sizeof(hdr));
    hdr.protocol_version = frame[0];
    hdr.message_type = frame[1];
    hdr.flags = rd_be16(frame + 2);
    hdr.reason_byte = frame[4];
    hdr.arm_code = frame[5];
    hdr.bit_width = frame[6];
    hdr.index_mode = frame[7];
    hdr.round_id = rd_be32(frame + 8);
    hdr.client_id = rd_be16(frame + 12);
    hdr.sample_count = rd_be32(frame + 14);
    hdr.d = rd_be32(frame + 18);
    hdr.k = rd_be32(frame + 22);
    hdr.wire_bits = rd_be32(frame + 26);
    wire_bits = hdr.wire_bits;
    d = hdr.d;
    k = hdr.k;
    if (hdr.protocol_version != HC_PROTOCOL_VERSION) {
        return HC_ERR_INVALID;
    }
    {
        int i;
        for (i = 30; i < 48; ++i) {
            if (frame[i] != 0u) {
                return HC_ERR_INVALID;
            }
        }
    }
    if ((hdr.flags & (uint16_t)(~0x0003u)) != 0u) {
        return HC_ERR_INVALID;
    }
    if (hdr.message_type < 1u || hdr.message_type > 4u) {
        return HC_ERR_INVALID;
    }
    if (hdr.arm_code > 7u) {
        return HC_ERR_INVALID;
    }
    if (d > HC_MAX_MODEL_DIM) {
        return HC_ERR_INVALID;
    }
    if (wire_bits < HC_HEADER_BITS || wire_bits > HC_MAX_FRAME_BITS) {
        return HC_ERR_INVALID;
    }
    if ((size_t)wire_bits > frame_len * 8u ||
        frame_len != ((size_t)wire_bits + 7u) / 8u) {
        return HC_ERR_INVALID;
    }
    guard = (hdr.flags & 0x0001u) != 0u;
    has_scale_b = (hdr.flags & 0x0002u) != 0u;
    if (expected_d >= 0 && (uint32_t)expected_d != d) {
        return HC_ERR_INVALID;
    }
    if (hdr.message_type == HC_MSG_NO_UPDATE) {
        if (hdr.reason_byte < 1u || hdr.reason_byte > 4u) {
            return HC_ERR_INVALID;
        }
    } else if (hdr.message_type == HC_MSG_REJECT) {
        if (!valid_reject_reason_byte(hdr.reason_byte)) {
            return HC_ERR_INVALID;
        }
    } else {
        if (hdr.reason_byte != 0u) {
            return HC_ERR_INVALID;
        }
    }
    br_init(&br, frame, frame_len * 8u, HC_HEADER_BITS);

    if (hdr.message_type == HC_MSG_NO_UPDATE) {
        int marker;
        if (wire_bits != HC_NO_UPDATE_WIRE_BITS || hdr.arm_code != 0u) {
            return HC_ERR_INVALID;
        }
        if (k != 0u || hdr.bit_width != 0u || hdr.index_mode != 0u ||
            guard || has_scale_b) {
            return HC_ERR_INVALID;
        }
        marker = br_read_bit(&br);
        if (marker != 1) {
            return HC_ERR_INVALID;
        }
        status = br_zero_padding(&br);
        if (status != HC_OK) {
            return status;
        }
        out->header = hdr;
        out->bit_width = hdr.bit_width;
        out->index_mode = hdr.index_mode;
        out->guard_triggered = (uint8_t)guard;
        return HC_OK;
    }

    if (hdr.message_type == HC_MSG_ACCEPT || hdr.message_type == HC_MSG_REJECT) {
        if (wire_bits != HC_ACK_WIRE_BITS || hdr.arm_code != 0u) {
            return HC_ERR_INVALID;
        }
        if (k != 0u || hdr.bit_width != 0u || hdr.index_mode != 0u ||
            guard || has_scale_b) {
            return HC_ERR_INVALID;
        }
        if (hdr.message_type == HC_MSG_ACCEPT && hdr.reason_byte != 0u) {
            return HC_ERR_INVALID;
        }
        if (hdr.message_type == HC_MSG_REJECT && !valid_reject_reason_byte(hdr.reason_byte)) {
            return HC_ERR_INVALID;
        }
        out->header = hdr;
        out->bit_width = hdr.bit_width;
        out->index_mode = hdr.index_mode;
        out->guard_triggered = 0u;
        return HC_OK;
    }

    /* UPDATE */
    b = (int)hdr.bit_width;
    if (hdr.arm_code == 0u || hdr.arm_code > 7u) {
        return HC_ERR_INVALID;
    }
    if (hdr.sample_count < 1u) {
        return HC_ERR_INVALID;
    }
    if (d < 1u || d > HC_MAX_MODEL_DIM) {
        return HC_ERR_INVALID;
    }
    if (k < 1u || k > d) {
        return HC_ERR_INVALID;
    }
    if (b != 1 && b != 2 && b != 4 && b != 8) {
        return HC_ERR_INVALID;
    }
    if (has_scale_b != (b == 2)) {
        return HC_ERR_INVALID;
    }
    if (!arm_matches_bit_width(HC_ARM_NAMES[hdr.arm_code], b)) {
        return HC_ERR_INVALID;
    }
    if (strncmp(HC_ARM_NAMES[hdr.arm_code], "dense_", 6u) == 0 && k != d) {
        return HC_ERR_INVALID;
    }
    if (k == d) {
        if (hdr.index_mode != 0u) {
            return HC_ERR_INVALID;
        }
    } else if (hdr.index_mode != 1u && hdr.index_mode != 2u) {
        return HC_ERR_INVALID;
    }
    {
        uint64_t min_wire = (uint64_t)HC_HEADER_BITS + HC_SCALE_BITS
            + (b == 2 ? 32u : 0u) + (guard ? (uint64_t)HC_GUARD_BITS : 0u)
            + (uint64_t)k * (uint64_t)b;
        if ((uint64_t)wire_bits < min_wire) {
            return HC_ERR_INVALID;
        }
    }
    {
        uint32_t bits32;
        float f;
        status = br_read_bits(&br, 32, &bits32);
        if (status != HC_OK) {
            return status;
        }
        f = u32_to_float(bits32);
        if (!isfinite(f) || f < 0.0f) {
            return HC_ERR_INVALID;
        }
        scale_a = f;
        if (b == 2) {
            status = br_read_bits(&br, 32, &bits32);
            if (status != HC_OK) {
                return status;
            }
            f = u32_to_float(bits32);
            if (!isfinite(f) || f < 0.0f) {
                return HC_ERR_INVALID;
            }
            scale_b = f;
        }
        if (guard) {
            status = br_read_bits(&br, HC_GUARD_BITS, &bits32);
            if (status != HC_OK) {
                return status;
            }
            f = u32_to_float(bits32);
            if (!isfinite(f) || f < 0.0f || f > 1.0f) {
                return HC_ERR_INVALID;
            }
            alpha_guard = f;
        }
    }
    {
        uint64_t values_bits = (uint64_t)k * (uint64_t)b;
        uint64_t fixed = (uint64_t)HC_HEADER_BITS + HC_SCALE_BITS
            + (b == 2 ? 32u : 0u) + (guard ? (uint64_t)HC_GUARD_BITS : 0u);
        uint64_t index_bits;
        if ((uint64_t)wire_bits < fixed + values_bits) {
            return HC_ERR_INVALID;
        }
        index_bits = (uint64_t)wire_bits - fixed - values_bits;
        if (k == d) {
            if (index_bits != 0u) {
                return HC_ERR_INVALID;
            }
            if (val_buf == NULL) {
                return HC_ERR_ARGUMENT;
            }
        } else {
            if (out->selected_indices == NULL || out->values == NULL) {
                return HC_ERR_ARGUMENT;
            }
            if (hdr.index_mode == 1u) {
                size_t nbytes;
                uint8_t *extracted;
                uint8_t *reencoded;
                uint64_t consumed = 0u;
                uint64_t re_bits = 0u;
                size_t p;
                if (index_bits == 0u || index_bits > (uint64_t)d) {
                    return HC_ERR_INVALID;
                }
                if (scratch == NULL) {
                    return HC_ERR_ARGUMENT;
                }
                mark = hc_arena_mark(scratch);
                scratch_used = 1;
                nbytes = (size_t)((index_bits + 7u) / 8u);
                extracted = (uint8_t *)hc_arena_alloc(scratch, nbytes, 1u);
                reencoded = (uint8_t *)hc_arena_alloc(scratch, nbytes, 1u);
                if (extracted == NULL || reencoded == NULL) {
                    status = HC_ERR_NOMEM;
                    goto done;
                }
                memset(extracted, 0, nbytes);
                for (p = 0; p < (size_t)index_bits; ++p) {
                    int bit = br_read_bit(&br);
                    if (bit < 0) {
                        status = HC_ERR_TRUNCATED;
                        goto done;
                    }
                    if (bit != 0) {
                        extracted[p >> 3] |= (uint8_t)(1u << (7u - (p & 7u)));
                    }
                }
                status = hc_golomb_rice_decode(
                    extracted, (size_t)index_bits, (int)k, (int)d,
                    out->selected_indices, &consumed);
                if (status != HC_OK) {
                    goto done;
                }
                if (consumed != index_bits) {
                    status = HC_ERR_INVALID;
                    goto done;
                }
                memset(reencoded, 0, nbytes);
                status = hc_golomb_rice_encode(
                    out->selected_indices, (int)k, (int)d,
                    reencoded, nbytes, &re_bits);
                if (status != HC_OK) {
                    goto done;
                }
                if (re_bits != index_bits ||
                    memcmp(extracted, reencoded, nbytes) != 0) {
                    status = HC_ERR_INVALID;
                    goto done;
                }
                {
                    int j;
                    for (j = 1; j < (int)k; ++j) {
                        if (out->selected_indices[j] <= out->selected_indices[j - 1]) {
                            status = HC_ERR_INVALID;
                            goto done;
                        }
                    }
                    if ((uint32_t)out->selected_indices[k - 1u] >= d) {
                        status = HC_ERR_INVALID;
                        goto done;
                    }
                }
            } else {
                size_t i;
                int count = 0;
                if (index_bits != (uint64_t)d) {
                    return HC_ERR_INVALID;
                }
                for (i = 0; i < (size_t)d; ++i) {
                    int bit = br_read_bit(&br);
                    if (bit < 0) {
                        status = HC_ERR_TRUNCATED;
                        goto done;
                    }
                    if (bit != 0) {
                        if ((uint32_t)count >= k) {
                            status = HC_ERR_INVALID;
                            goto done;
                        }
                        out->selected_indices[count++] = (uint16_t)i;
                    }
                }
                if ((uint32_t)count != k) {
                    status = HC_ERR_INVALID;
                    goto done;
                }
            }
            {
                uint64_t gr_bits = hc_golomb_rice_index_bits(
                    out->selected_indices, (int)k, (int)d);
                if (hdr.index_mode == 1u && gr_bits > (uint64_t)d) {
                    status = HC_ERR_INVALID;
                    goto done;
                }
                if (hdr.index_mode == 2u && (uint64_t)d >= gr_bits) {
                    status = HC_ERR_INVALID;
                    goto done;
                }
            }
            memset(out->values, 0, (size_t)d * sizeof(float));
        }
        {
            float mult = guard ? alpha_guard : 1.0f;
            uint32_t j;
            int half = (b == 4 || b == 8) ? ((1 << (b - 1)) - 1) : 0;
            for (j = 0; j < k; ++j) {
                uint32_t raw_code = 0u;
                uint32_t coord;
                float base_val;
                float decoded;
                status = br_read_bits(&br, b, &raw_code);
                if (status != HC_OK) {
                    goto done;
                }
                if ((b == 4 || b == 8) && (int)raw_code > 2 * half) {
                    status = HC_ERR_INVALID;
                    goto done;
                }
                status = decode_value_code(
                    (uint8_t)raw_code, b, scale_a, scale_b, b == 2, &base_val);
                if (status != HC_OK) {
                    goto done;
                }
                decoded = base_val * mult;
                coord = (k == d) ? j : (uint32_t)out->selected_indices[j];
                val_buf[coord] = decoded;
            }
        }
        if (br.pos != (size_t)wire_bits) {
            status = HC_ERR_INVALID;
            goto done;
        }
        status = br_zero_padding(&br);
        if (status != HC_OK) {
            goto done;
        }
    }
    out->header = hdr;
    out->scale_a = scale_a;
    out->scale_b = scale_b;
    out->alpha_guard = alpha_guard;
    out->has_scale_a = 1;
    out->has_scale_b = (b == 2);
    out->has_alpha_guard = guard;
    out->selected_count = (k < d) ? (int)k : 0;
    out->bit_width = hdr.bit_width;
    out->index_mode = hdr.index_mode;
    out->guard_triggered = (uint8_t)guard;

done:
    if (scratch != NULL && scratch_used) {
        (void)hc_arena_restore(scratch, mark);
    }
    return status;
}

void hc_replay_init(hc_replay_cache *cache, hc_replay_entry *entries, int capacity)
{
    int i;
    if (cache == NULL) {
        return;
    }
    cache->entries = entries;
    cache->capacity = (entries != NULL) ? capacity : 0;
    cache->count = 0;
    cache->next_slot = 0;
    if (entries != NULL) {
        for (i = 0; i < capacity; ++i) {
            memset(&entries[i], 0, sizeof(entries[i]));
        }
    }
}

int hc_replay_begin(
    hc_replay_cache *cache,
    uint32_t round_id,
    uint16_t client_id,
    const uint8_t *frame,
    size_t frame_len,
    hc_replay_result *out)
{
    int i;
    uint32_t crc;
    hc_replay_entry *slot;
    if (cache == NULL || out == NULL || cache->entries == NULL ||
        cache->capacity <= 0 || frame == NULL) {
        return HC_ERR_ARGUMENT;
    }
    crc = hc_crc32(frame, frame_len);
    for (i = 0; i < cache->capacity; ++i) {
        hc_replay_entry *entry = &cache->entries[i];
        if (entry->valid && entry->round_id == round_id &&
            entry->client_id == client_id) {
            out->entry = entry;
            out->should_apply = 0;
            if (entry->frame_crc32 == crc &&
                entry->frame_len == (uint32_t)frame_len) {
                out->status = 1;
            } else {
                out->status = 2;
            }
            return HC_OK;
        }
    }
    slot = &cache->entries[cache->next_slot];
    if (!slot->valid) {
        ++cache->count;
    }
    memset(slot, 0, sizeof(*slot));
    slot->round_id = round_id;
    slot->client_id = client_id;
    slot->frame_crc32 = crc;
    slot->frame_len = (uint32_t)frame_len;
    slot->valid = 1u;
    cache->next_slot = (cache->next_slot + 1) % cache->capacity;
    out->status = 0;
    out->should_apply = 1;
    out->entry = slot;
    return HC_OK;
}

void hc_replay_store_response(
    hc_replay_result *result,
    int accepted,
    int update_applied,
    uint8_t message_type,
    const uint8_t *response,
    size_t response_len)
{
    hc_replay_entry *entry;
    if (result == NULL || result->entry == NULL) {
        return;
    }
    entry = result->entry;
    entry->accepted = accepted ? 1u : 0u;
    entry->update_applied = update_applied ? 1u : 0u;
    entry->message_type = message_type;
    entry->response_len = (uint32_t)response_len;
    entry->response_crc32 = (response != NULL)
        ? hc_crc32(response, response_len)
        : hc_crc32((const uint8_t *)"", 0u);
}

int hc_ef_commit_or_decay(const hc_ef_commit *args)
{
    int i;
    if (args == NULL || args->n < 0) {
        return HC_ERR_ARGUMENT;
    }
    if (args->n == 0) {
        return HC_OK;
    }
    if (args->out == NULL || args->e_prev == NULL) {
        return HC_ERR_ARGUMENT;
    }
    if (args->ack_message_type == HC_MSG_ACCEPT && args->has_update &&
        args->accepted_update != NULL) {
        if (args->r_vec == NULL) {
            return HC_ERR_ARGUMENT;
        }
        for (i = 0; i < args->n; ++i) {
            args->out[i] = args->r_vec[i] - args->accepted_update[i];
        }
    } else {
        float decay = (float)args->staleness_decay;
        for (i = 0; i < args->n; ++i) {
            args->out[i] = args->e_prev[i] * decay;
        }
    }
    return HC_OK;
}
