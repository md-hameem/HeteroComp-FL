#include "bench_core.h"

#include <math.h>
#include <string.h>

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

static float rd_le_f32(const uint8_t *p)
{
    uint32_t bits = (uint32_t)p[0]
        | ((uint32_t)p[1] << 8)
        | ((uint32_t)p[2] << 16)
        | ((uint32_t)p[3] << 24);
    float value;
    memcpy(&value, &bits, sizeof(value));
    return value;
}

static uint32_t xorshift32(uint32_t *state)
{
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

static const hc_bench_model_info HC_MODEL_UCI_HAR = {
    "uci_har",
    { 561, 32, 32, 6, 32 },
    19238,
    0.02f,
    { 561 * 32, 32, 32 * 32, 32, 32 * 6, 6 }
};

static const hc_bench_model_info HC_MODEL_EDGE_IIOT = {
    "edge_iiot",
    { 46, 128, 64, 15, 32 },
    15247,
    0.05f,
    { 46 * 128, 128, 128 * 64, 64, 64 * 15, 15 }
};

void hc_bench_default_params(hc_controller_params *params)
{
    if (params == NULL) {
        return;
    }
    memset(params, 0, sizeof(*params));
    params->lambda_rd = 2.0;
    params->delta_min = 0.05;
    params->sparse_bits[0] = 1;
    params->sparse_bits[1] = 2;
    params->sparse_bits[2] = 4;
    params->n_sparse_bits = 3;
    params->sparse_ratios[0] = 0.02;
    params->sparse_ratios[1] = 0.05;
    params->sparse_ratios[2] = 0.10;
    params->sparse_ratios[3] = 0.25;
    params->n_sparse_ratios = 4;
    params->clipping_percentile = 99.9;
    params->staleness_decay = (double)HC_BENCH_STALENESS_DECAY;
    params->infeasible_reason = 0u;
}

const hc_bench_model_info *hc_bench_model_get(hc_bench_dataset dataset)
{
    if (dataset == HC_BENCH_DATASET_UCI_HAR) {
        return &HC_MODEL_UCI_HAR;
    }
    if (dataset == HC_BENCH_DATASET_EDGE_IIOT) {
        return &HC_MODEL_EDGE_IIOT;
    }
    return NULL;
}

int hc_bench_model_from_name(const char *name, hc_bench_dataset *out_dataset)
{
    if (name == NULL || out_dataset == NULL) {
        return HC_ERR_ARGUMENT;
    }
    if (strcmp(name, "uci_har") == 0) {
        *out_dataset = HC_BENCH_DATASET_UCI_HAR;
        return HC_OK;
    }
    if (strcmp(name, "edge_iiot") == 0) {
        *out_dataset = HC_BENCH_DATASET_EDGE_IIOT;
        return HC_OK;
    }
    return HC_ERR_ARGUMENT;
}

int hc_bench_init_context(
    hc_bench_context *ctx,
    hc_arena *internal,
    hc_arena *psram,
    hc_bench_dataset dataset,
    uint32_t total_bit_budget)
{
    const hc_bench_model_info *model;
    int d;
    int i;
    size_t d_bytes;
    size_t x_bytes;
    size_t y_bytes;
    size_t selected_bytes;
    size_t downlink_cap;
    size_t tx_cap;
    size_t ack_cap;

    if (ctx == NULL || internal == NULL || psram == NULL) {
        return HC_ERR_ARGUMENT;
    }
    model = hc_bench_model_get(dataset);
    if (model == NULL || model->d <= 0) {
        return HC_ERR_ARGUMENT;
    }
    memset(ctx, 0, sizeof(*ctx));
    ctx->model = model;
    ctx->internal = internal;
    ctx->psram = psram;
    ctx->total_bit_budget = (total_bit_budget == 0u)
        ? HC_BENCH_DEFAULT_BIT_BUDGET : total_bit_budget;
    hc_bench_default_params(&ctx->params);

    d = model->d;
    d_bytes = (size_t)d * sizeof(float);
    x_bytes = (size_t)model->shape.batch * (size_t)model->shape.in_dim
        * sizeof(float);
    y_bytes = (size_t)model->shape.batch * sizeof(int64_t);
    selected_bytes = (size_t)d * sizeof(uint16_t);
    /* 24-byte envelope header + max FP32 downlink payload + margin. */
    downlink_cap = HC_BENCH_ENVELOPE_HEADER_BYTES + d_bytes + 64u;
    tx_cap = HC_BENCH_ENVELOPE_HEADER_BYTES + HC_MAX_FRAME_BYTES + 16u;
    ack_cap = HC_BENCH_ENVELOPE_HEADER_BYTES + 256u;

    ctx->w_ref = (float *)hc_arena_alloc(psram, d_bytes, 16u);
    ctx->ef_residual = (float *)hc_arena_alloc(psram, d_bytes, 16u);
    ctx->local_w = (float *)hc_arena_alloc(psram, d_bytes, 16u);
    ctx->grad = (float *)hc_arena_alloc(psram, d_bytes, 16u);
    ctx->momentum = (float *)hc_arena_alloc(psram, d_bytes, 16u);
    ctx->compressed = (float *)hc_arena_alloc(psram, d_bytes, 16u);
    ctx->next_residual = (float *)hc_arena_alloc(psram, d_bytes, 16u);
    ctx->r_vec = (float *)hc_arena_alloc(psram, d_bytes, 16u);
    ctx->x = (float *)hc_arena_alloc(psram, x_bytes, 16u);
    ctx->y = (int64_t *)hc_arena_alloc(psram, y_bytes, 16u);
    ctx->selected = (uint16_t *)hc_arena_alloc(psram, selected_bytes, 4u);
    ctx->wire_frame = (uint8_t *)hc_arena_alloc(psram, HC_MAX_FRAME_BYTES, 16u);
    ctx->downlink_envelope = (uint8_t *)hc_arena_alloc(psram, downlink_cap, 16u);
    ctx->tx_envelope = (uint8_t *)hc_arena_alloc(psram, tx_cap, 16u);
    ctx->ack_envelope = (uint8_t *)hc_arena_alloc(psram, ack_cap, 16u);
    ctx->downlink_envelope_capacity = downlink_cap;
    ctx->tx_envelope_capacity = tx_cap;
    ctx->ack_envelope_capacity = ack_cap;

    if (ctx->w_ref == NULL || ctx->ef_residual == NULL ||
        ctx->local_w == NULL || ctx->grad == NULL ||
        ctx->momentum == NULL || ctx->compressed == NULL ||
        ctx->next_residual == NULL || ctx->r_vec == NULL ||
        ctx->x == NULL || ctx->y == NULL || ctx->selected == NULL ||
        ctx->wire_frame == NULL || ctx->downlink_envelope == NULL ||
        ctx->tx_envelope == NULL || ctx->ack_envelope == NULL) {
        return HC_ERR_NOMEM;
    }

    memset(ctx->w_ref, 0, d_bytes);
    memset(ctx->ef_residual, 0, d_bytes);
    memset(ctx->local_w, 0, d_bytes);
    memset(ctx->grad, 0, d_bytes);
    memset(ctx->momentum, 0, d_bytes);
    memset(ctx->compressed, 0, d_bytes);
    memset(ctx->next_residual, 0, d_bytes);
    memset(ctx->r_vec, 0, d_bytes);
    memset(ctx->x, 0, x_bytes);
    memset(ctx->y, 0, y_bytes);
    memset(ctx->selected, 0, selected_bytes);
    memset(ctx->wire_frame, 0, HC_MAX_FRAME_BYTES);
    ctx->last_loss = 0.0f;

    for (i = 0; i < (int)HC_BENCH_NUM_TENSORS; ++i) {
        if (model->tensor_sizes[i] <= 0) {
            return HC_ERR_ARGUMENT;
        }
    }
    return HC_OK;
}

int hc_bench_fill_default_weights(hc_bench_context *ctx, uint32_t seed)
{
    uint32_t rng;
    int i;
    int d;
    if (ctx == NULL || ctx->w_ref == NULL || ctx->model == NULL) {
        return HC_ERR_ARGUMENT;
    }
    rng = (seed == 0u) ? 0x13579BDFu : seed;
    d = ctx->model->d;
    for (i = 0; i < d; ++i) {
        uint32_t r = xorshift32(&rng);
        float u = ((float)(r >> 8) / 8388608.0f) - 1.0f;
        ctx->w_ref[i] = u * 0.05f;
    }
    memset(ctx->ef_residual, 0, (size_t)d * sizeof(float));
    return HC_OK;
}

int hc_bench_load_fp32_weights(
    hc_bench_context *ctx,
    const uint8_t *payload,
    size_t payload_len)
{
    int i;
    int d;
    size_t expected;
    if (ctx == NULL || ctx->w_ref == NULL || ctx->model == NULL ||
        payload == NULL) {
        return HC_ERR_ARGUMENT;
    }
    d = ctx->model->d;
    expected = (size_t)d * 4u;
    if (payload_len != expected) {
        return HC_ERR_INVALID;
    }
    for (i = 0; i < d; ++i) {
        float value = rd_le_f32(payload + (size_t)i * 4u);
        if (!isfinite(value)) {
            return HC_ERR_INVALID;
        }
        ctx->w_ref[i] = value;
    }
    return HC_OK;
}

int hc_bench_load_int8_weights(
    hc_bench_context *ctx,
    const uint8_t *payload,
    size_t payload_len)
{
    int layer;
    int offset;
    int i;
    int d;
    size_t expected;
    float steps[HC_BENCH_NUM_TENSORS];
    if (ctx == NULL || ctx->w_ref == NULL || ctx->model == NULL ||
        payload == NULL) {
        return HC_ERR_ARGUMENT;
    }
    d = ctx->model->d;
    expected = (size_t)d + (size_t)HC_BENCH_NUM_TENSORS * 4u;
    if (payload_len != expected) {
        return HC_ERR_INVALID;
    }
    for (layer = 0; layer < (int)HC_BENCH_NUM_TENSORS; ++layer) {
        steps[layer] = rd_le_f32(
            payload + (size_t)d + (size_t)layer * 4u);
        if (!isfinite(steps[layer]) || steps[layer] < 0.0f) {
            return HC_ERR_INVALID;
        }
    }
    offset = 0;
    for (layer = 0; layer < (int)HC_BENCH_NUM_TENSORS; ++layer) {
        int n = ctx->model->tensor_sizes[layer];
        for (i = 0; i < n; ++i) {
            int8_t q = (int8_t)payload[offset + i];
            float value = (float)q * steps[layer];
            if (!isfinite(value)) {
                return HC_ERR_INVALID;
            }
            ctx->w_ref[offset + i] = value;
        }
        offset += n;
    }
    if (offset != d) {
        return HC_ERR_INVALID;
    }
    return HC_OK;
}

int hc_bench_generate_batch(hc_bench_context *ctx, uint32_t seed)
{
    uint32_t rng;
    int n;
    int in_dim;
    int out_dim;
    int i;
    int j;
    if (ctx == NULL || ctx->model == NULL || ctx->x == NULL || ctx->y == NULL) {
        return HC_ERR_ARGUMENT;
    }
    n = ctx->model->shape.batch;
    in_dim = ctx->model->shape.in_dim;
    out_dim = ctx->model->shape.out_dim;
    rng = (seed == 0u) ? 0x2468ACE1u : seed;
    for (i = 0; i < n; ++i) {
        for (j = 0; j < in_dim; ++j) {
            uint32_t r = xorshift32(&rng);
            float u = ((float)(r >> 8) / 8388608.0f) - 1.0f;
            ctx->x[i * in_dim + j] = u;
        }
        ctx->y[i] = (int64_t)(xorshift32(&rng) % (uint32_t)out_dim);
    }
    return HC_OK;
}

int hc_bench_local_sgd(hc_bench_context *ctx, uint32_t seed)
{
    int status;
    int d;
    float loss = 0.0f;
    int i;
    if (ctx == NULL || ctx->model == NULL || ctx->w_ref == NULL ||
        ctx->local_w == NULL || ctx->grad == NULL ||
        ctx->momentum == NULL || ctx->x == NULL || ctx->y == NULL ||
        ctx->internal == NULL) {
        return HC_ERR_ARGUMENT;
    }
    status = hc_bench_generate_batch(ctx, seed);
    if (status != HC_OK) {
        return status;
    }
    d = ctx->model->d;
    memcpy(ctx->local_w, ctx->w_ref, (size_t)d * sizeof(float));
    memset(ctx->momentum, 0, (size_t)d * sizeof(float));
    status = hc_mlp_loss_and_grad(
        &ctx->model->shape,
        ctx->x,
        ctx->y,
        ctx->local_w,
        ctx->grad,
        ctx->internal,
        &loss);
    if (status != HC_OK) {
        return status;
    }
    status = hc_sgd_step(
        ctx->local_w,
        ctx->grad,
        ctx->momentum,
        d,
        ctx->model->lr,
        HC_BENCH_MOMENTUM,
        HC_BENCH_WEIGHT_DECAY);
    if (status != HC_OK) {
        return status;
    }
    ctx->last_loss = loss;
    for (i = 0; i < d; ++i) {
        ctx->grad[i] = ctx->w_ref[i] - ctx->local_w[i];
    }
    return HC_OK;
}

int hc_bench_compress(
    hc_bench_context *ctx,
    uint32_t round_id,
    uint16_t client_id,
    uint32_t sample_count,
    hc_bench_update_result *out_result)
{
    hc_controller_result res;
    int status;
    int d;
    int i;

    if (ctx == NULL || out_result == NULL || ctx->model == NULL ||
        ctx->grad == NULL || ctx->ef_residual == NULL ||
        ctx->compressed == NULL || ctx->next_residual == NULL ||
        ctx->r_vec == NULL || ctx->selected == NULL ||
        ctx->internal == NULL) {
        return HC_ERR_ARGUMENT;
    }
    memset(out_result, 0, sizeof(*out_result));
    d = ctx->model->d;
    for (i = 0; i < d; ++i) {
        ctx->r_vec[i] = ctx->grad[i] + ctx->ef_residual[i];
    }
    memset(&res, 0, sizeof(res));
    status = hc_controller_update(
        ctx->grad,
        ctx->ef_residual,
        d,
        ctx->total_bit_budget,
        &ctx->params,
        ctx->internal,
        ctx->compressed,
        ctx->next_residual,
        ctx->selected,
        d,
        &res);
    if (status != HC_OK) {
        return status;
    }

    out_result->round_id = round_id;
    out_result->client_id = client_id;
    out_result->sample_count = sample_count;
    out_result->valid_update = (uint8_t)(res.valid_update != 0 ? 1u : 0u);
    out_result->arm_id = (uint8_t)hc_arm_code_from_name(res.arm_name);
    if (out_result->arm_id > 7u) {
        out_result->arm_id = 0u;
    }
    strncpy(out_result->arm_name, res.arm_name,
            sizeof(out_result->arm_name) - 1u);
    out_result->arm_name[sizeof(out_result->arm_name) - 1u] = '\0';
    out_result->k = res.k;
    out_result->bit_width = res.bit_width;
    out_result->wire_bits = res.wire_bits;
    out_result->guard_triggered = (uint8_t)(res.guard_triggered != 0 ? 1u : 0u);
    out_result->reason_byte = res.reason_byte;
    out_result->scale_a = (double)res.scale_a;
    out_result->scale_b = (double)res.scale_b;
    out_result->alpha_guard = (double)res.alpha_guard;
    out_result->selected_count = res.selected_count;
    return HC_OK;
}

int hc_bench_encode_update(
    hc_bench_context *ctx,
    const hc_bench_update_result *compressed,
    hc_bench_update_result *out_result)
{
    hc_update_spec spec;
    hc_frame_tag tag;
    size_t frame_len = 0u;
    int status;
    int d;
    int arm_code;

    if (ctx == NULL || compressed == NULL || out_result == NULL ||
        ctx->model == NULL || ctx->compressed == NULL ||
        ctx->selected == NULL || ctx->wire_frame == NULL) {
        return HC_ERR_ARGUMENT;
    }
    *out_result = *compressed;
    d = ctx->model->d;
    memset(&spec, 0, sizeof(spec));
    memset(&tag, 0, sizeof(tag));
    if (compressed->valid_update) {
        arm_code = hc_arm_code_from_name(compressed->arm_name);
        if (arm_code <= 0) {
            return HC_ERR_INVALID;
        }
        spec.round_id = compressed->round_id;
        spec.client_id = compressed->client_id;
        spec.sample_count = compressed->sample_count;
        spec.d = (uint32_t)d;
        spec.k = (uint16_t)compressed->k;
        spec.bit_width = (uint8_t)compressed->bit_width;
        spec.index_mode = 0u;
        spec.flags = 0u;
        spec.arm_name = compressed->arm_name;
        spec.wire_bits = compressed->wire_bits;
        spec.scale_a = compressed->scale_a;
        spec.scale_b = compressed->scale_b;
        spec.alpha_guard = compressed->alpha_guard;
        spec.guard_triggered = (compressed->guard_triggered != 0) ? 1 : 0;
        spec.selected_indices = (compressed->selected_count > 0)
            ? ctx->selected : NULL;
        spec.compressed_delta = ctx->compressed;
        status = hc_wire_encode_update(
            &spec,
            ctx->wire_frame,
            HC_MAX_FRAME_BYTES,
            &frame_len,
            &tag);
    } else {
        status = hc_wire_encode_no_update(
            compressed->round_id,
            compressed->client_id,
            compressed->sample_count,
            compressed->reason_byte,
            (uint32_t)d,
            ctx->wire_frame,
            HC_MAX_FRAME_BYTES,
            &frame_len,
            &tag);
    }
    if (status != HC_OK) {
        return status;
    }
    out_result->frame_len = (uint32_t)frame_len;
    out_result->frame_crc32 = tag.crc32;
    return HC_OK;
}

int hc_bench_compress_and_encode(
    hc_bench_context *ctx,
    uint32_t round_id,
    uint16_t client_id,
    uint32_t sample_count,
    hc_bench_update_result *out_result)
{
    hc_bench_update_result compressed;
    int status;
    if (out_result == NULL) {
        return HC_ERR_ARGUMENT;
    }
    status = hc_bench_compress(
        ctx, round_id, client_id, sample_count, &compressed);
    if (status != HC_OK) {
        return status;
    }
    return hc_bench_encode_update(ctx, &compressed, out_result);
}

int hc_bench_apply_ack(
    hc_bench_context *ctx,
    const hc_bench_update_result *result,
    uint8_t ack_message_type)
{
    hc_ef_commit args;
    int d;
    int has_update;
    if (ctx == NULL || result == NULL || ctx->model == NULL ||
        ctx->ef_residual == NULL || ctx->r_vec == NULL ||
        ctx->compressed == NULL) {
        return HC_ERR_ARGUMENT;
    }
    d = ctx->model->d;
    has_update = (result->valid_update != 0 && ack_message_type == HC_MSG_ACCEPT)
        ? 1 : 0;
    memset(&args, 0, sizeof(args));
    args.r_vec = ctx->r_vec;
    args.e_prev = ctx->ef_residual;
    args.accepted_update = ctx->compressed;
    args.has_update = has_update;
    args.ack_message_type = ack_message_type;
    args.staleness_decay = HC_BENCH_STALENESS_DECAY;
    args.n = d;
    args.out = ctx->ef_residual;
    return hc_ef_commit_or_decay(&args);
}

double hc_bench_residual_norm(const hc_bench_context *ctx)
{
    double sum_sq = 0.0;
    int i;
    int d;
    if (ctx == NULL || ctx->model == NULL || ctx->ef_residual == NULL) {
        return 0.0;
    }
    d = ctx->model->d;
    for (i = 0; i < d; ++i) {
        double v = (double)ctx->ef_residual[i];
        sum_sq += v * v;
    }
    return sqrt(sum_sq);
}

int hc_bench_decode_ack_frame(
    const uint8_t *envelope_frame,
    size_t envelope_len,
    uint32_t expected_round_id,
    uint16_t expected_client_id,
    uint8_t *out_message_type,
    uint8_t *out_reason_byte)
{
    hc_bench_envelope_view view;
    hc_decoded_frame decoded;
    int status;
    uint8_t message_type;
    if (envelope_frame == NULL || out_message_type == NULL) {
        return HC_ERR_ARGUMENT;
    }
    status = hc_bench_envelope_decode(envelope_frame, envelope_len, &view);
    if (status != HC_OK) {
        return status;
    }
    if (view.kind != HC_BENCH_KIND_WIRE || view.payload_len < 48u) {
        return HC_ERR_INVALID;
    }
    message_type = view.payload[1];
    if (message_type != HC_MSG_NO_UPDATE &&
        message_type != HC_MSG_ACCEPT &&
        message_type != HC_MSG_REJECT) {
        return HC_ERR_INVALID;
    }
    memset(&decoded, 0, sizeof(decoded));
    status = hc_wire_decode(
        view.payload, (size_t)view.payload_len, -1, NULL, &decoded);
    if (status != HC_OK) {
        return status;
    }
    if (decoded.header.round_id != expected_round_id ||
        decoded.header.client_id != expected_client_id) {
        return HC_ERR_INVALID;
    }
    *out_message_type = decoded.header.message_type;
    if (out_reason_byte != NULL) {
        *out_reason_byte = decoded.header.reason_byte;
    }
    return HC_OK;
}

int hc_bench_envelope_encode(
    uint8_t *out_frame,
    size_t out_capacity,
    uint8_t kind,
    uint8_t model_format,
    uint32_t round_id,
    uint32_t replay_counter,
    const uint8_t *payload,
    uint32_t payload_len,
    uint32_t *out_len)
{
    size_t needed;
    uint32_t crc;
    if (out_len != NULL) {
        *out_len = 0u;
    }
    if (out_frame == NULL || out_len == NULL ||
        (payload == NULL && payload_len > 0u)) {
        return HC_ERR_ARGUMENT;
    }
    if (kind != HC_BENCH_KIND_MODEL && kind != HC_BENCH_KIND_WIRE) {
        return HC_ERR_ARGUMENT;
    }
    if (payload_len > HC_MAX_FRAME_BYTES &&
        kind == HC_BENCH_KIND_WIRE) {
        return HC_ERR_INVALID;
    }
    needed = (size_t)HC_BENCH_ENVELOPE_HEADER_BYTES + (size_t)payload_len;
    if (needed > out_capacity) {
        return HC_ERR_NOMEM;
    }
    wr_be32(out_frame + 0, HC_BENCH_ENVELOPE_MAGIC);
    out_frame[4] = kind;
    out_frame[5] = model_format;
    wr_be16(out_frame + 6, 0u);
    wr_be32(out_frame + 8, round_id);
    wr_be32(out_frame + 12, replay_counter);
    wr_be32(out_frame + 16, payload_len);
    crc = hc_crc32(payload != NULL ? payload
                                   : (const uint8_t *)"", payload_len);
    wr_be32(out_frame + 20, crc);
    if (payload_len > 0u) {
        memcpy(out_frame + HC_BENCH_ENVELOPE_HEADER_BYTES,
               payload, payload_len);
    }
    *out_len = (uint32_t)needed;
    return HC_OK;
}

int hc_bench_envelope_decode(
    const uint8_t *raw_frame,
    size_t raw_len,
    hc_bench_envelope_view *out_view)
{
    uint32_t magic;
    uint32_t payload_len;
    uint32_t crc;
    uint32_t expected_crc;
    if (out_view == NULL || raw_frame == NULL) {
        return HC_ERR_ARGUMENT;
    }
    memset(out_view, 0, sizeof(*out_view));
    if (raw_len < HC_BENCH_ENVELOPE_HEADER_BYTES) {
        return HC_ERR_TRUNCATED;
    }
    magic = rd_be32(raw_frame + 0);
    if (magic != HC_BENCH_ENVELOPE_MAGIC) {
        return HC_ERR_INVALID;
    }
    payload_len = rd_be32(raw_frame + 16);
    if ((size_t)HC_BENCH_ENVELOPE_HEADER_BYTES + (size_t)payload_len != raw_len) {
        return HC_ERR_INVALID;
    }
    crc = rd_be32(raw_frame + 20);
    expected_crc = hc_crc32(
        raw_frame + HC_BENCH_ENVELOPE_HEADER_BYTES, (size_t)payload_len);
    if (crc != expected_crc) {
        return HC_ERR_CRC;
    }
    out_view->kind = raw_frame[4];
    out_view->model_format = raw_frame[5];
    out_view->flags = (uint16_t)(((uint16_t)raw_frame[6] << 8)
        | (uint16_t)raw_frame[7]);
    out_view->round_id = rd_be32(raw_frame + 8);
    out_view->replay_counter = rd_be32(raw_frame + 12);
    out_view->payload_len = payload_len;
    out_view->crc32 = crc;
    out_view->payload = raw_frame + HC_BENCH_ENVELOPE_HEADER_BYTES;
    return HC_OK;
}
