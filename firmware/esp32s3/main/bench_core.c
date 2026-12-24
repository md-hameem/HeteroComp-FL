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

/*
 * Deterministic 200-round Tier-1 budget traces (gross wire bits per round).
 * Generated with numpy default_rng(13) from Protocol v7 noisy-CSI draws:
 * gaussian_log_normal sigma=0.20, backoff=0.90, Rayleigh + 4 dB shadowing,
 * deadline=1.5 s, access delay=0.05 s; energy never binds Tier-1 (3.0 J cap
 * versus ~0.5 W active power over <1.5 s).
 */
static const uint32_t HC_BUDGET_TRACE_100[HC_BENCH_BUDGET_TRACE_LEN] = {
    1034248u, 21893u, 3377u, 117310u, 86147u, 104713u, 689818u, 183107u, 46093u, 79268u,
    318986u, 99563u, 101682u, 173135u, 114745u, 133020u, 330665u, 60327u, 753589u, 143888u,
    24247u, 99096u, 592026u, 9556u, 645589u, 369561u, 109630u, 14185u, 841664u, 223193u,
    536692u, 54718u, 340913u, 108479u, 1394249u, 24576u, 578005u, 40105u, 369100u, 33611u,
    239334u, 135724u, 11978u, 127157u, 4364u, 2806u, 224986u, 42706u, 19311u, 11802u,
    122100u, 92044u, 165846u, 398389u, 199146u, 17564u, 8710u, 381290u, 40911u, 20139u,
    2412940u, 306627u, 19457u, 639658u, 580353u, 68645u, 1450u, 23214u, 41457u, 7765u,
    2040812u, 290623u, 19233u, 294808u, 136843u, 98500u, 78343u, 278177u, 1513u, 45445u,
    3996u, 156911u, 43106u, 6761u, 703276u, 5115u, 66820u, 5245u, 244898u, 2594356u,
    17688u, 91568u, 73911u, 258239u, 40648u, 26610u, 1450u, 189410u, 103336u, 135560u,
    349248u, 173648u, 175409u, 257032u, 172286u, 4423u, 95350u, 288177u, 60249u, 3074u,
    12884u, 3626u, 344555u, 524053u, 126915u, 1143986u, 123038u, 89502u, 35191u, 2663794u,
    110427u, 178878u, 95495u, 19102u, 440852u, 121991u, 45769u, 95836u, 48826u, 1188044u,
    1450u, 4751u, 218297u, 17507u, 288152u, 177504u, 1450u, 76367u, 211833u, 88862u,
    99193u, 62277u, 6084u, 165334u, 652005u, 113482u, 84769u, 712983u, 109141u, 104332u,
    89414u, 33801u, 15497u, 44417u, 92530u, 96221u, 57607u, 119766u, 581510u, 55400u,
    187575u, 129428u, 75060u, 364526u, 30039u, 169088u, 148564u, 28328u, 185122u, 95138u,
    120889u, 104135u, 1721163u, 30493u, 5544u, 12515u, 23755u, 102438u, 1708u, 76581u,
    1170399u, 62594u, 113677u, 1384971u, 329187u, 34475u, 1042123u, 156502u, 26237u, 33727u,
    118722u, 21184u, 95004u, 37009u, 171025u, 218099u, 199746u, 46288u, 380149u, 1605193u
};

static const uint32_t HC_BUDGET_TRACE_50[HC_BENCH_BUDGET_TRACE_LEN] = {
    1450u, 48939u, 98461u, 26512u, 387194u, 83270u, 39215u, 89337u, 146090u, 23912u,
    28295u, 2868u, 43932u, 147883u, 67771u, 149415u, 3718u, 280499u, 8215u, 52507u,
    55472u, 71588u, 133191u, 693967u, 1843u, 141610u, 52154u, 427548u, 97210u, 6131u,
    165940u, 1450u, 192675u, 56494u, 13781u, 17187u, 39884u, 706755u, 57007u, 76687u,
    63211u, 111955u, 7731u, 58811u, 28334u, 8426u, 605255u, 102135u, 166377u, 19981u,
    217595u, 14569u, 4502u, 98435u, 10493u, 7347u, 10238u, 277985u, 67393u, 260609u,
    182621u, 43473u, 41838u, 1450u, 16473u, 31441u, 41348u, 1450u, 7476u, 52583u,
    138376u, 7752u, 305385u, 37156u, 72780u, 8266u, 62532u, 35376u, 1450u, 52295u,
    7255u, 25744u, 48956u, 65564u, 67427u, 32325u, 45249u, 29853u, 125349u, 26913u,
    160895u, 6582u, 45244u, 60887u, 126283u, 6726u, 11267u, 2581u, 467224u, 387438u,
    51618u, 34741u, 52705u, 120085u, 73092u, 113795u, 32575u, 96758u, 24804u, 2463u,
    17514u, 113657u, 117435u, 2513u, 108307u, 1756537u, 65688u, 53483u, 121444u, 84719u,
    9248u, 30067u, 9050u, 20903u, 214678u, 97807u, 70889u, 130733u, 14923u, 35948u,
    71297u, 7762u, 69272u, 14677u, 117276u, 22167u, 14892u, 11559u, 126594u, 12939u,
    378066u, 32810u, 121673u, 6405u, 180282u, 42879u, 31932u, 3249u, 12053u, 50284u,
    48548u, 52222u, 9723u, 170024u, 38535u, 184545u, 18446u, 245300u, 10294u, 5179u,
    493060u, 55756u, 5505u, 125408u, 81562u, 11426u, 15202u, 7920u, 4367u, 45203u,
    24127u, 19880u, 52291u, 26322u, 37116u, 59853u, 16913u, 114076u, 45899u, 36571u,
    64294u, 1450u, 85044u, 288379u, 43728u, 55612u, 9587u, 293454u, 17875u, 22106u,
    18543u, 115546u, 24011u, 2274166u, 48680u, 17178u, 93827u, 53302u, 160069u, 10110u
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

uint32_t hc_bench_profile_from_flags(uint16_t flags)
{
    uint32_t profile = (uint32_t)(flags & HC_BENCH_BUDGET_PROFILE_MASK);
    if (profile == HC_BENCH_BUDGET_PROFILE_EXTREME_50) {
        return HC_BENCH_BUDGET_PROFILE_EXTREME_50;
    }
    return HC_BENCH_BUDGET_PROFILE_TIGHT_100;
}

const char *hc_bench_profile_name(uint32_t profile_id)
{
    if (profile_id == HC_BENCH_BUDGET_PROFILE_EXTREME_50) {
        return "50kbps_extreme";
    }
    if (profile_id == HC_BENCH_BUDGET_PROFILE_TIGHT_100) {
        return "100kbps_tight";
    }
    return "unknown";
}

uint32_t hc_bench_budget_bits_for_round(uint16_t flags, uint32_t round_id)
{
    const uint32_t *trace;
    uint32_t profile = hc_bench_profile_from_flags(flags);
    uint32_t index = (round_id == 0u) ? 0u : (round_id - 1u);
    trace = (profile == HC_BENCH_BUDGET_PROFILE_EXTREME_50)
        ? HC_BUDGET_TRACE_50 : HC_BUDGET_TRACE_100;
    return trace[index % HC_BENCH_BUDGET_TRACE_LEN];
}

void hc_bench_set_round_budget(
    hc_bench_context *ctx,
    uint16_t flags,
    uint32_t round_id)
{
    if (ctx == NULL) {
        return;
    }
    ctx->active_flags = flags;
    ctx->active_budget_profile = hc_bench_profile_from_flags(flags);
    ctx->total_bit_budget = hc_bench_budget_bits_for_round(flags, round_id);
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
    ctx->active_flags = (uint16_t)HC_BENCH_BUDGET_PROFILE_TIGHT_100;
    ctx->active_budget_profile = HC_BENCH_BUDGET_PROFILE_TIGHT_100;
    ctx->total_bit_budget = (total_bit_budget == 0u)
        ? hc_bench_budget_bits_for_round(
              (uint16_t)HC_BENCH_BUDGET_PROFILE_TIGHT_100, 1u)
        : total_bit_budget;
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
    float last_loss = 0.0f;
    int i;
    int step;
    uint32_t base_seed;
    if (ctx == NULL || ctx->model == NULL || ctx->w_ref == NULL ||
        ctx->local_w == NULL || ctx->grad == NULL ||
        ctx->momentum == NULL || ctx->x == NULL || ctx->y == NULL ||
        ctx->internal == NULL) {
        return HC_ERR_ARGUMENT;
    }
    d = ctx->model->d;
    memcpy(ctx->local_w, ctx->w_ref, (size_t)d * sizeof(float));
    memset(ctx->momentum, 0, (size_t)d * sizeof(float));
    base_seed = (seed == 0u) ? 0x2468ACE1u : seed;
    for (step = 0; step < (int)HC_BENCH_LOCAL_STEPS; ++step) {
        uint32_t step_seed = base_seed
            ^ ((uint32_t)(step + 1) * 0x9E3779B9u);
        float loss = 0.0f;
        status = hc_bench_generate_batch(ctx, step_seed);
        if (status != HC_OK) {
            return status;
        }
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
        last_loss = loss;
    }
    ctx->last_loss = last_loss;
    /* Full 15-step accumulated delta (requirement: delta_w = w_local - w_ref). */
    for (i = 0; i < d; ++i) {
        ctx->grad[i] = ctx->local_w[i] - ctx->w_ref[i];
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
        spec.flags = (uint8_t)(ctx->active_flags & 0xFFu);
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
    uint16_t flags,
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
    wr_be16(out_frame + 6, flags);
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
