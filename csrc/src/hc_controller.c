#include "hc_controller.h"

#include "hc_codec.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

static float psum_elem(
    const float *target,
    const float *q,
    int idx,
    int mode,
    float alpha)
{
    if (mode == 0) {
        float v = q[idx];
        return v * v;
    }
    if (mode == 1) {
        float d = q[idx] - target[idx];
        return d * d;
    }
    if (mode == 2) {
        return target[idx] * q[idx];
    }
    {
        float d = q[idx] * alpha - target[idx];
        return d * d;
    }
}

static float psum_ctx_rec(
    const float *target,
    const float *q,
    int off,
    int n,
    int mode,
    float alpha)
{
    int i;
    float res;
    if (n <= 0) {
        return 0.0f;
    }
    if (n < 8) {
        res = psum_elem(target, q, off, mode, alpha);
        for (i = 1; i < n; ++i) {
            res = res + psum_elem(target, q, off + i, mode, alpha);
        }
        return res;
    }
    if (n <= 128) {
        float r[8];
        for (i = 0; i < 8; ++i) {
            r[i] = psum_elem(target, q, off + i, mode, alpha);
        }
        i = 8;
        while (i < n - 7) {
            r[0] = r[0] + psum_elem(target, q, off + i + 0, mode, alpha);
            r[1] = r[1] + psum_elem(target, q, off + i + 1, mode, alpha);
            r[2] = r[2] + psum_elem(target, q, off + i + 2, mode, alpha);
            r[3] = r[3] + psum_elem(target, q, off + i + 3, mode, alpha);
            r[4] = r[4] + psum_elem(target, q, off + i + 4, mode, alpha);
            r[5] = r[5] + psum_elem(target, q, off + i + 5, mode, alpha);
            r[6] = r[6] + psum_elem(target, q, off + i + 6, mode, alpha);
            r[7] = r[7] + psum_elem(target, q, off + i + 7, mode, alpha);
            i += 8;
        }
        res = ((r[0] + r[1]) + (r[2] + r[3]))
            + ((r[4] + r[5]) + (r[6] + r[7]));
        while (i < n) {
            res = res + psum_elem(target, q, off + i, mode, alpha);
            ++i;
        }
        return res;
    }
    {
        int n2 = n / 2;
        float left;
        float right;
        n2 -= n2 % 8;
        left = psum_ctx_rec(target, q, off, n2, mode, alpha);
        right = psum_ctx_rec(target, q, off + n2, n - n2, mode, alpha);
        return left + right;
    }
}

static float dot_sq_arr(const float *a, int n)
{
    return psum_ctx_rec(a, a, 0, n, 0, 1.0f);
}

static float sum_sq_diff(const float *target, const float *q, int n)
{
    return psum_ctx_rec(target, q, 0, n, 1, 1.0f);
}

static float dot_mul(const float *a, const float *b, int n)
{
    return psum_ctx_rec(a, b, 0, n, 2, 1.0f);
}

static float sum_sq_diff_scaled(
    const float *target,
    const float *q,
    int n,
    float alpha)
{
    return psum_ctx_rec(target, q, 0, n, 3, alpha);
}

static uint64_t actual_sparse_wire_bits_c(
    const uint16_t *sorted_idx,
    int k,
    int b,
    int d,
    int guard_triggered,
    int extra_scale_bits,
    uint64_t precomputed_gr_bits)
{
    uint64_t idx_bits;
    (void)sorted_idx;
    if (k <= 0) {
        return HC_NO_UPDATE_WIRE_BITS;
    }
    if (k >= d) {
        idx_bits = 0u;
    } else {
        uint64_t gr_bits = precomputed_gr_bits;
        idx_bits = (gr_bits < (uint64_t)d) ? gr_bits : (uint64_t)d;
    }
    return idx_bits
        + (uint64_t)k * (uint64_t)b
        + (uint64_t)HC_HEADER_BITS
        + (uint64_t)HC_SCALE_BITS
        + (uint64_t)extra_scale_bits
        + (guard_triggered ? (uint64_t)HC_GUARD_BITS : 0u);
}

static int max_feasible_k_golomb(
    const uint16_t *desc_idx,
    int len,
    int d,
    int bit_width,
    uint32_t total_bit_budget,
    int extra_scale_bits,
    uint16_t *sorted_scratch)
{
    int fixed_hdr = (int)HC_HEADER_BITS + (int)HC_SCALE_BITS + extra_scale_bits;
    int64_t k_ub;
    int lo;
    int hi;
    int best_k = 0;
    int mid;
    uint64_t bits_up;
    if (total_bit_budget <= (uint32_t)fixed_hdr) {
        return 0;
    }
    k_ub = (int64_t)(total_bit_budget - (uint32_t)fixed_hdr)
        / (int64_t)(bit_width > 1 ? bit_width : 1);
    if (k_ub > (int64_t)len) {
        k_ub = (int64_t)len;
    }
    if (k_ub <= 0) {
        return 0;
    }
    memcpy(sorted_scratch, desc_idx, (size_t)k_ub * sizeof(uint16_t));
    hc_sort_indices_ascending(sorted_scratch, (int)k_ub);
    bits_up = actual_sparse_wire_bits_c(
        sorted_scratch,
        (int)k_ub,
        bit_width,
        d,
        0,
        extra_scale_bits,
        (k_ub >= d) ? 0u : hc_golomb_rice_index_bits(sorted_scratch, (int)k_ub, d));
    if (bits_up <= (uint64_t)total_bit_budget) {
        return (int)k_ub;
    }
    lo = 1;
    hi = (int)k_ub - 1;
    while (lo <= hi) {
        uint64_t w_mid;
        mid = (lo + hi) / 2;
        memcpy(sorted_scratch, desc_idx, (size_t)mid * sizeof(uint16_t));
        hc_sort_indices_ascending(sorted_scratch, mid);
        w_mid = actual_sparse_wire_bits_c(
            sorted_scratch,
            mid,
            bit_width,
            d,
            0,
            extra_scale_bits,
            (mid >= d) ? 0u : hc_golomb_rice_index_bits(sorted_scratch, mid, d));
        if (w_mid <= (uint64_t)total_bit_budget) {
            best_k = mid;
            lo = mid + 1;
        } else {
            hi = mid - 1;
        }
    }
    return best_k;
}

typedef struct {
    int has;
    double rd_cost;
    uint32_t wire_bits;
    int k;
    int b;
    int guard_triggered;
    int is_sparse;
    double alpha_guard;
    double scale_a;
    double scale_b;
    char arm_name[16];
} hc_best_state;

typedef struct {
    hc_best_state *best;
    float *out_compressed;
    uint16_t *out_selected;
    int d;
    uint32_t budget;
    double max_allowed_mse;
    double denom_r;
    double lambda_rd;
    double norm_bits_denom;
    double eps;
    int error;
} hc_consider_ctx;

static void consider_candidate(
    hc_consider_ctx *ctx,
    const char *arm_name,
    int k_cand,
    int b_cand,
    uint32_t base_w_bits,
    double trunc_mse,
    const float *target_vals,
    const float *q_vals,
    double scale_a,
    double scale_b,
    const uint16_t *sorted_idx,
    int is_sparse)
{
    int n_vals = is_sparse ? k_cand : ctx->d;
    double mse;
    double w_bits;
    int guard_trig = 0;
    double alpha_guard = 0.0;
    double rd_cost;
    double rel_delta;
    hc_best_state *best = ctx->best;
    int i;

    if (ctx->error) {
        return;
    }
    if ((uint64_t)base_w_bits > (uint64_t)ctx->budget) {
        return;
    }
    mse = trunc_mse + (double)sum_sq_diff(target_vals, q_vals, n_vals);
    w_bits = (double)base_w_bits;
    if (mse > ctx->max_allowed_mse) {
        float alpha_f;
        double q_denom;
        double raw_alpha;
        double alpha;
        if ((uint64_t)base_w_bits + (uint64_t)HC_GUARD_BITS > (uint64_t)ctx->budget) {
            return;
        }
        q_denom = (double)dot_sq_arr(q_vals, n_vals) + ctx->eps;
        raw_alpha = (double)dot_mul(target_vals, q_vals, n_vals) / q_denom;
        alpha = raw_alpha;
        if (alpha < 0.0) {
            alpha = 0.0;
        }
        if (alpha > 1.0) {
            alpha = 1.0;
        }
        alpha_f = (float)alpha;
        mse = trunc_mse
            + (double)sum_sq_diff_scaled(target_vals, q_vals, n_vals, alpha_f);
        if (mse > ctx->max_allowed_mse) {
            return;
        }
        w_bits = (double)(base_w_bits + (uint32_t)HC_GUARD_BITS);
        guard_trig = 1;
        alpha_guard = alpha;
    }
    rel_delta = 1.0 - (mse / ctx->denom_r);
    (void)rel_delta;
    rd_cost = (mse / ctx->denom_r)
        + ctx->lambda_rd * (w_bits / ctx->norm_bits_denom);
    if (!best->has || rd_cost < best->rd_cost ||
        (rd_cost == best->rd_cost && w_bits < (double)best->wire_bits)) {
        best->has = 1;
        best->rd_cost = rd_cost;
        best->wire_bits = (uint32_t)w_bits;
        best->k = k_cand;
        best->b = b_cand;
        best->guard_triggered = guard_trig;
        best->is_sparse = is_sparse;
        best->alpha_guard = alpha_guard;
        best->scale_a = scale_a;
        best->scale_b = scale_b;
        strncpy(best->arm_name, arm_name, sizeof(best->arm_name) - 1u);
        best->arm_name[sizeof(best->arm_name) - 1u] = '\0';
        if (is_sparse) {
            if (ctx->out_selected == NULL) {
                ctx->error = 1;
                return;
            }
            memset(ctx->out_compressed, 0, (size_t)ctx->d * sizeof(float));
            for (i = 0; i < k_cand; ++i) {
                uint16_t idx = sorted_idx[i];
                float q = q_vals[i];
                if (guard_trig) {
                    q = q * (float)alpha_guard;
                }
                ctx->out_compressed[idx] = q;
                ctx->out_selected[i] = idx;
            }
        } else {
            for (i = 0; i < ctx->d; ++i) {
                float q = q_vals[i];
                if (guard_trig) {
                    q = q * (float)alpha_guard;
                }
                ctx->out_compressed[i] = q;
            }
        }
    }
}

static void set_no_update(
    const float *residual,
    float *out_next_residual,
    float *out_compressed,
    int d,
    double staleness_decay,
    uint8_t reason_byte,
    hc_controller_result *out_result)
{
    int i;
    float decay_f = (float)staleness_decay;
    if (out_compressed != NULL) {
        for (i = 0; i < d; ++i) {
            out_compressed[i] = 0.0f;
        }
    }
    if (out_next_residual != NULL && residual != NULL) {
        for (i = 0; i < d; ++i) {
            out_next_residual[i] = residual[i] * decay_f;
        }
    }
    if (out_result != NULL) {
        memset(out_result, 0, sizeof(*out_result));
        out_result->valid_update = 0;
        strncpy(out_result->arm_name, "no_update", sizeof(out_result->arm_name) - 1u);
        out_result->k = 0;
        out_result->bit_width = 0;
        out_result->wire_bits = HC_NO_UPDATE_WIRE_BITS;
        out_result->guard_triggered = 0;
        out_result->scale_a = 0.0f;
        out_result->scale_b = 0.0f;
        out_result->alpha_guard = 0.0f;
        out_result->reason_byte = reason_byte;
        out_result->selected_count = 0;
    }
}

int hc_controller_update(
    const float *gradient,
    const float *residual,
    int d,
    uint32_t total_bit_budget,
    const hc_controller_params *params,
    hc_arena *scratch,
    float *out_compressed,
    float *out_next_residual,
    uint16_t *out_selected,
    int out_selected_capacity,
    hc_controller_result *out_result)
{
    size_t mark;
    double r_norm_sq;
    double denom_r;
    double max_allowed_mse;
    double norm_bits_denom;
    int sparse_bits[HC_MAX_SPARSE_BITS];
    int n_sparse_bits;
    double sparse_ratios[HC_MAX_SPARSE_RATIOS];
    int n_sparse_ratios;
    int base_k[HC_MAX_SPARSE_RATIOS];
    int base_k_count = 0;
    int k_max_sparse = 0;
    uint16_t *desc_idx = NULL;
    uint16_t *sorted_idx = NULL;
    float *target_vals = NULL;
    float *q_vals = NULL;
    float *workspace = NULL;
    int k_caps[HC_MAX_SPARSE_BITS];
    int all_k[HC_MAX_SPARSE_BITS + HC_MAX_SPARSE_RATIOS];
    int all_k_count = 0;
    int prefix_pos = 0;
    double prefix_sum = 0.0;
    hc_best_state best;
    hc_consider_ctx ctx;
    int i;
    int status = HC_OK;

    if (out_result == NULL) {
        return HC_ERR_ARGUMENT;
    }
    memset(&best, 0, sizeof(best));
    memset(out_result, 0, sizeof(*out_result));
    if (gradient == NULL || residual == NULL || out_compressed == NULL ||
        out_next_residual == NULL || params == NULL || scratch == NULL ||
        d <= 0) {
        return HC_ERR_ARGUMENT;
    }
    if (params->n_sparse_bits <= 0 || params->n_sparse_bits > HC_MAX_SPARSE_BITS ||
        params->n_sparse_ratios <= 0 ||
        params->n_sparse_ratios > HC_MAX_SPARSE_RATIOS) {
        return HC_ERR_ARGUMENT;
    }
    n_sparse_bits = params->n_sparse_bits;
    n_sparse_ratios = params->n_sparse_ratios;
    for (i = 0; i < n_sparse_bits; ++i) {
        sparse_bits[i] = params->sparse_bits[i];
    }
    for (i = 1; i < n_sparse_bits; ++i) {
        int v = sparse_bits[i];
        int j = i - 1;
        while (j >= 0 && sparse_bits[j] > v) {
            sparse_bits[j + 1] = sparse_bits[j];
            --j;
        }
        sparse_bits[j + 1] = v;
    }
    for (i = 0; i < n_sparse_ratios; ++i) {
        sparse_ratios[i] = params->sparse_ratios[i];
    }
    for (i = 1; i < n_sparse_ratios; ++i) {
        double v = sparse_ratios[i];
        int j = i - 1;
        while (j >= 0 && sparse_ratios[j] > v) {
            sparse_ratios[j + 1] = sparse_ratios[j];
            --j;
        }
        sparse_ratios[j + 1] = v;
    }
    mark = hc_arena_mark(scratch);

    if (total_bit_budget <= (uint32_t)(HC_HEADER_BITS + HC_SCALE_BITS + 1u)) {
        uint8_t reason = params->infeasible_reason != 0u
            ? params->infeasible_reason
            : (uint8_t)HC_REASON_DEADLINE_EXCEEDED;
        set_no_update(residual, out_next_residual, out_compressed, d,
                      params->staleness_decay, reason, out_result);
        return HC_OK;
    }

    for (i = 0; i < d; ++i) {
        out_next_residual[i] = gradient[i] + residual[i];
    }
    r_norm_sq = (double)dot_sq_arr(out_next_residual, d);
    if (r_norm_sq <= 1e-12) {
        set_no_update(residual, out_next_residual, out_compressed, d,
                      params->staleness_decay, (uint8_t)HC_REASON_ZERO_RESIDUAL,
                      out_result);
        return HC_OK;
    }
    denom_r = r_norm_sq + 1e-12;
    max_allowed_mse = (1.0 - params->delta_min) * denom_r;
    norm_bits_denom = 32.0 * (double)(d > 1 ? d : 1);

    for (i = 0; i < n_sparse_ratios; ++i) {
        double rd = sparse_ratios[i] * (double)d;
        int ki = (int)nearbyint(rd);
        int j;
        int dup = 0;
        if (ki < 1) {
            ki = 1;
        }
        if (ki > d) {
            ki = d;
        }
        for (j = 0; j < base_k_count; ++j) {
            if (base_k[j] == ki) {
                dup = 1;
                break;
            }
        }
        if (!dup) {
            base_k[base_k_count++] = ki;
        }
    }
    for (i = 1; i < base_k_count; ++i) {
        int v = base_k[i];
        int j = i - 1;
        while (j >= 0 && base_k[j] > v) {
            base_k[j + 1] = base_k[j];
            --j;
        }
        base_k[j + 1] = v;
    }
    k_max_sparse = base_k[base_k_count - 1];
    if (out_selected == NULL || out_selected_capacity < k_max_sparse) {
        return HC_ERR_ARGUMENT;
    }
    desc_idx = (uint16_t *)hc_arena_alloc(
        scratch, (size_t)k_max_sparse * sizeof(uint16_t), 2u);
    sorted_idx = (uint16_t *)hc_arena_alloc(
        scratch, (size_t)k_max_sparse * sizeof(uint16_t), 2u);
    target_vals = (float *)hc_arena_alloc(
        scratch, (size_t)k_max_sparse * sizeof(float), 4u);
    q_vals = (float *)hc_arena_alloc(
        scratch, (size_t)k_max_sparse * sizeof(float), 4u);
    workspace = (float *)hc_arena_alloc(
        scratch, (size_t)d * sizeof(float), 4u);
    if (desc_idx == NULL || sorted_idx == NULL || target_vals == NULL ||
        q_vals == NULL || workspace == NULL) {
        status = HC_ERR_NOMEM;
        goto done;
    }

    ctx.best = &best;
    ctx.out_compressed = out_compressed;
    ctx.out_selected = out_selected;
    ctx.d = d;
    ctx.budget = total_bit_budget;
    ctx.max_allowed_mse = max_allowed_mse;
    ctx.denom_r = denom_r;
    ctx.lambda_rd = params->lambda_rd;
    ctx.norm_bits_denom = norm_bits_denom;
    ctx.eps = 1e-12;
    ctx.error = 0;

    /* 1. Dense 1-bit. */
    {
        uint64_t w_d1 = (uint64_t)d + (uint64_t)HC_HEADER_BITS
            + (uint64_t)HC_SCALE_BITS;
        if (w_d1 <= (uint64_t)total_bit_budget) {
            float sa = 0.0f;
            hc_quantize_1bit(out_next_residual, d, workspace, &sa);
            consider_candidate(
                &ctx, "dense_1b", d, 1, (uint32_t)w_d1, 0.0,
                out_next_residual, workspace, (double)sa, 0.0, NULL, 0);
        }
    }
    /* 2. Dense 2-bit Dual-Init. */
    {
        uint64_t w_d2 = (uint64_t)d * 2u + (uint64_t)HC_HEADER_BITS
            + (uint64_t)HC_SCALE_BITS + 32u;
        if (w_d2 <= (uint64_t)total_bit_budget) {
            float sa = 0.0f;
            float sb = 0.0f;
            hc_quantize_2bit(out_next_residual, d, workspace, &sa, &sb);
            consider_candidate(
                &ctx, "dense_2b", d, 2, (uint32_t)w_d2, 0.0,
                out_next_residual, workspace, (double)sa, (double)sb, NULL, 0);
        }
    }

    /* 3. Sparse arms. */
    {
        int n_desc = hc_topk_desc_indices(
            out_next_residual, d, k_max_sparse, desc_idx);
        if (n_desc < k_max_sparse) {
            k_max_sparse = n_desc;
        }
    }
    for (i = 0; i < n_sparse_bits; ++i) {
        int b_cand = sparse_bits[i];
        int extra_bits = (b_cand == 2) ? 32 : 0;
        if (b_cand != 1 && b_cand != 2 && b_cand != 4) {
            k_caps[i] = 0;
            continue;
        }
        k_caps[i] = max_feasible_k_golomb(
            desc_idx, k_max_sparse, d, b_cand, total_bit_budget,
            extra_bits, sorted_idx);
        if (k_caps[i] > 0) {
            int j;
            int dup = 0;
            for (j = 0; j < all_k_count; ++j) {
                if (all_k[j] == k_caps[i]) {
                    dup = 1;
                    break;
                }
            }
            if (!dup) {
                all_k[all_k_count++] = k_caps[i];
            }
        }
    }
    for (i = 0; i < base_k_count; ++i) {
        int j;
        int dup = 0;
        for (j = 0; j < all_k_count; ++j) {
            if (all_k[j] == base_k[i]) {
                dup = 1;
                break;
            }
        }
        if (!dup) {
            all_k[all_k_count++] = base_k[i];
        }
    }
    for (i = 1; i < all_k_count; ++i) {
        int v = all_k[i];
        int j = i - 1;
        while (j >= 0 && all_k[j] > v) {
            all_k[j + 1] = all_k[j];
            --j;
        }
        all_k[j + 1] = v;
    }
    for (i = 0; i < all_k_count; ++i) {
        int k_cand = all_k[i];
        int is_base = 0;
        int j;
        double trunc_mse;
        uint64_t gr_bits;
        for (j = 0; j < base_k_count; ++j) {
            if (base_k[j] == k_cand) {
                is_base = 1;
                break;
            }
        }
        while (prefix_pos < k_cand) {
            double v = (double)out_next_residual[desc_idx[prefix_pos]];
            prefix_sum += v * v;
            ++prefix_pos;
        }
        trunc_mse = (k_cand == d)
            ? 0.0
            : (r_norm_sq - prefix_sum);
        if (trunc_mse < 0.0) {
            trunc_mse = 0.0;
        }
        if (trunc_mse > max_allowed_mse) {
            continue;
        }
        memcpy(sorted_idx, desc_idx, (size_t)k_cand * sizeof(uint16_t));
        hc_sort_indices_ascending(sorted_idx, k_cand);
        gr_bits = (k_cand < d)
            ? hc_golomb_rice_index_bits(sorted_idx, k_cand, d)
            : 0u;
        for (j = 0; j < k_cand; ++j) {
            target_vals[j] = out_next_residual[sorted_idx[j]];
        }
        for (j = 0; j < n_sparse_bits; ++j) {
            int b_cand = sparse_bits[j];
            int extra_bits;
            uint64_t w_sp;
            float sa = 0.0f;
            float sb = 0.0f;
            char arm_name[16];
            if (!is_base && k_caps[j] != k_cand) {
                continue;
            }
            if (b_cand != 1 && b_cand != 2 && b_cand != 4) {
                continue;
            }
            extra_bits = (b_cand == 2) ? 32 : 0;
            w_sp = actual_sparse_wire_bits_c(
                sorted_idx, k_cand, b_cand, d, 0, extra_bits, gr_bits);
            if (w_sp > (uint64_t)total_bit_budget) {
                continue;
            }
            if (b_cand == 1) {
                hc_quantize_1bit(target_vals, k_cand, q_vals, &sa);
            } else if (b_cand == 2) {
                hc_quantize_2bit(target_vals, k_cand, q_vals, &sa, &sb);
            } else {
                hc_quantize_4bit(
                    target_vals, k_cand, params->clipping_percentile,
                    q_vals, &sa);
            }
            (void)snprintf(arm_name, sizeof(arm_name), "sp_%db", b_cand);
            consider_candidate(
                &ctx, arm_name, k_cand, b_cand, (uint32_t)w_sp, trunc_mse,
                target_vals, q_vals, (double)sa,
                (b_cand == 2) ? (double)sb : 0.0, sorted_idx, 1);
            if (ctx.error) {
                status = HC_ERR_ARGUMENT;
                goto done;
            }
        }
    }

    if (!best.has) {
        uint8_t reason = params->infeasible_reason != 0u
            ? params->infeasible_reason
            : (uint8_t)HC_REASON_CONTRACTION_INFEASIBLE;
        set_no_update(residual, out_next_residual, out_compressed, d,
                      params->staleness_decay, reason, out_result);
        goto done;
    }
    for (i = 0; i < d; ++i) {
        out_next_residual[i] = out_next_residual[i] - out_compressed[i];
    }
    out_result->valid_update = 1;
    strncpy(out_result->arm_name, best.arm_name,
            sizeof(out_result->arm_name) - 1u);
    out_result->arm_name[sizeof(out_result->arm_name) - 1u] = '\0';
    out_result->k = best.k;
    out_result->bit_width = best.b;
    out_result->wire_bits = best.wire_bits;
    out_result->guard_triggered = best.guard_triggered;
    out_result->scale_a = (float)best.scale_a;
    out_result->scale_b = (float)best.scale_b;
    out_result->alpha_guard = (float)best.alpha_guard;
    out_result->reason_byte = 0u;
    out_result->selected_count = best.is_sparse ? best.k : 0;

done:
    (void)hc_arena_restore(scratch, mark);
    return status;
}
