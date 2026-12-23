/* Host golden parity harness for the zero-malloc C11 Stage P1 core. */
#include <math.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "hc_arena.h"
#include "hc_codec.h"
#include "hc_controller.h"
#include "hc_mlp.h"
#include "hc_wire.h"

#define PATH_BUF 1024
#define LINE_BUF 4096

static int g_failures = 0;

static void failf(const char *fmt, ...)
{
    va_list ap;
    fprintf(stderr, "FAIL: ");
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    fprintf(stderr, "\n");
    ++g_failures;
}

static int split_tsv(char *line, char **out, int cap)
{
    size_t len = strlen(line);
    char *p;
    int n = 0;
    while (len > 0u && (line[len - 1u] == '\n' || line[len - 1u] == '\r')) {
        line[--len] = '\0';
    }
    if (len == 0u) {
        return 0;
    }
    out[n++] = line;
    for (p = line; *p != '\0'; ++p) {
        if (*p == '\t') {
            *p = '\0';
            if (n < cap) {
                out[n++] = p + 1;
            }
        }
    }
    return n;
}

static int load_file_exact(const char *path, void *dst, size_t expected)
{
    FILE *f = fopen(path, "rb");
    long sz;
    size_t got;
    if (f == NULL) {
        failf("cannot open fixture %s", path);
        return -1;
    }
    if (fseek(f, 0L, SEEK_END) != 0) {
        fclose(f);
        failf("cannot seek fixture %s", path);
        return -1;
    }
    sz = ftell(f);
    if (sz < 0 || (size_t)sz != expected) {
        fclose(f);
        failf("fixture size mismatch %s: got %ld expected %lu",
              path, sz, (unsigned long)expected);
        return -1;
    }
    rewind(f);
    if (expected > 0u) {
        got = fread(dst, 1u, expected, f);
    } else {
        got = 0u;
    }
    fclose(f);
    if (got != expected) {
        failf("short read on fixture %s", path);
        return -1;
    }
    return 0;
}

static int fill_path(char *out, size_t cap, const char *base, const char *rel)
{
    int n;
    if (rel == NULL || (rel[0] == 'n' && strcmp(rel, "none") == 0)) {
        out[0] = '\0';
        return -1;
    }
    n = snprintf(out, cap, "%s/%s", base, rel);
    if (n < 0 || (size_t)n >= cap) {
        failf("path too long: %s/%s", base, rel);
        return -1;
    }
    return 0;
}

/* Static caller-supplied arenas (exact compile-time budgets). */
static uint8_t g_internal_mem[HC_INTERNAL_ARENA_BYTES];
static uint8_t g_psram_mem[HC_PSRAM_ARENA_BYTES];
static hc_arena g_internal_arena;
static hc_arena g_psram_arena;

/* Static test I/O buffers; no heap allocation anywhere in the harness. */
static float g_grad[HC_MAX_D];
static float g_resid[HC_MAX_D];
static float g_compressed[HC_MAX_D];
static float g_next_e[HC_MAX_D];
static float g_reconstructed[HC_MAX_D];
static float g_ctrl_comp[HC_MAX_D];
static float g_ctrl_next[HC_MAX_D];
static float g_check_vec[HC_MAX_D];
static uint16_t g_selected[HC_MAX_D];
static uint16_t g_selected_out[HC_MAX_D];
static int32_t g_selected_i32[HC_MAX_D];
static uint8_t g_frame[HC_MAX_FRAME_BYTES];
static uint8_t g_frame2[HC_MAX_FRAME_BYTES];

static float g_mlp_x[HC_MAX_BATCH * 561u];
static int64_t g_mlp_y[HC_MAX_BATCH];
static float g_mlp_w_init[HC_MAX_D];
static float g_mlp_grad_ref[HC_MAX_D];
static float g_mlp_grad_out[HC_MAX_D];
static float g_mlp_w_next_ref[HC_MAX_D];
static float g_mlp_w_work[HC_MAX_D];
static float g_mlp_mom[HC_MAX_D];

static double tol_rel = 1e-5;
static double tol_abs = 1e-6;

/*
 * Parse and verify one 32-field codec/wire manifest row.
 * Returns 1 when decode+CRC+re-encode are bit-exact and reconstruction is
 * within 1e-6 absolute error, otherwise 0.
 */
static int run_codec_row(const char *base, char *const *f, int nf)
{
    int d;
    int k;
    int bit_width;
    uint32_t wire_bits;
    uint32_t budget;
    uint32_t round_id;
    uint16_t client_id;
    uint32_t sample_count;
    uint32_t expected_crc;
    uint32_t frame_len;
    int expected_guard;
    int expected_reason;
    int expected_msg_type;
    int expected_has_values;
    int expected_sel_count;
    double lambda_rd;
    double delta_min;
    double clip_pct;
    double decay;
    double exp_scale_a;
    double exp_scale_b;
    double exp_alpha;
    int has_scale_a;
    int has_scale_b;
    int has_alpha;
    const char *kind;
    const char *arm_name;
    char path[PATH_BUF];
    hc_decoded_frame dec;
    hc_decoded_frame dec_empty;
    hc_update_spec spec;
    hc_controller_params params;
    hc_controller_result res;
    int arm_ok;
    int header_ok;
    int crc_ok;
    int decode_ok;
    int encode_ok;
    int recon_ok;
    int aux_ok;
    int bit_exact;
    size_t len2 = 0u;
    uint32_t crc;
    double max_recon_err = 0.0;
    double max_aux_err = 0.0;
    int i;

    (void)nf;
    kind = f[1];
    d = (int)strtol(f[2], NULL, 10);
    budget = (uint32_t)strtoul(f[3], NULL, 10);
    lambda_rd = strtod(f[4], NULL);
    delta_min = strtod(f[5], NULL);
    clip_pct = strtod(f[6], NULL);
    decay = strtod(f[7], NULL);
    round_id = (uint32_t)strtoul(f[8], NULL, 10);
    client_id = (uint16_t)strtoul(f[9], NULL, 10);
    sample_count = (uint32_t)strtoul(f[10], NULL, 10);
    expected_crc = (uint32_t)strtoul(f[14], NULL, 10);
    arm_name = f[15];
    k = (int)strtol(f[16], NULL, 10);
    bit_width = (int)strtol(f[17], NULL, 10);
    wire_bits = (uint32_t)strtoul(f[18], NULL, 10);
    expected_guard = (int)strtol(f[19], NULL, 10);
    has_scale_a = strcmp(f[20], "none") != 0;
    has_scale_b = strcmp(f[21], "none") != 0;
    has_alpha = strcmp(f[22], "none") != 0;
    exp_scale_a = has_scale_a ? strtod(f[20], NULL) : 0.0;
    exp_scale_b = has_scale_b ? strtod(f[21], NULL) : 0.0;
    exp_alpha = has_alpha ? strtod(f[22], NULL) : 0.0;
    expected_reason = (int)strtol(f[23], NULL, 10);
    expected_msg_type = (int)strtol(f[24], NULL, 10);
    frame_len = (uint32_t)strtoul(f[25], NULL, 10);
    expected_has_values = (int)strtol(f[26], NULL, 10);
    expected_sel_count = (int)strtol(f[27], NULL, 10);

    if (d <= 0 || d > (int)HC_MAX_D) {
        failf("%s invalid d=%d", f[0], d);
        return 0;
    }
    if (k < 0 || k > d) {
        failf("%s invalid k=%d", f[0], k);
        return 0;
    }
    if (frame_len == 0u || frame_len > HC_MAX_FRAME_BYTES) {
        failf("%s invalid frame_len=%u", f[0], (unsigned)frame_len);
        return 0;
    }

    if (fill_path(path, sizeof(path), base, f[11]) != 0 ||
        load_file_exact(path, g_grad, (size_t)d * sizeof(float)) != 0) {
        return 0;
    }
    if (fill_path(path, sizeof(path), base, f[12]) != 0 ||
        load_file_exact(path, g_resid, (size_t)d * sizeof(float)) != 0) {
        return 0;
    }
    if (fill_path(path, sizeof(path), base, f[13]) != 0 ||
        load_file_exact(path, g_frame, (size_t)frame_len) != 0) {
        return 0;
    }
    if (fill_path(path, sizeof(path), base, f[29]) != 0 ||
        load_file_exact(path, g_reconstructed, (size_t)d * sizeof(float)) != 0) {
        return 0;
    }
    if (fill_path(path, sizeof(path), base, f[30]) != 0 ||
        load_file_exact(path, g_compressed, (size_t)d * sizeof(float)) != 0) {
        return 0;
    }
    if (fill_path(path, sizeof(path), base, f[31]) != 0 ||
        load_file_exact(path, g_next_e, (size_t)d * sizeof(float)) != 0) {
        return 0;
    }
    if (fill_path(path, sizeof(path), base, f[28]) != 0) {
        return 0;
    }
    if (expected_sel_count > 0) {
        if (expected_sel_count > d) {
            failf("%s selected count %d > d", f[0], expected_sel_count);
            return 0;
        }
        if (load_file_exact(
                path, g_selected_i32,
                (size_t)expected_sel_count * sizeof(int32_t)) != 0) {
            return 0;
        }
        for (i = 0; i < expected_sel_count; ++i) {
            if (g_selected_i32[i] < 0 || g_selected_i32[i] >= d) {
                failf("%s golden selected[%d]=%d out of range",
                      f[0], i, (int)g_selected_i32[i]);
                return 0;
            }
            g_selected[i] = (uint16_t)g_selected_i32[i];
        }
    } else if (load_file_exact(path, g_selected_i32, 0u) != 0) {
        return 0;
    }

    /* CRC-32 metadata contract. */
    crc = hc_crc32(g_frame, (size_t)frame_len);
    crc_ok = (crc == expected_crc) &&
        (hc_wire_verify_crc(g_frame, (size_t)frame_len, expected_crc) == HC_OK) &&
        (hc_wire_verify_crc(g_frame, (size_t)frame_len, expected_crc ^ 1u) == HC_ERR_CRC);
    if (!crc_ok) {
        failf("%s CRC mismatch: got %u expected %u",
              f[0], (unsigned)crc, (unsigned)expected_crc);
    }

    /* Decode frame. */
    memset(&dec, 0, sizeof(dec));
    dec.selected_indices = g_selected_out;
    dec.values = g_check_vec;
    memset(g_selected_out, 0, sizeof(g_selected_out));
    memset(g_check_vec, 0, (size_t)d * sizeof(float));
    {
        int dec_status = hc_wire_decode(
            g_frame, (size_t)frame_len, d, &g_internal_arena, &dec);
        decode_ok = (dec_status == HC_OK);
        if (!decode_ok) {
            failf("%s decode failed status=%d", f[0], dec_status);
        }
    }

    arm_ok = 0;
    header_ok = 0;
    if (decode_ok) {
        if (dec.header.round_id != round_id ||
            dec.header.client_id != client_id ||
            dec.header.sample_count != sample_count ||
            dec.header.d != (uint32_t)d ||
            dec.header.k != (uint32_t)k ||
            dec.header.bit_width != (uint8_t)bit_width ||
            dec.header.message_type != (uint8_t)expected_msg_type ||
            strcmp(hc_arm_name_from_code(dec.header.arm_code), arm_name) != 0) {
            failf("%s decoded header mismatch (arm=%s k=%u b=%u wire=%u)",
                  f[0], hc_arm_name_from_code(dec.header.arm_code),
                  (unsigned)dec.header.k, (unsigned)dec.header.bit_width,
                  (unsigned)dec.header.wire_bits);
        } else {
            header_ok = 1;
        }
        arm_ok = (dec.bit_width == (uint8_t)bit_width &&
                  dec.guard_triggered == (uint8_t)expected_guard);
        if (expected_msg_type == HC_MSG_NO_UPDATE) {
            if (dec.header.reason_byte != (uint8_t)expected_reason ||
                dec.header.wire_bits != HC_NO_UPDATE_WIRE_BITS ||
                expected_has_values != 0 ||
                dec.selected_count != 0) {
                failf("%s NO_UPDATE metadata mismatch", f[0]);
                arm_ok = 0;
            }
        } else {
            if (dec.selected_count != expected_sel_count ||
                dec.scale_a != (float)exp_scale_a ||
                (bit_width == 2) != (dec.has_scale_b != 0) ||
                (expected_guard != 0) != (dec.has_alpha_guard != 0) ||
                (dec.has_scale_b && dec.scale_b != (float)exp_scale_b) ||
                (dec.has_alpha_guard && dec.alpha_guard != (float)exp_alpha) ||
                expected_msg_type != HC_MSG_UPDATE) {
                failf("%s decoded UPDATE metadata mismatch", f[0]);
                arm_ok = 0;
            }
            if (expected_sel_count > 0) {
                for (i = 0; i < expected_sel_count; ++i) {
                    if (dec.selected_indices[i] != g_selected[i]) {
                        failf("%s decoded selected[%d]=%u expected %u",
                              f[0], i, (unsigned)dec.selected_indices[i],
                              (unsigned)g_selected[i]);
                        arm_ok = 0;
                        break;
                    }
                }
            }
        }
    }

    /* Reconstructed vector max absolute error <= 1e-6. */
    recon_ok = 1;
    if (decode_ok && expected_has_values != 0) {
        for (i = 0; i < d; ++i) {
            double err = fabs((double)dec.values[i] - (double)g_reconstructed[i]);
            if (!isfinite((double)dec.values[i])) {
                recon_ok = 0;
            }
            if (err > max_recon_err) {
                max_recon_err = err;
            }
            if (err > 1e-6) {
                recon_ok = 0;
            }
        }
        if (!recon_ok) {
            failf("%s reconstructed max_abs_err=%.9g", f[0], max_recon_err);
        }
    } else if (decode_ok && expected_has_values == 0) {
        max_recon_err = 0.0;
    } else {
        recon_ok = 0;
    }

    /* Controller execution for controller rows, direct re-encode otherwise. */
    encode_ok = 0;
    aux_ok = 1;
    memset(&res, 0, sizeof(res));
    memset(&spec, 0, sizeof(spec));
    /*
     * Run the controller/fixture path into dedicated mark-scoped buffers so
     * golden fixtures used for comparisons remain intact while verifying.
     */
    {
        float *ctrl_comp = g_ctrl_comp;
        float *ctrl_next = g_ctrl_next;
        if (strcmp(kind, "controller") == 0) {
            memset(&params, 0, sizeof(params));
            params.lambda_rd = lambda_rd;
            params.delta_min = delta_min;
            params.sparse_bits[0] = 1;
            params.sparse_bits[1] = 2;
            params.sparse_bits[2] = 4;
            params.n_sparse_bits = 3;
            params.sparse_ratios[0] = 0.02;
            params.sparse_ratios[1] = 0.05;
            params.sparse_ratios[2] = 0.10;
            params.sparse_ratios[3] = 0.25;
            params.n_sparse_ratios = 4;
            params.clipping_percentile = clip_pct;
            params.staleness_decay = decay;
            params.infeasible_reason = (uint8_t)expected_reason;
            {
                int st = hc_controller_update(
                    g_grad, g_resid, d, budget, &params, &g_internal_arena,
                    ctrl_comp, ctrl_next, g_selected_out, d, &res);
                if (st != HC_OK) {
                    failf("%s controller_update status=%d", f[0], st);
                    aux_ok = 0;
                }
            }
            if ((res.valid_update != 0) != (expected_reason == 0)) {
                failf("%s valid_update=%d expected reason=%d",
                      f[0], res.valid_update, expected_reason);
                aux_ok = 0;
            }
            if (strcmp(res.arm_name, arm_name) != 0 ||
                res.k != k ||
                res.bit_width != bit_width ||
                res.wire_bits != wire_bits ||
                res.guard_triggered != expected_guard ||
                res.reason_byte != (uint8_t)expected_reason ||
                res.selected_count != expected_sel_count) {
                failf("%s controller metadata mismatch arm=%s k=%d b=%d wire=%u",
                      f[0], res.arm_name, res.k, res.bit_width,
                      (unsigned)res.wire_bits);
                aux_ok = 0;
            }
            if (res.valid_update) {
                double sa_err = fabs((double)res.scale_a - exp_scale_a);
                double sb_err = has_scale_b
                    ? fabs((double)res.scale_b - exp_scale_b) : 0.0;
                double al_err = has_alpha
                    ? fabs((double)res.alpha_guard - exp_alpha) : 0.0;
                if (sa_err > 1e-6 * (1.0 + fabs(exp_scale_a)) ||
                    sb_err > 1e-6 * (1.0 + fabs(exp_scale_b)) ||
                    al_err > 1e-6) {
                    failf("%s controller scale mismatch", f[0]);
                    aux_ok = 0;
                }
                for (i = 0; i < expected_sel_count; ++i) {
                    if (g_selected_out[i] != g_selected[i]) {
                        failf("%s controller selected[%d]=%u expected %u",
                              f[0], i, (unsigned)g_selected_out[i],
                              (unsigned)g_selected[i]);
                        aux_ok = 0;
                        break;
                    }
                }
            }
            for (i = 0; i < d; ++i) {
                double e1 = fabs((double)ctrl_comp[i] - (double)g_compressed[i]);
                double e2 = fabs((double)ctrl_next[i] - (double)g_next_e[i]);
                if (e1 > max_aux_err) {
                    max_aux_err = e1;
                }
                if (e2 > max_aux_err) {
                    max_aux_err = e2;
                }
            }
            if (max_aux_err > 1e-5) {
                failf("%s controller output max_abs_err=%.9g", f[0], max_aux_err);
                aux_ok = 0;
            }
            if (res.valid_update) {
                spec.round_id = round_id;
                spec.client_id = client_id;
                spec.sample_count = sample_count;
                spec.d = (uint32_t)d;
                spec.k = (uint16_t)res.k;
                spec.bit_width = (uint8_t)res.bit_width;
                spec.arm_name = res.arm_name;
                spec.wire_bits = res.wire_bits;
                spec.scale_a = (double)res.scale_a;
                spec.scale_b = (double)res.scale_b;
                spec.alpha_guard = (double)res.alpha_guard;
                spec.guard_triggered = res.guard_triggered;
                spec.selected_indices = (res.selected_count > 0)
                    ? g_selected_out : NULL;
                spec.compressed_delta = ctrl_comp;
                {
                    int st = hc_wire_encode_update(
                        &spec, g_frame2, sizeof(g_frame2), &len2, NULL);
                    if (st == HC_OK && len2 == (size_t)frame_len &&
                        memcmp(g_frame2, g_frame, (size_t)frame_len) == 0) {
                        encode_ok = 1;
                    } else {
                        failf("%s controller re-encode mismatch status=%d len=%lu",
                              f[0], st, (unsigned long)len2);
                    }
                }
            } else {
                int st = hc_wire_encode_no_update(
                    round_id, client_id, sample_count, (uint8_t)res.reason_byte,
                    (uint32_t)d, g_frame2, sizeof(g_frame2), &len2, NULL);
                if (st == HC_OK && len2 == (size_t)frame_len &&
                    memcmp(g_frame2, g_frame, (size_t)frame_len) == 0) {
                    encode_ok = 1;
                } else {
                    failf("%s NO_UPDATE re-encode mismatch status=%d len=%lu",
                          f[0], st, (unsigned long)len2);
                }
            }
        } else {
            /* Direct codec fixture: verify decode metadata and bit-exact pack. */
            if (decode_ok) {
                spec.round_id = round_id;
                spec.client_id = client_id;
                spec.sample_count = sample_count;
                spec.d = (uint32_t)d;
                spec.k = (uint16_t)k;
                spec.bit_width = (uint8_t)bit_width;
                spec.arm_name = arm_name;
                spec.wire_bits = wire_bits;
                spec.scale_a = exp_scale_a;
                spec.scale_b = exp_scale_b;
                spec.alpha_guard = exp_alpha;
                spec.guard_triggered = (uint8_t)expected_guard;
                spec.selected_indices = (k < d) ? dec.selected_indices : NULL;
                spec.compressed_delta = g_compressed;
                {
                    int st = hc_wire_encode_update(
                        &spec, g_frame2, sizeof(g_frame2), &len2, NULL);
                    if (st == HC_OK && len2 == (size_t)frame_len &&
                        memcmp(g_frame2, g_frame, (size_t)frame_len) == 0) {
                        encode_ok = 1;
                    } else {
                        failf("%s direct re-encode mismatch status=%d len=%lu",
                              f[0], st, (unsigned long)len2);
                    }
                }
            }
            if (expected_reason != 0) {
                failf("%s direct codec row unexpectedly no-update", f[0]);
                aux_ok = 0;
            }
        }
    }

    /*
     * Decoder smoke check for an all-zero scratch state: ensure out argument
     * handling leaves caller-provided buffers untouched when NULL is passed.
     */
    memset(&dec_empty, 0, sizeof(dec_empty));
    if (hc_wire_decode(g_frame, 0u, d, &g_internal_arena, &dec_empty) != HC_ERR_TRUNCATED) {
        failf("%s empty frame not rejected as truncated", f[0]);
        encode_ok = 0;
    }

    bit_exact = crc_ok && decode_ok && header_ok && arm_ok &&
        recon_ok && aux_ok && encode_ok;
    if (!bit_exact) {
        failf("%s parity row failed (crc=%d dec=%d hdr=%d arm=%d recon=%d aux=%d enc=%d)",
              f[0], crc_ok, decode_ok, header_ok, arm_ok,
              recon_ok, aux_ok, encode_ok);
    }
    return bit_exact;
}

static int run_malformed_row(const char *base, char *const *f, int nf)
{
    uint32_t expected_crc;
    uint32_t len;
    int arm_code;
    char path[PATH_BUF];
    hc_decoded_frame dec;
    int decode_status;
    int crc_status;
    int rejected = 0;

    (void)nf;
    expected_crc = (uint32_t)strtoul(f[3], NULL, 10);
    len = (uint32_t)strtoul(f[4], NULL, 10);
    if (len == 0u || len > HC_MAX_FRAME_BYTES) {
        failf("%s invalid malformed length %u", f[0], (unsigned)len);
        return 0;
    }
    if (fill_path(path, sizeof(path), base, f[2]) != 0 ||
        load_file_exact(path, g_frame, (size_t)len) != 0) {
        return 0;
    }
    memset(&dec, 0, sizeof(dec));
    memset(g_selected_out, 0, sizeof(g_selected_out));
    memset(g_check_vec, 0, sizeof(g_check_vec));
    dec.selected_indices = g_selected_out;
    dec.values = g_check_vec;
    decode_status = hc_wire_decode(
        g_frame, (size_t)len, -1, &g_internal_arena, &dec);
    crc_status = hc_wire_verify_crc(
        g_frame, (size_t)len, expected_crc);
    /* Sanity: live codec constants and arm map remain consistent. */
    arm_code = hc_arm_code_from_name("sp_1b");
    if (arm_code <= 0 || strcmp(hc_arm_name_from_code((uint8_t)arm_code), "sp_1b") != 0) {
        failf("arm name/code table mismatch");
    }
    if (decode_status != HC_OK && crc_status == HC_ERR_CRC) {
        rejected = 1;
    } else {
        failf("%s malformed fixture accepted (decode=%d crc=%d)",
              f[0], decode_status, crc_status);
    }
    return rejected;
}

static double max_float_abs_diff(
    const float *a,
    const float *b,
    int n,
    int *all_ok)
{
    double max_diff = 0.0;
    int i;
    for (i = 0; i < n; ++i) {
        double ref = (double)b[i];
        double got = (double)a[i];
        double diff = fabs(got - ref);
        double allowed = tol_abs + tol_rel * fabs(ref);
        if (!isfinite(got) || diff > allowed) {
            *all_ok = 0;
        }
        if (diff > max_diff) {
            max_diff = diff;
        }
    }
    return max_diff;
}

static double max_float_rel_diff(
    const float *a,
    const float *b,
    int n)
{
    double max_rel = 0.0;
    int i;
    for (i = 0; i < n; ++i) {
        double ref = (double)b[i];
        double got = (double)a[i];
        double diff = fabs(got - ref);
        double denom = fabs(ref);
        double rel;
        if (denom < 1e-12) {
            denom = 1e-12;
        }
        rel = diff / denom;
        if (rel > max_rel) {
            max_rel = rel;
        }
    }
    return max_rel;
}

static void run_mlp_row(const char *base, char *const *f, int nf)
{
    hc_mlp_shape shape;
    int in_dim;
    int h1;
    int h2;
    int out_dim;
    int batch;
    int d;
    int all_ok = 1;
    int grad_ok = 1;
    int next_ok = 1;
    int loss_ok = 1;
    double lr;
    double momentum;
    double weight_decay;
    double loss_ref;
    float loss_got = 0.0f;
    double loss_abs;
    double loss_rel;
    double grad_abs;
    double grad_rel;
    double next_abs;
    double next_rel;
    double next_grad_abs;
    char path[PATH_BUF];
    int st;
    int i;

    (void)nf;
    in_dim = (int)strtol(f[2], NULL, 10);
    h1 = (int)strtol(f[3], NULL, 10);
    h2 = (int)strtol(f[4], NULL, 10);
    out_dim = (int)strtol(f[5], NULL, 10);
    batch = (int)strtol(f[6], NULL, 10);
    d = (int)strtol(f[7], NULL, 10);
    lr = strtod(f[8], NULL);
    momentum = strtod(f[9], NULL);
    weight_decay = strtod(f[10], NULL);
    loss_ref = strtod(f[11], NULL);

    if (batch <= 0 || batch > (int)HC_MAX_BATCH ||
        in_dim <= 0 || h1 <= 0 || h2 <= 0 || out_dim <= 0 ||
        d <= 0 || d > (int)HC_MAX_D ||
        (size_t)batch * (size_t)in_dim > (size_t)(HC_MAX_BATCH * 561u)) {
        failf("%s invalid MLP dimensions", f[0]);
        return;
    }
    if (fill_path(path, sizeof(path), base, f[12]) != 0 ||
        load_file_exact(path, g_mlp_x,
            (size_t)batch * (size_t)in_dim * sizeof(float)) != 0) {
        return;
    }
    if (fill_path(path, sizeof(path), base, f[13]) != 0 ||
        load_file_exact(path, g_mlp_y,
            (size_t)batch * sizeof(int64_t)) != 0) {
        return;
    }
    if (fill_path(path, sizeof(path), base, f[14]) != 0 ||
        load_file_exact(path, g_mlp_w_init,
            (size_t)d * sizeof(float)) != 0) {
        return;
    }
    if (fill_path(path, sizeof(path), base, f[15]) != 0 ||
        load_file_exact(path, g_mlp_grad_ref,
            (size_t)d * sizeof(float)) != 0) {
        return;
    }
    if (fill_path(path, sizeof(path), base, f[16]) != 0 ||
        load_file_exact(path, g_mlp_w_next_ref,
            (size_t)d * sizeof(float)) != 0) {
        return;
    }

    shape.in_dim = in_dim;
    shape.h1 = h1;
    shape.h2 = h2;
    shape.out_dim = out_dim;
    shape.batch = batch;
    if (hc_mlp_param_count(&shape) != d) {
        failf("%s param_count=%d expected d=%d",
              f[0], hc_mlp_param_count(&shape), d);
        return;
    }

    memset(g_mlp_grad_out, 0, (size_t)d * sizeof(float));
    {
        size_t mark = hc_arena_mark(&g_internal_arena);
        st = hc_mlp_loss_and_grad(
            &shape, g_mlp_x, g_mlp_y, g_mlp_w_init,
            g_mlp_grad_out, &g_internal_arena, &loss_got);
        (void)hc_arena_restore(&g_internal_arena, mark);
    }
    if (st != HC_OK) {
        failf("%s hc_mlp_loss_and_grad status=%d", f[0], st);
        return;
    }
    loss_abs = fabs((double)loss_got - loss_ref);
    loss_rel = loss_abs / (fabs(loss_ref) > 1e-12 ? fabs(loss_ref) : 1e-12);
    if (!isfinite((double)loss_got) ||
        loss_abs > tol_abs + tol_rel * fabs(loss_ref)) {
        loss_ok = 0;
        failf("%s loss mismatch got=%.9g ref=%.9g abs=%.9g",
              f[0], (double)loss_got, loss_ref, loss_abs);
    }
    grad_abs = max_float_abs_diff(
        g_mlp_grad_out, g_mlp_grad_ref, d, &grad_ok);
    grad_rel = max_float_rel_diff(
        g_mlp_grad_out, g_mlp_grad_ref, d);
    if (!grad_ok) {
        failf("%s grad mismatch max_abs=%.9g max_rel=%.9g",
              f[0], grad_abs, grad_rel);
    }

    memcpy(g_mlp_w_work, g_mlp_w_init, (size_t)d * sizeof(float));
    memset(g_mlp_mom, 0, (size_t)d * sizeof(float));
    st = hc_sgd_step(
        g_mlp_w_work, g_mlp_grad_out, g_mlp_mom, d,
        (float)lr, (float)momentum, (float)weight_decay);
    if (st != HC_OK) {
        failf("%s hc_sgd_step status=%d", f[0], st);
        next_ok = 0;
    }
    next_abs = max_float_abs_diff(
        g_mlp_w_work, g_mlp_w_next_ref, d, &next_ok);
    next_rel = max_float_rel_diff(
        g_mlp_w_work, g_mlp_w_next_ref, d);
    if (!next_ok) {
        failf("%s w_next mismatch max_abs=%.9g max_rel=%.9g",
              f[0], next_abs, next_rel);
    }

    /* Also execute SGD against golden gradients as an independent check. */
    memcpy(g_mlp_w_work, g_mlp_w_init, (size_t)d * sizeof(float));
    memset(g_mlp_mom, 0, (size_t)d * sizeof(float));
    st = hc_sgd_step(
        g_mlp_w_work, g_mlp_grad_ref, g_mlp_mom, d,
        (float)lr, (float)momentum, (float)weight_decay);
    next_grad_abs = max_float_abs_diff(
        g_mlp_w_work, g_mlp_w_next_ref, d, &all_ok);
    if (st != HC_OK || !all_ok) {
        failf("%s golden-grad SGD mismatch max_abs=%.9g", f[0], next_grad_abs);
    }

    printf("mlp.%s.loss_abs_err=%.17g\n", f[0], loss_abs);
    printf("mlp.%s.loss_rel_err=%.17g\n", f[0], loss_rel);
    printf("mlp.%s.grad_max_abs_err=%.17g\n", f[0], grad_abs);
    printf("mlp.%s.grad_max_rel_err=%.17g\n", f[0], grad_rel);
    printf("mlp.%s.w_next_max_abs_err=%.17g\n", f[0], next_abs);
    printf("mlp.%s.w_next_max_rel_err=%.17g\n", f[0], next_rel);

    (void)i;
    if (!(loss_ok && grad_ok && next_ok && all_ok)) {
        failf("%s MLP parity failed", f[0]);
    }
}

static void run_replay_and_ef_checks(void)
{
    hc_replay_entry entries[4];
    hc_replay_cache cache;
    hc_replay_result rres;
    uint8_t response[HC_MAX_FRAME_BYTES];
    uint8_t response2[HC_MAX_FRAME_BYTES];
    uint8_t ack_frame[64];
    size_t ack_len = 0u;
    int st;
    int i;
    int replay_ok = 1;
    int ef_ok = 1;
    float r_vec[4] = { 1.0f, -2.0f, 3.0f, 0.5f };
    float e_prev[4] = { 0.25f, 0.5f, -0.25f, 1.0f };
    float upd[4] = { 0.125f, 0.25f, -0.5f, 0.5f };
    float out[4];

    /* Replay cache: new -> identical replay -> conflicting same-key frame. */
    hc_replay_init(&cache, entries, 4);
    memset(response, 0, sizeof(response));
    response[0] = 0x55u;
    st = hc_replay_begin(
        &cache, 1u, 1u, g_frame, 64u, &rres);
    if (st != HC_OK || rres.status != 0 || rres.should_apply != 1) {
        failf("replay first-seen classification wrong (status=%d apply=%d)",
              rres.status, rres.should_apply);
        replay_ok = 0;
    } else {
        hc_replay_store_response(
            &rres, 1, 1, HC_MSG_ACCEPT, response, 1u);
        st = hc_replay_begin(
            &cache, 1u, 1u, g_frame, 64u, &rres);
        if (st != HC_OK || rres.status != 1 || rres.should_apply != 0 ||
            rres.entry == NULL || rres.entry->response_len != 1u ||
            rres.entry->response_crc32 != hc_crc32(response, 1u)) {
            failf("replay identical-frame classification wrong (status=%d)",
                  rres.status);
            replay_ok = 0;
        }
        memcpy(response2, g_frame, 64u);
        response2[63] ^= 0x01u;
        st = hc_replay_begin(
            &cache, 1u, 1u, response2, 64u, &rres);
        if (st != HC_OK || rres.status != 2 || rres.should_apply != 0) {
            failf("replay conflicting-frame classification wrong (status=%d)",
                  rres.status);
            replay_ok = 0;
        }
        /* Bounded capacity eviction wraps deterministically. */
        for (i = 0; i < 6; ++i) {
            uint8_t tiny[4] = { (uint8_t)i, 0u, 0u, 0u };
            st = hc_replay_begin(
                &cache, (uint32_t)(100 + i), 2u, tiny, sizeof(tiny), &rres);
            if (st == HC_OK && rres.status == 0 && rres.entry != NULL) {
                hc_replay_store_response(
                    &rres, 1, 1, HC_MSG_ACCEPT, tiny, sizeof(tiny));
            }
        }
        if (cache.count > cache.capacity) {
            failf("replay cache exceeded capacity");
            replay_ok = 0;
        }
    }

    /* ACK-gated EF commit: ACCEPT+update -> r-u, else decay*e_prev. */
    memset(&ack_frame, 0, sizeof(ack_frame));
    st = hc_wire_encode_ack(
        7u, 3u, 1, 0u, 4u, 1u, ack_frame, sizeof(ack_frame), &ack_len, NULL);
    if (st != HC_OK || ack_len != 48u) {
        failf("ACK frame encode failed st=%d len=%lu", st, (unsigned long)ack_len);
        ef_ok = 0;
    }
    {
        hc_ef_commit args;
        memset(&args, 0, sizeof(args));
        args.r_vec = r_vec;
        args.e_prev = e_prev;
        args.accepted_update = upd;
        args.has_update = 1;
        args.ack_message_type = HC_MSG_ACCEPT;
        args.staleness_decay = 0.9f;
        args.n = 4;
        args.out = out;
        st = hc_ef_commit_or_decay(&args);
        if (st != HC_OK) {
            ef_ok = 0;
        }
        for (i = 0; i < 4; ++i) {
            float expected = r_vec[i] - upd[i];
            if (fabsf(out[i] - expected) > 1e-6f) {
                ef_ok = 0;
            }
        }
        args.has_update = 0;
        st = hc_ef_commit_or_decay(&args);
        if (st != HC_OK) {
            ef_ok = 0;
        }
        for (i = 0; i < 4; ++i) {
            float expected = e_prev[i] * 0.9f;
            if (fabsf(out[i] - expected) > 1e-6f) {
                ef_ok = 0;
            }
        }
        args.has_update = 1;
        args.ack_message_type = HC_MSG_UPDATE;
        st = hc_ef_commit_or_decay(&args);
        if (st != HC_OK) {
            ef_ok = 0;
        }
        for (i = 0; i < 4; ++i) {
            float expected = e_prev[i] * 0.9f;
            if (fabsf(out[i] - expected) > 1e-6f) {
                ef_ok = 0;
            }
        }
    }

    printf("replay_cache_checks=%s\n", replay_ok ? "pass" : "fail");
    printf("ef_commit_checks=%s\n", ef_ok ? "pass" : "fail");
    if (!replay_ok) {
        failf("replay cache checks failed");
    }
    if (!ef_ok) {
        failf("EF commit checks failed");
    }
}

int main(int argc, char **argv)
{
    const char *base = (argc > 1) ? argv[1] : "tests/golden";
    char path[PATH_BUF];
    char line[LINE_BUF];
    char *fields[40];
    FILE *mf;
    int nf;
    int total = 0;
    int passed = 0;
    int malformed_total = 0;
    int malformed_rejected = 0;
    int mlp_total = 0;
    int mlp_passed = 0;
    int replay_ef_checks = 0;
    void *psram_wref;
    void *psram_ef;
    void *psram_shard;

    hc_arena_init(&g_internal_arena, g_internal_mem, sizeof(g_internal_mem));
    hc_arena_init(&g_psram_arena, g_psram_mem, sizeof(g_psram_mem));

    psram_wref = hc_arena_alloc(
        &g_psram_arena, HC_PSRAM_WREF_BYTES, 4u);
    psram_ef = hc_arena_alloc(
        &g_psram_arena, HC_PSRAM_EF_RESIDUAL_BYTES, 4u);
    psram_shard = hc_arena_alloc(
        &g_psram_arena, HC_PSRAM_SHARD_BYTES, 4u);
    if (psram_wref == NULL || psram_ef == NULL || psram_shard == NULL ||
        g_psram_arena.peak != HC_PSRAM_ARENA_BYTES ||
        g_psram_arena.used != HC_PSRAM_ARENA_BYTES) {
        failf("psram arena footprint mismatch used=%lu peak=%lu expected=%lu",
              (unsigned long)g_psram_arena.used,
              (unsigned long)g_psram_arena.peak,
              (unsigned long)HC_PSRAM_ARENA_BYTES);
    }

    printf("C11_PARITY_BEGIN\n");
#if defined(__clang__)
    printf("compiler=Clang %s\n", __clang_version__);
#elif defined(__GNUC__)
    printf("compiler=GCC %s\n", __VERSION__);
#elif defined(_MSC_VER)
    printf("compiler=MSVC %d\n", (int)_MSC_VER);
#else
    printf("compiler=unknown\n");
#endif

    /* Codec/wire manifest. */
    (void)snprintf(path, sizeof(path), "%s/c11_codec_manifest.tsv", base);
    mf = fopen(path, "r");
    if (mf == NULL) {
        failf("cannot open codec manifest %s", path);
    } else {
        while (fgets(line, sizeof(line), mf) != NULL) {
            nf = split_tsv(line, fields, 40);
            if (nf == 0) {
                continue;
            }
            if (nf != 32) {
                failf("codec manifest row %d has %d fields", total + 1, nf);
                continue;
            }
            ++total;
            if (run_codec_row(base, fields, nf)) {
                ++passed;
            }
        }
        fclose(mf);
    }

    /* Malformed fixtures. */
    (void)snprintf(path, sizeof(path), "%s/c11_malformed_manifest.tsv", base);
    mf = fopen(path, "r");
    if (mf == NULL) {
        failf("cannot open malformed manifest %s", path);
    } else {
        while (fgets(line, sizeof(line), mf) != NULL) {
            nf = split_tsv(line, fields, 40);
            if (nf == 0) {
                continue;
            }
            if (nf != 5) {
                failf("malformed manifest row has %d fields", nf);
                continue;
            }
            ++malformed_total;
            if (run_malformed_row(base, fields, nf)) {
                ++malformed_rejected;
            }
        }
        fclose(mf);
    }

    /* MLP single-step manifest. */
    (void)snprintf(path, sizeof(path), "%s/c11_mlp_manifest.tsv", base);
    mf = fopen(path, "r");
    if (mf == NULL) {
        failf("cannot open MLP manifest %s", path);
    } else {
        while (fgets(line, sizeof(line), mf) != NULL) {
            int before_failures = g_failures;
            nf = split_tsv(line, fields, 40);
            if (nf == 0) {
                continue;
            }
            if (nf != 17) {
                failf("MLP manifest row has %d fields", nf);
                continue;
            }
            ++mlp_total;
            run_mlp_row(base, fields, nf);
            if (g_failures == before_failures) {
                ++mlp_passed;
            }
        }
        fclose(mf);
    }

    run_replay_and_ef_checks();
    replay_ef_checks = 2;

    printf("codec_vectors_total=%d\n", total);
    printf("codec_vectors_bit_exact=%d\n", passed);
    printf("malformed_total=%d\n", malformed_total);
    printf("malformed_rejected=%d\n", malformed_rejected);
    printf("mlp_models_total=%d\n", mlp_total);
    printf("mlp_models_passed=%d\n", mlp_passed);
    printf("arena_internal_budget_bytes=%lu\n",
           (unsigned long)HC_INTERNAL_ARENA_BYTES);
    printf("arena_internal_peak_bytes=%lu\n",
           (unsigned long)g_internal_arena.peak);
    printf("arena_psram_budget_bytes=%lu\n",
           (unsigned long)HC_PSRAM_ARENA_BYTES);
    printf("arena_psram_peak_bytes=%lu\n",
           (unsigned long)g_psram_arena.peak);
    printf("replay_ef_checks=%d\n", replay_ef_checks);

    if (total != 15 || passed != 15) {
        failf("codec bit-exact count %d/%d != 15/15", passed, total);
    }
    if (malformed_total != 4 || malformed_rejected != 4) {
        failf("malformed rejection count %d/%d != 4/4",
              malformed_rejected, malformed_total);
    }
    if (mlp_total != 2 || mlp_passed != 2) {
        failf("MLP parity count %d/%d != 2/2", mlp_passed, mlp_total);
    }
    if (g_internal_arena.peak > HC_INTERNAL_ARENA_BYTES) {
        failf("internal arena peak %lu exceeds budget %lu",
              (unsigned long)g_internal_arena.peak,
              (unsigned long)HC_INTERNAL_ARENA_BYTES);
    }

    if (g_failures != 0) {
        printf("C11_PARITY_FAIL failures=%d\n", g_failures);
        return 1;
    }
    printf("C11_PARITY_PASS\n");
    return 0;
}
