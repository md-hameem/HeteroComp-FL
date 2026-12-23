#include "hc_mlp.h"

#include <math.h>
#include <stddef.h>
#include <string.h>

int hc_mlp_param_count(const hc_mlp_shape *shape)
{
    int64_t total;
    if (shape == NULL || shape->in_dim <= 0 || shape->h1 <= 0 ||
        shape->h2 <= 0 || shape->out_dim <= 0) {
        return 0;
    }
    total = (int64_t)(shape->in_dim + 1) * (int64_t)shape->h1;
    total += (int64_t)(shape->h1 + 1) * (int64_t)shape->h2;
    total += (int64_t)(shape->h2 + 1) * (int64_t)shape->out_dim;
    if (total > 2147483647LL) {
        return 0;
    }
    return (int)total;
}

static float dot_f32(const float *a, const float *b, int n)
{
    double acc = 0.0;
    int i;
    for (i = 0; i < n; ++i) {
        acc += (double)a[i] * (double)b[i];
    }
    return (float)acc;
}

int hc_mlp_loss_and_grad(
    const hc_mlp_shape *shape,
    const float *x,
    const int64_t *y,
    const float *w_flat,
    float *grad_out,
    hc_arena *scratch,
    float *loss_out)
{
    int in_dim;
    int h1;
    int h2;
    int out_dim;
    int batch;
    int total;
    int off_w0 = 0;
    int off_b0;
    int off_w1;
    int off_b1;
    int off_w2;
    int off_b2;
    const float *w0;
    const float *b0;
    const float *w1;
    const float *b1;
    const float *w2;
    const float *b2;
    float *gw0;
    float *gb0;
    float *gw1;
    float *gb1;
    float *gw2;
    float *gb2;
    size_t mark;
    float *a1;
    float *a2;
    float *probs;
    float *dz2;
    double loss_sum = 0.0;
    int b;
    int o;
    int p;
    int c;
    int i;
    int status = HC_OK;

    if (shape == NULL || x == NULL || y == NULL || w_flat == NULL ||
        grad_out == NULL || scratch == NULL || loss_out == NULL) {
        return HC_ERR_ARGUMENT;
    }
    in_dim = shape->in_dim;
    h1 = shape->h1;
    h2 = shape->h2;
    out_dim = shape->out_dim;
    batch = shape->batch;
    if (in_dim <= 0 || h1 <= 0 || h2 <= 0 || out_dim <= 0 || batch <= 0) {
        return HC_ERR_ARGUMENT;
    }
    total = hc_mlp_param_count(shape);
    if (total <= 0) {
        return HC_ERR_ARGUMENT;
    }
    off_b0 = in_dim * h1;
    off_w1 = off_b0 + h1;
    off_b1 = off_w1 + h1 * h2;
    off_w2 = off_b1 + h2;
    off_b2 = off_w2 + h2 * out_dim;
    if (off_b2 + out_dim != total) {
        return HC_ERR_ARGUMENT;
    }
    w0 = w_flat + off_w0;
    b0 = w_flat + off_b0;
    w1 = w_flat + off_w1;
    b1 = w_flat + off_b1;
    w2 = w_flat + off_w2;
    b2 = w_flat + off_b2;
    gw0 = grad_out + off_w0;
    gb0 = grad_out + off_b0;
    gw1 = grad_out + off_w1;
    gb1 = grad_out + off_b1;
    gw2 = grad_out + off_w2;
    gb2 = grad_out + off_b2;

    for (b = 0; b < batch; ++b) {
        int yb = (int)y[b];
        if (yb < 0 || yb >= out_dim) {
            return HC_ERR_ARGUMENT;
        }
    }

    mark = hc_arena_mark(scratch);
    a1 = (float *)hc_arena_alloc(
        scratch, (size_t)batch * (size_t)h1 * sizeof(float), 4u);
    a2 = (float *)hc_arena_alloc(
        scratch, (size_t)batch * (size_t)h2 * sizeof(float), 4u);
    probs = (float *)hc_arena_alloc(
        scratch, (size_t)batch * (size_t)out_dim * sizeof(float), 4u);
    dz2 = (float *)hc_arena_alloc(
        scratch, (size_t)batch * (size_t)h2 * sizeof(float), 4u);
    if (a1 == NULL || a2 == NULL || probs == NULL || dz2 == NULL) {
        (void)hc_arena_restore(scratch, mark);
        return HC_ERR_NOMEM;
    }

    /* Forward: Linear -> ReLU -> Linear -> ReLU -> Linear -> softmax/CE. */
    for (b = 0; b < batch; ++b) {
        const float *xb = x + (size_t)b * (size_t)in_dim;
        float *a1b = a1 + (size_t)b * (size_t)h1;
        float *a2b = a2 + (size_t)b * (size_t)h2;
        float *pb = probs + (size_t)b * (size_t)out_dim;
        double max_logit;
        double sum_exp = 0.0;
        double logit_y;
        int yb = (int)y[b];
        for (o = 0; o < h1; ++o) {
            float z = (float)((double)b0[o] +
                (double)dot_f32(xb, w0 + (size_t)o * (size_t)in_dim, in_dim));
            a1b[o] = (z > 0.0f) ? z : 0.0f;
        }
        for (p = 0; p < h2; ++p) {
            float z = (float)((double)b1[p] +
                (double)dot_f32(a1b, w1 + (size_t)p * (size_t)h1, h1));
            a2b[p] = (z > 0.0f) ? z : 0.0f;
        }
        for (c = 0; c < out_dim; ++c) {
            pb[c] = (float)((double)b2[c] +
                (double)dot_f32(a2b, w2 + (size_t)c * (size_t)h2, h2));
        }
        max_logit = (double)pb[0];
        for (c = 1; c < out_dim; ++c) {
            if ((double)pb[c] > max_logit) {
                max_logit = (double)pb[c];
            }
        }
        logit_y = (double)pb[yb];
        for (c = 0; c < out_dim; ++c) {
            double e = exp((double)pb[c] - max_logit);
            pb[c] = (float)e;
            sum_exp += e;
        }
        loss_sum += log(sum_exp) + max_logit - logit_y;
        for (c = 0; c < out_dim; ++c) {
            pb[c] = (float)((double)pb[c] / sum_exp);
        }
    }
    *loss_out = (float)(loss_sum / (double)batch);

    /* dlogits = (softmax - onehot) / batch, stored in probs. */
    for (b = 0; b < batch; ++b) {
        float *pb = probs + (size_t)b * (size_t)out_dim;
        int yb = (int)y[b];
        for (c = 0; c < out_dim; ++c) {
            float d = pb[c] - ((c == yb) ? 1.0f : 0.0f);
            pb[c] = d / (float)batch;
        }
    }

    memset(grad_out, 0, (size_t)total * sizeof(float));

    /* Layer 2 backward: W2 [out,h2], b2 [out]. */
    for (c = 0; c < out_dim; ++c) {
        double bsum = 0.0;
        float *gw2c = gw2 + (size_t)c * (size_t)h2;
        for (b = 0; b < batch; ++b) {
            float d = probs[(size_t)b * (size_t)out_dim + (size_t)c];
            const float *a2b = a2 + (size_t)b * (size_t)h2;
            bsum += (double)d;
            for (p = 0; p < h2; ++p) {
                gw2c[p] += d * a2b[p];
            }
        }
        gb2[c] = (float)bsum;
    }

    /* dz2 = (dlogits @ W2) * (a2 > 0). */
    for (b = 0; b < batch; ++b) {
        const float *pb = probs + (size_t)b * (size_t)out_dim;
        const float *a2b = a2 + (size_t)b * (size_t)h2;
        float *dz2b = dz2 + (size_t)b * (size_t)h2;
        for (p = 0; p < h2; ++p) {
            double acc = 0.0;
            for (c = 0; c < out_dim; ++c) {
                acc += (double)pb[c] * (double)w2[(size_t)c * (size_t)h2 + (size_t)p];
            }
            dz2b[p] = (a2b[p] > 0.0f) ? (float)acc : 0.0f;
        }
    }

    /* Layer 1 backward: W1 [h2,h1], b1 [h2]. */
    for (p = 0; p < h2; ++p) {
        double bsum = 0.0;
        float *gw1p = gw1 + (size_t)p * (size_t)h1;
        for (b = 0; b < batch; ++b) {
            float d = dz2[(size_t)b * (size_t)h2 + (size_t)p];
            const float *a1b = a1 + (size_t)b * (size_t)h1;
            bsum += (double)d;
            for (i = 0; i < h1; ++i) {
                gw1p[i] += d * a1b[i];
            }
        }
        gb1[p] = (float)bsum;
    }

    /* Layer 0 backward: W0 [h1,in], b0 [h1]. */
    for (b = 0; b < batch; ++b) {
        const float *xb = x + (size_t)b * (size_t)in_dim;
        const float *a1b = a1 + (size_t)b * (size_t)h1;
        const float *dz2b = dz2 + (size_t)b * (size_t)h2;
        for (i = 0; i < h1; ++i) {
            double acc = 0.0;
            float dz1;
            float *gw0i = gw0 + (size_t)i * (size_t)in_dim;
            if (a1b[i] <= 0.0f) {
                continue;
            }
            for (p = 0; p < h2; ++p) {
                acc += (double)dz2b[p] * (double)w1[(size_t)p * (size_t)h1 + (size_t)i];
            }
            dz1 = (float)acc;
            gb0[i] += dz1;
            for (o = 0; o < in_dim; ++o) {
                gw0i[o] += dz1 * xb[o];
            }
        }
    }

    (void)hc_arena_restore(scratch, mark);
    return status;
}

int hc_sgd_step(
    float *w,
    const float *grad,
    float *momentum_buffer,
    int n,
    float lr,
    float momentum,
    float weight_decay)
{
    int i;
    if (w == NULL || grad == NULL || momentum_buffer == NULL || n < 0) {
        return HC_ERR_ARGUMENT;
    }
    if (!isfinite(lr) || !isfinite(momentum) || !isfinite(weight_decay)) {
        return HC_ERR_ARGUMENT;
    }
    for (i = 0; i < n; ++i) {
        float g = grad[i] + weight_decay * w[i];
        float buf = momentum * momentum_buffer[i] + g;
        momentum_buffer[i] = buf;
        w[i] = w[i] - lr * buf;
    }
    return HC_OK;
}
