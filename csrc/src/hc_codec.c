#include "hc_codec.h"

#include <math.h>
#include <string.h>

static float psum_values_rec(const float *a, int off, int n)
{
    int i;
    float res;
    if (n <= 0) {
        return 0.0f;
    }
    if (n < 8) {
        res = a[off];
        for (i = 1; i < n; ++i) {
            res = res + a[off + i];
        }
        return res;
    }
    if (n <= 128) {
        float r[8];
        for (i = 0; i < 8; ++i) {
            r[i] = a[off + i];
        }
        i = 8;
        while (i < n - 7) {
            r[0] = r[0] + a[off + i + 0];
            r[1] = r[1] + a[off + i + 1];
            r[2] = r[2] + a[off + i + 2];
            r[3] = r[3] + a[off + i + 3];
            r[4] = r[4] + a[off + i + 4];
            r[5] = r[5] + a[off + i + 5];
            r[6] = r[6] + a[off + i + 6];
            r[7] = r[7] + a[off + i + 7];
            i += 8;
        }
        res = ((r[0] + r[1]) + (r[2] + r[3]))
            + ((r[4] + r[5]) + (r[6] + r[7]));
        while (i < n) {
            res = res + a[off + i];
            ++i;
        }
        return res;
    }
    {
        int n2 = n / 2;
        float left;
        float right;
        n2 -= n2 % 8;
        left = psum_values_rec(a, off, n2);
        right = psum_values_rec(a, off + n2, n - n2);
        return left + right;
    }
}

float hc_pairwise_sum_f32(const float *values, int n)
{
    if (values == NULL || n <= 0) {
        return 0.0f;
    }
    return psum_values_rec(values, 0, n);
}

float hc_mean_f32(const float *values, int n)
{
    if (values == NULL || n <= 0) {
        return 0.0f;
    }
    return hc_pairwise_sum_f32(values, n) / (float)n;
}

static float absf32(float value)
{
    uint32_t bits;
    float out;
    memcpy(&bits, &value, sizeof(bits));
    bits &= 0x7FFFFFFFu;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

uint32_t hc_float_abs_u32(float value)
{
    uint32_t bits;
    memcpy(&bits, &value, sizeof(bits));
    return bits & 0x7FFFFFFFu;
}

float hc_abs_bits_value(float value)
{
    uint32_t bits = hc_float_abs_u32(value);
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static float psum_abs_rec(const float *a, int off, int n)
{
    int i;
    float res;
    if (n <= 0) {
        return 0.0f;
    }
    if (n < 8) {
        res = absf32(a[off]);
        for (i = 1; i < n; ++i) {
            res = res + absf32(a[off + i]);
        }
        return res;
    }
    if (n <= 128) {
        float r[8];
        for (i = 0; i < 8; ++i) {
            r[i] = absf32(a[off + i]);
        }
        i = 8;
        while (i < n - 7) {
            r[0] = r[0] + absf32(a[off + i + 0]);
            r[1] = r[1] + absf32(a[off + i + 1]);
            r[2] = r[2] + absf32(a[off + i + 2]);
            r[3] = r[3] + absf32(a[off + i + 3]);
            r[4] = r[4] + absf32(a[off + i + 4]);
            r[5] = r[5] + absf32(a[off + i + 5]);
            r[6] = r[6] + absf32(a[off + i + 6]);
            r[7] = r[7] + absf32(a[off + i + 7]);
            i += 8;
        }
        res = ((r[0] + r[1]) + (r[2] + r[3]))
            + ((r[4] + r[5]) + (r[6] + r[7]));
        while (i < n) {
            res = res + absf32(a[off + i]);
            ++i;
        }
        return res;
    }
    {
        int n2 = n / 2;
        float left;
        float right;
        n2 -= n2 % 8;
        left = psum_abs_rec(a, off, n2);
        right = psum_abs_rec(a, off + n2, n - n2);
        return left + right;
    }
}

static float psum_abs_masked_rec(
    const float *a,
    int off,
    int n,
    float threshold,
    int want_le)
{
    int i;
    int count = 0;
    for (i = 0; i < n; ++i) {
        float v = absf32(a[off + i]);
        int ok = want_le ? (v <= threshold) : (v > threshold);
        if (ok) {
            ++count;
        }
    }
    if (count == 0) {
        return 0.0f;
    }
    if (count < 8) {
        float res = 0.0f;
        int seen = 0;
        for (i = 0; i < n; ++i) {
            float v = absf32(a[off + i]);
            int ok = want_le ? (v <= threshold) : (v > threshold);
            if (ok) {
                if (seen == 0) {
                    res = v;
                } else {
                    res = res + v;
                }
                ++seen;
            }
        }
        return res;
    }
    if (count <= 128) {
        float buf[128];
        int k = 0;
        float res;
        for (i = 0; i < n; ++i) {
            float v = absf32(a[off + i]);
            int ok = want_le ? (v <= threshold) : (v > threshold);
            if (ok) {
                buf[k++] = v;
            }
        }
        if (k < 8) {
            res = buf[0];
            for (i = 1; i < k; ++i) {
                res = res + buf[i];
            }
            return res;
        }
        {
            float r[8];
            for (i = 0; i < 8; ++i) {
                r[i] = buf[i];
            }
            i = 8;
            while (i < k - 7) {
                r[0] = r[0] + buf[i + 0];
                r[1] = r[1] + buf[i + 1];
                r[2] = r[2] + buf[i + 2];
                r[3] = r[3] + buf[i + 3];
                r[4] = r[4] + buf[i + 4];
                r[5] = r[5] + buf[i + 5];
                r[6] = r[6] + buf[i + 6];
                r[7] = r[7] + buf[i + 7];
                i += 8;
            }
            res = ((r[0] + r[1]) + (r[2] + r[3]))
                + ((r[4] + r[5]) + (r[6] + r[7]));
            while (i < k) {
                res = res + buf[i];
                ++i;
            }
            return res;
        }
    }
    {
        int half = count / 2;
        int n2 = half - (half % 8);
        int split = off + n;
        int seen = 0;
        float left;
        float right;
        for (i = 0; i < n; ++i) {
            float v = absf32(a[off + i]);
            int ok = want_le ? (v <= threshold) : (v > threshold);
            if (ok) {
                ++seen;
                if (seen == n2) {
                    split = off + i + 1;
                    break;
                }
            }
        }
        left = psum_abs_masked_rec(a, off, split - off, threshold, want_le);
        right = psum_abs_masked_rec(a, split, off + n - split, threshold, want_le);
        return left + right;
    }
}

static double mean_abs_where_double(
    const float *values,
    int n,
    float threshold,
    int want_le,
    double fallback)
{
    int i;
    int count = 0;
    float sum;
    for (i = 0; i < n; ++i) {
        float v = absf32(values[i]);
        int ok = want_le ? (v <= threshold) : (v > threshold);
        if (ok) {
            ++count;
        }
    }
    if (count == 0) {
        return fallback;
    }
    sum = psum_abs_masked_rec(values, 0, n, threshold, want_le);
    return (double)(sum / (float)count);
}

static float psum_sq_abs_dev_rec(
    const float *a,
    int off,
    int n,
    float mean)
{
    int i;
    float res;
    if (n <= 0) {
        return 0.0f;
    }
    if (n < 8) {
        float d0 = absf32(a[off]) - mean;
        res = d0 * d0;
        for (i = 1; i < n; ++i) {
            float d = absf32(a[off + i]) - mean;
            res = res + d * d;
        }
        return res;
    }
    if (n <= 128) {
        float r[8];
        for (i = 0; i < 8; ++i) {
            float d = absf32(a[off + i]) - mean;
            r[i] = d * d;
        }
        i = 8;
        while (i < n - 7) {
            int j;
            for (j = 0; j < 8; ++j) {
                float d = absf32(a[off + i + j]) - mean;
                r[j] = r[j] + d * d;
            }
            i += 8;
        }
        res = ((r[0] + r[1]) + (r[2] + r[3]))
            + ((r[4] + r[5]) + (r[6] + r[7]));
        while (i < n) {
            float d = absf32(a[off + i]) - mean;
            res = res + d * d;
            ++i;
        }
        return res;
    }
    {
        int n2 = n / 2;
        float left;
        float right;
        n2 -= n2 % 8;
        left = psum_sq_abs_dev_rec(a, off, n2, mean);
        right = psum_sq_abs_dev_rec(a, off + n2, n - n2, mean);
        return left + right;
    }
}

static float hc_std_abs_f32(const float *values, int n)
{
    float mean;
    float var;
    if (values == NULL || n <= 0) {
        return 0.0f;
    }
    mean = (float)(psum_abs_rec(values, 0, n) / (float)n);
    var = (float)(psum_sq_abs_dev_rec(values, 0, n, mean) / (float)n);
    return sqrtf(var);
}

float hc_std_f32(const float *values, int n)
{
    float mean;
    float var;
    if (values == NULL || n <= 0) {
        return 0.0f;
    }
    mean = hc_mean_f32(values, n);
    if (n < 8) {
        float res = 0.0f;
        int i;
        for (i = 0; i < n; ++i) {
            float d = values[i] - mean;
            res = res + d * d;
        }
        var = res / (float)n;
    } else {
        int i;
        float r[8];
        float res;
        for (i = 0; i < 8; ++i) {
            float d = values[i] - mean;
            r[i] = d * d;
        }
        i = 8;
        while (i < n - 7) {
            int j;
            for (j = 0; j < 8; ++j) {
                float d = values[i + j] - mean;
                r[j] = r[j] + d * d;
            }
            i += 8;
        }
        res = ((r[0] + r[1]) + (r[2] + r[3]))
            + ((r[4] + r[5]) + (r[6] + r[7]));
        while (i < n) {
            float d = values[i] - mean;
            res = res + d * d;
            ++i;
        }
        var = res / (float)n;
    }
    return sqrtf(var);
}

void hc_quantize_1bit(const float *values, int n, float *out, float *scale_a)
{
    float sum;
    float mu;
    int i;
    if (scale_a != NULL) {
        *scale_a = 0.0f;
    }
    if (values == NULL || out == NULL || n <= 0) {
        return;
    }
    sum = psum_abs_rec(values, 0, n);
    mu = sum / (float)n;
    if (!(mu > 1e-12f)) {
        for (i = 0; i < n; ++i) {
            out[i] = 0.0f;
        }
        return;
    }
    for (i = 0; i < n; ++i) {
        out[i] = (values[i] >= 0.0f) ? mu : -mu;
    }
    if (scale_a != NULL) {
        *scale_a = mu;
    }
}

typedef struct {
    double c1;
    double c2;
    float err;
    float thresh;
    float c1f;
    float c2f;
} hc_lloyd_candidate;

static float psum_sq_dual_rec(
    const float *a,
    int off,
    int n,
    float threshold,
    float c1f,
    float c2f)
{
    int i;
    float res;
    if (n <= 0) {
        return 0.0f;
    }
    if (n < 8) {
        float v = absf32(a[off]);
        float q = (v <= threshold) ? c1f : c2f;
        float d = v - q;
        res = d * d;
        for (i = 1; i < n; ++i) {
            v = absf32(a[off + i]);
            q = (v <= threshold) ? c1f : c2f;
            d = v - q;
            res = res + d * d;
        }
        return res;
    }
    if (n <= 128) {
        float r[8];
        for (i = 0; i < 8; ++i) {
            float v = absf32(a[off + i]);
            float q = (v <= threshold) ? c1f : c2f;
            float d = v - q;
            r[i] = d * d;
        }
        i = 8;
        while (i < n - 7) {
            int j;
            for (j = 0; j < 8; ++j) {
                float v = absf32(a[off + i + j]);
                float q = (v <= threshold) ? c1f : c2f;
                float d = v - q;
                r[j] = r[j] + d * d;
            }
            i += 8;
        }
        res = ((r[0] + r[1]) + (r[2] + r[3]))
            + ((r[4] + r[5]) + (r[6] + r[7]));
        while (i < n) {
            float v = absf32(a[off + i]);
            float q = (v <= threshold) ? c1f : c2f;
            float d = v - q;
            res = res + d * d;
            ++i;
        }
        return res;
    }
    {
        int n2 = n / 2;
        float left;
        float right;
        n2 -= n2 % 8;
        left = psum_sq_dual_rec(a, off, n2, threshold, c1f, c2f);
        right = psum_sq_dual_rec(a, off + n2, n - n2, threshold, c1f, c2f);
        return left + right;
    }
}

static hc_lloyd_candidate lloyd_one_step(
    const float *vals,
    int n,
    double c1_init,
    double c2_init)
{
    hc_lloyd_candidate out;
    double thresh0;
    double thresh1;
    float thresh0f;
    float thresh1f;
    double c1;
    double c2;
    double tmp;
    if (c1_init > c2_init) {
        tmp = c1_init;
        c1_init = c2_init;
        c2_init = tmp;
    }
    thresh0 = 0.5 * (c1_init + c2_init);
    thresh0f = (float)thresh0;
    c1 = mean_abs_where_double(vals, n, thresh0f, 1, c1_init);
    c2 = mean_abs_where_double(vals, n, thresh0f, 0, c2_init);
    if (c1 > c2) {
        tmp = c1;
        c1 = c2;
        c2 = tmp;
    }
    thresh1 = 0.5 * (c1 + c2);
    thresh1f = (float)thresh1;
    out.c1 = c1;
    out.c2 = c2;
    out.thresh = thresh1f;
    out.c1f = (float)c1;
    out.c2f = (float)c2;
    out.err = psum_sq_dual_rec(vals, 0, n, thresh1f, out.c1f, out.c2f);
    return out;
}

void hc_quantize_2bit(
    const float *values,
    int n,
    float *out,
    float *scale_a,
    float *scale_b)
{
    int i;
    float max_a;
    float mean_a;
    float std_a;
    hc_lloyd_candidate a;
    hc_lloyd_candidate b;
    hc_lloyd_candidate chosen;
    if (scale_a != NULL) {
        *scale_a = 0.0f;
    }
    if (scale_b != NULL) {
        *scale_b = 0.0f;
    }
    if (values == NULL || out == NULL || n <= 0) {
        return;
    }
    max_a = absf32(values[0]);
    for (i = 1; i < n; ++i) {
        float v = absf32(values[i]);
        if (v > max_a) {
            max_a = v;
        }
    }
    if (!(max_a > 1e-12f)) {
        for (i = 0; i < n; ++i) {
            out[i] = 0.0f;
        }
        return;
    }
    mean_a = (float)(psum_abs_rec(values, 0, n) / (float)n);
    std_a = hc_std_abs_f32(values, n);
    {
        double mean_d = (double)mean_a;
        double max_d = (double)max_a;
        double std_d = (double)std_a;
        double c1b = 0.5 * mean_d;
        double c2b;
        if (c1b < 1e-12) {
            c1b = 1e-12;
        }
        c2b = mean_d + 1.5 * std_d;
        if (c2b > max_d) {
            c2b = max_d;
        }
        a = lloyd_one_step(values, n, 0.25 * max_d, 0.75 * max_d);
        b = lloyd_one_step(values, n, c1b, c2b);
    }
    chosen = (a.err <= b.err) ? a : b;
    for (i = 0; i < n; ++i) {
        float v = absf32(values[i]);
        float q = (v <= chosen.thresh) ? chosen.c1f : chosen.c2f;
        if (values[i] >= 0.0f) {
            out[i] = q;
        } else {
            out[i] = -q;
        }
    }
    if (scale_a != NULL) {
        *scale_a = chosen.c1f;
    }
    if (scale_b != NULL) {
        *scale_b = chosen.c2f;
    }
}

static float quickselect_f32(float *a, int n, int k)
{
    int lo = 0;
    int hi = n - 1;
    while (lo < hi) {
        float pivot = a[lo + (hi - lo) / 2];
        int i = lo;
        int j = hi;
        while (i <= j) {
            while (a[i] < pivot) {
                ++i;
            }
            while (a[j] > pivot) {
                --j;
            }
            if (i <= j) {
                float tmp = a[i];
                a[i] = a[j];
                a[j] = tmp;
                ++i;
                --j;
            }
        }
        if (k <= j) {
            hi = j;
        } else if (k >= i) {
            lo = i;
        } else {
            break;
        }
    }
    return a[k];
}

void hc_quantize_4bit(
    const float *values,
    int n,
    double clip_percentile,
    float *out,
    float *scale_a)
{
    int i;
    float max_abs = 0.0f;
    float clip_a;
    double step_d;
    float step_f;
    if (scale_a != NULL) {
        *scale_a = 0.0f;
    }
    if (values == NULL || out == NULL || n <= 0) {
        return;
    }
    for (i = 0; i < n; ++i) {
        float v = absf32(values[i]);
        if (i == 0 || v > max_abs) {
            max_abs = v;
        }
    }
    if (!(max_abs > 1e-12f)) {
        for (i = 0; i < n; ++i) {
            out[i] = 0.0f;
        }
        return;
    }
    if (clip_percentile < 100.0 && n > 1) {
        int nth = (int)((1.0 - clip_percentile / 100.0) * (double)n);
        if (nth < 1) {
            nth = 1;
        }
        if (nth > n) {
            nth = n;
        }
        for (i = 0; i < n; ++i) {
            out[i] = absf32(values[i]);
        }
        clip_a = quickselect_f32(out, n, n - nth);
    } else {
        clip_a = max_abs;
    }
    if (!(clip_a > 1e-12f)) {
        for (i = 0; i < n; ++i) {
            out[i] = 0.0f;
        }
        return;
    }
    step_d = (double)clip_a / 7.0;
    step_f = (float)step_d;
    for (i = 0; i < n; ++i) {
        float v = values[i];
        float clipped;
        float q;
        if (v > clip_a) {
            clipped = clip_a;
        } else if (v < -clip_a) {
            clipped = -clip_a;
        } else {
            clipped = v;
        }
        q = rintf(clipped / step_f);
        out[i] = q * step_f;
    }
    if (scale_a != NULL) {
        *scale_a = clip_a;
    }
}

static int idx_better(const float *values, uint16_t a, uint16_t b)
{
    uint32_t aa = hc_float_abs_u32(values[a]);
    uint32_t bb = hc_float_abs_u32(values[b]);
    if (aa != bb) {
        return aa > bb;
    }
    return a < b;
}

static int idx_worse(const float *values, uint16_t a, uint16_t b)
{
    return idx_better(values, b, a);
}

static void heap_sift_down(
    const float *values,
    uint16_t *heap,
    int root,
    int size)
{
    for (;;) {
        int left = 2 * root + 1;
        int right = left + 1;
        int worst = root;
        if (left < size && idx_worse(values, heap[left], heap[worst])) {
            worst = left;
        }
        if (right < size && idx_worse(values, heap[right], heap[worst])) {
            worst = right;
        }
        if (worst == root) {
            break;
        }
        {
            uint16_t tmp = heap[root];
            heap[root] = heap[worst];
            heap[worst] = tmp;
        }
        root = worst;
    }
}

int hc_topk_desc_indices(
    const float *values,
    int d,
    int k,
    uint16_t *out_indices)
{
    int size;
    int i;
    int root;
    if (values == NULL || out_indices == NULL || d <= 0 || k <= 0) {
        return 0;
    }
    if (k > d) {
        k = d;
    }
    size = k;
    for (i = 0; i < size; ++i) {
        out_indices[i] = (uint16_t)i;
    }
    for (root = size / 2 - 1; root >= 0; --root) {
        heap_sift_down(values, out_indices, root, size);
    }
    for (i = size; i < d; ++i) {
        if (idx_better(values, (uint16_t)i, out_indices[0])) {
            out_indices[0] = (uint16_t)i;
            heap_sift_down(values, out_indices, 0, size);
        }
    }
    for (i = size - 1; i > 0; --i) {
        uint16_t tmp = out_indices[0];
        out_indices[0] = out_indices[i];
        out_indices[i] = tmp;
        heap_sift_down(values, out_indices, 0, i);
    }
    return size;
}

void hc_sort_indices_ascending(uint16_t *indices, int n)
{
    int i;
    if (indices == NULL || n <= 1) {
        return;
    }
    for (i = n / 2 - 1; i >= 0; --i) {
        int root = i;
        for (;;) {
            int left = 2 * root + 1;
            int right = left + 1;
            int largest = root;
            if (left < n && indices[left] > indices[largest]) {
                largest = left;
            }
            if (right < n && indices[right] > indices[largest]) {
                largest = right;
            }
            if (largest == root) {
                break;
            }
            {
                uint16_t tmp = indices[root];
                indices[root] = indices[largest];
                indices[largest] = tmp;
            }
            root = largest;
        }
    }
    for (i = n - 1; i > 0; --i) {
        int root = 0;
        uint16_t tmp = indices[0];
        indices[0] = indices[i];
        indices[i] = tmp;
        for (;;) {
            int left = 2 * root + 1;
            int right = left + 1;
            int largest = root;
            if (left < i && indices[left] > indices[largest]) {
                largest = left;
            }
            if (right < i && indices[right] > indices[largest]) {
                largest = right;
            }
            if (largest == root) {
                break;
            }
            {
                uint16_t t2 = indices[root];
                indices[root] = indices[largest];
                indices[largest] = t2;
            }
            root = largest;
        }
    }
}

int hc_golomb_rice_param_p(int k, int d)
{
    double ratio;
    int p;
    if (k <= 0 || d <= 0) {
        return 0;
    }
    ratio = (0.69 * (double)d) / (double)k;
    if (ratio < 1.0) {
        ratio = 1.0;
    }
    p = (int)floor(log2(ratio));
    if (p < 0) {
        p = 0;
    }
    return p;
}

uint64_t hc_golomb_rice_index_bits(
    const uint16_t *sorted_indices,
    int k,
    int d)
{
    int p;
    int j;
    uint64_t total = 0;
    uint32_t prev = 0;
    if (sorted_indices == NULL || k <= 0 || k >= d) {
        return 0u;
    }
    p = hc_golomb_rice_param_p(k, d);
    for (j = 0; j < k; ++j) {
        uint32_t idx = (uint32_t)sorted_indices[j];
        uint32_t delta = (j == 0) ? idx : (idx - prev - 1u);
        total += (uint64_t)(delta >> p);
        prev = idx;
    }
    total += (uint64_t)k * (uint64_t)(p + 1);
    return total;
}

int hc_golomb_rice_encode(
    const uint16_t *sorted_indices,
    int k,
    int d,
    uint8_t *out,
    size_t out_capacity,
    uint64_t *out_bits)
{
    int p;
    int j;
    uint64_t bitpos = 0;
    uint32_t prev = 0;
    uint64_t needed;
    if (out_bits != NULL) {
        *out_bits = 0u;
    }
    if (sorted_indices == NULL || out == NULL || k <= 0 || k >= d) {
        return HC_ERR_ARGUMENT;
    }
    p = hc_golomb_rice_param_p(k, d);
    needed = (hc_golomb_rice_index_bits(sorted_indices, k, d) + 7u) / 8u;
    if (needed > out_capacity) {
        return HC_ERR_NOMEM;
    }
    if (needed > 0u) {
        memset(out, 0, (size_t)needed);
    }
    for (j = 0; j < k; ++j) {
        uint32_t idx = (uint32_t)sorted_indices[j];
        uint32_t delta = (j == 0) ? idx : (idx - prev - 1u);
        uint32_t q = delta >> p;
        uint32_t r = delta & (((uint32_t)1u << p) - 1u);
        uint32_t c;
        for (c = 0; c < q; ++c) {
            out[bitpos >> 3] |= (uint8_t)(1u << (7u - (bitpos & 7u)));
            ++bitpos;
        }
        ++bitpos; /* terminating zero bit already initialized */
        for (c = 0; c < (uint32_t)p; ++c) {
            uint32_t shift = (uint32_t)p - 1u - c;
            if (((r >> shift) & 1u) != 0u) {
                out[bitpos >> 3] |= (uint8_t)(1u << (7u - (bitpos & 7u)));
            }
            ++bitpos;
        }
        prev = idx;
    }
    if (out_bits != NULL) {
        *out_bits = bitpos;
    }
    return HC_OK;
}

int hc_golomb_rice_decode(
    const uint8_t *data,
    size_t data_bits,
    int k,
    int d,
    uint16_t *out_indices,
    uint64_t *out_consumed_bits)
{
    int p;
    int j;
    size_t bitpos = 0;
    uint32_t prev = 0;
    if (out_consumed_bits != NULL) {
        *out_consumed_bits = 0u;
    }
    if (k <= 0) {
        return HC_OK;
    }
    if (out_indices == NULL || d <= 0 || k > d) {
        return HC_ERR_ARGUMENT;
    }
    if (k >= d) {
        uint32_t i;
        for (i = 0; i < (uint32_t)d; ++i) {
            out_indices[i] = (uint16_t)i;
        }
        return HC_OK;
    }
    if (data == NULL) {
        return HC_ERR_TRUNCATED;
    }
    p = hc_golomb_rice_param_p(k, d);
    for (j = 0; j < k; ++j) {
        uint64_t q = 0;
        uint64_t r = 0;
        uint64_t delta;
        uint64_t idx;
        int b;
        for (;;) {
            if (bitpos >= data_bits) {
                return HC_ERR_TRUNCATED;
            }
            b = (data[bitpos >> 3] >> (7u - (bitpos & 7u))) & 1;
            ++bitpos;
            if (b == 0) {
                break;
            }
            ++q;
        }
        if ((size_t)p > data_bits - bitpos) {
            return HC_ERR_TRUNCATED;
        }
        for (b = 0; b < p; ++b) {
            int bit = (data[bitpos >> 3] >> (7u - (bitpos & 7u))) & 1;
            ++bitpos;
            r = (r << 1) | (uint64_t)bit;
        }
        if (q > ((uint64_t)1u << 32)) {
            return HC_ERR_INVALID;
        }
        delta = (q << p) | r;
        if (j == 0) {
            idx = delta;
        } else {
            idx = (uint64_t)prev + 1u + delta;
        }
        if (idx >= (uint64_t)d) {
            return HC_ERR_INVALID;
        }
        if (j > 0 && idx <= (uint64_t)prev) {
            return HC_ERR_INVALID;
        }
        out_indices[j] = (uint16_t)idx;
        prev = (uint32_t)idx;
    }
    if (out_consumed_bits != NULL) {
        *out_consumed_bits = (uint64_t)bitpos;
    }
    return HC_OK;
}
