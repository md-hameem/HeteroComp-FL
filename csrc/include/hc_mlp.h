#ifndef HC_MLP_H
#define HC_MLP_H

#include <stdint.h>

#include "hc_arena.h"
#include "hc_codec.h"

typedef struct {
    int in_dim;
    int h1;
    int h2;
    int out_dim;
    int batch;
} hc_mlp_shape;

int hc_mlp_param_count(const hc_mlp_shape *shape);

/*
 * Cross-entropy loss (mean over batch) and flat parameter gradient matching
 * PyTorch float32 Linear-ReLU-Linear-ReLU-Linear + CrossEntropyLoss(mean).
 * Parameter flat order: W0[h1*in], b0[h1], W1[h2*h1], b1[h2],
 * W2[out*h2], b2[out].
 */
int hc_mlp_loss_and_grad(
    const hc_mlp_shape *shape,
    const float *x,      /* [batch, in_dim] */
    const int64_t *y,    /* [batch] */
    const float *w_flat, /* [param_count] */
    float *grad_out,     /* [param_count], fully overwritten */
    hc_arena *scratch,
    float *loss_out);

/* Standard PyTorch-style SGD with caller-supplied momentum buffer. */
int hc_sgd_step(
    float *w,
    const float *grad,
    float *momentum_buffer,
    int n,
    float lr,
    float momentum,
    float weight_decay);

#endif /* HC_MLP_H */
