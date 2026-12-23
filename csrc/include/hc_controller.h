#ifndef HC_CONTROLLER_H
#define HC_CONTROLLER_H

#include <stdint.h>

#include "hc_arena.h"

typedef struct {
    int valid_update;
    char arm_name[16];
    int k;
    int bit_width;
    uint32_t wire_bits;
    int guard_triggered;
    float scale_a;
    float scale_b;
    float alpha_guard;
    uint8_t reason_byte; /* 0 when valid_update */
    int selected_count;
} hc_controller_result;

#define HC_MAX_SPARSE_BITS 8
#define HC_MAX_SPARSE_RATIOS 8

typedef struct {
    double lambda_rd;
    double delta_min;
    int sparse_bits[HC_MAX_SPARSE_BITS];
    int n_sparse_bits;
    double sparse_ratios[HC_MAX_SPARSE_RATIOS];
    int n_sparse_ratios;
    double clipping_percentile;
    double staleness_decay;
    uint8_t infeasible_reason;
} hc_controller_params;

/*
 * Deterministic C11 port of UnifiedRDController.compress for finite float32
 * inputs. ``scratch`` is reset to its entry mark on return. Outputs are
 * caller-supplied buffers:
 *   out_compressed[d], out_next_residual[d] (may alias residual),
 *   out_selected[max k] when a sparse arm wins.
 */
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
    hc_controller_result *out_result);

#endif /* HC_CONTROLLER_H */
