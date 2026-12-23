#ifndef HC_ARENA_H
#define HC_ARENA_H

#include <stddef.h>
#include <stdint.h>

/* Maximum frozen model/controller dimensions for Stage P1 host parity. */
#define HC_MAX_D 19238u
#define HC_MAX_K_SPARSE 4810u
#define HC_MAX_BATCH 32u
#define HC_GR_SCRATCH_BYTES 4096u

/*
 * Caller-supplied static memory budgets (bytes).
 *
 * internal_arena (SRAM-class):
 *   w + grad + bounded activations + bitmap (ceil(d/8) = 2405 B at d=19238)
 *   + Top-k heap (uint16_t indices) + wire scratch. Static budget is 180 KiB
 *   and the C parity test reports the actual high-water mark, asserted <= budget.
 *
 * psram_arena (PSRAM-class):
 *   w_ref (max d float32) + ef_residual (max d float32) + one Edge-IIoT
 *   local shard (20,000 x 46 float32 features).
 */
#define HC_INTERNAL_ARENA_BYTES (180u * 1024u)
#define HC_PSRAM_WREF_BYTES (HC_MAX_D * sizeof(float))
#define HC_PSRAM_EF_RESIDUAL_BYTES (HC_MAX_D * sizeof(float))
#define HC_PSRAM_SHARD_ROWS 20000u
#define HC_PSRAM_SHARD_FEATURES 46u
#define HC_PSRAM_SHARD_BYTES \
    (HC_PSRAM_SHARD_ROWS * HC_PSRAM_SHARD_FEATURES * sizeof(float))
#define HC_PSRAM_ARENA_BYTES \
    (HC_PSRAM_WREF_BYTES + HC_PSRAM_EF_RESIDUAL_BYTES + HC_PSRAM_SHARD_BYTES)

typedef struct {
    uint8_t *base;
    size_t capacity;
    size_t used;
    size_t peak;
} hc_arena;

#define HC_ARENA_OK 0
#define HC_ARENA_ERR (-1)

void hc_arena_init(hc_arena *arena, void *memory, size_t capacity);
void hc_arena_reset(hc_arena *arena);
size_t hc_arena_mark(const hc_arena *arena);
int hc_arena_restore(hc_arena *arena, size_t mark);
void *hc_arena_alloc(hc_arena *arena, size_t bytes, size_t alignment);

#endif /* HC_ARENA_H */
