#include "hc_arena.h"

#include <stdint.h>

void hc_arena_init(hc_arena *arena, void *memory, size_t capacity)
{
    if (arena == NULL) {
        return;
    }
    arena->base = (uint8_t *)memory;
    arena->capacity = (memory != NULL) ? capacity : 0u;
    arena->used = 0u;
    arena->peak = 0u;
}

void hc_arena_reset(hc_arena *arena)
{
    if (arena == NULL) {
        return;
    }
    arena->used = 0u;
}

size_t hc_arena_mark(const hc_arena *arena)
{
    if (arena == NULL) {
        return 0u;
    }
    return arena->used;
}

int hc_arena_restore(hc_arena *arena, size_t mark)
{
    if (arena == NULL || mark > arena->used || mark > arena->capacity) {
        return HC_ARENA_ERR;
    }
    arena->used = mark;
    return HC_ARENA_OK;
}

void *hc_arena_alloc(hc_arena *arena, size_t bytes, size_t alignment)
{
    size_t align;
    uintptr_t base_addr;
    uintptr_t current;
    uintptr_t aligned;
    size_t offset;
    size_t end;

    if (arena == NULL || arena->base == NULL) {
        return NULL;
    }
    if (bytes == 0u) {
        bytes = 1u;
    }
    align = (alignment == 0u) ? 1u : alignment;
    if ((align & (align - 1u)) != 0u) {
        return NULL;
    }
    base_addr = (uintptr_t)arena->base;
    current = base_addr + (uintptr_t)arena->used;
    aligned = (current + (uintptr_t)align - 1u) & ~((uintptr_t)align - 1u);
    if (aligned < current) {
        return NULL;
    }
    offset = (size_t)(aligned - base_addr);
    if (offset > arena->capacity || bytes > arena->capacity - offset) {
        return NULL;
    }
    end = offset + bytes;
    arena->used = end;
    if (end > arena->peak) {
        arena->peak = end;
    }
    return (void *)(aligned);
}
