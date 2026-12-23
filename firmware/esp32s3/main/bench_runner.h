#ifndef BENCH_RUNNER_H
#define BENCH_RUNNER_H

#include <stdint.h>

#include "bench_core.h"
#include "hc_arena.h"

typedef struct {
    hc_arena internal;
    hc_arena psram;
    hc_bench_dataset dataset;
    const char *host;
    uint16_t port;
} hc_bench_worker_args;

void hc_bench_log_heap_stats(const char *tag);
void hc_bench_worker_task(void *arg);

#endif /* BENCH_RUNNER_H */
