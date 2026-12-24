/*
 * Stage P3 host loopback TCP client.
 *
 * Compiles with the same portable bench_core.c + csrc/ C11 core used by the
 * ESP32-S3 firmware and drives the Wi-Fi/TCP HIL server over 127.0.0.1 for
 * deterministic host E2E verification (ACK, injected NACK, bad CRC, replay,
 * EF commit/decay, WIRE/ACK envelope framing).
 */
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#define _POSIX_C_SOURCE 200809L
#include <arpa/inet.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>
#endif

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bench_core.h"
#include "hc_arena.h"

#ifdef _WIN32
typedef SOCKET hc_sock_t;
#define HC_INVALID_SOCK INVALID_SOCKET
#else
typedef int hc_sock_t;
#define HC_INVALID_SOCK (-1)
#endif

#define HC_HOST_ACK_CAP 512u

static int64_t now_us(void)
{
#ifdef _WIN32
    LARGE_INTEGER freq;
    LARGE_INTEGER counter;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&counter);
    return (int64_t)((counter.QuadPart * 1000000LL) / freq.QuadPart);
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000LL + (int64_t)(ts.tv_nsec / 1000L);
#endif
}

static int send_all(hc_sock_t sock, const uint8_t *data, size_t len)
{
    size_t sent = 0u;
    while (sent < len) {
#ifdef _WIN32
        int n = send(sock, (const char *)(data + sent), (int)(len - sent), 0);
#else
        ssize_t n = send(sock, data + sent, len - sent, 0);
#endif
        if (n <= 0) {
#ifndef _WIN32
            if (n < 0 && errno == EINTR) {
                continue;
            }
#endif
            return -1;
        }
        sent += (size_t)n;
    }
    return 0;
}

static int send_frame(hc_sock_t sock, const uint8_t *frame, uint32_t len)
{
    uint8_t prefix[4];
    prefix[0] = (uint8_t)((len >> 24) & 0xFFu);
    prefix[1] = (uint8_t)((len >> 16) & 0xFFu);
    prefix[2] = (uint8_t)((len >> 8) & 0xFFu);
    prefix[3] = (uint8_t)(len & 0xFFu);
    if (send_all(sock, prefix, sizeof(prefix)) != 0) {
        return -1;
    }
    return send_all(sock, frame, (size_t)len);
}

/* Returns 0 on success, -1 on timeout, -2 on clean EOF, -3 on error. */
static int recv_exact(hc_sock_t sock, uint8_t *buf, size_t n)
{
    size_t got = 0u;
    while (got < n) {
#ifdef _WIN32
        int r = recv(sock, (char *)(buf + got), (int)(n - got), 0);
#else
        ssize_t r = recv(sock, buf + got, n - got, 0);
#endif
        if (r > 0) {
            got += (size_t)r;
            continue;
        }
        if (r == 0) {
            return -2;
        }
#ifdef _WIN32
        {
            int err = WSAGetLastError();
            if (err == WSAETIMEDOUT || err == WSAEWOULDBLOCK) {
                return -1;
            }
        }
#else
        if (errno == EINTR) {
            continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK || errno == ETIMEDOUT) {
            return -1;
        }
#endif
        return -3;
    }
    return 0;
}

static int recv_frame(
    hc_sock_t sock,
    uint8_t *buf,
    size_t cap,
    uint32_t *out_len)
{
    uint8_t prefix[4];
    uint32_t len;
    int rc = recv_exact(sock, prefix, sizeof(prefix));
    if (rc != 0) {
        return rc;
    }
    len = ((uint32_t)prefix[0] << 24)
        | ((uint32_t)prefix[1] << 16)
        | ((uint32_t)prefix[2] << 8)
        | (uint32_t)prefix[3];
    if (len == 0u || (size_t)len > cap) {
        return -3;
    }
    rc = recv_exact(sock, buf, (size_t)len);
    if (rc != 0) {
        return rc;
    }
    *out_len = len;
    return 0;
}

static hc_sock_t connect_tcp(const char *host, uint16_t port, int timeout_ms)
{
    struct addrinfo hints;
    struct addrinfo *res = NULL;
    struct addrinfo *it;
    char port_str[16];
    hc_sock_t sock = HC_INVALID_SOCK;
    int one = 1;
#ifndef _WIN32
    struct timeval tv;
#endif

#ifdef _WIN32
    WSADATA wsa;
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        return HC_INVALID_SOCK;
    }
#endif
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    snprintf(port_str, sizeof(port_str), "%u", (unsigned)port);
    if (getaddrinfo(host, port_str, &hints, &res) != 0 || res == NULL) {
        return HC_INVALID_SOCK;
    }
    for (it = res; it != NULL; it = it->ai_next) {
        sock = socket(it->ai_family, it->ai_socktype, it->ai_protocol);
        if (sock == HC_INVALID_SOCK) {
            continue;
        }
#ifdef _WIN32
        (void)setsockopt(
            sock, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof(one));
#else
        (void)setsockopt(
            sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#endif
#ifdef _WIN32
        {
            DWORD io_timeout_ms = (DWORD)timeout_ms;
            (void)setsockopt(
                sock, SOL_SOCKET, SO_RCVTIMEO,
                (const char *)&io_timeout_ms, sizeof(io_timeout_ms));
            (void)setsockopt(
                sock, SOL_SOCKET, SO_SNDTIMEO,
                (const char *)&io_timeout_ms, sizeof(io_timeout_ms));
        }
#else
        tv.tv_sec = (time_t)(timeout_ms / 1000);
        tv.tv_usec = (suseconds_t)((timeout_ms % 1000) * 1000);
        (void)setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO,
                         &tv, sizeof(tv));
        (void)setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO,
                         &tv, sizeof(tv));
#endif
        if (connect(sock, it->ai_addr, it->ai_addrlen) == 0) {
            break;
        }
#ifdef _WIN32
        closesocket(sock);
#else
        close(sock);
#endif
        sock = HC_INVALID_SOCK;
    }
    freeaddrinfo(res);
    return sock;
}

static void close_tcp(hc_sock_t sock)
{
    if (sock == HC_INVALID_SOCK) {
        return;
    }
#ifdef _WIN32
    closesocket(sock);
    WSACleanup();
#else
    close(sock);
#endif
}

static const char *ack_name(uint8_t ack_type)
{
    if (ack_type == HC_MSG_ACCEPT) {
        return "ACCEPT";
    }
    if (ack_type == HC_MSG_REJECT) {
        return "REJECT";
    }
    if (ack_type == HC_MSG_NO_UPDATE) {
        return "NO_UPDATE";
    }
    return "TIMEOUT";
}

static int parse_u32(const char *text, uint32_t *out)
{
    char *end = NULL;
    unsigned long value;
    if (text == NULL || out == NULL || text[0] == '\0') {
        return -1;
    }
    value = strtoul(text, &end, 10);
    if (end == NULL || *end != '\0' || value > 0xFFFFFFFFul) {
        return -1;
    }
    *out = (uint32_t)value;
    return 0;
}

int main(int argc, char **argv)
{
    const char *host = "127.0.0.1";
    uint32_t port = 9000u;
    uint32_t max_rounds = 0u;
    uint32_t replay_round = 0u;
    uint32_t bad_crc_round = 0u;
    uint32_t timeout_ms = 30000u;
    const char *telemetry_path = NULL;
    FILE *telemetry_fp = NULL;
    hc_bench_dataset dataset = HC_BENCH_DATASET_UCI_HAR;
    void *internal_mem = NULL;
    void *psram_mem = NULL;
    hc_arena internal;
    hc_arena psram;
    hc_bench_context ctx;
    hc_sock_t sock = HC_INVALID_SOCK;
    uint32_t rounds_done = 0u;
    uint32_t replay_counter = 0u;
    int exit_code = 0;
    int i;
    int status;

    for (i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            host = argv[++i];
        } else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            if (parse_u32(argv[++i], &port) != 0 || port == 0u ||
                port > 65535u) {
                fprintf(stderr, "invalid --port\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--dataset") == 0 && i + 1 < argc) {
            const char *name = argv[++i];
            if (hc_bench_model_from_name(name, &dataset) != HC_OK) {
                fprintf(stderr, "invalid --dataset %s\n", name);
                return 2;
            }
        } else if (strcmp(argv[i], "--max-rounds") == 0 && i + 1 < argc) {
            if (parse_u32(argv[++i], &max_rounds) != 0) {
                fprintf(stderr, "invalid --max-rounds\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--replay-round") == 0 && i + 1 < argc) {
            if (parse_u32(argv[++i], &replay_round) != 0) {
                fprintf(stderr, "invalid --replay-round\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--bad-crc-round") == 0 && i + 1 < argc) {
            if (parse_u32(argv[++i], &bad_crc_round) != 0) {
                fprintf(stderr, "invalid --bad-crc-round\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--timeout-ms") == 0 && i + 1 < argc) {
            if (parse_u32(argv[++i], &timeout_ms) != 0 || timeout_ms == 0u) {
                fprintf(stderr, "invalid --timeout-ms\n");
                return 2;
            }
        } else if (strcmp(argv[i], "--telemetry-file") == 0 && i + 1 < argc) {
            telemetry_path = argv[++i];
        } else {
            fprintf(stderr, "unknown argument: %s\n", argv[i]);
            return 2;
        }
    }

    internal_mem = malloc(HC_INTERNAL_ARENA_BYTES);
    psram_mem = malloc(HC_PSRAM_ARENA_BYTES);
    if (internal_mem == NULL || psram_mem == NULL) {
        fprintf(stderr, "arena allocation failed\n");
        free(internal_mem);
        free(psram_mem);
        return 1;
    }
    hc_arena_init(&internal, internal_mem, HC_INTERNAL_ARENA_BYTES);
    hc_arena_init(&psram, psram_mem, HC_PSRAM_ARENA_BYTES);
    status = hc_bench_init_context(
        &ctx, &internal, &psram, dataset, 0u);
    if (status != HC_OK) {
        fprintf(stderr, "hc_bench_init_context failed: %d\n", status);
        free(internal_mem);
        free(psram_mem);
        return 1;
    }
    (void)hc_bench_fill_default_weights(&ctx, 0xC0FFEE01u);

    for (i = 0; i < 20 && sock == HC_INVALID_SOCK; ++i) {
        sock = connect_tcp(host, (uint16_t)port, (int)timeout_ms);
        if (sock == HC_INVALID_SOCK) {
#ifdef _WIN32
            Sleep(50);
#else
            struct timespec ts = { 0, 50000000L };
            nanosleep(&ts, NULL);
#endif
        }
    }
    if (sock == HC_INVALID_SOCK) {
        fprintf(stderr, "connect %s:%u failed\n", host, (unsigned)port);
        free(internal_mem);
        free(psram_mem);
        return 1;
    }
    if (telemetry_path != NULL) {
        telemetry_fp = fopen(telemetry_path, "w");
        if (telemetry_fp == NULL) {
            fprintf(stderr, "cannot open telemetry file %s\n", telemetry_path);
            close_tcp(sock);
            free(internal_mem);
            free(psram_mem);
            return 2;
        }
    }

    for (;;) {
        uint8_t ack_copy[HC_HOST_ACK_CAP];
        uint32_t rx_len = 0u;
        uint32_t ack_len = 0u;
        uint32_t tx_len = 0u;
        uint32_t round_id;
        uint32_t seed;
        const char *downlink_fmt = "unknown";
        const char *ack_str;
        uint8_t ack_type = 0u;
        uint8_t ack_reason = 0u;
        int ack_valid = 0;
        int bad_crc_injected = 0;
        int replay_attempted = 0;
        int replay_ack_same = 0;
        int replay_ack_valid = 0;
        int rc;
        int64_t t0;
        int64_t t1;
        int64_t t2;
        int64_t t3;
        int64_t t_tx0;
        int64_t t_tx1;
        double ack_rtt_ms;
        double ef_before;
        double ef_after;
        hc_bench_update_result compressed;
        hc_bench_update_result encoded;
        hc_bench_envelope_view downlink;

        if (max_rounds > 0u && rounds_done >= max_rounds) {
            break;
        }
        rc = recv_frame(
            sock,
            ctx.downlink_envelope,
            ctx.downlink_envelope_capacity,
            &rx_len);
        if (rc == -2) {
            break;
        }
        if (rc != 0) {
            fprintf(stderr, "downlink recv failed: %d\n", rc);
            exit_code = 1;
            break;
        }
        status = hc_bench_envelope_decode(
            ctx.downlink_envelope, (size_t)rx_len, &downlink);
        if (status != HC_OK || downlink.kind != HC_BENCH_KIND_MODEL) {
            fprintf(stderr, "bad downlink envelope status=%d kind=%u\n",
                    status, (unsigned)downlink.kind);
            exit_code = 1;
            break;
        }
        round_id = downlink.round_id;
        if (downlink.model_format == HC_BENCH_MODEL_FP32) {
            downlink_fmt = "fp32";
            status = hc_bench_load_fp32_weights(
                &ctx, downlink.payload, (size_t)downlink.payload_len);
        } else if (downlink.model_format == HC_BENCH_MODEL_INT8) {
            downlink_fmt = "int8";
            status = hc_bench_load_int8_weights(
                &ctx, downlink.payload, (size_t)downlink.payload_len);
        } else {
            status = HC_ERR_INVALID;
        }
        if (status != HC_OK) {
            fprintf(stderr, "downlink model load failed: %d\n", status);
            exit_code = 1;
            break;
        }

        ef_before = hc_bench_residual_norm(&ctx);
        hc_bench_set_round_budget(&ctx, downlink.flags, round_id);
        seed = (round_id * 0x9E3779B9u) ^ 0xA5A55A5Au;
        if (seed == 0u) {
            seed = round_id + 1u;
        }
        t0 = now_us();
        status = hc_bench_local_sgd(&ctx, seed);
        t1 = now_us();
        if (status != HC_OK) {
            fprintf(stderr, "local_sgd failed: %d\n", status);
            exit_code = 1;
            break;
        }
        status = hc_bench_compress(
            &ctx,
            round_id,
            0u,
            (uint32_t)ctx.model->shape.batch,
            &compressed);
        t2 = now_us();
        if (status != HC_OK) {
            fprintf(stderr, "compress failed: %d\n", status);
            exit_code = 1;
            break;
        }
        status = hc_bench_encode_update(&ctx, &compressed, &encoded);
        t3 = now_us();
        if (status != HC_OK) {
            fprintf(stderr, "encode failed: %d\n", status);
            exit_code = 1;
            break;
        }

        ++replay_counter;
        status = hc_bench_envelope_encode(
            ctx.tx_envelope,
            ctx.tx_envelope_capacity,
            HC_BENCH_KIND_WIRE,
            0u,
            (uint16_t)(ctx.active_budget_profile & 0x00FFu),
            round_id,
            replay_counter,
            ctx.wire_frame,
            encoded.frame_len,
            &tx_len);
        if (status != HC_OK) {
            fprintf(stderr, "tx envelope encode failed: %d\n", status);
            exit_code = 1;
            break;
        }
        if (bad_crc_round == round_id && tx_len > HC_BENCH_ENVELOPE_HEADER_BYTES) {
            size_t payload_bytes = (size_t)tx_len - HC_BENCH_ENVELOPE_HEADER_BYTES;
            size_t flip_at = HC_BENCH_ENVELOPE_HEADER_BYTES + payload_bytes / 2u;
            ctx.tx_envelope[flip_at] ^= 0x5Au;
            bad_crc_injected = 1;
        }

        t_tx0 = now_us();
        if (send_frame(sock, ctx.tx_envelope, tx_len) != 0) {
            fprintf(stderr, "uplink send failed\n");
            exit_code = 1;
            break;
        }
        rc = recv_frame(sock, ctx.ack_envelope, ctx.ack_envelope_capacity, &ack_len);
        t_tx1 = now_us();
        ack_rtt_ms = (double)(t_tx1 - t_tx0) / 1000.0;
        if (rc != 0) {
            ack_type = 0u;
            ack_reason = 0u;
            ack_valid = 0;
            (void)hc_bench_apply_ack(&ctx, &encoded, ack_type);
            ef_after = hc_bench_residual_norm(&ctx);
            {
                char line[2048];
                int line_len = snprintf(
                    line, sizeof(line),
                    "{\"event\":\"round\",\"dataset\":\"%s\","
                    "\"round\":%" PRIu32 ",\"client_id\":0,"
                    "\"downlink_format\":\"%s\",\"downlink_bytes\":%" PRIu32 ","
                    "\"tx_replay_counter\":%" PRIu32 ","
                    "\"local_steps\":%u,\"batch_size\":%u,"
                    "\"train_ms\":%.3f,\"ctrl_ms\":%.3f,\"encode_ms\":%.3f,"
                    "\"ack_rtt_ms\":%.3f,"
                    "\"wire_bytes\":%" PRIu32 ",\"wire_bits\":%" PRIu32 ","
                    "\"budget_profile\":\"%s\",\"local_budget_bits\":%" PRIu32 ","
                    "\"arm\":\"%s\",\"arm_id\":%u,\"k\":%d,\"b\":%d,"
                    "\"ack\":\"TIMEOUT\",\"ack_reason\":0,\"ack_valid\":0,"
                    "\"bad_crc_injected\":%d,\"replay_attempted\":0,"
                    "\"replay_ack_same\":0,\"replay_ack_valid\":0,"
                    "\"ef_norm_before\":%.9f,\"ef_norm_after\":%.9f,"
                    "\"free_internal_min_b\":0,\"largest_internal_block_b\":0,"
                    "\"free_psram_min_b\":0,\"stack_high_water_b\":0,"
                    "\"idf_version\":\"host_loopback_c11_core\","
                    "\"chip_model\":\"host_loopback_c11_core\"}\n",
                    ctx.model->name, round_id, downlink_fmt,
                    downlink.payload_len, replay_counter,
                    (unsigned)HC_BENCH_LOCAL_STEPS,
                    (unsigned)HC_BENCH_BATCH_SIZE,
                    (double)(t1 - t0) / 1000.0,
                    (double)(t2 - t1) / 1000.0,
                    (double)(t3 - t2) / 1000.0,
                    ack_rtt_ms,
                    encoded.frame_len, encoded.wire_bits,
                    hc_bench_profile_name(ctx.active_budget_profile),
                    ctx.total_bit_budget,
                    encoded.arm_name, (unsigned)encoded.arm_id,
                    encoded.k, encoded.bit_width,
                    bad_crc_injected, ef_before, ef_after);
                if (line_len > 0) {
                    fputs(line, stdout);
                    if (telemetry_fp != NULL) {
                        fputs(line, telemetry_fp);
                        fflush(telemetry_fp);
                    }
                }
            }
            fflush(stdout);
            exit_code = 1;
            break;
        }
        memcpy(ack_copy, ctx.ack_envelope, (size_t)ack_len);
        status = hc_bench_decode_ack_frame(
            ctx.ack_envelope, (size_t)ack_len, round_id, 0u,
            &ack_type, &ack_reason);
        if (status != HC_OK) {
            ack_type = HC_MSG_REJECT;
            ack_reason = 0u;
            ack_valid = 0;
        } else {
            ack_valid = 1;
        }
        ack_str = ack_name(ack_valid ? ack_type : HC_MSG_REJECT);

        if (!bad_crc_injected && replay_round == round_id) {
            uint32_t ack2_len = 0u;
            uint8_t replay_type = 0u;
            uint8_t replay_reason = 0u;
            replay_attempted = 1;
            if (send_frame(sock, ctx.tx_envelope, tx_len) == 0 &&
                recv_frame(sock, ctx.ack_envelope, ctx.ack_envelope_capacity,
                           &ack2_len) == 0) {
                replay_ack_same = (ack2_len == ack_len &&
                    memcmp(ctx.ack_envelope, ack_copy, (size_t)ack_len) == 0)
                    ? 1 : 0;
                if (hc_bench_decode_ack_frame(
                        ctx.ack_envelope, (size_t)ack2_len, round_id, 0u,
                        &replay_type, &replay_reason) == HC_OK) {
                    replay_ack_valid = 1;
                }
            }
        }

        status = hc_bench_apply_ack(&ctx, &encoded, ack_type);
        if (status != HC_OK) {
            fprintf(stderr, "apply_ack failed: %d\n", status);
            exit_code = 1;
            break;
        }
        ef_after = hc_bench_residual_norm(&ctx);
        {
            char line[2048];
            int line_len = snprintf(
                line, sizeof(line),
                "{\"event\":\"round\",\"dataset\":\"%s\","
                "\"round\":%" PRIu32 ",\"client_id\":0,"
                "\"downlink_format\":\"%s\",\"downlink_bytes\":%" PRIu32 ","
                "\"tx_replay_counter\":%" PRIu32 ","
                "\"local_steps\":%u,\"batch_size\":%u,"
                "\"train_ms\":%.3f,\"ctrl_ms\":%.3f,\"encode_ms\":%.3f,"
                "\"ack_rtt_ms\":%.3f,"
                "\"wire_bytes\":%" PRIu32 ",\"wire_bits\":%" PRIu32 ","
                "\"budget_profile\":\"%s\",\"local_budget_bits\":%" PRIu32 ","
                "\"arm\":\"%s\",\"arm_id\":%u,\"k\":%d,\"b\":%d,"
                "\"ack\":\"%s\",\"ack_reason\":%u,\"ack_valid\":%d,"
                "\"bad_crc_injected\":%d,\"replay_attempted\":%d,"
                "\"replay_ack_same\":%d,\"replay_ack_valid\":%d,"
                "\"ef_norm_before\":%.9f,\"ef_norm_after\":%.9f,"
                "\"free_internal_min_b\":0,\"largest_internal_block_b\":0,"
                "\"free_psram_min_b\":0,\"stack_high_water_b\":0,"
                "\"idf_version\":\"host_loopback_c11_core\","
                "\"chip_model\":\"host_loopback_c11_core\"}\n",
                ctx.model->name, round_id, downlink_fmt, downlink.payload_len,
                replay_counter,
                (unsigned)HC_BENCH_LOCAL_STEPS,
                (unsigned)HC_BENCH_BATCH_SIZE,
                (double)(t1 - t0) / 1000.0,
                (double)(t2 - t1) / 1000.0,
                (double)(t3 - t2) / 1000.0,
                ack_rtt_ms,
                encoded.frame_len, encoded.wire_bits,
                hc_bench_profile_name(ctx.active_budget_profile),
                ctx.total_bit_budget,
                encoded.arm_name, (unsigned)encoded.arm_id,
                encoded.k, encoded.bit_width,
                ack_str, (unsigned)ack_reason, ack_valid,
                bad_crc_injected, replay_attempted,
                replay_ack_same, replay_ack_valid,
                ef_before, ef_after);
            if (line_len > 0) {
                fputs(line, stdout);
                if (telemetry_fp != NULL) {
                    fputs(line, telemetry_fp);
                    fflush(telemetry_fp);
                }
            }
        }
        fflush(stdout);
        ++rounds_done;
    }

    printf("{\"event\":\"done\",\"dataset\":\"%s\","
           "\"rounds_done\":%" PRIu32 ",\"ef_norm_final\":%.9f,"
           "\"local_steps\":%u,\"batch_size\":%u,"
           "\"idf_version\":\"host_loopback_c11_core\","
           "\"chip_model\":\"host_loopback_c11_core\"}\n",
           ctx.model->name, rounds_done, hc_bench_residual_norm(&ctx),
           (unsigned)HC_BENCH_LOCAL_STEPS,
           (unsigned)HC_BENCH_BATCH_SIZE);
    fflush(stdout);
    if (telemetry_fp != NULL) {
        fclose(telemetry_fp);
    }
    close_tcp(sock);
    free(internal_mem);
    free(psram_mem);
    return exit_code;
}
