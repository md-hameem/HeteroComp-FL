#ifndef WIFI_TCP_CLIENT_H
#define WIFI_TCP_CLIENT_H

#include <stddef.h>
#include <stdint.h>

/* 24-byte outer envelope header + max FP32 downlink payload (UCIHarMLP d=19238) + margin. */
#define HC_TCP_MAX_ENVELOPE_BYTES (24u + 19238u * 4u + 64u)

#define HC_TCP_OK 0
#define HC_TCP_ERR (-1)
#define HC_TCP_TIMEOUT (-2)
#define HC_TCP_CLOSED (-3)

int hc_wifi_sta_connect(const char *ssid, const char *password, int timeout_ms);
int hc_tcp_client_connect(const char *host, uint16_t port, int timeout_ms);
int hc_tcp_send_frame(int fd, const uint8_t *frame, uint32_t len);
int hc_tcp_recv_frame(
    int fd,
    uint8_t *buf,
    size_t cap,
    uint32_t *out_len,
    int timeout_ms);
void hc_tcp_client_close(int fd);

#endif /* WIFI_TCP_CLIENT_H */
