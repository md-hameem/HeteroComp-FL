#include "wifi_tcp_client.h"

#include <errno.h>
#include <stdio.h>
#include <string.h>
#include <sys/time.h>

#include "esp_err.h"
#include "esp_event.h"
#include "esp_log.h"
#include "esp_netif.h"
#include "esp_wifi.h"
#include "esp_wifi_default.h"
#include "freertos/FreeRTOS.h"
#include "freertos/event_groups.h"
#include "freertos/task.h"
#include "lwip/netdb.h"
#include "lwip/sockets.h"

static const char *TAG = "HC_WIFI_TCP";

#define HC_WIFI_CONNECTED_BIT BIT0
#define HC_WIFI_FAIL_BIT BIT1
#define HC_WIFI_MAX_RETRY 20

static EventGroupHandle_t s_wifi_event_group;
static int s_wifi_retry_num;

static void wifi_event_handler(
    void *arg,
    esp_event_base_t event_base,
    int32_t event_id,
    void *event_data)
{
    (void)arg;
    (void)event_data;
    if (event_base == WIFI_EVENT && event_id == WIFI_EVENT_STA_START) {
        esp_wifi_connect();
    } else if (event_base == WIFI_EVENT &&
               event_id == WIFI_EVENT_STA_DISCONNECTED) {
        if (s_wifi_retry_num < HC_WIFI_MAX_RETRY) {
            esp_wifi_connect();
            ++s_wifi_retry_num;
            ESP_LOGW(TAG, "STA disconnected, retry %d/%d",
                     s_wifi_retry_num, HC_WIFI_MAX_RETRY);
        } else {
            xEventGroupSetBits(s_wifi_event_group, HC_WIFI_FAIL_BIT);
        }
    } else if (event_base == IP_EVENT && event_id == IP_EVENT_STA_GOT_IP) {
        s_wifi_retry_num = 0;
        xEventGroupSetBits(s_wifi_event_group, HC_WIFI_CONNECTED_BIT);
    }
}

int hc_wifi_sta_connect(const char *ssid, const char *password, int timeout_ms)
{
    EventBits_t bits;
    wifi_init_config_t init_cfg = WIFI_INIT_CONFIG_DEFAULT();
    wifi_config_t wifi_config;
    esp_err_t err;

    if (ssid == NULL || password == NULL) {
        return -1;
    }
    s_wifi_event_group = xEventGroupCreate();
    if (s_wifi_event_group == NULL) {
        return -1;
    }
    s_wifi_retry_num = 0;

    err = esp_netif_init();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_netif_init failed: %s", esp_err_to_name(err));
        return -1;
    }
    err = esp_event_loop_create_default();
    if (err != ESP_OK && err != ESP_ERR_INVALID_STATE) {
        ESP_LOGE(TAG, "esp_event_loop_create_default failed: %s", esp_err_to_name(err));
        return -1;
    }
    if (esp_netif_create_default_wifi_sta() == NULL) {
        ESP_LOGE(TAG, "failed to create default Wi-Fi STA netif");
        return -1;
    }
    err = esp_wifi_init(&init_cfg);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_wifi_init failed: %s", esp_err_to_name(err));
        return -1;
    }
    err = esp_event_handler_instance_register(
        WIFI_EVENT, ESP_EVENT_ANY_ID, &wifi_event_handler, NULL, NULL);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "register wifi event handler failed: %s", esp_err_to_name(err));
        return -1;
    }
    err = esp_event_handler_instance_register(
        IP_EVENT, IP_EVENT_STA_GOT_IP, &wifi_event_handler, NULL, NULL);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "register ip event handler failed: %s", esp_err_to_name(err));
        return -1;
    }

    memset(&wifi_config, 0, sizeof(wifi_config));
    strncpy((char *)wifi_config.sta.ssid, ssid,
            sizeof(wifi_config.sta.ssid) - 1u);
    strncpy((char *)wifi_config.sta.password, password,
            sizeof(wifi_config.sta.password) - 1u);
    wifi_config.sta.threshold.authmode = (password[0] == '\0')
        ? WIFI_AUTH_OPEN : WIFI_AUTH_WPA_WPA2_PSK;
    if (password[0] == '\0') {
        wifi_config.sta.threshold.authmode = WIFI_AUTH_OPEN;
    }

    err = esp_wifi_set_mode(WIFI_MODE_STA);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_wifi_set_mode failed: %s", esp_err_to_name(err));
        return -1;
    }
    err = esp_wifi_set_config(WIFI_IF_STA, &wifi_config);
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_wifi_set_config failed: %s", esp_err_to_name(err));
        return -1;
    }
    err = esp_wifi_start();
    if (err != ESP_OK) {
        ESP_LOGE(TAG, "esp_wifi_start failed: %s", esp_err_to_name(err));
        return -1;
    }

    bits = xEventGroupWaitBits(
        s_wifi_event_group,
        HC_WIFI_CONNECTED_BIT | HC_WIFI_FAIL_BIT,
        pdFALSE,
        pdFALSE,
        pdMS_TO_TICKS((uint32_t)(timeout_ms > 0 ? timeout_ms : 30000)));
    if ((bits & HC_WIFI_CONNECTED_BIT) != 0) {
        ESP_LOGI(TAG, "Wi-Fi STA connected to SSID '%s'", ssid);
        return 0;
    }
    ESP_LOGE(TAG, "Wi-Fi STA connect failed/timeout");
    return -1;
}

int hc_tcp_client_connect(const char *host, uint16_t port, int timeout_ms)
{
    struct addrinfo hints;
    struct addrinfo *res = NULL;
    struct addrinfo *it;
    char port_str[16];
    int fd = -1;
    int one = 1;
    struct timeval tv;

    if (host == NULL) {
        return -1;
    }
    memset(&hints, 0, sizeof(hints));
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    snprintf(port_str, sizeof(port_str), "%u", (unsigned)port);
    if (getaddrinfo(host, port_str, &hints, &res) != 0 || res == NULL) {
        ESP_LOGE(TAG, "getaddrinfo(%s:%s) failed", host, port_str);
        return -1;
    }
    for (it = res; it != NULL; it = it->ai_next) {
        fd = socket(it->ai_family, it->ai_socktype, it->ai_protocol);
        if (fd < 0) {
            continue;
        }
        if (setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one)) != 0) {
            ESP_LOGW(TAG, "setsockopt TCP_NODELAY failed");
        }
        {
            int timeout = timeout_ms > 0 ? timeout_ms : 5000;
            tv.tv_sec = (time_t)(timeout / 1000);
            tv.tv_usec = (timeout % 1000) * 1000;
        }
        (void)setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
        (void)setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
        if (connect(fd, it->ai_addr, it->ai_addrlen) == 0) {
            ESP_LOGI(TAG, "TCP connected to %s:%u (TCP_NODELAY)", host, (unsigned)port);
            break;
        }
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}

static int send_all(int fd, const uint8_t *data, size_t len)
{
    size_t sent = 0u;
    while (sent < len) {
        int n = send(fd, data + sent, len - sent, 0);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            return HC_TCP_ERR;
        }
        if (n == 0) {
            return HC_TCP_CLOSED;
        }
        sent += (size_t)n;
    }
    return HC_TCP_OK;
}

int hc_tcp_send_frame(int fd, const uint8_t *frame, uint32_t len)
{
    uint8_t prefix[4];
    int rc;
    if (fd < 0 || frame == NULL || len == 0u ||
        len > HC_TCP_MAX_ENVELOPE_BYTES) {
        return HC_TCP_ERR;
    }
    prefix[0] = (uint8_t)((len >> 24) & 0xFFu);
    prefix[1] = (uint8_t)((len >> 16) & 0xFFu);
    prefix[2] = (uint8_t)((len >> 8) & 0xFFu);
    prefix[3] = (uint8_t)(len & 0xFFu);
    rc = send_all(fd, prefix, sizeof(prefix));
    if (rc != HC_TCP_OK) {
        return rc;
    }
    return send_all(fd, frame, (size_t)len);
}

static int set_recv_timeout(int fd, int timeout_ms)
{
    struct timeval tv;
    int ms = timeout_ms > 0 ? timeout_ms : 1;
    tv.tv_sec = (time_t)(ms / 1000);
    tv.tv_usec = (ms % 1000) * 1000;
    return setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
}

static int recv_exact(int fd, uint8_t *buf, size_t n, int timeout_ms)
{
    size_t got = 0u;
    if (set_recv_timeout(fd, timeout_ms) != 0) {
        return HC_TCP_ERR;
    }
    while (got < n) {
        int r = recv(fd, buf + got, n - got, 0);
        if (r < 0) {
            if (errno == EINTR) {
                continue;
            }
            if (errno == EAGAIN || errno == EWOULDBLOCK ||
                errno == ETIMEDOUT) {
                return HC_TCP_TIMEOUT;
            }
            return HC_TCP_ERR;
        }
        if (r == 0) {
            return HC_TCP_CLOSED;
        }
        got += (size_t)r;
    }
    return HC_TCP_OK;
}

int hc_tcp_recv_frame(
    int fd,
    uint8_t *buf,
    size_t cap,
    uint32_t *out_len,
    int timeout_ms)
{
    uint8_t prefix[4];
    uint32_t len;
    int rc;

    if (out_len != NULL) {
        *out_len = 0u;
    }
    if (fd < 0 || buf == NULL || out_len == NULL) {
        return HC_TCP_ERR;
    }
    rc = recv_exact(fd, prefix, sizeof(prefix), timeout_ms);
    if (rc != HC_TCP_OK) {
        return rc;
    }
    len = ((uint32_t)prefix[0] << 24)
        | ((uint32_t)prefix[1] << 16)
        | ((uint32_t)prefix[2] << 8)
        | (uint32_t)prefix[3];
    if (len == 0u || len > cap || len > HC_TCP_MAX_ENVELOPE_BYTES) {
        ESP_LOGE(TAG, "invalid TCP frame length %u (cap=%u)",
                 (unsigned)len, (unsigned)cap);
        return HC_TCP_ERR;
    }
    rc = recv_exact(fd, buf, (size_t)len, timeout_ms);
    if (rc != HC_TCP_OK) {
        return rc;
    }
    *out_len = len;
    return HC_TCP_OK;
}

void hc_tcp_client_close(int fd)
{
    if (fd >= 0) {
        close(fd);
    }
}
