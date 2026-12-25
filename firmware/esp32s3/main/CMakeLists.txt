idf_component_register(
    SRCS
        "app_main.c"
        "wifi_tcp_client.c"
        "bench_runner.c"
        "bench_core.c"
        "${CMAKE_CURRENT_LIST_DIR}/../../../csrc/src/hc_arena.c"
        "${CMAKE_CURRENT_LIST_DIR}/../../../csrc/src/hc_codec.c"
        "${CMAKE_CURRENT_LIST_DIR}/../../../csrc/src/hc_controller.c"
        "${CMAKE_CURRENT_LIST_DIR}/../../../csrc/src/hc_mlp.c"
        "${CMAKE_CURRENT_LIST_DIR}/../../../csrc/src/hc_wire.c"
    INCLUDE_DIRS
        "."
        "${CMAKE_CURRENT_LIST_DIR}/../../../csrc/include"
    REQUIRES
        driver
        esp_wifi
        esp_event
        esp_netif
        lwip
        nvs_flash
        esp_timer
        esp_system
        heap
)

# Keep the frozen C11 golden-parity arithmetic flags for the shared csrc core.
target_compile_options(${COMPONENT_LIB} PRIVATE
    -O2
    -fno-fast-math
    -ffp-contract=off
)
