cmake_minimum_required(VERSION 3.13)

set(PICO_BOARD pico2_w CACHE STRING "Board type")   # RP2350, Arm cores by default
include(pico_sdk_import.cmake)

project(picotranscribe C CXX ASM)
set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
pico_sdk_init()

# TensorFlow Lite Micro for RP2350 (vendored copy of raspberrypi/pico-tflmicro, see lib/README)
set(PICO_TFLMICRO_PATH ${CMAKE_CURRENT_LIST_DIR}/lib/pico-tflmicro)
include(cmake/pico_tflmicro.cmake)

add_executable(picotranscribe
    src/main.c
    src/mic.c
    src/yin.c
    src/dac_tone.c
    src/ssd1306.c
    src/display.c
    src/ina219.c
    src/nn_pitch.cpp
    src/nn_model_data.c
)
pico_generate_pio_header(picotranscribe ${CMAKE_CURRENT_LIST_DIR}/src/i2s_in.pio)
target_include_directories(picotranscribe PRIVATE src)
target_compile_options(picotranscribe PRIVATE -O2 -Wall -Wextra -Wno-unused-parameter
    $<$<COMPILE_LANGUAGE:CXX>:-fno-rtti -fno-exceptions -fno-threadsafe-statics>)

target_link_libraries(picotranscribe
    pico_stdlib
    pico_multicore
    hardware_pio
    hardware_dma
    hardware_spi
    hardware_i2c
    pico-tflmicro
)

pico_enable_stdio_usb(picotranscribe 1)
pico_enable_stdio_uart(picotranscribe 0)
pico_set_binary_type(picotranscribe copy_to_ram)
pico_add_extra_outputs(picotranscribe)   # .uf2 / .bin / .map / .dis
