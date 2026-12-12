#include "mic.h"
#include "config.h"
#include "hardware/pio.h"
#include "hardware/dma.h"
#include "i2s_in.pio.h"

#define RING_SAMPLES   1024u                      // power of two
#define RING_BYTES     (RING_SAMPLES * 4u)
#define RING_LOG2      12                         // log2(RING_BYTES)

static uint32_t ring[RING_SAMPLES] __attribute__((aligned(RING_BYTES)));
static int      dma_ch;
static uint32_t read_idx;                         // index of next sample to read
static uint32_t overruns;

void mic_init(void) {
    PIO pio = pio0;
    uint sm = pio_claim_unused_sm(pio, true);
    uint offset = pio_add_program(pio, &i2s_in_program);
    i2s_in_program_init(pio, sm, offset, MIC_PIN_SD, MIC_PIN_BCLK, SAMPLE_RATE_HZ);

    dma_ch = dma_claim_unused_channel(true);
    dma_channel_config c = dma_channel_get_default_config(dma_ch);
    channel_config_set_transfer_data_size(&c, DMA_SIZE_32);
    channel_config_set_read_increment(&c, false);
    channel_config_set_write_increment(&c, true);
    channel_config_set_ring(&c, true /*write*/, RING_LOG2);
    channel_config_set_dreq(&c, pio_get_dreq(pio, sm, false));
    dma_channel_configure(dma_ch, &c, ring, &pio->rxf[sm],
                          dma_encode_endless_transfer_count(), true);

    read_idx = 0;
    pio_sm_set_enabled(pio, sm, true);
}

static inline uint32_t write_idx(void) {
    uint32_t addr = dma_hw->ch[dma_ch].write_addr;
    return ((addr - (uint32_t)ring) >> 2) & (RING_SAMPLES - 1);
}

size_t mic_available(void) {
    return (write_idx() - read_idx) & (RING_SAMPLES - 1);
}

uint32_t mic_overruns(void) { return overruns; }

void mic_read(float *dst_f32, int16_t *dst_i16, size_t n) {
    // If we are within one hop of wrapping, the writer has lapped us: count it.
    if (mic_available() > RING_SAMPLES - HOP_SAMPLES) overruns++;

    const float scale = 1.0f / 2147483648.0f;     // 2^31: 24-bit sample is left-justified
    const int gain_shift = MIC_STREAM_GAIN_DB / 6;
    for (size_t i = 0; i < n; i++) {
        int32_t s = (int32_t)ring[read_idx];
        read_idx = (read_idx + 1) & (RING_SAMPLES - 1);
        if (dst_f32) dst_f32[i] = (float)s * scale;
        if (dst_i16) {
            int32_t v = s >> (16 - gain_shift);   // 24-bit -> int16 with gain
            if (v > 32767) v = 32767;
            if (v < -32768) v = -32768;
            dst_i16[i] = (int16_t)v;
        }
    }
}
