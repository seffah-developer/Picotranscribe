#include "dac_tone.h"
#include "config.h"
#include <math.h>
#include "hardware/spi.h"
#include "hardware/dma.h"
#include "hardware/gpio.h"
#include "hardware/clocks.h"

#define TBL_MIN 1024
#define TBL_MAX 2048

static uint16_t tbl[TBL_MAX];
static const uint16_t *tbl_ptr = tbl;
static int  data_ch, ctrl_ch, pace_timer;
static dma_channel_config data_cfg;
static float dac_fs;
static bool playing;

// MCP48x2 command word: channel A, gain 1x, active, data left-aligned in bits 11..0
static inline uint16_t dac_word(uint32_t code) {
    return (uint16_t)((0u << 15) | (1u << 13) | (1u << 12) | ((code << (12 - DAC_BITS)) & 0x0FFFu));
}

static void write_midscale(void) {
    uint16_t w = dac_word(1u << (DAC_BITS - 1));
    spi_write16_blocking(DAC_SPI, &w, 1);
}

void dac_init(void) {
    spi_init(DAC_SPI, DAC_SPI_HZ);
    spi_set_format(DAC_SPI, 16, SPI_CPOL_0, SPI_CPHA_0, SPI_MSB_FIRST);
    gpio_set_function(DAC_PIN_SCK, GPIO_FUNC_SPI);
    gpio_set_function(DAC_PIN_MOSI, GPIO_FUNC_SPI);
    gpio_set_function(DAC_PIN_CS, GPIO_FUNC_SPI);   // hardware CS pulses high between words -> latches DAC
#if DAC_PIN_LDAC >= 0
    gpio_init(DAC_PIN_LDAC);
    gpio_set_dir(DAC_PIN_LDAC, GPIO_OUT);
    gpio_put(DAC_PIN_LDAC, 0);                       // LDAC low: output updates on CS rising edge
#endif
    gpio_init(PIN_TONE_SYNC);
    gpio_set_dir(PIN_TONE_SYNC, GPIO_OUT);
    gpio_put(PIN_TONE_SYNC, 0);

    // DMA pacing timer: clk_sys * 1 / Y ~= SAMPLE_RATE_HZ (exact at 150 MHz: Y = 9375)
    uint32_t clk = clock_get_hz(clk_sys);
    uint32_t Y = (clk + SAMPLE_RATE_HZ / 2) / SAMPLE_RATE_HZ;
    if (Y > 0xFFFF) Y = 0xFFFF;
    pace_timer = dma_claim_unused_timer(true);
    dma_timer_set_fraction(pace_timer, 1, (uint16_t)Y);
    dac_fs = (float)clk / (float)Y;

    data_ch = dma_claim_unused_channel(true);
    ctrl_ch = dma_claim_unused_channel(true);
    write_midscale();
}

float dac_sample_rate(void) { return dac_fs; }
bool  dac_tone_playing(void) { return playing; }

float dac_tone_start(float freq_hz) { return dac_tone_start_level(freq_hz, 0.0f); }

float dac_tone_start_level(float freq_hz, float level_db) {
    if (playing) dac_tone_stop();
    if (level_db > 0.0f) level_db = 0.0f;

    // Pick a table length L holding k whole cycles so k*fs/L is as close to freq as possible.
    int best_L = TBL_MIN, best_k = 1;
    float best_err = 1e9f;
    for (int L = TBL_MIN; L <= TBL_MAX; L++) {
        int k = (int)lroundf(freq_hz * (float)L / dac_fs);
        if (k < 1) k = 1;
        float err = fabsf((float)k * dac_fs / (float)L - freq_hz);
        if (err < best_err) { best_err = err; best_L = L; best_k = k; }
    }
    float actual = (float)best_k * dac_fs / (float)best_L;

    const float mid = (float)(1u << (DAC_BITS - 1));
    const float amp = TONE_AMPLITUDE * (mid - 1.0f) * powf(10.0f, level_db / 20.0f);
    for (int i = 0; i < best_L; i++) {
        float s = sinf(2.0f * (float)M_PI * (float)best_k * (float)i / (float)best_L);
        tbl[i] = dac_word((uint32_t)lroundf(mid + amp * s));
    }

    // Data channel: table -> SPI DR, paced by the DMA timer, then chains to the control channel.
    data_cfg = dma_channel_get_default_config(data_ch);
    channel_config_set_transfer_data_size(&data_cfg, DMA_SIZE_16);
    channel_config_set_read_increment(&data_cfg, true);
    channel_config_set_write_increment(&data_cfg, false);
    channel_config_set_dreq(&data_cfg, dma_get_timer_dreq(pace_timer));
    channel_config_set_chain_to(&data_cfg, ctrl_ch);
    dma_channel_configure(data_ch, &data_cfg, &spi_get_hw(DAC_SPI)->dr, tbl, best_L, false);

    // Control channel: rewrites the data channel's read address and retriggers it (endless loop).
    dma_channel_config c = dma_channel_get_default_config(ctrl_ch);
    channel_config_set_transfer_data_size(&c, DMA_SIZE_32);
    channel_config_set_read_increment(&c, false);
    channel_config_set_write_increment(&c, false);
    dma_channel_configure(ctrl_ch, &c, &dma_hw->ch[data_ch].al3_read_addr_trig, &tbl_ptr, 1, false);

    gpio_put(PIN_TONE_SYNC, 1);
    dma_channel_start(data_ch);
    playing = true;
    return actual;
}

void dac_tone_stop(void) {
    if (!playing) return;
    channel_config_set_chain_to(&data_cfg, data_ch);   // break the loop before aborting
    dma_channel_set_config(data_ch, &data_cfg, false);
    dma_channel_abort(ctrl_ch);
    dma_channel_abort(data_ch);
    while (spi_is_busy(DAC_SPI)) tight_loop_contents();
    write_midscale();
    gpio_put(PIN_TONE_SYNC, 0);
    playing = false;
}
