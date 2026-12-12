// Exact-pitch test tones on an MCP48x2 SPI DAC, generated entirely by DMA
// (no CPU or interrupts while playing, so tones don't disturb timing measurements).
#pragma once
#include <stdbool.h>

void  dac_init(void);
// Start a continuous sine near freq_hz. Returns the exact frequency actually
// generated (table length x DAC rate), which is the ground truth for evaluation.
float dac_tone_start(float freq_hz);
// Same, at level_db (<= 0) relative to the normal tone level, for controlled-SNR tests.
float dac_tone_start_level(float freq_hz, float level_db);
void  dac_tone_stop(void);
bool  dac_tone_playing(void);
float dac_sample_rate(void);
