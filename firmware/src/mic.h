// INMP441 capture via PIO + endless DMA into a ring buffer.
#pragma once
#include <stdint.h>
#include <stddef.h>

void     mic_init(void);
// Number of new samples waiting in the ring buffer.
size_t   mic_available(void);
// Copy n samples out of the ring (n <= mic_available()), as floats in [-1, 1)
// (24-bit full scale) and, optionally, as gained int16 for USB streaming.
void     mic_read(float *dst_f32, int16_t *dst_i16, size_t n);
// Times the reader fell more than a whole ring behind (samples lost).
uint32_t mic_overruns(void);
