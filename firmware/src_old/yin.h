// YIN pitch estimator (de Cheveigné & Kawahara, 2002) — portable C, no Pico deps.
// Used as the classical on-device baseline; also compiled natively for unit tests.
#pragma once
#include <stdbool.h>

typedef struct {
    float f0_hz;        // estimated fundamental (valid if voiced)
    float cmnd;         // CMND value at the chosen lag (lower = more periodic)
    float confidence;   // 1 - cmnd, clamped to [0, 1]
    bool  voiced;       // true if a dip below the threshold was found
} yin_result_t;

// Work buffer must hold at least yin_work_size(fs, fmin) floats.
int  yin_work_size(float fs, float fmin);

// x: n samples. Requires n > tau_max = ceil(fs / fmin).
void yin_estimate(const float *x, int n, float fs, float fmin, float fmax,
                  float threshold, float *work, yin_result_t *out);

// Frame energy in dBFS (full scale = 1.0).
float frame_dbfs(const float *x, int n);
