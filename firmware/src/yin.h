// YIN pitch estimator (de Cheveigné & Kawahara, 2002) — portable C, no Pico deps.
// Used as the classical on-device baseline, and its CMND curve is the input
// feature for the neural pitch model. Also compiled natively for unit tests.
#pragma once
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float f0_hz;        // estimated fundamental (valid if voiced)
    float cmnd;         // CMND value at the chosen lag (lower = more periodic)
    float confidence;   // 1 - cmnd, clamped to [0, 1]
    bool  voiced;       // true if a dip below the threshold was found
} yin_result_t;

// Lag range for a frame of n samples: tau_min..tau_max searched, top = tau_max + 1 computed.
typedef struct { int tau_min, tau_max, top, W; } yin_lags_t;
yin_lags_t yin_lags(int n, float fs, float fmin, float fmax);

// Work buffer must hold at least yin_work_size(fs, fmin) floats.
int  yin_work_size(float fs, float fmin);

// Step 2, two ways. Both fill d[0..top] with the difference function d(tau).
//   direct: O(top * W) multiply-adds (the original baseline, ~3.6 ms on the Pico)
//   fft   : cross-correlation with a 1024-point FFT, O(N log N). Needs n <= 512.
void yin_diff_direct(const float *x, int n, yin_lags_t L, float *d);
void yin_diff_fft(const float *x, int n, yin_lags_t L, float *d);

// Step 3 in place: d -> cumulative mean normalised difference (CMND).
void yin_cmnd(float *d, yin_lags_t L);

// Steps 4-5 on a CMND curve: threshold dip search + parabolic interpolation.
void yin_pick(const float *cmnd, yin_lags_t L, float fs, float threshold, yin_result_t *out);

// Parabolic refinement of the CMND minimum nearest to a period guess (used by the NN hybrid).
// Searches lags within +-frac of tau_guess; returns the refined frequency in Hz.
float yin_refine_near(const float *cmnd, yin_lags_t L, float fs, float tau_guess, float frac);

// Convenience wrapper: steps 2-5. use_fft selects the step-2 implementation.
void yin_estimate_ex(const float *x, int n, float fs, float fmin, float fmax,
                     float threshold, bool use_fft, float *work, yin_result_t *out);

// Original API (direct difference function).
void yin_estimate(const float *x, int n, float fs, float fmin, float fmax,
                  float threshold, float *work, yin_result_t *out);

// Frame energy in dBFS (full scale = 1.0).
float frame_dbfs(const float *x, int n);

#ifdef __cplusplus
}
#endif
