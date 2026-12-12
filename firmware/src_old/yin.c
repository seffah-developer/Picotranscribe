#include "yin.h"
#include <math.h>

int yin_work_size(float fs, float fmin) {
    return (int)ceilf(fs / fmin) + 2;            // lags 0 .. tau_max+1
}

float frame_dbfs(const float *x, int n) {
    float acc = 0.0f;
    for (int i = 0; i < n; i++) acc += x[i] * x[i];
    float rms = sqrtf(acc / (float)n);
    return 20.0f * log10f(rms + 1e-12f);
}

void yin_estimate(const float *x, int n, float fs, float fmin, float fmax,
                  float threshold, float *d, yin_result_t *out) {
    int tau_min = (int)floorf(fs / fmax);
    int tau_max = (int)ceilf(fs / fmin);
    if (tau_min < 2) tau_min = 2;
    if (tau_max > n / 2) tau_max = n / 2;        // keep the integration window >= half the frame
    int top = tau_max + 1;                       // one extra lag for the local-min walk
    int W = n - top;                             // integration window length

    // Step 2: difference function d(tau), tau = 1 .. top
    d[0] = 0.0f;
    for (int tau = 1; tau <= top; tau++) {
        float acc = 0.0f;
        const float *b = x + tau;
        for (int j = 0; j < W; j++) {
            float diff = x[j] - b[j];
            acc += diff * diff;
        }
        d[tau] = acc;
    }

    // Step 3: cumulative mean normalised difference (in place)
    d[0] = 1.0f;
    float running = 0.0f;
    for (int tau = 1; tau <= top; tau++) {
        running += d[tau];
        d[tau] = (running > 0.0f) ? d[tau] * (float)tau / running : 1.0f;
    }

    // Step 4: absolute threshold — first dip below threshold, then walk to its local minimum
    int best = -1;
    for (int tau = tau_min; tau <= tau_max; tau++) {
        if (d[tau] < threshold) {
            while (tau + 1 <= top && d[tau + 1] < d[tau]) tau++;
            best = tau;
            break;
        }
    }
    bool voiced = true;
    if (best < 0) {                              // no dip: global minimum, flagged unvoiced
        voiced = false;
        best = tau_min;
        for (int tau = tau_min + 1; tau <= tau_max; tau++)
            if (d[tau] < d[best]) best = tau;
    }

    // Step 5: parabolic interpolation around the chosen lag
    float tau_f = (float)best;
    if (best > 1 && best < top) {
        float s0 = d[best - 1], s1 = d[best], s2 = d[best + 1];
        float denom = s0 - 2.0f * s1 + s2;
        if (fabsf(denom) > 1e-12f) tau_f += 0.5f * (s0 - s2) / denom;
    }

    out->f0_hz = fs / tau_f;
    out->cmnd = d[best];
    float conf = 1.0f - d[best];
    out->confidence = conf < 0.0f ? 0.0f : (conf > 1.0f ? 1.0f : conf);
    out->voiced = voiced;
}
