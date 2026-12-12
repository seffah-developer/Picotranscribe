// Native check: FFT difference function vs direct, and YIN estimates with each.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include "yin.h"
#define N 512
static float frand(void) { return (float)rand() / RAND_MAX * 2.0f - 1.0f; }
int main(void) {
    float x[N], d1[512], d2[512];
    yin_lags_t L = yin_lags(N, 16000.f, 70.f, 2200.f);
    double worst_rel = 0, worst_cents = 0; int mism_voiced = 0, n = 0;
    srand(1);
    for (int trial = 0; trial < 2000; trial++) {
        float f = 70.f * powf(2200.f / 70.f, (float)rand() / RAND_MAX);
        float amp = powf(10.f, -(float)(rand() % 50) / 20.f) * 0.5f;   // 0 .. -50 dB
        float noise = amp * powf(10.f, -(float)(rand() % 40) / 20.f);   // SNR 0..40 dB
        float ph = frand() * 3.14f, dc = frand() * 0.01f;
        for (int i = 0; i < N; i++)
            x[i] = dc + amp * (sinf(2 * 3.14159265f * f * i / 16000.f + ph) + 0.3f * sinf(4 * 3.14159265f * f * i / 16000.f))
                   + noise * frand();
        yin_diff_direct(x, N, L, d1);
        yin_diff_fft(x, N, L, d2);
        double e0 = 0; for (int j = 0; j < L.W; j++) e0 += (double)x[j] * x[j];
        for (int t = 1; t <= L.top; t++) {
            double rel = fabs(d1[t] - d2[t]) / (2 * e0 + 1e-30);
            if (rel > worst_rel) worst_rel = rel;
        }
        yin_result_t a, b;
        yin_cmnd(d1, L); yin_cmnd(d2, L);
        yin_pick(d1, L, 16000.f, 0.15f, &a);
        yin_pick(d2, L, 16000.f, 0.15f, &b);
        if (a.voiced != b.voiced) mism_voiced++;
        else if (a.voiced) { double c = fabs(1200 * log2(a.f0_hz / b.f0_hz)); if (c > worst_cents) worst_cents = c; n++; }
    }
    printf("worst |d_fft - d_direct| / (2*E0): %.2e\n", worst_rel);
    printf("voiced decisions differing: %d of 2000\n", mism_voiced);
    printf("worst pitch difference over %d voiced frames: %.4f cents\n", n, worst_cents);
    int ok = worst_rel < 1e-4 && mism_voiced <= 4 && worst_cents < 1.0;
    printf("%s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
