// Native harness: firmware front-end (yin.c) + firmware NN runner (nn_pitch.cpp, TFLite Micro)
// on frames read from stdin. Output per frame: dbfs f0_hz f0_nn_hz confidence voiced
#include <cstdio>
extern "C" {
#include "yin.h"
}
#include "nn_pitch.h"
int main() {
    if (!nn_init()) { fprintf(stderr, "nn_init failed\n"); return 1; }
    fprintf(stderr, "arena used %d bytes, model %d bytes\n", nn_arena_used(), nn_model_bytes());
    float x[512], d[512];
    yin_lags_t L = yin_lags(512, 16000.f, 70.f, 2200.f);
    while (fread(x, sizeof(float), 512, stdin) == 512) {
        float db = frame_dbfs(x, 512);
        yin_diff_fft(x, 512, L, d);
        yin_cmnd(d, L);
        nn_result_t r;
        if (!nn_estimate(d, db, L, 16000.f, &r)) { fprintf(stderr, "invoke failed\n"); return 1; }
        printf("%.3f %.5f %.5f %.5f %d\n", db, r.f0_hz, r.f0_nn_hz, r.confidence, r.voiced ? 1 : 0);
    }
    return 0;
}
