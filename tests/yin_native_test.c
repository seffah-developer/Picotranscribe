// Native (desktop) harness for firmware/src/yin.c.
// Reads frames of float32 samples from stdin (WIN per frame) and prints
// "f0 cmnd voiced" per frame. Used by test_yin_equivalence.py.
#include <stdio.h>
#include "yin.h"

#define WIN 512

int main(void) {
    float x[WIN], work[512];
    yin_result_t r;
    while (fread(x, sizeof(float), WIN, stdin) == WIN) {
        yin_estimate(x, WIN, 16000.0f, 70.0f, 2200.0f, 0.15f, work, &r);
        printf("%.5f %.6f %d\n", r.f0_hz, r.cmnd, r.voiced ? 1 : 0);
    }
    return 0;
}
