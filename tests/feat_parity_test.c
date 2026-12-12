// Prints the C CMND curve (FFT path) for frames read from stdin, for comparison with train/features.py.
#include <stdio.h>
#include "yin.h"
int main(void) {
    float x[512], d[512];
    yin_lags_t L = yin_lags(512, 16000.f, 70.f, 2200.f);
    while (fread(x, sizeof(float), 512, stdin) == 512) {
        yin_diff_fft(x, 512, L, d);
        yin_cmnd(d, L);
        fwrite(d, sizeof(float), L.top + 1, stdout);
    }
    return 0;
}
