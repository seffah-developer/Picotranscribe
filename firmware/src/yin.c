#include "yin.h"
#include <math.h>
#include <string.h>

int yin_work_size(float fs, float fmin) {
    return (int)ceilf(fs / fmin) + 2;            // lags 0 .. tau_max+1
}

float frame_dbfs(const float *x, int n) {
    float acc = 0.0f;
    for (int i = 0; i < n; i++) acc += x[i] * x[i];
    float rms = sqrtf(acc / (float)n);
    return 20.0f * log10f(rms + 1e-12f);
}

yin_lags_t yin_lags(int n, float fs, float fmin, float fmax) {
    yin_lags_t L;
    L.tau_min = (int)floorf(fs / fmax);
    L.tau_max = (int)ceilf(fs / fmin);
    if (L.tau_min < 2) L.tau_min = 2;
    if (L.tau_max > n / 2) L.tau_max = n / 2;    // keep the integration window >= half the frame
    L.top = L.tau_max + 1;                       // one extra lag for interpolation
    L.W = n - L.top;                             // integration window length
    return L;
}

// ---------------------------------------------------------------- step 2, direct
void yin_diff_direct(const float *x, int n, yin_lags_t L, float *d) {
    (void)n;
    d[0] = 0.0f;
    for (int tau = 1; tau <= L.top; tau++) {
        float acc = 0.0f;
        const float *b = x + tau;
        for (int j = 0; j < L.W; j++) {
            float diff = x[j] - b[j];
            acc += diff * diff;
        }
        d[tau] = acc;
    }
}

// ---------------------------------------------------------------- step 2, FFT
// d(tau) = E0 + E(tau) - 2 r(tau), with
//   E0     = sum_{j<W} x[j]^2
//   E(tau) = sum_{j<W} x[j+tau]^2          (prefix sums)
//   r(tau) = sum_{j<W} x[j] x[j+tau]       (cross-correlation via FFT)
// Two real signals are packed into one complex FFT, then one inverse FFT: 2 x 512-point.
// 512 points are enough: r(tau) only needs x[j + tau] with j < W and tau <= top, and
// W + top <= n = 512, so the circular correlation never wraps around.
#define NFFT 512
#define LOG2_NFFT 9
static float tw_re[NFFT / 2], tw_im[NFFT / 2];
static unsigned short bitrev[NFFT];
static int fft_ready;
static float zr[NFFT], zi[NFFT];

static void fft_init(void) {
    for (int k = 0; k < NFFT / 2; k++) {
        double a = -2.0 * M_PI * k / NFFT;
        tw_re[k] = (float)cos(a);
        tw_im[k] = (float)sin(a);
    }
    for (int i = 0; i < NFFT; i++) {
        unsigned r = 0;
        for (int b = 0; b < LOG2_NFFT; b++) if (i & (1 << b)) r |= 1u << (LOG2_NFFT - 1 - b);
        bitrev[i] = (unsigned short)r;
    }
    fft_ready = 1;
}

// In-place radix-2 complex FFT; inverse = 1 conjugates the twiddles (no 1/N scaling).
static void fft_c(float *re, float *im, int inverse) {
    for (int i = 0; i < NFFT; i++) {
        int j = bitrev[i];
        if (j > i) {
            float t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (int len = 2, step = NFFT / 2; len <= NFFT; len <<= 1, step >>= 1) {
        int half = len >> 1;
        for (int s = 0; s < NFFT; s += len) {
            for (int k = 0; k < half; k++) {
                float wr = tw_re[k * step];
                float wi = inverse ? -tw_im[k * step] : tw_im[k * step];
                int a = s + k, b = a + half;
                float xr = re[b] * wr - im[b] * wi;
                float xi = re[b] * wi + im[b] * wr;
                re[b] = re[a] - xr; im[b] = im[a] - xi;
                re[a] += xr;        im[a] += xi;
            }
        }
    }
}

void yin_diff_fft(const float *x, int n, yin_lags_t L, float *d) {
    if (n > NFFT || L.W + L.top > NFFT) { yin_diff_direct(x, n, L, d); return; }   // would wrap
    if (!fft_ready) fft_init();
    // z = a + i*x, where a = first W samples of x (zero padded), x = whole frame (zero padded)
    for (int j = 0; j < NFFT; j++) {
        zr[j] = (j < L.W) ? x[j] : 0.0f;
        zi[j] = (j < n) ? x[j] : 0.0f;
    }
    fft_c(zr, zi, 0);
    // Unpack A[k] = (Z[k] + conj Z[N-k]) / 2, X[k] = (Z[k] - conj Z[N-k]) / (2i),
    // R[k] = conj(A[k]) X[k]. R is Hermitian (r is real), so compute k = 0..N/2 and mirror.
    for (int k = 0; k <= NFFT / 2; k++) {
        int m = (NFFT - k) & (NFFT - 1);
        float ar = 0.5f * (zr[k] + zr[m]), ai = 0.5f * (zi[k] - zi[m]);
        float xr = 0.5f * (zi[k] + zi[m]), xi = -0.5f * (zr[k] - zr[m]);
        float rr = ar * xr + ai * xi;            // conj(A) * X
        float ri = ar * xi - ai * xr;
        zr[k] = rr; zi[k] = ri;
        if (m != k) { zr[m] = rr; zi[m] = -ri; }
    }
    fft_c(zr, zi, 1);                            // zr[tau] * N = r(tau)
    const float inv_n = 1.0f / (float)NFFT;

    float e0 = 0.0f;
    for (int j = 0; j < L.W; j++) e0 += x[j] * x[j];
    float etau = e0;                             // E(0) = E0; slide the window one sample at a time
    d[0] = 0.0f;
    for (int tau = 1; tau <= L.top; tau++) {
        float out = x[tau - 1], in = x[tau - 1 + L.W];
        etau += in * in - out * out;
        float v = e0 + etau - 2.0f * zr[tau] * inv_n;
        d[tau] = v > 0.0f ? v : 0.0f;
    }
}

// ---------------------------------------------------------------- step 3
void yin_cmnd(float *d, yin_lags_t L) {
    d[0] = 1.0f;
    float running = 0.0f;
    for (int tau = 1; tau <= L.top; tau++) {
        running += d[tau];
        d[tau] = (running > 0.0f) ? d[tau] * (float)tau / running : 1.0f;
    }
}

static float parabolic(const float *c, yin_lags_t L, int best) {
    float tau_f = (float)best;
    if (best > 1 && best < L.top) {
        float s0 = c[best - 1], s1 = c[best], s2 = c[best + 1];
        float denom = s0 - 2.0f * s1 + s2;
        if (fabsf(denom) > 1e-12f) {
            float adj = 0.5f * (s0 - s2) / denom;
            if (adj > 1.0f) adj = 1.0f;          // a parabola step beyond one lag is not a minimum
            if (adj < -1.0f) adj = -1.0f;
            tau_f += adj;
        }
    }
    return tau_f;
}

// ---------------------------------------------------------------- steps 4-5
void yin_pick(const float *d, yin_lags_t L, float fs, float threshold, yin_result_t *out) {
    // Step 4: absolute threshold. Take the first dip that goes below the threshold and use the
    // lowest point of that whole dip (all consecutive lags below threshold). Walking downhill from
    // the first lag below threshold stops early on noise ripple in wide, shallow dips (low notes,
    // low SNR) and biases the period short, i.e. the pitch sharp.
    int best = -1;
    for (int tau = L.tau_min; tau <= L.tau_max; tau++) {
        if (d[tau] < threshold) {
            int end = tau;
            while (end + 1 <= L.tau_max && d[end + 1] < threshold) end++;
            best = tau;
            for (int k = tau + 1; k <= end; k++)
                if (d[k] < d[best]) best = k;
            break;
        }
    }
    bool voiced = true;
    if (best < 0) {                              // no dip: global minimum, flagged unvoiced
        voiced = false;
        best = L.tau_min;
        for (int tau = L.tau_min + 1; tau <= L.tau_max; tau++)
            if (d[tau] < d[best]) best = tau;
    }
    // Step 5: parabolic interpolation around the chosen lag
    float tau_f = parabolic(d, L, best);
    out->f0_hz = fs / tau_f;
    out->cmnd = d[best];
    float conf = 1.0f - d[best];
    out->confidence = conf < 0.0f ? 0.0f : (conf > 1.0f ? 1.0f : conf);
    out->voiced = voiced;
}

float yin_refine_near(const float *d, yin_lags_t L, float fs, float tau_guess, float frac) {
    int lo = (int)floorf(tau_guess * (1.0f - frac)), hi = (int)ceilf(tau_guess * (1.0f + frac));
    int g = (int)lroundf(tau_guess);
    if (lo > g - 1) lo = g - 1;
    if (hi < g + 1) hi = g + 1;
    if (lo < L.tau_min) lo = L.tau_min;
    if (hi > L.tau_max) hi = L.tau_max;
    if (lo > hi) return fs / tau_guess;
    int best = lo;
    for (int t = lo + 1; t <= hi; t++) if (d[t] < d[best]) best = t;
    return fs / parabolic(d, L, best);
}

void yin_estimate_ex(const float *x, int n, float fs, float fmin, float fmax,
                     float threshold, bool use_fft, float *d, yin_result_t *out) {
    yin_lags_t L = yin_lags(n, fs, fmin, fmax);
    if (use_fft) yin_diff_fft(x, n, L, d);
    else         yin_diff_direct(x, n, L, d);
    yin_cmnd(d, L);
    yin_pick(d, L, fs, threshold, out);
}

void yin_estimate(const float *x, int n, float fs, float fmin, float fmax,
                  float threshold, float *d, yin_result_t *out) {
    yin_estimate_ex(x, n, fs, fmin, fmax, threshold, false, d, out);
}
