#include "nn_pitch.h"

#include <math.h>
#include <stdint.h>

#if __has_include("pico/time.h")
#include "pico/time.h"
#else
static inline uint32_t time_us_32(void) { return 0; }   // native test build (tests/native_nn)
#endif
#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/schema/schema_generated.h"

extern "C" {
#include "nn_model_data.h"
}

// Decoding options (export.py writes them into nn_model_data.h; these are the defaults).
#ifndef NN_USE_REFINE
#define NN_USE_REFINE 0          // refinement measured slightly worse on the test songs
#endif
#ifndef NN_OCTAVE_THR
#define NN_OCTAVE_THR 0.0f       // octave check (0.15 = YIN's first-dip rule); 0 = off
#endif
#ifndef NN_VOICE_CMND_MAX
#define NN_VOICE_CMND_MAX 0.0f   // e.g. 0.3: also require a periodicity dip this deep (0 = off): stops
#endif                           // the network calling steady noise a note
#ifndef NN_OCTAVE_FRAC
#define NN_OCTAVE_FRAC 0.03f
#endif

#ifndef NN_ARENA_BYTES
#define NN_ARENA_BYTES (16 * 1024)   // the base model uses ~7.3 KB
#endif

namespace {
alignas(16) uint8_t g_arena[NN_ARENA_BYTES];
tflite::MicroInterpreter *g_interp = nullptr;
TfLiteTensor *g_in = nullptr, *g_out = nullptr;
float g_lag_frac[NN_N_CMND];
uint16_t g_lag_i0[NN_N_CMND];
float g_bin_c[NN_N_BINS];
float g_logits[NN_N_OUT];
nn_timing_t g_t;                 // stage times of the last call, microseconds
}  // namespace

extern "C" nn_timing_t nn_last_timing(void) { return g_t; }

// While the CMND curve also dips below the threshold near HALF the network's period, the
// shorter period is the real one (YIN's first-dip rule): go up an octave. This fixes the
// octave-low answers the network gives on pure tones, where every multiple of the period
// produces an equally deep dip.
static float octave_check(const float *cmnd, yin_lags_t L, float fs, float f) {
    for (int it = 0; it < 3 && NN_OCTAVE_THR > 0.0f; it++) {
        float th = fs / f * 0.5f;
        int lo = (int)floorf(th * (1.0f - NN_OCTAVE_FRAC)), hi = (int)ceilf(th * (1.0f + NN_OCTAVE_FRAC));
        if (lo < L.tau_min) lo = L.tau_min;
        if (hi > L.tau_max) hi = L.tau_max;
        if (lo > hi) break;
        float m = cmnd[lo];
        for (int t = lo + 1; t <= hi; t++) if (cmnd[t] < m) m = cmnd[t];
        if (m >= NN_OCTAVE_THR) break;
        f *= 2.0f;
    }
    return f;
}

extern "C" bool nn_init(void) {
    const tflite::Model *model = tflite::GetModel(g_pitch_model);
    if (model->version() != TFLITE_SCHEMA_VERSION) return false;

    static tflite::MicroMutableOpResolver<3> resolver;
    resolver.AddReshape();
    resolver.AddConv2D();
    resolver.AddFullyConnected();

    static tflite::MicroInterpreter interp(model, resolver, g_arena, NN_ARENA_BYTES);
    if (interp.AllocateTensors() != kTfLiteOk) return false;
    g_interp = &interp;
    g_in = interp.input(0);
    g_out = interp.output(0);
    if (g_in->type != kTfLiteInt8 || g_out->type != kTfLiteInt8) return false;

    // Log-spaced lag grid, same formula as features.LAG_GRID (computed in double, like NumPy).
    for (int i = 0; i < NN_N_CMND; i++) {
        double g = NN_TAU_MIN * pow((double)NN_TAU_MAX / NN_TAU_MIN, (double)i / (NN_N_CMND - 1));
        int i0 = (int)floor(g);
        if (i0 > NN_TAU_MAX - 1) i0 = NN_TAU_MAX - 1;
        g_lag_i0[i] = (uint16_t)i0;
        g_lag_frac[i] = (float)(g - i0);
    }
    for (int k = 0; k < NN_N_BINS; k++) g_bin_c[k] = NN_CENTS0 + NN_BIN_CENTS * (float)k;
    return true;
}

extern "C" bool nn_ready(void) { return g_interp != nullptr; }
extern "C" int nn_arena_used(void) { return g_interp ? (int)g_interp->arena_used_bytes() : 0; }
extern "C" int nn_model_bytes(void) { return (int)g_pitch_model_len; }

static inline int8_t quant_in(float v) {
    float q = roundf(v / NN_IN_SCALE) + (float)NN_IN_ZP;
    if (q > 127.0f) q = 127.0f;
    if (q < -128.0f) q = -128.0f;
    return (int8_t)q;
}

extern "C" bool nn_estimate(const float *cmnd, float dbfs, yin_lags_t L, float fs, nn_result_t *out) {
    if (!g_interp) return false;
    uint32_t t0 = time_us_32();

    // ---- features: CMND on the log-lag grid, clipped, + frame energy
    int8_t *in = g_in->data.int8;
    for (int i = 0; i < NN_N_CMND; i++) {
        float a = cmnd[g_lag_i0[i]], b = cmnd[g_lag_i0[i] + 1];
        float v = a + (b - a) * g_lag_frac[i];
        if (v < 0.0f) v = 0.0f;
        if (v > NN_CMND_CLIP) v = NN_CMND_CLIP;
        in[i] = quant_in(v);
    }
    float e = (dbfs - NN_GATE_DBFS) / 30.0f;
    if (e < -1.0f) e = -1.0f;
    if (e > 2.0f) e = 2.0f;
    in[NN_N_CMND] = quant_in(e);

    uint32_t t1 = time_us_32();
    if (g_interp->Invoke() != kTfLiteOk) return false;
    uint32_t t2 = time_us_32();

    // ---- decode: softmax, voicing, local weighted average around the best pitch bin
    const int8_t *o = g_out->data.int8;
    float mx = -1e30f;
    for (int k = 0; k < NN_N_OUT; k++) {
        g_logits[k] = ((float)o[k] - (float)NN_OUT_ZP) * NN_OUT_SCALE;
        if (g_logits[k] > mx) mx = g_logits[k];
    }
    float sum = 0.0f;
    int best = 0;
    for (int k = 0; k < NN_N_OUT; k++) {
        g_logits[k] = expf(g_logits[k] - mx);       // now unnormalised probabilities
        sum += g_logits[k];
        if (k < NN_N_BINS && g_logits[k] > g_logits[best]) best = k;
    }
    float p_unv = g_logits[NN_UNVOICED] / sum;
    int lo = best - NN_LOCAL_HALF < 0 ? 0 : best - NN_LOCAL_HALF;
    int hi = best + NN_LOCAL_HALF + 1 > NN_N_BINS ? NN_N_BINS : best + NN_LOCAL_HALF + 1;
    float wsum = 0.0f, csum = 0.0f;
    for (int k = lo; k < hi; k++) { wsum += g_logits[k]; csum += g_logits[k] * g_bin_c[k]; }
    float cents = csum / (wsum > 1e-30f ? wsum : 1e-30f);
    float f_nn = 10.0f * exp2f(cents / 1200.0f);

    // ---- hybrid step on the CMND curve: octave check, then optional refinement
    float f = octave_check(cmnd, L, fs, f_nn);
#if NN_USE_REFINE
    float fr = yin_refine_near(cmnd, L, fs, fs / f, NN_REFINE_FRAC);
    if (fr > 0.0f && fabsf(1200.0f * log2f(fr / f)) < NN_REFINE_CENTS) f = fr;
#endif
    uint32_t t3 = time_us_32();
    g_t.feat_us = t1 - t0;
    g_t.invoke_us = t2 - t1;
    g_t.decode_us = t3 - t2;

    out->f0_nn_hz = f_nn;
    out->f0_hz = f;
    out->confidence = 1.0f - p_unv;
    bool periodic = true;
    if (NN_VOICE_CMND_MAX > 0.0f) {
        float m = cmnd[L.tau_min];
        for (int t = L.tau_min + 1; t <= L.tau_max; t++) if (cmnd[t] < m) m = cmnd[t];
        periodic = m < NN_VOICE_CMND_MAX;
    }
    out->voiced = (1.0f - p_unv) > 0.5f && periodic;
    return true;
}
