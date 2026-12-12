// Neural pitch estimator: YIN CMND curve -> small INT8 CNN (TFLite Micro) -> pitch bins,
// then an octave check on the CMND curve (hybrid). Decoding mirrors train/features.py.
#pragma once
#include <stdbool.h>
#include "yin.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    float f0_hz;        // final pitch (valid if voiced)
    float f0_nn_hz;     // network estimate before the octave check
    float confidence;   // 1 - P(unvoiced)
    bool  voiced;
} nn_result_t;

typedef struct {
    unsigned feat_us;    // CMND -> log-lag features + quantization
    unsigned invoke_us;  // TFLite Micro Invoke (the network itself)
    unsigned decode_us;  // softmax, pitch average, octave check
} nn_timing_t;

bool nn_init(void);                 // false if the model fails to load or allocate
bool nn_ready(void);
int  nn_arena_used(void);           // bytes of tensor arena actually used
int  nn_model_bytes(void);

// cmnd: CMND curve for lags 0..L.top (from yin_cmnd); dbfs: frame energy.
// Returns false if inference failed.
bool nn_estimate(const float *cmnd, float dbfs, yin_lags_t L, float fs, nn_result_t *out);
nn_timing_t nn_last_timing(void);   // stage times of the last nn_estimate call

#ifdef __cplusplus
}
#endif
