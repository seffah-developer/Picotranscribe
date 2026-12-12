// Core 1: OLED tuner readout + scrolling piano roll, fed by a queue from core 0.
#pragma once
#include <stdbool.h>
#include <stdint.h>

typedef struct {
    float    f0_hz;
    float    confidence;
    bool     voiced;          // voiced AND above the energy gate
} pitch_msg_t;

void display_start_core1(void);           // launches core 1
void display_post(const pitch_msg_t *m);  // non-blocking; drops if the queue is full
bool display_ok(void);                    // false if the OLED did not respond

// Helpers shared with the USB logger
float hz_to_midi(float hz);
void  midi_to_name(int midi, char out[8]);  // e.g. "A4", "C#5"

// INA219 power monitor (read on core 1). display_power_take returns the mean over all readings
// since the last call (and resets them); false if there were none.
bool display_power_ok(void);
bool display_power_take(float *mw, float *ma, float *v, unsigned *n);
void display_set_low_power(bool on);   // core 1 sleeps between events (default on)
