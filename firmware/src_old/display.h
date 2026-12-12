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
