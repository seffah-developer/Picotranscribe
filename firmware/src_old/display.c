#include "display.h"
#include "ssd1306.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "pico/stdlib.h"
#include "pico/multicore.h"
#include "pico/util/queue.h"

#define ROLL_TOP     24          // piano roll occupies rows 24..63
#define ROLL_H       40
#define ROLL_LO_MIDI 40          // E2
#define ROLL_HI_MIDI 96          // C7
#define FRAMES_PER_COLUMN 4      // 40 ms per pixel column -> ~5 s on screen

static queue_t q;
static volatile bool oled_ok;
static uint8_t roll[OLED_W];     // 0 = silence, else MIDI note

float hz_to_midi(float hz) { return 69.0f + 12.0f * log2f(hz / 440.0f); }

void midi_to_name(int midi, char out[8]) {
    static const char *names[12] = {"C","C#","D","D#","E","F","F#","G","G#","A","A#","B"};
    int pc = ((midi % 12) + 12) % 12;
    int octave = midi / 12 - 1;
    if (octave < -1) octave = -1;
    if (octave > 9) octave = 9;
    snprintf(out, 8, "%s%d", names[pc], octave);
}

bool display_ok(void) { return oled_ok; }

void display_post(const pitch_msg_t *m) { queue_try_add(&q, m); }

static void render(const pitch_msg_t *cur) {
    oled_clear();
    if (cur->voiced) {
        float m = hz_to_midi(cur->f0_hz);
        int n = (int)lroundf(m);
        int cents = (int)lroundf((m - (float)n) * 100.0f);
        char name[8], line[24];
        midi_to_name(n, name);
        oled_text(0, 0, name, 2);
        snprintf(line, sizeof line, "%+dC", cents);
        oled_text(50, 0, line, 2);
        snprintf(line, sizeof line, "%.1f HZ  Q%.2f", cur->f0_hz, cur->confidence);
        oled_text(0, 16, line, 1);
    } else {
        oled_text(0, 0, "--", 2);
        oled_text(0, 16, "LISTENING...", 1);
    }
    // piano roll
    oled_hline(0, OLED_W - 1, ROLL_TOP - 1);
    for (int x = 0; x < OLED_W; x++) {
        if (!roll[x]) continue;
        int y = ROLL_TOP + ROLL_H - 1 -
                (roll[x] - ROLL_LO_MIDI) * (ROLL_H - 1) / (ROLL_HI_MIDI - ROLL_LO_MIDI);
        oled_pixel(x, y, true);
        oled_pixel(x, y - 1, true);
    }
    oled_flush();
}

static void core1_main(void) {
    oled_ok = oled_init();
    pitch_msg_t cur = {0}, m;
    int frames = 0, col_note = 0;
    absolute_time_t next_draw = get_absolute_time();
    while (true) {
        while (queue_try_remove(&q, &m)) {
            cur = m;
            if (m.voiced) {
                int n = (int)lroundf(hz_to_midi(m.f0_hz));
                if (n >= ROLL_LO_MIDI && n <= ROLL_HI_MIDI) col_note = n;
            }
            if (++frames >= FRAMES_PER_COLUMN) {        // scroll one column
                memmove(roll, roll + 1, OLED_W - 1);
                roll[OLED_W - 1] = (uint8_t)col_note;
                frames = 0;
                col_note = 0;
            }
        }
        if (oled_ok && absolute_time_diff_us(next_draw, get_absolute_time()) >= 0) {
            render(&cur);
            next_draw = make_timeout_time_ms(66);       // ~15 fps
        }
        tight_loop_contents();
    }
}

void display_start_core1(void) {
    queue_init(&q, sizeof(pitch_msg_t), 64);
    multicore_launch_core1(core1_main);
}
