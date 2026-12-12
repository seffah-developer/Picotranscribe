#include "display.h"
#include "ssd1306.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "pico/stdlib.h"
#include "pico/multicore.h"
#include "pico/util/queue.h"
#include "pico/sync.h"
#include "ina219.h"
#include "config.h"

#define ROLL_TOP     24          // piano roll occupies rows 24..63
#define ROLL_H       40
#define ROLL_LO_MIDI 40          // E2
#define ROLL_HI_MIDI 96          // C7
#define FRAMES_PER_COLUMN 4      // 40 ms per pixel column -> ~5 s on screen

static queue_t q;
static volatile bool oled_ok;
static uint8_t roll[OLED_W];     // 0 = silence, else MIDI note

// INA219 power readings, summed on core 1 and collected by core 0 once a second
static critical_section_t pw_cs;
static volatile bool ina_ok;
static double pw_mw, pw_ma, pw_v;
static uint32_t pw_n;
static float last_mw = -1.0f;

bool display_power_ok(void) { return ina_ok; }

// Low-power waiting: when on, core 1 sleeps (WFE, clock-gated) between display and power-monitor
// events instead of spinning.
static volatile bool low_power = true;
void display_set_low_power(bool on) { low_power = on; }

bool display_power_take(float *mw, float *ma, float *v, unsigned *n) {
    critical_section_enter_blocking(&pw_cs);
    unsigned k = pw_n;
    if (k) { *mw = (float)(pw_mw / k); *ma = (float)(pw_ma / k); *v = (float)(pw_v / k); }
    pw_mw = pw_ma = pw_v = 0.0; pw_n = 0;
    critical_section_exit(&pw_cs);
    *n = k;
    return k > 0;
}

static void power_poll(void) {
    float v, ma;
    if (!ina_ok) return;
    if (!ina219_read(&v, &ma)) { ina_ok = false; return; }
    critical_section_enter_blocking(&pw_cs);
    pw_mw += (double)v * ma; pw_ma += ma; pw_v += v; pw_n++;
    critical_section_exit(&pw_cs);
    last_mw = v * ma;
}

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
        if (ina_ok) snprintf(line, sizeof line, "%.1f HZ", cur->f0_hz);      // room for power
        else        snprintf(line, sizeof line, "%.1f HZ  Q%.2f", cur->f0_hz, cur->confidence);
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
    if (ina_ok && last_mw >= 0.0f) {                 // board power, top right: "123MW"
        char pw[12];
        snprintf(pw, sizeof pw, "%4.0fMW", last_mw);
        oled_text(OLED_W - 6 * 6, 16, pw, 1);
    }
    if (!oled_flush()) oled_ok = false;     // display hung or glitched: core1_main re-inits it
}

static void core1_main(void) {
    oled_ok = oled_init();                               // also starts the I2C bus
    ina_ok = ina219_init();
    pitch_msg_t cur = {0}, m;
    int frames = 0, col_note = 0;
    absolute_time_t next_draw = get_absolute_time();
    absolute_time_t next_pw = get_absolute_time(), next_ina_retry = make_timeout_time_ms(1000);
    while (true) {
        if (absolute_time_diff_us(next_pw, get_absolute_time()) >= 0) {
            power_poll();
            next_pw = make_timeout_time_ms(INA219_PERIOD_MS);
        }
        if (!ina_ok && absolute_time_diff_us(next_ina_retry, get_absolute_time()) >= 0) {
            ina_ok = ina219_init();                      // plugged in later, or a bus glitch
            next_ina_retry = make_timeout_time_ms(1000);
        }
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
        if (!oled_ok && absolute_time_diff_us(next_draw, get_absolute_time()) >= 0) {
            oled_ok = oled_init();                       // retry once a second until it answers
            next_draw = make_timeout_time_ms(1000);
            continue;
        }
        if (oled_ok && absolute_time_diff_us(next_draw, get_absolute_time()) >= 0) {
            render(&cur);
            next_draw = make_timeout_time_ms(66);       // ~15 fps
        }
        if (low_power) sleep_us(1000);                  // WFE until the timer wakes us
        else tight_loop_contents();
    }
}

void display_start_core1(void) {
    queue_init(&q, sizeof(pitch_msg_t), 64);
    critical_section_init(&pw_cs);
    multicore_launch_core1(core1_main);
}
