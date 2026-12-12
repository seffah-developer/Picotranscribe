// PicoTranscribe — milestone firmware
//   core 0: I2S mic capture (PIO+DMA) -> 32 ms window / 10 ms hop -> energy gate -> YIN pitch
//           -> USB log (+ optional raw audio stream) ; DAC test tones (DMA, no CPU)
//   core 1: OLED tuner readout + scrolling piano roll
//
// USB serial commands (end with newline):
//   p          pitch log on  (P lines, default)       q   pitch log off
//   s          start binary audio stream              x   stop stream
//   t F [MS]   play DAC tone at F Hz (for MS ms; 0/omitted = until 'n')
//   n          stop tone                              i   print info
//
// Output lines:
//   P,t_us,frame,f0_hz,conf,voiced,dbfs,proc_us
//   T,t_us,actual_hz   (tone started)                  N,t_us  (tone stopped)
//   S,t_us,frames,overruns,proc_mean_us,proc_p_max_us  (once per second)
//   Binary stream frame: 0xA5 0x5A, uint16 n (LE), n x int16 (LE)

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "pico/stdlib.h"
#include "pico/stdio_usb.h"
#include "pico/stdio/driver.h"
#include "hardware/clocks.h"
#include "config.h"
#include "mic.h"
#include "yin.h"
#include "dac_tone.h"
#include "display.h"

static float   window[WINDOW_SAMPLES];
static float   hop_f32[HOP_SAMPLES];
static int16_t hop_i16[HOP_SAMPLES];
static float   yin_work[512];

static bool log_pitch = true;
static bool streaming = false;
static uint64_t tone_stop_at_us = 0;

static void print_info(void) {
    printf("# PicoTranscribe milestone fw | fs=%d hop=%d win=%d | f0 %.0f-%.0f Hz | yin_thr=%.2f gate=%.0f dBFS\n",
           SAMPLE_RATE_HZ, HOP_SAMPLES, WINDOW_SAMPLES, F0_MIN_HZ, F0_MAX_HZ,
           YIN_THRESHOLD, ENERGY_GATE_DBFS);
    printf("# clk_sys=%lu Hz dac_fs=%.3f Hz oled=%s overruns=%lu\n",
           (unsigned long)clock_get_hz(clk_sys), dac_sample_rate(),
           display_ok() ? "ok" : "NOT FOUND", (unsigned long)mic_overruns());
}

static void handle_command(char *line) {
    switch (line[0]) {
    case 'p': log_pitch = true;  break;
    case 'q': log_pitch = false; break;
    case 's': streaming = true;  stdio_set_translate_crlf(&stdio_usb, false); break;
    case 'x': streaming = false; stdio_set_translate_crlf(&stdio_usb, true);  break;
    case 'i': print_info(); break;
    case 'n':
        if (dac_tone_playing()) { dac_tone_stop(); printf("N,%llu\n", time_us_64()); }
        tone_stop_at_us = 0;
        break;
    case 't': {
        char *end;
        float f = strtof(line + 1, &end);
        long ms = strtol(end, NULL, 10);
        if (f < 20.0f || f > 7000.0f) { printf("# bad tone freq\n"); break; }
        float actual = dac_tone_start(f);
        uint64_t now = time_us_64();
        tone_stop_at_us = ms > 0 ? now + (uint64_t)ms * 1000u : 0;
        if (!streaming) printf("T,%llu,%.4f\n", now, actual);
        break;
    }
    default: break;
    }
}

static void poll_usb(void) {
    static char buf[48];
    static int len = 0;
    int c;
    while ((c = getchar_timeout_us(0)) != PICO_ERROR_TIMEOUT) {
        if (c == '\r') continue;
        if (c == '\n') { buf[len] = 0; if (len) handle_command(buf); len = 0; }
        else if (len < (int)sizeof buf - 1) buf[len++] = (char)c;
    }
}

static void stream_hop(void) {
    static uint8_t pkt[4 + 2 * HOP_SAMPLES];
    pkt[0] = 0xA5; pkt[1] = 0x5A;
    pkt[2] = HOP_SAMPLES & 0xFF; pkt[3] = HOP_SAMPLES >> 8;
    memcpy(pkt + 4, hop_i16, 2 * HOP_SAMPLES);      // RP2350 is little-endian
    stdio_usb.out_chars((const char *)pkt, sizeof pkt);
}

int main(void) {
    stdio_init_all();
    gpio_init(PIN_BUSY); gpio_set_dir(PIN_BUSY, GPIO_OUT); gpio_put(PIN_BUSY, 0);
    gpio_init(PIN_NOTE); gpio_set_dir(PIN_NOTE, GPIO_OUT); gpio_put(PIN_NOTE, 0);

    dac_init();
    display_start_core1();
    sleep_ms(1500);                                  // give USB time to enumerate
    mic_init();
    print_info();

    uint32_t frame = 0, stat_frames = 0, proc_max = 0;
    uint64_t proc_sum = 0, next_stat = time_us_64() + 1000000;

    while (true) {
        poll_usb();
        if (tone_stop_at_us && time_us_64() >= tone_stop_at_us) {
            dac_tone_stop();
            tone_stop_at_us = 0;
            if (!streaming) printf("N,%llu\n", time_us_64());
        }
        if (mic_available() < HOP_SAMPLES) continue;

        // ---- one hop of audio is ready: this timestamp is when its last sample arrived
        uint64_t t_avail = time_us_64();
        gpio_put(PIN_BUSY, 1);

        mic_read(hop_f32, streaming ? hop_i16 : NULL, HOP_SAMPLES);
        memmove(window, window + HOP_SAMPLES, (WINDOW_SAMPLES - HOP_SAMPLES) * sizeof(float));
        memcpy(window + WINDOW_SAMPLES - HOP_SAMPLES, hop_f32, HOP_SAMPLES * sizeof(float));

        float dbfs = frame_dbfs(window, WINDOW_SAMPLES);
        yin_result_t r = {0};
        bool loud = dbfs > ENERGY_GATE_DBFS;
        if (loud)                                    // energy gate: skip YIN on silence
            yin_estimate(window, WINDOW_SAMPLES, (float)SAMPLE_RATE_HZ, F0_MIN_HZ, F0_MAX_HZ,
                         YIN_THRESHOLD, yin_work, &r);
        bool voiced = loud && r.voiced;

        uint32_t proc_us = (uint32_t)(time_us_64() - t_avail);
        gpio_put(PIN_BUSY, 0);
        gpio_put(PIN_NOTE, voiced);

        pitch_msg_t msg = { r.f0_hz, r.confidence, voiced };
        display_post(&msg);

        if (streaming) stream_hop();
        else if (log_pitch)
            printf("P,%llu,%lu,%.3f,%.3f,%d,%.1f,%lu\n", t_avail, (unsigned long)frame,
                   voiced ? r.f0_hz : 0.0f, r.confidence, voiced, dbfs, (unsigned long)proc_us);

        frame++; stat_frames++; proc_sum += proc_us;
        if (proc_us > proc_max) proc_max = proc_us;
        if (t_avail >= next_stat) {
            if (!streaming)
                printf("S,%llu,%lu,%lu,%.1f,%lu\n", t_avail, (unsigned long)stat_frames,
                       (unsigned long)mic_overruns(), (double)proc_sum / stat_frames,
                       (unsigned long)proc_max);
            stat_frames = 0; proc_sum = 0; proc_max = 0;
            next_stat += 1000000;
        }
    }
}
