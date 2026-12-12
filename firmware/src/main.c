// PicoTranscribe firmware
//   core 0: I2S mic capture (PIO+DMA) -> 32 ms window / 10 ms hop -> energy gate -> pitch
//           estimator (mode 0/1/2, below) -> USB log (+ optional raw audio stream);
//           DAC test tones (DMA, no CPU)
//   core 1: OLED tuner readout + scrolling piano roll
//
// USB serial commands (end with newline):
//   p          pitch log on  (P lines, default)       q   pitch log off
//   s          start binary audio stream              x   stop stream
//   t F [MS] [DB]  play DAC tone at F Hz (for MS ms; 0/omitted = until 'n'), DB <= 0 attenuates
//   n          stop tone                              i   print info
//   m K        estimator: 0 = YIN (direct difference function, the original baseline)
//                         1 = YIN (FFT difference function, same result, faster)
//                         2 = neural (FFT front-end + INT8 CNN + octave check), default
//   z 0|1      low-power waiting off/on (cores sleep between frames; default on)
//   b          print mean per-stage compute time since the last 'b', then reset it
//
// Output lines:
//   P,t_us,frame,f0_hz,conf,voiced,dbfs,proc_us
//   T,t_us,actual_hz   (tone started)                  N,t_us  (tone stopped)
//   S,t_us,frames,overruns,proc_mean_us,proc_p_max_us  (once per second)
//   E,t_us,readings,bus_V,current_mA,power_mW          (once per second, if an INA219 is fitted)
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
#include "ssd1306.h"
#include "nn_pitch.h"
#include "nn_model_data.h"
#define NN_PARAMS_COUNT NN_PARAMS
#define NN_MACS_COUNT NN_MACS

static float   window[WINDOW_SAMPLES];
static float   hop_f32[HOP_SAMPLES];
static int16_t hop_i16[HOP_SAMPLES];
static float   yin_work[512];

static bool log_pitch = true;
static bool low_power = true;             // 'z' command: sleep (WFE) while waiting for audio
static int  est_mode = 2;                 // see 'm' command; falls back to 1 if the model fails
static const char *mode_name[3] = {"yin-direct", "yin-fft", "nn"};
static bool streaming = false;
static uint64_t tone_stop_at_us = 0;

// Per-stage timing, summed over frames that passed the gate; printed and reset by the 'b' command.
static struct { uint32_t n; uint64_t pre, front, feat, invoke, decode, total; } tsum;

static void print_timing(void) {
    uint32_t n = tsum.n ? tsum.n : 1;
    printf("# timing mode=%d frames=%lu | mean us: pre=%lu front=%lu nn_feat=%lu nn_invoke=%lu nn_decode=%lu total=%lu\n",
           est_mode, (unsigned long)tsum.n, (unsigned long)(tsum.pre / n), (unsigned long)(tsum.front / n),
           (unsigned long)(tsum.feat / n), (unsigned long)(tsum.invoke / n), (unsigned long)(tsum.decode / n),
           (unsigned long)(tsum.total / n));
    memset(&tsum, 0, sizeof tsum);
}

static void print_info(void) {
    printf("# PicoTranscribe milestone fw | fs=%d hop=%d win=%d | f0 %.0f-%.0f Hz | yin_thr=%.2f gate=%.0f dBFS\n",
           SAMPLE_RATE_HZ, HOP_SAMPLES, WINDOW_SAMPLES, F0_MIN_HZ, F0_MAX_HZ,
           YIN_THRESHOLD, ENERGY_GATE_DBFS);
    printf("# mode=%d (%s) | nn=%s model=%d B arena_used=%d B params=%d macs=%d\n", est_mode,
           mode_name[est_mode], nn_ready() ? "ok" : "FAILED", nn_model_bytes(), nn_arena_used(),
           NN_PARAMS_COUNT, NN_MACS_COUNT);
    printf("# clk_sys=%lu Hz dac_fs=%.3f Hz overruns=%lu lowpower=%d\n",
           (unsigned long)clock_get_hz(clk_sys), dac_sample_rate(), (unsigned long)mic_overruns(), low_power);
    const uint8_t *dev;
    int n = oled_bus_devices(&dev);
    printf("# oled=%s addr=0x%02X | I2C devices on GP%d/GP%d:", display_ok() ? "ok" : "NOT FOUND",
           oled_addr(), OLED_PIN_SDA, OLED_PIN_SCL);
    if (n == 0) printf(" none");
    for (int k = 0; k < n; k++) printf(" 0x%02X", dev[k]);
    printf("\n# ina219=%s (addr 0x%02X, shunt %.3f ohm)\n", display_power_ok() ? "ok" : "not found",
           INA219_ADDR, (double)INA219_SHUNT_OHMS);
}

static void handle_command(char *line) {
    switch (line[0]) {
    case 'p': log_pitch = true;  break;
    case 'q': log_pitch = false; break;
    case 's': streaming = true;  stdio_set_translate_crlf(&stdio_usb, false); break;
    case 'x': streaming = false; stdio_set_translate_crlf(&stdio_usb, true);  break;
    case 'i': print_info(); break;
    case 'b': print_timing(); break;
    case 'm': {
        int k = atoi(line + 1);
        if (k < 0 || k > 2) { printf("# bad mode\n"); break; }
        if (k == 2 && !nn_ready()) { printf("# nn not available\n"); break; }
        est_mode = k;
        printf("# mode=%d (%s)\n", est_mode, mode_name[est_mode]);
        break;
    }
    case 'z': {
        low_power = atoi(line + 1) != 0;
        display_set_low_power(low_power);
        printf("# lowpower=%d\n", low_power);
        break;
    }
    case 'n':
        if (dac_tone_playing()) { dac_tone_stop(); printf("N,%llu\n", time_us_64()); }
        tone_stop_at_us = 0;
        break;
    case 't': {
        char *end;
        float f = strtof(line + 1, &end);
        long ms = strtol(end, &end, 10);
        float level_db = strtof(end, NULL);          // optional 3rd value: level in dB (<= 0)
        if (f < 20.0f || f > 7000.0f) { printf("# bad tone freq\n"); break; }
        float actual = dac_tone_start_level(f, level_db);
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
    if (!nn_init()) est_mode = 1;                    // model missing or arena too small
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
        size_t avail = mic_available();
        if (avail < HOP_SAMPLES) {
            // Wait for the next hop. With low_power the core sleeps (WFE, clock-gated) until just
            // before the samples are due, instead of spinning; the DMA keeps filling the ring.
            if (low_power) {
                uint32_t wait_us = (uint32_t)((HOP_SAMPLES - avail) * 1000000ull / SAMPLE_RATE_HZ);
                if (wait_us > 300) sleep_us(wait_us - 200);
            }
            continue;
        }

        // ---- one hop of audio is ready: this timestamp is when its last sample arrived
        uint64_t t_avail = time_us_64();
        gpio_put(PIN_BUSY, 1);

        mic_read(hop_f32, streaming ? hop_i16 : NULL, HOP_SAMPLES);
        memmove(window, window + HOP_SAMPLES, (WINDOW_SAMPLES - HOP_SAMPLES) * sizeof(float));
        memcpy(window + WINDOW_SAMPLES - HOP_SAMPLES, hop_f32, HOP_SAMPLES * sizeof(float));

        float dbfs = frame_dbfs(window, WINDOW_SAMPLES);
        yin_result_t r = {0};
        bool loud = dbfs > ENERGY_GATE_DBFS;
        if (loud) {                                  // energy gate: skip estimation on silence
            const float fs = (float)SAMPLE_RATE_HZ;
            uint32_t ta = time_us_32();
            tsum.pre += ta - (uint32_t)t_avail;      // mic read, window shift, energy
            if (est_mode == 2) {
                yin_lags_t L = yin_lags(WINDOW_SAMPLES, fs, F0_MIN_HZ, F0_MAX_HZ);
                yin_diff_fft(window, WINDOW_SAMPLES, L, yin_work);
                yin_cmnd(yin_work, L);
                tsum.front += time_us_32() - ta;     // difference function + CMND
                nn_result_t nr;
                if (nn_estimate(yin_work, dbfs, L, fs, &nr)) {
                    r.f0_hz = nr.f0_hz; r.confidence = nr.confidence; r.voiced = nr.voiced;
                }
                nn_timing_t nt = nn_last_timing();
                tsum.feat += nt.feat_us; tsum.invoke += nt.invoke_us; tsum.decode += nt.decode_us;
            } else {
                yin_estimate_ex(window, WINDOW_SAMPLES, fs, F0_MIN_HZ, F0_MAX_HZ,
                                YIN_THRESHOLD, est_mode == 1, yin_work, &r);
                tsum.front += time_us_32() - ta;     // whole YIN
            }
            tsum.total += time_us_32() - (uint32_t)t_avail;
            tsum.n++;
        }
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
            float mw, ma, v; unsigned pn;
            if (display_power_take(&mw, &ma, &v, &pn) && !streaming)
                printf("E,%llu,%u,%.3f,%.2f,%.1f\n", t_avail, pn, v, ma, mw);
            stat_frames = 0; proc_sum = 0; proc_max = 0;
            next_stat += 1000000;
        }
    }
}
