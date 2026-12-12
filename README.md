# PicoTranscribe — milestone starter code

Real-time pitch estimation on the Raspberry Pi Pico 2 W (CS/ECE528 project, Daniel Seffah-Duodu).

This first version gets the **classical baseline running on the device with on-device
measurements**, which is what the Nov 14 milestone asks for:

- INMP441 mic captured with **PIO + endless DMA** (no CPU per sample), 16 kHz
- 32 ms window / 10 ms hop, **energy gate** (cheap cascade stage), **YIN** pitch estimator
- **Core 1** drives the OLED: note name, cents, Hz, and a scrolling piano roll
- **DAC test tones generated entirely by DMA** at an exactly known frequency (ground truth)
- Per-frame compute time over USB, plus **scope pins** for latency and power measurements
- Host scripts: raw-audio recorder, automatic tone-sweep evaluation, desktop baselines

The neural model (distilled PESTO-style CNN via TFLM or ExecuTorch) plugs into the same
pipeline next; YIN stays as the classical baseline.

```
firmware/            Pico SDK C project (builds picotranscribe.uf2)
  prebuilt/          ready-to-flash picotranscribe.uf2 (built with Pico SDK 2.2.0)
  src/config.h       <- all pins and parameters live here
host/                Python tools (run on your laptop)
tests/               YIN C-vs-Python check, simulated device log
```

## 1. Wiring

| Part | Part pin | Pico 2 W GPIO (physical pin) |
|---|---|---|
| INMP441 mic | VDD | 3V3 OUT (36) |
| | GND | GND |
| | L/R | **GND** (selects left channel) |
| | SCK | GP10 (14) |
| | WS | GP11 (15) |
| | SD | GP12 (16) |
| SSD1306 OLED | VCC / GND | 3V3 / GND |
| | SDA / SCL | GP4 (6) / GP5 (7) |
| MCP48x2 DAC | VDD / VSS | 3V3 / GND |
| | SCK | GP18 (24) |
| | SDI | GP19 (25) |
| | CS | GP17 (22) |
| | LDAC | GP20 (26) — or tie to GND |
| | VOUTA | -> speaker/amp input |
| Scope probes | BUSY | GP14 (19): high while a frame is processed |
| | NOTE | GP15 (20): high while a note is detected |
| | TONE_SYNC | GP16 (21): rises when a DAC tone starts |

Notes
- The kit card says "MCP48122"; the code drives the standard MCP48x2 SPI command format
  (MCP4802/4812/4822). Check the marking on the chip and set `DAC_BITS` in `config.h`
  (8, 10 or 12). If your part uses a different command format, only `dac_word()` in
  `dac_tone.c` needs changing.
- Mount the mic with its **sound hole (underside)** facing the speaker/instrument.
- Don't use GP23–25 or GP29: they belong to the Wi-Fi chip on the Pico 2 W.

## 2. Flash the firmware

Fastest: hold BOOTSEL, plug in the Pico, and drag `firmware/prebuilt/picotranscribe.uf2`
onto the `RP2350` drive.

To build it yourself (needed once you change code): install the **Raspberry Pi Pico**
VS Code extension, open the `firmware` folder, choose board **pico2_w**, and build. Or from
a terminal with the SDK installed:

```
cd firmware
cmake -S . -B build -G Ninja -DPICO_SDK_PATH=/path/to/pico-sdk
cmake --build build          # -> build/picotranscribe.uf2
```

With the Debug Probe connected you can flash and debug from the extension instead.

## 3. First checks (in this order)

```
cd host
pip install -r requirements.txt
```

1. **Is it alive?** Open the serial port (VS Code Serial Monitor, PuTTY, `screen`).
   You should see a `# PicoTranscribe ...` banner (send `i` to print it again) and
   `oled=ok`. Then `P,...` lines stream at 100 per second.
2. **Does the mic work?** `python record_audio.py --seconds 5 --out test.wav`, then listen
   to `test.wav`. All zeros means check SD wiring, 3.3 V, and L/R to GND.
3. **Does the whole loop work?** `python record_audio.py --seconds 3 --tone 440 --out a4.wav`
   The DAC plays A4 into the mic; the FFT peak printed should be ~440 Hz.
4. **Live tuner:** sing or play near the mic; the OLED shows the note and piano roll.

## 4. Milestone measurements

**On-device accuracy + latency + compute (one command):**

```
python eval_tones.py --out results/yin_baseline
```

Sweeps E2..C7 through the DAC and speaker and reports RPA/RCA (within 50 cents),
voicing recall and false-alarm rate, onset latency (mean/p50/p95), and per-frame compute
time (mean/p50/p95/p99/max), all broken down by low/mid/high register. It saves
`summary.json`, `tones.csv`, `frames.csv`, the raw log and three plots.
Use `--lo 52 --hi 84 --step 2` for a quick run.

The small speaker can't reproduce the lowest notes well; YIN usually still finds the
fundamental from the harmonics, but expect the low register to be the weakest, which is
exactly the low-register experiment in the proposal.

**Memory:** after building, `arm-none-eabi-size build/picotranscribe.elf` (current build:
58.5 KB flash, 21 KB static SRAM of 520 KB). The `.map` file gives per-module detail.

**Latency on the scope:** BUSY pulse width = compute time per frame; TONE_SYNC rising edge
to NOTE rising edge = end-to-end (acoustic + window buffering + compute).

**Power:** put a 1 Ω shunt in the supply line (power the board through VSYS from a bench
supply), probe across it, and trigger on BUSY to see per-frame current. Use the INA219
for long-run average power.

**Desktop references (same YIN, plus CREPE/PESTO):**

```
python desktop_baselines.py --synthetic --methods yin pyin           # sanity check, no download
python desktop_baselines.py --data /path/to/MDB-stem-synth --methods yin crepe pesto
```

## 5. Serial protocol

Commands (newline-terminated): `p`/`q` pitch log on/off, `s`/`x` start/stop binary audio
stream, `t <Hz> [ms]` play DAC tone, `n` stop tone, `i` info.

| Line | Fields |
|---|---|
| `P` | t_us (when the hop's last sample arrived), frame, f0_hz, confidence, voiced, dBFS, compute_us |
| `T` | t_us, exact generated frequency (Hz) |
| `N` | t_us (tone stopped) |
| `S` | t_us, frames in last second, mic overruns, mean compute_us, max compute_us |

Binary stream frame: `A5 5A`, uint16 count (little-endian), then count × int16.

## 6. What's verified

- Firmware builds cleanly with Pico SDK 2.2.0 for `pico2_w` (RP2350 Arm, no warnings).
- `tests/test_yin_equivalence.py` compiles the firmware `yin.c` natively and matches the
  NumPy reference exactly (0.000 cents) on 57 notes E2..C7; worst error vs ground truth
  17 cents at 30 dB SNR (highest notes, where the lag is only ~8 samples).
- `eval_tones.py` analysis tested on a simulated device log; `desktop_baselines.py` tested
  on the synthetic set.
- **Not yet run on real hardware**: the PIO I2S timing, DAC command format and OLED init
  are written to the datasheets but need your bench check (steps 1–4 above).

## Update: neural pitch model (December)

- **Three estimators on the Pico**, picked with the serial command `m 0|1|2` or `eval_tones.py --mode`:
  0 = YIN direct (original baseline), 1 = YIN with an FFT difference function (same answers,
  faster), 2 = INT8 neural network on the CMND curve plus refinement (default).
- **YIN fix:** the threshold step now takes the lowest point of the whole first dip (the old
  version read noisy low notes sharp). On the device this raised RPA from 84.6% to 92.9%.
- **Training pipeline** in `train/`; full instructions in `train/README.md`.
- **TensorFlow Lite Micro** vendored in `firmware/lib/pico-tflmicro` (see `firmware/lib/README.md`).
- **Tests:** `tests/fft_diff_test.c` (FFT vs direct difference function) and
  `tests/native_nn/check_nn_parity.py` (firmware NN path vs Python, frame by frame).

**VS Code note:** the Pico extension adds a block to the top of `firmware/CMakeLists.txt`
(between `# == DO NOT EDIT THE FOLLOWING LINES` and `# ====`). This update ships a new
`CMakeLists.txt` without it, so copy that block from your old file back to the top of the new one.
