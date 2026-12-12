# Neural pitch model: train on the Mac, run on the Pico

The model is a **hybrid**. The Pico computes YIN's CMND curve (now with an FFT, about 4x
cheaper than before), a small INT8 CNN reads that curve and decides *whether* a note is
playing and *which* dip is the real period, and a classical parabolic step refines the
pitch on the curve. It targets exactly where YIN failed on the device: noisy, weak low notes.

| | |
|---|---|
| Input | CMND curve resampled to 223 log-spaced lags (70–2,200 Hz) + frame energy |
| Network | 3 × Conv2D(1×k, stride 2) → Dense(64) → 301 outputs (300 pitch bins of 20 cents + "unvoiced") |
| Size (width 1) | 50.6k parameters, 65.7 KB as INT8, 140k MACs per frame, 7.3 KB tensor arena |
| Runtime | TensorFlow Lite Micro + CMSIS-NN kernels (vendored in `firmware/lib/pico-tflmicro`) |

All commands run from the `picotranscribe` folder with the training environment active:

```
cd ~/Desktop/ECE528-Fa26/picotranscribe
source train_env/bin/activate
cd train
```

## 1. Build the dataset (about 15–30 minutes)

```
python prepare_data.py --data ~/datasets/MDB-stem-synth --out data --teacher pesto
```

- Frames every stem exactly as the firmware does (512-sample window, 10 ms hop, −60 dBFS gate).
- Makes a clean copy plus 2 "device-like" copies of each stem: random level, room noise,
  60 Hz hum, a small-speaker bass cut, and mild clipping.
- `--teacher pesto` also stores PESTO's pitch and confidence for every frame (knowledge
  distillation). It's slower, but one dataset then supports runs with and without the teacher.
- Splits by **song** (70/15/15), so stems from one song never land in two splits.
- Quick trial run first, if you like: add `--limit 20 --out data_small`.

## 2. Train (about 5–15 minutes each on the M2)

```
python train.py --data data --out runs/base                        # ground-truth labels only
python train.py --data data --out runs/kd --teacher-weight 0.3     # + 30% PESTO soft labels
python train.py --data data --out runs/w05 --width 0.5             # smaller model
python train.py --data data --out runs/w2  --width 2               # bigger model
```

Each run prints validation accuracy for YIN and the network, and saves `model.keras` and
`train_info.json` (parameters, MACs, training curves).

## 3. Convert to INT8 and evaluate (about 1–2 minutes each)

```
python export.py --run runs/base --data data
```

This prints a table on the **test songs** for YIN, NN float, NN INT8, and NN INT8 without the
refinement step, split into clean and device-like audio and into low, mid and high notes. It
also saves `runs/base/results.json` and `model_int8.tflite`. Repeat for each run.

Then put the best run into the firmware (this overwrites `firmware/src/nn_model_data.c/.h`):

```
python export.py --run runs/base --data data --firmware ../firmware/src
```

Optional: check that the C code gives the same answers as Python for that exact model:

```
cd .. && python tests/native_nn/check_nn_parity.py --tflite train/runs/base/model_int8.tflite && cd train
```

## 4. Build, flash, measure on the Pico

1. In VS Code: **Compile Project**, then **Flash Project (SWD)**. The first build compiles
   TensorFlow Lite Micro and takes several minutes; later builds are quick.
2. Close the Serial Monitor. Then, from `host/` with its own environment (`source .venv/bin/activate`):

```
python eval_tones.py --mode 0 --out results/m0_yin_direct --port /dev/tty.usbmodem11201
python eval_tones.py --mode 1 --out results/m1_yin_fft    --port /dev/tty.usbmodem11201
python eval_tones.py --mode 2 --out results/m2_nn         --port /dev/tty.usbmodem11201
```

Keep the mic, speaker and volume identical across the three runs.

| Mode | What runs on the Pico | What it shows |
|---|---|---|
| 0 | YIN, direct difference function | the original baseline |
| 1 | YIN, FFT difference function | same accuracy, lower latency (algorithm/software optimization) |
| 2 | FFT front-end + INT8 CNN + refinement | the optimized model |

You can also switch modes by hand in the Serial Monitor: `m 0`, `m 1` or `m 2`. `i` prints
the current mode, model size and arena use. The firmware starts in mode 2, and falls back to
mode 1 if the model can't load.

## What gives you the co-design results for the report

- **Accuracy:** modes 0 vs 2 on the device; YIN vs NN on the test songs (`export.py`).
- **Latency:** compute time per frame, from the `S` lines or `eval_tones` (p50/p95/p99), for
  modes 0, 1 and 2.
- **Model size vs accuracy vs latency:** widths 0.5, 1 and 2. Export each one to the
  firmware in turn and run `eval_tones --mode 2` for its latency.
- **Quantization:** NN float vs NN INT8 rows in `export.py`.
- **Hybrid design:** NN INT8 with vs without refinement.
- **Distillation:** `runs/kd` vs `runs/base`.
- **Energy:** compute time per frame × active power (shunt on the scope, trigger on BUSY, GP14).

## Results so far (synthetic notes only; replace with MDB-stem-synth numbers)

The pipeline was tested end to end on a synthetic set (harmonic notes with vibrato). On its
device-like copies YIN scored 72.6% RPA and the INT8 network 96.2%. INT8 matched float to
within 0.1 point. These numbers only show the pipeline works; the real ones come from step 3.
The model currently in `firmware/src/nn_model_data.c` is that synthetic placeholder.
