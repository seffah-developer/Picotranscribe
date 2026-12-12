"""Build training / validation / test features from MDB-stem-synth.

    python prepare_data.py --data ~/datasets/MDB-stem-synth --out data
    python prepare_data.py --synthetic --out data_synth          # pipeline test, no download

For every stem it makes a clean copy plus --copies augmented "device-like" copies
(random level, room/mic noise, mains hum, small-speaker high-pass, soft clipping),
frames them exactly like the firmware, keeps only frames that pass the -60 dBFS gate,
and stores CMND features + labels. Splits are by song, so stems of one song never
appear in two splits.

Optional: --teacher pesto adds PESTO pitch/confidence per frame (knowledge distillation).
"""
import argparse
import time
import glob
import hashlib
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F  # noqa: E402


# ------------------------------------------------------------------ audio + labels
def load_audio(path):
    import librosa
    x, _ = librosa.load(path, sr=F.FS, mono=True, res_type="soxr_hq")
    return x.astype(np.float32)


def load_f0(csv_path, times):
    a = np.loadtxt(csv_path, delimiter=",", ndmin=2)
    t, f = a[:, 0], a[:, 1]
    idx = np.clip(np.searchsorted(t, times), 1, len(t) - 1)
    near = np.where(np.abs(t[idx - 1] - times) <= np.abs(t[idx] - times), idx - 1, idx)
    f0 = f[near]
    f0[np.abs(t[near] - times) > 0.02] = 0.0          # outside the annotated span
    return f0


def song_of(stem):
    base = os.path.basename(stem)
    return base.split("_STEM")[0] if "_STEM" in base else base.split(".")[0]


def split_of(song):
    h = int(hashlib.md5(song.encode()).hexdigest(), 16) % 100
    return "train" if h < 70 else ("val" if h < 85 else "test")


# ------------------------------------------------------------------ augmentation
def coloured_noise(n, rng, kind):
    w = rng.normal(size=n)
    if kind == "white":
        return w
    spec = np.fft.rfft(w)
    f = np.maximum(np.arange(len(spec)), 1)
    spec /= np.sqrt(f) if kind == "pink" else f        # pink 1/f, brown 1/f^2 power
    return np.fft.irfft(spec, n)


def highpass(x, fc, rng):
    from scipy.signal import butter, sosfilt
    sos = butter(2, fc, btype="highpass", fs=F.FS, output="sos")
    return sosfilt(sos, x)


def augment(x, rng):
    """Device-like copy: level, speaker roll-off, clipping, room noise, hum, mic floor."""
    y = x.astype(np.float64)
    active = y[np.abs(y) > 1e-4]
    rms = np.sqrt(np.mean(active ** 2)) if len(active) else 1e-3
    y *= 10 ** (rng.uniform(-50, -15) / 20) / max(rms, 1e-9)      # signal level -50..-15 dBFS
    if rng.random() < 0.5:                                         # small speaker: weak bass
        y = highpass(y, rng.uniform(60, 250), rng)
    if rng.random() < 0.2:                                         # mild overdrive
        g = rng.uniform(2, 8)
        peak = np.max(np.abs(y)) + 1e-12
        y = np.tanh(g * y / peak) / np.tanh(g) * peak
    sig_rms = np.sqrt(np.mean(y[np.abs(y) > 1e-6] ** 2)) if np.any(np.abs(y) > 1e-6) else 1e-4
    if rng.random() < 0.85:                                        # room / amp noise
        n = coloured_noise(len(y), rng, rng.choice(["white", "pink", "brown"]))
        n *= sig_rms * 10 ** (-rng.uniform(0, 35) / 20) / (np.sqrt(np.mean(n ** 2)) + 1e-12)
        y += n
    if rng.random() < 0.3:                                         # mains hum 60 Hz + harmonics
        t = np.arange(len(y)) / F.FS
        h = sum((0.7 ** k) * np.sin(2 * np.pi * 60 * (k + 1) * t + rng.uniform(0, 6.28)) for k in range(4))
        y += h * sig_rms * 10 ** (-rng.uniform(10, 35) / 20)
    y += rng.normal(0, 10 ** (-80 / 20), len(y))                    # mic self-noise floor
    return np.clip(y, -1, 1).astype(np.float32)


# ------------------------------------------------------------------ teacher (optional)
def pesto_track(x, chunk_s=20.0, pad_s=1.0):
    """PESTO (pesto-pitch 2.x) pitch in Hz + confidence, resampled onto the firmware frame grid.

    Runs in 20 s chunks (with 1 s of context on each side) under inference_mode. Passing a whole
    multi-minute stem in one call is very slow and can use tens of GB of memory.
    """
    import torch
    import pesto
    times = F.frame_centre_times(len(x) // F.HOP)
    step, pad = int(chunk_s * F.FS), int(pad_s * F.FS)
    ts, fs, cs = [], [], []
    with torch.inference_mode():
        for a in range(0, len(x), step):
            lo, hi = max(0, a - pad), min(len(x), a + step + pad)
            seg = torch.from_numpy(np.ascontiguousarray(x[lo:hi])).float()
            t_ms, f_hz, conf, _ = pesto.predict(seg, F.FS, step_size=10.0)
            t = t_ms.cpu().numpy().reshape(-1) / 1000.0 + lo / F.FS   # PESTO timesteps are in ms
            keep = (t >= a / F.FS) & (t < min(a + step, len(x)) / F.FS)
            ts.append(t[keep]); fs.append(f_hz.cpu().numpy().reshape(-1)[keep])
            cs.append(conf.cpu().numpy().reshape(-1)[keep])
    t, f, c = np.concatenate(ts), np.concatenate(fs), np.concatenate(cs)
    return np.interp(times, t, f), np.interp(times, t, c)


# ------------------------------------------------------------------ main
def process(x, f0_all, rng, max_frames, teacher=None, store_cmnd=False):
    frames = F.frame_audio(x)
    db = F.frames_dbfs(frames)
    keep = np.where(db > F.GATE_DBFS)[0]                 # the firmware gate
    if max_frames and len(keep) > max_frames:
        keep = np.sort(rng.choice(keep, max_frames, replace=False))
    cm = F.cmnd_batch(frames[keep])
    out = dict(x=F.make_features(cm, db[keep]).astype(np.float16), f0=f0_all[keep].astype(np.float32))
    if store_cmnd:                      # linear-lag CMND for YIN scoring and the refinement step
        out["cm"] = cm.astype(np.float32)
    if teacher is not None:
        out["t_f0"] = teacher[0][keep].astype(np.float32)
        out["t_conf"] = teacher[1][keep].astype(np.float32)
    return out


def make_synthetic(folder, n_files=80, seconds=6.0, seed=0):
    """MDB-like folder of harmonic notes (exact labels) for testing the pipeline."""
    import soundfile as sf
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(folder, "audio_stems"), exist_ok=True)
    os.makedirs(os.path.join(folder, "annotation_stems"), exist_ok=True)
    for i in range(n_files):
        n = int(seconds * F.FS)
        t = np.arange(n) / F.FS
        f0 = np.zeros(n)
        pos = 0
        while pos < n:
            L = int(rng.uniform(0.2, 0.9) * F.FS)
            base = 440 * 2 ** ((rng.uniform(40, 96) - 69) / 12)
            seg = base * (1 + 0.005 * np.sin(2 * np.pi * rng.uniform(4, 6) * t[:L]))
            f0[pos:pos + L] = seg[:max(0, min(L, n - pos))]
            pos += L + int(rng.uniform(0.05, 0.3) * F.FS)
        ph = 2 * np.pi * np.cumsum(f0) / F.FS
        amps = rng.uniform(0.2, 1.0, 8)
        x = sum(amps[k] / (k + 1) * np.sin((k + 1) * ph) * ((k + 1) * f0 < F.FS / 2) for k in range(8))
        x = 0.2 * x * (f0 > 0)
        name = f"Synth{i:02d}_Song{i % 20}_STEM_{i:02d}.RESYN"
        sf.write(os.path.join(folder, "audio_stems", name + ".wav"), x.astype(np.float32), F.FS)
        ta = np.arange(0, seconds, 128 / 44100)
        fa = np.interp(ta, t, f0)
        fa[np.interp(ta, t, (f0 > 0).astype(float)) < 1] = 0
        np.savetxt(os.path.join(folder, "annotation_stems", name + ".csv"), np.c_[ta, fa], delimiter=",", fmt="%.6f")
    return folder


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="MDB-stem-synth folder (audio_stems/, annotation_stems/)")
    ap.add_argument("--synthetic", action="store_true", help="generate a small synthetic set instead")
    ap.add_argument("--out", default="data")
    ap.add_argument("--copies", type=int, default=2, help="augmented copies per stem (plus 1 clean)")
    ap.add_argument("--max-frames", type=int, default=2000, help="frames kept per copy (0 = all)")
    ap.add_argument("--teacher", choices=["none", "pesto"], default="none")
    ap.add_argument("--limit", type=int, help="only process the first N stems (quick test)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    folder = make_synthetic(os.path.join(args.out, "synthetic_source")) if args.synthetic else args.data
    if not folder:
        ap.error("pass --data or --synthetic")
    wavs = sorted(glob.glob(os.path.join(folder, "audio_stems", "*.wav")))
    if args.limit:
        wavs = wavs[:args.limit]
    if not wavs:
        raise SystemExit(f"no wav files in {folder}/audio_stems")
    paired = [w for w in wavs if os.path.exists(
        os.path.join(folder, "annotation_stems", os.path.splitext(os.path.basename(w))[0] + ".csv"))]
    if not paired:
        anns = sorted(glob.glob(os.path.join(folder, "annotation_stems", "*.csv")))[:3]
        raise SystemExit(f"No audio file has a matching annotation .csv. Example audio: "
                         f"{os.path.basename(wavs[0])}; example annotations: {[os.path.basename(a) for a in anns]}")
    print(f"{len(paired)} of {len(wavs)} audio stems have pitch annotations")
    rng = np.random.default_rng(args.seed)
    buckets = {s: {} for s in ("train", "val", "test")}
    os.makedirs(args.out, exist_ok=True)

    for i, wav in enumerate(wavs):
        t_start = time.time()
        stem = os.path.splitext(os.path.basename(wav))[0]
        csv = os.path.join(folder, "annotation_stems", stem + ".csv")
        if not os.path.exists(csv):
            continue
        split = split_of(song_of(stem))
        x = load_audio(wav)
        n = len(x) // F.HOP
        f0 = load_f0(csv, F.frame_centre_times(n))
        f0[(f0 > 0) & ((f0 < F.FMIN) | (f0 > F.FMAX))] = -1.0     # out of range: ignored in training
        teacher = pesto_track(x) if args.teacher == "pesto" else None
        # test split keeps more frames so the evaluation is not subsampled away
        cap = int(args.max_frames * (1.5 if split == "test" else 1))
        versions = [("clean", x)] + [("aug", augment(x, rng)) for _ in range(args.copies)]
        for kind, y in versions:
            if kind == "clean":
                y = y * 10 ** (rng.uniform(-30, -12) / 20) / max(np.sqrt(np.mean(y[np.abs(y) > 1e-4] ** 2)) if np.any(np.abs(y) > 1e-4) else 1, 1e-9)
            part = process(y, f0, rng, cap, teacher, store_cmnd=(split != "train"))
            part["kind"] = np.full(len(part["f0"]), 0 if kind == "clean" else 1, np.int8)
            for k, v in part.items():
                buckets[split].setdefault(k, []).append(v)
        done = sum(len(np.concatenate(b["f0"])) if b else 0 for b in buckets.values())
        print(f"[{i + 1}/{len(wavs)}] {stem[:48]:48s} {split:5s} frames so far {done}  ({time.time() - t_start:.1f} s)", flush=True)

    for split, b in buckets.items():
        if not b:
            print(f"{split}: empty")
            continue
        arrs = {k: np.concatenate(v) for k, v in b.items()}
        np.savez_compressed(os.path.join(args.out, f"{split}.npz"), **arrs)
        f0 = arrs["f0"]
        print(f"{split}: {len(f0)} frames  voiced {np.mean(f0 > 0) * 100:.0f}%  ignored {np.mean(f0 < 0) * 100:.1f}%")
    print("saved to", args.out)


if __name__ == "__main__":
    main()
