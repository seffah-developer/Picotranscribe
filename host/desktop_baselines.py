"""Desktop reference baselines on MDB-stem-synth (or a synthetic sanity set).

Computes Raw Pitch Accuracy (RPA), Raw Chroma Accuracy (RCA), voicing recall and
false alarm with mir_eval for:
    yin    - NumPy port of the firmware YIN (same algorithm/params as on the Pico)
    pyin   - librosa.pyin                       (optional, slow)
    crepe  - pip install crepe tensorflow       (optional; teacher / upper bound)
    pesto  - pip install pesto-pitch torch      (optional; starting architecture)

Dataset: MDB-stem-synth from https://zenodo.org/record/1481172 — unpack so the
folder contains audio_stems/*.wav and annotation_stems/*.csv.

    python desktop_baselines.py --data /path/to/MDB-stem-synth --methods yin crepe pesto
    python desktop_baselines.py --synthetic --methods yin pyin    # no download needed
    python desktop_baselines.py --data ... --max-files 20         # quick subset
"""
import argparse
import glob
import json
import os
import time

import numpy as np

from yin_ref import FS, HOP, WIN, yin_track

REGISTERS = [("low", 0, 200), ("mid", 200, 800), ("high", 800, 1e9)]


def load_audio(path, fs=FS):
    import librosa
    x, _ = librosa.load(path, sr=fs, mono=True)
    return x.astype(np.float32)


def load_ref(csv_path):
    a = np.loadtxt(csv_path, delimiter=",")
    return a[:, 0], a[:, 1]


# ---------------------------------------------------------------- methods
def run_yin(x):
    t_end, f0 = yin_track(x)
    return t_end - (WIN / 2) / FS, f0          # frame-centre times for accuracy scoring


def run_pyin(x):
    import librosa
    f0, vflag, _ = librosa.pyin(x, fmin=70, fmax=2200, sr=FS, frame_length=1024, hop_length=HOP)
    t = librosa.times_like(f0, sr=FS, hop_length=HOP)
    return t, np.where(vflag, np.nan_to_num(f0), 0.0)


def run_crepe(x):
    import crepe
    t, f, conf, _ = crepe.predict(x, FS, viterbi=True, step_size=10, verbose=0)
    return t, np.where(conf > 0.5, f, 0.0)


def run_pesto(x):
    import pesto
    import torch
    t, f, conf, _ = pesto.predict(torch.from_numpy(x), FS, step_size=10.0)
    t = np.asarray(t) / 1000.0                  # pesto returns ms
    return t, np.where(np.asarray(conf) > 0.5, np.asarray(f), 0.0)


METHODS = dict(yin=run_yin, pyin=run_pyin, crepe=run_crepe, pesto=run_pesto)


# ---------------------------------------------------------------- data
def make_synthetic(folder, n_files=6, seconds=4.0, seed=0):
    """Harmonic notes with vibrato and noise, exact f0 labels (MDB-like layout)."""
    import soundfile as sf
    rng = np.random.default_rng(seed)
    os.makedirs(os.path.join(folder, "audio_stems"), exist_ok=True)
    os.makedirs(os.path.join(folder, "annotation_stems"), exist_ok=True)
    fs_ann, hop_ann = 44100, 128
    for i in range(n_files):
        n = int(seconds * FS)
        t = np.arange(n) / FS
        f0 = np.zeros(n)
        pos = 0
        while pos < n:                          # notes of 0.3-0.8 s separated by rests
            L = int(rng.uniform(0.3, 0.8) * FS)
            midi = rng.uniform(40, 96)
            vib = 1 + 0.004 * np.sin(2 * np.pi * 5.5 * t[:L])
            f0[pos:pos + L] = (440 * 2 ** ((midi - 69) / 12) * vib)[: max(0, min(L, n - pos))]
            pos += L + int(rng.uniform(0.05, 0.25) * FS)
        phase = 2 * np.pi * np.cumsum(f0) / FS
        x = sum((0.5 / k) * np.sin(k * phase) * (k * f0 < FS / 2) for k in range(1, 7))
        x = x * (f0 > 0) * 0.3 + rng.normal(0, 0.003, n)
        sf.write(os.path.join(folder, "audio_stems", f"synth_{i:02d}.wav"), x.astype(np.float32), FS)
        ta = np.arange(0, seconds, hop_ann / fs_ann)
        fa = np.interp(ta, t, f0)
        fa[np.interp(ta, t, (f0 > 0).astype(float)) < 1] = 0
        np.savetxt(os.path.join(folder, "annotation_stems", f"synth_{i:02d}.csv"),
                   np.c_[ta, fa], delimiter=",", fmt="%.6f")
    return folder


def pairs(folder, max_files=None):
    wavs = sorted(glob.glob(os.path.join(folder, "audio_stems", "*.wav")))
    out = []
    for w in wavs:
        stem = os.path.splitext(os.path.basename(w))[0]
        c = os.path.join(folder, "annotation_stems", stem + ".csv")
        if os.path.exists(c):
            out.append((w, c))
    return out[:max_files] if max_files else out


# ---------------------------------------------------------------- scoring
def score(ref_t, ref_f, est_t, est_f):
    import mir_eval
    m = mir_eval.melody.evaluate(ref_t, ref_f, est_t, est_f)
    return dict(rpa=m["Raw Pitch Accuracy"], rca=m["Raw Chroma Accuracy"],
                voicing_recall=m["Voicing Recall"], false_alarm=m["Voicing False Alarm"])


def score_registers(ref_t, ref_f, est_t, est_f):
    """RPA restricted to reference frames in each register."""
    import mir_eval
    ref_v, ref_c, est_v, est_c = mir_eval.melody.to_cent_voicing(ref_t, ref_f, est_t, est_f)
    hz = 10.0 * 2 ** (ref_c / 1200)
    out = {}
    for name, lo, hi in REGISTERS:
        sel = (ref_v > 0) & (hz >= lo) & (hz < hi)
        if sel.sum() < 10:
            continue
        ok = (est_v[sel] > 0) & (np.abs(ref_c[sel] - est_c[sel]) < 50)
        out[name] = dict(rpa=float(ok.mean()), frames=int(sel.sum()))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", help="MDB-stem-synth folder")
    ap.add_argument("--synthetic", action="store_true", help="generate and use a synthetic set")
    ap.add_argument("--methods", nargs="+", default=["yin"], choices=list(METHODS))
    ap.add_argument("--max-files", type=int)
    ap.add_argument("--out", default="results/desktop_baselines.json")
    args = ap.parse_args()

    if args.synthetic:
        folder = make_synthetic(os.path.join("results", "synthetic_set"))
    elif args.data:
        folder = args.data
    else:
        ap.error("pass --data or --synthetic")
    files = pairs(folder, args.max_files)
    if not files:
        raise SystemExit(f"no audio_stems/*.wav with matching annotation_stems/*.csv in {folder}")

    results = {}
    for method in args.methods:
        fn = METHODS[method]
        rows, regs, t0 = [], {}, time.time()
        for i, (wav, csv_path) in enumerate(files):
            print(f"{method}: {i + 1}/{len(files)} {os.path.basename(wav)}", end="\r")
            x = load_audio(wav)
            ref_t, ref_f = load_ref(csv_path)
            est_t, est_f = fn(x)
            rows.append(score(ref_t, ref_f, est_t, est_f))
            for k, v in score_registers(ref_t, ref_f, est_t, est_f).items():
                regs.setdefault(k, []).append(v)
        print()
        agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
        agg["by_register_rpa"] = {
            k: float(np.average([v["rpa"] for v in vs], weights=[v["frames"] for v in vs]))
            for k, vs in regs.items()}
        agg["files"] = len(rows)
        agg["seconds"] = round(time.time() - t0, 1)
        results[method] = agg

    print(f"\n{'method':8s} {'RPA':>7s} {'RCA':>7s} {'VoxRec':>7s} {'FA':>7s}   RPA low/mid/high")
    for m, r in results.items():
        reg = r["by_register_rpa"]
        regtxt = " / ".join(f"{100 * reg[k]:.1f}" if k in reg else "-" for k in ("low", "mid", "high"))
        print(f"{m:8s} {100 * r['rpa']:6.1f}% {100 * r['rca']:6.1f}% {100 * r['voicing_recall']:6.1f}% "
              f"{100 * r['false_alarm']:6.1f}%   {regtxt}")
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
