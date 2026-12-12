"""Checks the firmware YIN (C, compiled natively) against the NumPy reference
and against known pitches across the E2..C7 range.

    python tests/test_yin_equivalence.py
"""
import os
import subprocess
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "host"))
from yin_ref import yin_frame, WIN, FS  # noqa: E402


def build_native():
    exe = os.path.join(tempfile.gettempdir(), "yin_native_test")
    src = os.path.join(ROOT, "firmware", "src")
    subprocess.run(["gcc", "-O2", "-Wall", "-I", src,
                    os.path.join(ROOT, "tests", "yin_native_test.c"),
                    os.path.join(src, "yin.c"), "-lm", "-o", exe], check=True)
    return exe


def harmonic_tone(f0, n=WIN, fs=FS, snr_db=30, rng=None):
    t = np.arange(n) / fs
    x = sum((0.6 / k) * np.sin(2 * np.pi * k * f0 * t + rng.uniform(0, 6.28))
            for k in range(1, 6) if k * f0 < fs / 2)
    x = x / np.max(np.abs(x)) * 0.3
    noise = rng.normal(0, 0.3 / (10 ** (snr_db / 20)), n)
    return (x + noise).astype(np.float32)


def cents(a, b):
    return 1200 * np.log2(a / b)


def main():
    exe = build_native()
    rng = np.random.default_rng(0)
    midis = np.arange(40, 97)                 # E2 .. C7
    f0s = 440.0 * 2 ** ((midis - 69) / 12)
    frames = [harmonic_tone(f, rng=rng) for f in f0s]
    frames.append(rng.normal(0, 0.1, WIN).astype(np.float32))   # noise: should be unvoiced

    out = subprocess.run([exe], input=np.concatenate(frames).tobytes(),
                         capture_output=True, check=True).stdout.decode().split("\n")
    c_res = [tuple(map(float, l.split())) for l in out if l.strip()]
    assert len(c_res) == len(frames), (len(c_res), len(frames))

    worst_c_vs_py, worst_truth, fails = 0.0, 0.0, []
    for i, frame in enumerate(frames[:-1]):
        c_f0, _, c_v = c_res[i]
        p_f0, _, _, p_v = yin_frame(frame)
        worst_c_vs_py = max(worst_c_vs_py, abs(cents(c_f0, p_f0)))
        err = abs(cents(c_f0, f0s[i]))
        worst_truth = max(worst_truth, err)
        if not c_v or err > 50:
            fails.append((int(midis[i]), round(f0s[i], 1), round(c_f0, 1), int(c_v)))

    print(f"C vs NumPy reference: worst diff {worst_c_vs_py:.3f} cents over {len(f0s)} notes")
    print(f"C vs ground truth   : worst error {worst_truth:.2f} cents (E2..C7, 30 dB SNR)")
    print(f"noise frame voiced  : {int(c_res[-1][2])} (expected 0)")
    if fails:
        print("FAILED notes (midi, true Hz, est Hz, voiced):", fails)
    ok = worst_c_vs_py < 1.0 and not fails and c_res[-1][2] == 0
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
