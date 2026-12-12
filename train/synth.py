"""Synthetic training / test frames for what MDB-stem-synth lacks but the Pico sees:

- near-pure tones (1-4 harmonics, often a single sine), as from the DAC + small speaker,
  at low levels and SNRs, sometimes with the bass cut by the speaker;
- noise-only frames that are loud enough to pass the -60 dBFS gate (room, amp and mic noise,
  mains hum), labelled unvoiced.

Frames are built exactly like the firmware's (512 samples), so they go through the same
CMND + feature code as the real data.
"""
import numpy as np

import features as F


def _coloured(shape, rng, kind):
    w = rng.normal(size=shape)
    if kind == "white":
        return w
    spec = np.fft.rfft(w, axis=-1)
    f = np.maximum(np.arange(spec.shape[-1]), 1)
    spec /= np.sqrt(f) if kind == "pink" else f
    return np.fft.irfft(spec, shape[-1], axis=-1)


def _rms(x):
    return np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True)) + 1e-12


def synth_frames(n, rng, tone_frac=0.6, chunk=4000, store_cmnd=False):
    """Returns dict(x=features float16, f0=Hz (0 = unvoiced), kind=2) for frames past the gate."""
    from scipy.signal import butter, sosfilt
    pad = 256                                   # filter warm-up, dropped
    L = F.WIN + pad
    t = np.arange(L) / F.FS
    xs, fs_, cms = [], [], []
    made = 0
    while made < n:
        m = min(chunk, n - made)
        tonal = rng.random(m) < tone_frac
        f0 = np.exp(rng.uniform(np.log(F.FMIN * 1.02), np.log(F.FMAX * 0.98), m))
        sig = np.zeros((m, L))
        n_h = np.where(rng.random(m) < 0.45, 1, rng.integers(2, 5, m))       # 45% pure sines
        for h in range(1, 5):
            on = (n_h >= h) & (h * f0 < F.FS / 2)
            amp = np.where(h == 1, 1.0, rng.uniform(0.05, 0.7, m) / h)
            ph = rng.uniform(0, 2 * np.pi, m)
            sig += (on * amp)[:, None] * np.sin(2 * np.pi * (h * f0)[:, None] * t[None, :] + ph[:, None])
        sig *= tonal[:, None]
        # level of the tone, -50 .. -12 dBFS
        sig *= 10 ** (rng.uniform(-50, -12, m) / 20)[:, None] / _rms(sig)
        # small-speaker bass cut on half of the tones (one cutoff per chunk)
        if rng.random() < 0.5:
            sos = butter(2, rng.uniform(60, 300), btype="highpass", fs=F.FS, output="sos")
            sig = sosfilt(sos, sig, axis=-1)
        # noise: tones get SNR 0..40 dB; noise-only frames get an absolute level -62 .. -25 dBFS
        noise = _coloured((m, L), rng, rng.choice(["white", "pink", "brown"]))
        snr = rng.uniform(0, 40, m)
        lvl_tone = _rms(sig)[:, 0] * 10 ** (-snr / 20)
        lvl_noise = 10 ** (rng.uniform(-62, -25, m) / 20)
        noise *= (np.where(tonal, lvl_tone, lvl_noise) / _rms(noise)[:, 0])[:, None]
        y = sig + noise
        hum = rng.random(m) < 0.3                                         # 60 Hz mains hum
        if hum.any():
            h = sum((0.7 ** k) * np.sin(2 * np.pi * 60 * (k + 1) * t + rng.uniform(0, 6.28)) for k in range(4))
            y += (hum * _rms(y)[:, 0] * 10 ** (-rng.uniform(0, 25, m) / 20))[:, None] * h[None, :] / _rms(h)
        y += rng.normal(0, 10 ** (-80 / 20), y.shape)                    # mic self-noise
        frames = np.clip(y[:, pad:], -1, 1).astype(np.float32)
        db = F.frames_dbfs(frames)
        keep = db > F.GATE_DBFS
        cm = F.cmnd_batch(frames[keep])
        xs.append(F.make_features(cm, db[keep]).astype(np.float16))
        if store_cmnd:
            cms.append(cm.astype(np.float32))
        fs_.append(np.where(tonal, f0, 0.0)[keep].astype(np.float32))
        made += m
    x, f = np.concatenate(xs), np.concatenate(fs_)
    out = dict(x=x, f0=f, kind=np.full(len(f), 2, np.int8))
    if store_cmnd:
        out["cm"] = np.concatenate(cms)
    return out


def synth_test(n=20000, seed=1234):
    """Fixed synthetic test set (with linear CMND) for export.py: device-like tones + noise."""
    rng = np.random.default_rng(seed)
    return synth_frames(n, rng, store_cmnd=True)
