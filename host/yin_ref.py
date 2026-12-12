"""NumPy reference of the firmware YIN (firmware/src/yin.c), step for step.

Used for (1) checking the C port is correct and (2) desktop baselines on
datasets, so desktop and on-device numbers come from the same algorithm.
"""
import numpy as np

FS = 16000
HOP = 160
WIN = 512
FMIN = 70.0
FMAX = 2200.0
THRESH = 0.15
GATE_DBFS = -60.0


def frame_dbfs(x):
    return 20.0 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))) + 1e-12)


def yin_frame(x, fs=FS, fmin=FMIN, fmax=FMAX, threshold=THRESH):
    """Returns (f0_hz, cmnd, confidence, voiced) for one frame, matching yin.c."""
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    tau_min = max(2, int(np.floor(fs / fmax)))
    tau_max = min(int(np.ceil(fs / fmin)), n // 2)
    top = tau_max + 1
    W = n - top

    d = np.zeros(top + 1, dtype=np.float64)
    base = x[:W].astype(np.float64)
    for tau in range(1, top + 1):
        diff = base - x[tau:tau + W]
        d[tau] = np.dot(diff, diff)

    cmnd = np.ones_like(d)
    running = np.cumsum(d[1:])
    taus = np.arange(1, top + 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cmnd[1:] = np.where(running > 0, d[1:] * taus / running, 1.0)

    # First dip below threshold; take the lowest point of the whole dip (see yin.c, step 4).
    best, voiced = -1, True
    for tau in range(tau_min, tau_max + 1):
        if cmnd[tau] < threshold:
            end = tau
            while end + 1 <= tau_max and cmnd[end + 1] < threshold:
                end += 1
            best = tau + int(np.argmin(cmnd[tau:end + 1]))
            break
    if best < 0:
        voiced = False
        best = tau_min + int(np.argmin(cmnd[tau_min:tau_max + 1]))

    tau_f = float(best)
    if 1 < best < top:
        s0, s1, s2 = cmnd[best - 1], cmnd[best], cmnd[best + 1]
        denom = s0 - 2 * s1 + s2
        if abs(denom) > 1e-12:
            tau_f += float(np.clip(0.5 * (s0 - s2) / denom, -1.0, 1.0))
    conf = float(np.clip(1.0 - cmnd[best], 0.0, 1.0))
    return fs / tau_f, float(cmnd[best]), conf, voiced


def yin_track(audio, fs=FS, hop=HOP, win=WIN, gate_dbfs=GATE_DBFS, **kw):
    """Streaming-style track: frame i ends at sample (i+1)*hop, like the firmware.

    Returns times (s, at frame end) and f0 (Hz, 0 = unvoiced).
    """
    audio = np.asarray(audio, dtype=np.float32)
    padded = np.concatenate([np.zeros(win - hop, np.float32), audio])
    n_frames = len(audio) // hop
    times = np.zeros(n_frames)
    f0 = np.zeros(n_frames)
    for i in range(n_frames):
        frame = padded[i * hop: i * hop + win]
        times[i] = (i + 1) * hop / fs
        if frame_dbfs(frame) <= gate_dbfs:
            continue
        hz, _, _, voiced = yin_frame(frame, fs=fs, **kw)
        if voiced:
            f0[i] = hz
    return times, f0
