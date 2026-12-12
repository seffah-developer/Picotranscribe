"""Shared front-end, labels and decoding for the PicoTranscribe neural pitch model.

Everything here mirrors the firmware exactly:
  framing  : firmware/src/main.c  (512-sample window, 160-sample hop, frame i ends at (i+1)*160)
  features : firmware/src/yin.c   (YIN difference function -> CMND, lags tau_min..tau_max)
  decoding : firmware/src/nn_pitch.cpp (argmax over pitch bins, local average, CMND refinement)
"""
import numpy as np

FS = 16000
HOP = 160
WIN = 512
FMIN, FMAX = 70.0, 2200.0
GATE_DBFS = -60.0

TAU_MIN = max(2, int(np.floor(FS / FMAX)))          # 7
TAU_MAX = min(int(np.ceil(FS / FMIN)), WIN // 2)    # 229
TOP = TAU_MAX + 1
W = WIN - TOP                                       # 282
N_CMND = TAU_MAX - TAU_MIN + 1                      # 223
N_IN = N_CMND + 1                                   # + frame energy

BIN_CENTS = 20.0
CENTS0 = 1200.0 * np.log2(FMIN / 10.0)              # bin 0 centre, cents re 10 Hz
N_BINS = int(np.ceil(1200.0 * np.log2(FMAX / FMIN) / BIN_CENTS)) + 1   # 300
UNVOICED = N_BINS                                   # extra class index
N_OUT = N_BINS + 1
BIN_C = CENTS0 + BIN_CENTS * np.arange(N_BINS)

CMND_CLIP = 2.0
REFINE_FRAC = 0.03       # +-3% lag search around the NN period (~ +-50 cents)
REFINE_MAX_CENTS = 50.0  # accept the refined pitch only if it stays this close to the NN guess
LOCAL_HALF = 4           # bins either side of the argmax used for the weighted average
USE_REFINE = False       # snap to the CMND minimum near the NN period (measured: slightly worse)
OCTAVE_THR = 0.0         # octave check: go up an octave while the CMND dips below this at half the
                         # period (0.15 = YIN's rule, 0 = off). Off by default: costs ~2 RPA on MDB
OCTAVE_FRAC = 0.03       # +-3% lag window for the octave check
VOICE_CMND_MAX = 0.0     # hybrid voicing gate (e.g. 0.3); off: costs ~5 RPA points on MDB


def hz_to_cents(f):
    return 1200.0 * np.log2(np.asarray(f, dtype=np.float64) / 10.0)


def cents_to_hz(c):
    return 10.0 * 2.0 ** (np.asarray(c, dtype=np.float64) / 1200.0)


# ------------------------------------------------------------------ framing
def frame_audio(x):
    """Frames exactly as the firmware sees them: frame i = samples [(i+1)*HOP - WIN, (i+1)*HOP)."""
    x = np.asarray(x, dtype=np.float32)
    padded = np.concatenate([np.zeros(WIN - HOP, np.float32), x])
    n = len(x) // HOP
    idx = np.arange(n)[:, None] * HOP + np.arange(WIN)[None, :]
    return padded[idx]


def frame_centre_times(n_frames):
    return ((np.arange(n_frames) + 1) * HOP - WIN / 2) / FS


def frames_dbfs(frames):
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    return 20.0 * np.log10(rms + 1e-12)


# ------------------------------------------------------------------ YIN front-end
def cmnd_batch(frames):
    """CMND curve (lags 0..TOP) for a batch of frames, via FFT, same maths as yin_diff_fft()."""
    f = frames.astype(np.float64)
    a = f[:, :W]
    A = np.fft.rfft(a, 1024)
    X = np.fft.rfft(f, 1024)
    r = np.fft.irfft(np.conj(A) * X, 1024)[:, :TOP + 1]
    e0 = np.sum(a * a, axis=1)
    cs = np.concatenate([np.zeros((len(f), 1)), np.cumsum(f * f, axis=1)], axis=1)
    etau = cs[:, W:W + TOP + 1] - cs[:, 0:TOP + 1]
    d = np.maximum(e0[:, None] + etau - 2.0 * r, 0.0)
    d[:, 0] = 0.0
    run = np.cumsum(d[:, 1:], axis=1)
    taus = np.arange(1, TOP + 1)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(run > 0, d[:, 1:] * taus / run, 1.0)
    return np.concatenate([np.ones((len(f), 1)), c], axis=1)      # (F, TOP+1)


# Log-spaced lag grid: the CMND is sampled at N_CMND lags from TAU_MIN to TAU_MAX with a constant
# ratio, so every octave gets the same number of inputs (~27 cents apart), like the pitch bins.
# A pitch change then shifts the pattern along the input instead of stretching it, which suits
# the convolutions. The firmware builds the same table (nn_pitch.cpp) and interpolates linearly.
LAG_GRID = TAU_MIN * (TAU_MAX / TAU_MIN) ** (np.arange(N_CMND) / (N_CMND - 1))
LAG_I0 = np.minimum(np.floor(LAG_GRID).astype(np.int64), TAU_MAX - 1)
LAG_FRAC = (LAG_GRID - LAG_I0).astype(np.float64)


def resample_cmnd(cmnd):
    """CMND (F, TOP+1) -> (F, N_CMND) on the log-lag grid, by linear interpolation."""
    a = cmnd[:, LAG_I0]
    b = cmnd[:, LAG_I0 + 1]
    return a + (b - a) * LAG_FRAC[None, :]


def make_features(cmnd, dbfs):
    """Model input: clipped log-lag CMND + a scaled frame-energy value."""
    feat = np.empty((len(cmnd), N_IN), np.float32)
    feat[:, :N_CMND] = np.clip(resample_cmnd(cmnd), 0.0, CMND_CLIP)
    feat[:, N_CMND] = np.clip((dbfs - GATE_DBFS) / 30.0, -1.0, 2.0)
    return feat


# ------------------------------------------------------------------ labels
def soft_label(f0_hz, sigma_cents=25.0):
    """Gaussian-blurred pitch label over the bins (rows sum to 1); f0 <= 0 -> unvoiced class."""
    f0 = np.asarray(f0_hz, dtype=np.float64)
    y = np.zeros((len(f0), N_OUT), np.float32)
    v = f0 > 0
    if v.any():
        c = hz_to_cents(f0[v])[:, None]
        g = np.exp(-0.5 * ((BIN_C[None, :] - c) / sigma_cents) ** 2)
        g /= np.maximum(g.sum(axis=1, keepdims=True), 1e-12)
        y[np.where(v)[0], :N_BINS] = g
    y[~v, UNVOICED] = 1.0
    return y


# ------------------------------------------------------------------ YIN baseline on a CMND curve
def yin_pick_batch(cmnd, threshold=0.15):
    """Vectorised copy of yin_pick(): returns (f0_hz, voiced)."""
    c = cmnd[:, TAU_MIN:TAU_MAX + 1]
    below = c < threshold
    has = below.any(axis=1)
    first = np.argmax(below, axis=1)
    best = np.empty(len(c), np.int64)
    for i in np.where(has)[0]:                       # lowest point of the first dip
        s = first[i]
        e = s
        while e + 1 < c.shape[1] and below[i, e + 1]:
            e += 1
        best[i] = s + int(np.argmin(c[i, s:e + 1]))
    best[~has] = np.argmin(c[~has], axis=1)
    tau = best + TAU_MIN
    return FS / parabolic_batch(cmnd, tau), has


def parabolic_batch(cmnd, tau):
    tau = np.asarray(tau)
    tf = tau.astype(np.float64)
    ok = (tau > 1) & (tau < TOP)
    i = np.where(ok)[0]
    s0, s1, s2 = cmnd[i, tau[i] - 1], cmnd[i, tau[i]], cmnd[i, tau[i] + 1]
    den = s0 - 2 * s1 + s2
    adj = np.where(np.abs(den) > 1e-12, 0.5 * (s0 - s2) / np.where(den == 0, 1, den), 0.0)
    tf[i] += np.clip(adj, -1.0, 1.0)
    return tf


# ------------------------------------------------------------------ NN decoding (mirrors C)
def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def decode(logits, cmnd=None, refine=USE_REFINE, voicing_threshold=0.5, octave_thr=OCTAVE_THR,
           voice_cmnd_max=VOICE_CMND_MAX):
    """logits (F, N_OUT) -> (f0_hz, voiced). Mirrors nn_estimate() in firmware/src/nn_pitch.cpp.

    With cmnd: optional refinement on the CMND curve, then the octave check.
    """
    p = softmax(np.asarray(logits, dtype=np.float64))
    voiced = (1.0 - p[:, UNVOICED]) > voicing_threshold
    if cmnd is not None and voice_cmnd_max > 0:          # hybrid voicing (nn_pitch.cpp)
        voiced &= np.min(np.asarray(cmnd)[:, TAU_MIN:TAU_MAX + 1], axis=1) < voice_cmnd_max
    k = np.argmax(p[:, :N_BINS], axis=1)
    f0 = np.zeros(len(p))
    for i in range(len(p)):
        lo, hi = max(0, k[i] - LOCAL_HALF), min(N_BINS, k[i] + LOCAL_HALF + 1)
        w = p[i, lo:hi]
        c = float(np.sum(w * BIN_C[lo:hi]) / max(np.sum(w), 1e-12))
        f = float(cents_to_hz(c))
        if cmnd is not None and octave_thr > 0:
            f = octave_up(cmnd[i], f, octave_thr)
        if refine and cmnd is not None:
            fr = refine_near(cmnd[i], FS / f)
            if abs(1200 * np.log2(fr / f)) < REFINE_MAX_CENTS:
                f = fr
        f0[i] = f
    return f0, voiced


def octave_up(cmnd_row, f, thr=OCTAVE_THR, frac=OCTAVE_FRAC):
    """Copy of octave_check() in nn_pitch.cpp: while the CMND dips below thr near half the
    period, the true period is the shorter one (YIN's first-dip rule), so double the pitch."""
    for _ in range(3):
        th = FS / f / 2.0
        lo = max(TAU_MIN, int(np.floor(th * (1 - frac))))
        hi = min(TAU_MAX, int(np.ceil(th * (1 + frac))))
        if lo > hi or np.min(cmnd_row[lo:hi + 1]) >= thr:
            break
        f *= 2.0
    return f


def refine_near(cmnd_row, tau_guess, frac=REFINE_FRAC):
    """Copy of yin_refine_near(): parabolic minimum of the CMND within +-frac of tau_guess."""
    lo = int(np.floor(tau_guess * (1 - frac)))
    hi = int(np.ceil(tau_guess * (1 + frac)))
    g = int(np.floor(tau_guess + 0.5))
    lo, hi = min(lo, g - 1), max(hi, g + 1)
    lo, hi = max(lo, TAU_MIN), min(hi, TAU_MAX)
    if lo > hi:
        return FS / tau_guess
    best = lo + int(np.argmin(cmnd_row[lo:hi + 1]))
    return float(FS / parabolic_batch(cmnd_row[None, :], np.array([best]))[0])


# ------------------------------------------------------------------ scoring
REGISTERS = [("low", 0.0, 200.0), ("mid", 200.0, 800.0), ("high", 800.0, 1e9)]


def score(f0_ref, f0_est, voiced_est):
    """Frame-level RPA / RCA (50 cents), voicing recall and false alarm, plus RPA per register."""
    f0_ref = np.asarray(f0_ref, float)
    ref_v = f0_ref > 0
    est_v = np.asarray(voiced_est, bool)
    out = {}
    ok = np.zeros(len(f0_ref), bool)
    okc = np.zeros(len(f0_ref), bool)
    both = ref_v & est_v
    if both.any():
        cents = 1200 * np.log2(np.asarray(f0_est)[both] / f0_ref[both])
        ok[both] = np.abs(cents) < 50
        okc[both] = np.abs(((cents + 600) % 1200) - 600) < 50
    nv = max(ref_v.sum(), 1)
    out["rpa"] = float(ok[ref_v].sum() / nv)
    out["rca"] = float(okc[ref_v].sum() / nv)
    out["voicing_recall"] = float(est_v[ref_v].sum() / nv)
    out["false_alarm"] = float(est_v[~ref_v].mean()) if (~ref_v).any() else float("nan")
    for name, lo, hi in REGISTERS:
        sel = ref_v & (f0_ref >= lo) & (f0_ref < hi)
        out[f"rpa_{name}"] = float(ok[sel].mean()) if sel.any() else float("nan")
    out["frames_voiced"] = int(ref_v.sum())
    out["frames_unvoiced"] = int((~ref_v).sum())
    return out
