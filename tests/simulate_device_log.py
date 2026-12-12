"""Generates a fake firmware log (T/P/N/S lines) from synthetic tones so the
eval_tones.py analysis can be tested without hardware.

    python tests/simulate_device_log.py OUT_DIR
    python host/eval_tones.py --analyze OUT_DIR/log.txt
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "host"))
from yin_ref import FS, HOP, WIN, frame_dbfs, yin_frame  # noqa: E402


def main(outdir):
    rng = np.random.default_rng(1)
    notes = list(range(40, 97, 4))
    dur, gap, acoustic_delay = 0.8, 0.4, 0.002
    seg = []
    for m in notes:
        f = 440 * 2 ** ((m - 69) / 12)
        n_on, n_off = int(dur * FS), int(gap * FS)
        t = np.arange(n_on) / FS
        x = sum((0.5 / k) * np.sin(2 * np.pi * k * f * t) for k in range(1, 5) if k * f < FS / 2) * 0.02
        seg.append((f, np.r_[np.zeros(int(acoustic_delay * FS)), x, np.zeros(n_off)]))
    audio = np.concatenate([s for _, s in seg]) + rng.normal(0, 1e-4, sum(len(s) for _, s in seg))

    lines, t0, pos = [], 1_000_000, 0
    for f, s in seg:
        lines.append(f"T,{t0 + int(pos / FS * 1e6)},{f:.4f}")
        lines.append(f"N,{t0 + int((pos + int(dur * FS)) / FS * 1e6)}")
        pos += len(s)
    padded = np.r_[np.zeros(WIN - HOP), audio].astype(np.float32)
    plines = []
    for i in range(len(audio) // HOP):
        fr = padded[i * HOP:i * HOP + WIN]
        t_us = t0 + int((i + 1) * HOP / FS * 1e6)
        db = frame_dbfs(fr)
        f0, _, conf, v = yin_frame(fr) if db > -60 else (0, 1, 0, False)
        proc = int(rng.normal(900, 40)) if db > -60 else int(rng.normal(60, 5))
        plines.append((t_us, f"P,{t_us},{i},{f0 if v else 0:.3f},{conf:.3f},{int(v)},{db:.1f},{proc}"))
    tagged = [(int(l.split(",")[1]), l) for l in lines] + plines
    tagged.sort(key=lambda p: p[0])
    out = [l for _, l in tagged] + [f"S,{tagged[-1][0]},100,0,500.0,1000"]
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "log.txt"), "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"wrote {len(out)} lines to {outdir}/log.txt")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/sim")
