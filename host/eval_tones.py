"""On-device evaluation with DAC-played tones (exact ground truth).

The Pico plays each note through the DAC -> amp -> speaker, its own mic hears it,
and the firmware logs pitch per 10 ms frame. This script sweeps the notes, then
reports accuracy, voicing, latency and compute-time statistics.

    python eval_tones.py --out results/yin_baseline            # full E2..C7 sweep
    python eval_tones.py --lo 52 --hi 84 --step 2 --dur 1000    # quicker subset
    python eval_tones.py --analyze results/yin_baseline/log.txt # re-analyse a saved log

Outputs in --out: log.txt (raw device lines), frames.csv, tones.csv, summary.json, plots.
"""
import argparse
import csv
import json
import os

import numpy as np

from picolink import parse_line

REGISTERS = [("low (<200 Hz)", 0, 200), ("mid (200-800 Hz)", 200, 800), ("high (>800 Hz)", 800, 1e9)]


def midi_to_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def cents(a, b):
    return 1200.0 * np.log2(a / b)


def pct(v, q):
    return float(np.percentile(v, q)) if len(v) else float("nan")


def analyze(lines, settle_ms=150.0):
    P, tones, stats = [], [], []
    cur = None
    for line in lines:
        kind, d = parse_line(line)
        if kind == "P":
            P.append(d)
        elif kind == "T":
            cur = dict(t_on=d["t_us"], freq=d["freq"], t_off=None)
            tones.append(cur)
        elif kind == "N" and cur is not None and cur["t_off"] is None:
            cur["t_off"] = d["t_us"]
        elif kind == "S":
            stats.append(d)
    if not P:
        raise SystemExit("No pitch (P) lines received. Usually this means the wrong serial port was used "
                         "(e.g. the Debug Probe) or the Serial Monitor still has the port open. "
                         "Close the Serial Monitor and pass --port with the Pico's port.")
    t = np.array([p["t_us"] for p in P], dtype=np.int64)
    f0 = np.array([p["f0"] for p in P])
    voiced = np.array([p["voiced"] for p in P], dtype=bool)
    proc = np.array([p["proc_us"] for p in P], dtype=float)
    dbfs = np.array([p["dbfs"] for p in P])

    truth = np.zeros(len(P))                     # 0 = silence (gap between tones)
    per_tone = []
    for tn in tones:
        if tn["t_off"] is None:
            continue
        seg = (t >= tn["t_on"]) & (t < tn["t_off"])
        truth[seg] = tn["freq"]
        steady = (t >= tn["t_on"] + settle_ms * 1000) & (t < tn["t_off"])
        ok = np.zeros(len(P), bool)
        ok[voiced] = np.abs(cents(f0[voiced], tn["freq"])) < 50
        ok_chroma = np.zeros(len(P), bool)
        if voiced.any():
            c = cents(f0[voiced], tn["freq"])
            ok_chroma[voiced] = np.abs(((c + 600) % 1200) - 600) < 50
        n_st = int(steady.sum())
        hit = np.where(seg & ok)[0]
        lat_ms = float((t[hit[0]] + proc[hit[0]] - tn["t_on"]) / 1000) if len(hit) else float("nan")
        st_voiced = steady & voiced
        med_err = float(np.median(cents(f0[st_voiced], tn["freq"]))) if st_voiced.any() else float("nan")
        per_tone.append(dict(
            freq=tn["freq"], midi=round(69 + 12 * np.log2(tn["freq"] / 440), 2),
            frames=n_st,
            rpa=float((steady & ok).sum() / n_st) if n_st else float("nan"),
            rca=float((steady & ok_chroma).sum() / n_st) if n_st else float("nan"),
            voicing_recall=float(st_voiced.sum() / n_st) if n_st else float("nan"),
            median_err_cents=med_err,
            onset_latency_ms=lat_ms))

    silence = truth == 0
    if tones:                                    # only count silence inside the sweep
        silence &= (t > tones[0]["t_on"]) & (t < max(x["t_off"] or 0 for x in tones))
    loud = dbfs > -60.0

    def agg(rows, key):
        v = np.array([r[key] for r in rows], float)
        v = v[~np.isnan(v)]
        return float(v.mean()) if len(v) else float("nan")

    lat = np.array([r["onset_latency_ms"] for r in per_tone], float)
    lat = lat[~np.isnan(lat)]
    summary = dict(
        n_frames=int(len(P)), n_tones=len(per_tone),
        rpa=agg(per_tone, "rpa"), rca=agg(per_tone, "rca"),
        voicing_recall=agg(per_tone, "voicing_recall"),
        voicing_false_alarm=float(voiced[silence].mean()) if silence.any() else float("nan"),
        onset_latency_ms=dict(mean=float(lat.mean()) if len(lat) else float("nan"),
                              p50=pct(lat, 50), p95=pct(lat, 95), detected=int(len(lat))),
        compute_us_all_frames=dict(mean=float(proc.mean()), p50=pct(proc, 50), p95=pct(proc, 95),
                                   p99=pct(proc, 99), max=float(proc.max())),
        compute_us_gated_on=dict(mean=float(proc[loud].mean()) if loud.any() else float("nan"),
                                 p95=pct(proc[loud], 95)),
        frames_skipped_by_gate=float((~loud).mean()),
        overruns=int(stats[-1]["overruns"]) if stats else None,
        by_register={},
        latency_budget_note="onset latency = acoustic + window buffering (~32-42 ms) + compute",
    )
    for name, lo, hi in REGISTERS:
        rows = [r for r in per_tone if lo <= r["freq"] < hi]
        summary["by_register"][name] = dict(n=len(rows), rpa=agg(rows, "rpa"), rca=agg(rows, "rca"),
                                            onset_latency_ms=agg(rows, "onset_latency_ms"))
    frames = dict(t_us=t, f0=f0, voiced=voiced, truth=truth, proc_us=proc, dbfs=dbfs)
    return summary, per_tone, frames


def save(outdir, lines, summary, per_tone, frames):
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "log.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(outdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(outdir, "tones.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_tone[0].keys()) if per_tone else ["freq"])
        w.writeheader()
        w.writerows(per_tone)
    with open(os.path.join(outdir, "frames.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(list(frames.keys()))
        w.writerows(zip(*[frames[k] for k in frames]))
    try:
        plot(outdir, per_tone, frames)
    except Exception as e:                      # plotting is optional
        print("plotting skipped:", e)


def plot(outdir, per_tone, frames):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    if per_tone:
        m = [r["midi"] for r in per_tone]
        fig, ax = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        ax[0].plot(m, [100 * r["rpa"] for r in per_tone], "o-", label="RPA (50 c)")
        ax[0].plot(m, [100 * r["rca"] for r in per_tone], "s--", label="RCA")
        ax[0].set_ylabel("% steady frames")
        ax[0].legend()
        ax[1].plot(m, [r["onset_latency_ms"] for r in per_tone], "o-")
        ax[1].set_ylabel("onset latency (ms)")
        ax[1].set_xlabel("MIDI note")
        fig.tight_layout()
        fig.savefig(os.path.join(outdir, "accuracy_latency_by_note.png"), dpi=150)
        plt.close(fig)
    t = (frames["t_us"] - frames["t_us"][0]) / 1e6
    fig, ax = plt.subplots(figsize=(10, 4))
    tr = np.where(frames["truth"] > 0, frames["truth"], np.nan)
    est = np.where(frames["voiced"], frames["f0"], np.nan)
    ax.semilogy(t, tr, "k-", lw=3, alpha=0.3, label="ground truth (DAC)")
    ax.semilogy(t, est, ".", ms=2, label="Pico estimate")
    ax.set_xlabel("time (s)")
    ax.set_ylabel("Hz")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "pitch_track.png"), dpi=150)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(frames["proc_us"], bins=60)
    ax.set_xlabel("per-frame compute (us)")
    ax.set_ylabel("frames")
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "compute_hist.png"), dpi=150)
    plt.close(fig)


def print_summary(s):
    print(f"tones {s['n_tones']}, frames {s['n_frames']}, overruns {s['overruns']}")
    print(f"RPA {100 * s['rpa']:.1f}%  RCA {100 * s['rca']:.1f}%  "
          f"voicing recall {100 * s['voicing_recall']:.1f}%  false alarm {100 * s['voicing_false_alarm']:.1f}%")
    L = s["onset_latency_ms"]
    print(f"onset latency ms: mean {L['mean']:.1f}  p50 {L['p50']:.1f}  p95 {L['p95']:.1f}  "
          f"({L['detected']}/{s['n_tones']} detected)")
    C = s["compute_us_all_frames"]
    print(f"compute us: mean {C['mean']:.0f}  p50 {C['p50']:.0f}  p95 {C['p95']:.0f}  "
          f"p99 {C['p99']:.0f}  max {C['max']:.0f}  | gate skipped {100 * s['frames_skipped_by_gate']:.0f}% of frames")
    for name, r in s["by_register"].items():
        print(f"  {name:18s} n={r['n']:2d}  RPA {100 * r['rpa']:.1f}%  RCA {100 * r['rca']:.1f}%  "
              f"latency {r['onset_latency_ms']:.1f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--lo", type=int, default=40, help="lowest MIDI note (40 = E2)")
    ap.add_argument("--hi", type=int, default=96, help="highest MIDI note (96 = C7)")
    ap.add_argument("--step", type=int, default=1)
    ap.add_argument("--dur", type=int, default=800, help="tone length (ms)")
    ap.add_argument("--gap", type=int, default=400, help="silence between tones (ms)")
    ap.add_argument("--settle", type=float, default=150.0, help="ms after onset excluded from accuracy")
    ap.add_argument("--out", default="results/run")
    ap.add_argument("--analyze", help="analyse an existing log.txt instead of running a sweep")
    ap.add_argument("--level", type=float, default=0.0,
                    help="tone level in dB relative to normal (e.g. -20): lower = worse SNR at the mic")
    ap.add_argument("--mode", type=int, choices=[0, 1, 2],
                    help="pitch estimator on the Pico: 0 = YIN direct, 1 = YIN FFT, 2 = neural network")
    args = ap.parse_args()

    if args.analyze:
        with open(args.analyze) as f:
            lines = [l.strip() for l in f]
        outdir = os.path.dirname(os.path.abspath(args.analyze))
    else:
        from picolink import PicoLink
        link = PicoLink(args.port)
        link.send("x")
        link.send("p")
        if args.mode is not None:
            link.send(f"m {args.mode}")
        link.send("i")            # model size / params go into the log and summary
        link.send("b")            # reset the per-stage timers
        lines = link.read_lines_for(0.5)
        if args.mode is not None and not any(l.startswith(f"# mode={args.mode}") for l in lines):
            raise SystemExit(f"The Pico did not confirm mode {args.mode}. Is the new firmware flashed? "
                             f"(lines received: {[l for l in lines if l.startswith('#')]})")
        notes = list(range(args.lo, args.hi + 1, args.step))
        for i, m in enumerate(notes):
            f = midi_to_hz(m)
            print(f"[{i + 1}/{len(notes)}] MIDI {m}  {f:.2f} Hz", end="\r")
            link.send(f"t {f:.4f} {args.dur} {args.level:g}")
            lines += link.read_lines_for((args.dur + args.gap) / 1000.0)
        link.send("b")            # per-stage timing over the sweep (newer firmware)
        lines += link.read_lines_for(0.5)
        link.close()
        print()
        outdir = args.out

    summary, per_tone, frames = analyze(lines, settle_ms=args.settle)
    modes = [l for l in lines if l.startswith("# mode=")]
    summary["firmware_mode"] = modes[-1][2:] if modes else "unknown (old firmware or not set)"
    summary["tone_level_db"] = getattr(args, "level", 0.0)
    pw = []
    for l in lines:                       # E,t_us,readings,bus_V,current_mA,power_mW (INA219)
        if l.startswith("E,"):
            try:
                _, _, n, v, ma, mw = l.split(",")
                pw.append((int(n), float(v), float(ma), float(mw)))
            except ValueError:
                pass
    if pw:
        a = np.array(pw)
        wts = a[:, 0]
        summary["power"] = dict(seconds=len(pw), mean_mW=float(np.average(a[:, 3], weights=wts)),
                                mean_mA=float(np.average(a[:, 2], weights=wts)),
                                mean_V=float(np.average(a[:, 1], weights=wts)),
                                min_mW=float(a[:, 3].min()), max_mW=float(a[:, 3].max()))
    timing = [l for l in lines if l.startswith("# timing")]
    if timing:
        summary["stage_timing_line"] = timing[-1][2:]
        summary["stage_timing_us"] = {k: int(v) for k, v in
                                      (kv.split("=") for kv in timing[-1].split("|")[1].split(":")[1].split())}
    save(outdir, lines, summary, per_tone, frames)
    print_summary(summary)
    if "power" in summary:
        P = summary["power"]
        print(f"power (INA219, {P['seconds']} s): mean {P['mean_mW']:.1f} mW = {P['mean_mA']:.2f} mA at "
              f"{P['mean_V']:.3f} V  (1 s means ranged {P['min_mW']:.1f}-{P['max_mW']:.1f} mW)")
    if "stage_timing_us" in summary:
        print("per stage (frames past the gate), mean us:",
              "  ".join(f"{k} {v}" for k, v in summary["stage_timing_us"].items()))
    print(f"saved results to {outdir}/")


if __name__ == "__main__":
    main()
