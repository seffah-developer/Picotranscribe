"""Average board power per estimator mode, from the INA219 (E lines), with a steady test tone.

    python power_test.py --out results/power            # modes 0, 1, 2 + silence, spinning and sleeping
    python power_test.py --seconds 30 --freq 220

For each mode the DAC plays one continuous tone (so every frame passes the gate and runs the
estimator), the pitch log is switched off (so USB traffic is the same in every mode), and the
mean power over --seconds is recorded after a short settle. A last run with no tone gives the
"silence" baseline, where the energy gate skips the estimator.

Energy per 10 ms frame = mean power x 10 ms. Extra energy of mode X over mode 1 =
(P_X - P_1) x 10 ms, which isolates the cost of the estimator because everything else on the
board (radio off, OLED, mic, DAC, amplifier) is the same in every run.
"""
import argparse
import json
import os
import time

import numpy as np

from picolink import PicoLink

HOP_S = 0.010


def measure(link, seconds, settle):
    link.read_lines_for(settle)                       # let power settle, discard
    lines = link.read_lines_for(seconds)
    e = []
    for l in lines:
        if l.startswith("E,"):
            _, _, n, v, ma, mw = l.split(",")
            e.append((int(n), float(v), float(ma), float(mw)))
    return np.array(e) if e else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--settle", type=float, default=3.0)
    ap.add_argument("--freq", type=float, default=440.0)
    ap.add_argument("--level", type=float, default=0.0)
    ap.add_argument("--out", default="results/power")
    ap.add_argument("--lowpower", type=int, nargs="+", default=[0, 1],
                    help="low-power waiting settings to measure: 0 = cores spin, 1 = cores sleep (WFE)")
    args = ap.parse_args()

    link = PicoLink(args.port)
    link.send("x")
    link.send("q")                                    # no P lines: same USB load in every mode
    link.send("i")
    info = [l for l in link.read_lines_for(0.5) if l.startswith("#")]
    if not any("ina219=ok" in l for l in info):
        raise SystemExit("The Pico reports no INA219 (send 'i' in the Serial Monitor to check). "
                         f"Info lines: {info}")

    runs = []
    plan = [(lp, mode, tone) for lp in args.lowpower for mode, tone in ((0, True), (1, True), (2, True), (2, False))]
    for lp, mode, tone in plan:
        name = f"{'sleep' if lp else 'spin '} mode {mode}" + ("" if tone else " silence")
        link.send(f"z {lp}")
        link.send(f"m {mode}")
        link.send(f"t {args.freq} 0 {args.level:g}" if tone else "n")
        link.send("b")
        print(f"{name}: measuring {args.seconds:.0f} s ...", flush=True)
        e = measure(link, args.seconds, args.settle)
        link.send("b")
        timing = [l for l in link.read_lines_for(0.5) if l.startswith("# timing")]
        link.send("n")
        if e is None:
            raise SystemExit("No E lines: is the INA219 wired and is the new firmware flashed?")
        r = dict(name=name, lowpower=lp, mode=mode, tone=tone, seconds=len(e),
                 mean_mW=float(np.average(e[:, 3], weights=e[:, 0])),
                 std_mW_1s=float(np.std(e[:, 3])),
                 mean_mA=float(np.average(e[:, 2], weights=e[:, 0])),
                 mean_V=float(np.average(e[:, 1], weights=e[:, 0])),
                 timing=timing[-1][2:] if timing else "")
        r["energy_per_frame_mJ"] = r["mean_mW"] * HOP_S
        runs.append(r)
    link.send("z 1")
    link.send("p")
    link.close()

    print(f"\n{'run':22s} {'power mW':>9s} {'+-1s':>6s} {'mA':>7s} {'V':>6s} {'mJ/frame':>9s} {'vs mode1':>9s}")
    for r in runs:
        p1 = next(q["mean_mW"] for q in runs if q["mode"] == 1 and q["tone"] and q["lowpower"] == r["lowpower"])
        r["extra_vs_mode1_uJ_per_frame"] = (r["mean_mW"] - p1) * HOP_S * 1000
        print(f"{r['name']:22s} {r['mean_mW']:9.1f} {r['std_mW_1s']:6.1f} {r['mean_mA']:7.2f} "
              f"{r['mean_V']:6.3f} {r['energy_per_frame_mJ']:9.3f} {r['extra_vs_mode1_uJ_per_frame']:+8.0f} uJ")
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "power.json"), "w") as f:
        json.dump(dict(args=vars(args), runs=runs, info=info,
                       time=time.strftime("%Y-%m-%d %H:%M:%S")), f, indent=2)
    print(f"saved {args.out}/power.json")


if __name__ == "__main__":
    main()
