"""Checks that the firmware's neural pitch path gives the same answers as the Python pipeline.

Builds TFLite Micro + firmware/src/{yin.c, nn_pitch.cpp, nn_model_data.c} natively with g++
(the same C/C++ that runs on the Pico), runs both on 600 noisy test frames, and compares.

    python tests/native_nn/check_nn_parity.py --tflite train/runs/base/model_int8.tflite

Needs g++/gcc (macOS: Xcode command-line tools) and the train_env Python (tensorflow).
The first run compiles ~260 library files (a few minutes); later runs reuse them.
"""
import argparse
import concurrent.futures as cf
import os
import re
import subprocess
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FW = os.path.join(ROOT, "firmware")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "train"))
import features as F  # noqa: E402

P = os.path.join(FW, "lib", "pico-tflmicro", "src")
INC = [f"-I{P}", f"-I{P}/third_party/ruy", f"-I{P}/third_party/gemmlowp", f"-I{P}/third_party/flatbuffers/include",
       f"-I{P}/third_party/cmsis/CMSIS/Core/Include", f"-I{P}/third_party/cmsis_nn/Include", f"-I{P}/third_party/kissfft"]
DEF = ["-DTF_LITE_STATIC_MEMORY=1", "-DTF_LITE_DISABLE_X86_NEON=1", "-DCMSIS_NN=1", "-DARDUINO=1",
       "-DTF_LITE_USE_CTIME=1", "-DTFLITE_USE_CTIME=1"]
SKIP = ("micro_time.cpp", "system_setup.cpp", "debug_log.cpp", "_test.cpp", "test_helper", "/signal/", "kissfft")


def build(work):
    cm = open(os.path.join(FW, "cmake", "pico_tflmicro.cmake")).read()
    srcs = sorted({s.replace("${PICO_TFLMICRO_PATH}", os.path.join(FW, "lib", "pico-tflmicro"))
                   for s in re.findall(r"\$\{PICO_TFLMICRO_PATH\}/src/\S+?\.(?:cpp|cc|c)\b", cm)})
    srcs = [s for s in srcs if not any(k in s for k in SKIP)] + [os.path.join(HERE, "stubs.cpp")]
    obj = os.path.join(work, "obj")
    os.makedirs(obj, exist_ok=True)

    def one(f):
        o = os.path.join(obj, f.replace("/", "_").replace(":", "_") + ".o")
        if os.path.exists(o) and os.path.getmtime(o) > os.path.getmtime(f):
            return f, 0, ""
        cmd = (["gcc", "-O2", "-w"] if f.endswith(".c") else
               ["g++", "-std=c++17", "-O2", "-w", "-fno-rtti", "-fno-exceptions"]) + INC + DEF + ["-c", f, "-o", o]
        r = subprocess.run(cmd, capture_output=True, text=True)
        return f, r.returncode, r.stderr[-800:]
    with cf.ThreadPoolExecutor(os.cpu_count() or 4) as ex:
        bad = [(f, e) for f, rc, e in ex.map(one, srcs) if rc]
    if bad:
        raise SystemExit(f"{len(bad)} files failed, first: {bad[0][0]}\n{bad[0][1]}")
    exe = os.path.join(work, "nn_harness")
    lib = os.path.join(work, "libtflm_native.a")       # an archive links only what is used
    if os.path.exists(lib):
        os.remove(lib)
    subprocess.run(["ar", "rcs", lib] + sorted(os.path.join(obj, n) for n in os.listdir(obj)), check=True)
    objs = [lib]
    cmd = (["g++", "-std=c++17", "-O2", "-w"] + INC + DEF + [f"-I{FW}/src", os.path.join(HERE, "harness.cpp"),
           f"{FW}/src/nn_pitch.cpp", "-x", "c", f"{FW}/src/yin.c", f"{FW}/src/nn_model_data.c", "-x", "none"] +
           objs + ["-lm", "-o", exe])
    subprocess.run(cmd, check=True)
    return exe


def python_reference(frames, tflite_path):
    import tensorflow as tf
    db = F.frames_dbfs(frames)
    cm = F.cmnd_batch(frames)
    feat = F.make_features(cm, db)
    it = tf.lite.Interpreter(model_path=tflite_path)
    it.allocate_tensors()
    i_d, o_d = it.get_input_details()[0], it.get_output_details()[0]
    si, zi = i_d["quantization"]
    so, zo = o_d["quantization"]
    logits = []
    for v in feat:
        it.set_tensor(i_d["index"], np.clip(np.round(v / si) + zi, -128, 127).astype(np.int8)[None])
        it.invoke()
        logits.append((it.get_tensor(o_d["index"])[0].astype(np.float32) - zo) * so)
    return F.decode(np.array(logits), cm)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tflite", required=True, help="the model_int8.tflite that nn_model_data.c was made from")
    ap.add_argument("--work", default=os.path.join(HERE, "build"))
    args = ap.parse_args()
    exe = build(args.work)

    rng = np.random.default_rng(7)
    t = np.arange(F.WIN) / F.FS
    frames = []
    for k in range(600):
        f = 70 * (2200 / 70) ** rng.random()
        a = 10 ** (-rng.uniform(5, 45) / 20) * 0.5
        x = a * (np.sin(2 * np.pi * f * t + rng.uniform(0, 6)) + rng.uniform(0, .6) * np.sin(4 * np.pi * f * t)
                 + rng.uniform(0, .4) * np.sin(6 * np.pi * f * t))
        x = x * (k % 7 != 0) + a * 10 ** (-rng.uniform(0, 30) / 20) * rng.normal(size=F.WIN)
        frames.append(x.astype(np.float32))
    frames = np.array(frames)
    out = subprocess.run([exe], input=frames.tobytes(), capture_output=True, check=True)
    print(out.stderr.decode().strip())
    c = np.array([list(map(float, l.split())) for l in out.stdout.decode().splitlines() if l.strip()])
    f_py, v_py = python_reference(frames, args.tflite)
    v_c, f_c = c[:, 4].astype(bool), c[:, 1]
    both = v_c & v_py
    dc = np.abs(1200 * np.log2(f_c[both] / f_py[both]))
    agree = np.mean(v_c == v_py)
    print(f"voicing agreement {100 * agree:.2f}% | pitch difference on {both.sum()} voiced frames: "
          f"median {np.median(dc):.3f} c, max {dc.max():.2f} c")
    ok = agree > 0.98 and dc.max() < 10
    print("PASS" if ok else "FAIL (check that nn_model_data.c and --tflite come from the same export)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
