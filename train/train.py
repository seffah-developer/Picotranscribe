"""Train the PicoTranscribe pitch network on features from prepare_data.py.

    python train.py --data data --out runs/base
    python train.py --data data --out runs/w2 --width 2          # wider model (co-design sweep)
    python train.py --data data --out runs/kd --teacher-weight 0.3   # needs prepare_data --teacher pesto
    python train.py --data data --out runs/base_syn --synth-frac 0.2  # + pure tones / noise-only frames

Model: CMND curve (223 lags) + frame energy -> 3 small 1-D convolutions -> dense -> 300 pitch
bins (20 cents, 70-2200 Hz) + 1 unvoiced class. Built from Conv2D(1 x k) layers so the INT8
TFLite model only needs RESHAPE, CONV_2D and FULLY_CONNECTED on the Pico.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F  # noqa: E402


def load_split(path):
    d = np.load(path)
    return {k: d[k] for k in d.files}


def targets(split, teacher_weight=0.0, teacher_conf=0.5):
    f0 = split["f0"].astype(np.float64)
    y = F.soft_label(np.where(f0 > 0, f0, 0.0))
    w = (f0 >= 0).astype(np.float32)                       # -1 = out of range -> ignored
    if teacher_weight > 0 and "t_f0" in split:
        tf0 = split["t_f0"].astype(np.float64)
        conf = split["t_conf"].astype(np.float64)
        ok = (conf > teacher_conf) & (tf0 >= F.FMIN) & (tf0 <= F.FMAX)
        yt = F.soft_label(np.where(ok, tf0, 0.0))
        y = ((1 - teacher_weight) * y + teacher_weight * yt).astype(np.float32)
    return y, w


def build_model(width=1.0, seed=0, batch_size=None):
    """batch_size=1 builds the static-shape copy used for export to TFLite Micro."""
    from tensorflow import keras
    keras.utils.set_random_seed(seed)
    c1, c2, c3, dense = (max(4, int(round(n * width))) for n in (8, 16, 16, 64))
    inp = keras.Input((F.N_IN,), batch_size=batch_size, name="features")
    x = keras.layers.Reshape((1, F.N_IN, 1))(inp)
    x = keras.layers.Conv2D(c1, (1, 7), strides=(1, 2), padding="same", activation="relu")(x)
    x = keras.layers.Conv2D(c2, (1, 7), strides=(1, 2), padding="same", activation="relu")(x)
    x = keras.layers.Conv2D(c3, (1, 5), strides=(1, 2), padding="same", activation="relu")(x)
    x = keras.layers.Flatten()(x)
    x = keras.layers.Dense(dense, activation="relu")(x)
    x = keras.layers.Dropout(0.1)(x)
    out = keras.layers.Dense(F.N_OUT, name="logits")(x)
    return keras.Model(inp, out)


def count_macs(model):
    macs = 0
    for layer in model.layers:
        cfg = layer.__class__.__name__
        if cfg == "Conv2D":
            _, h, w, c_out = layer.output.shape
            kh, kw = layer.kernel_size
            macs += h * w * c_out * kh * kw * layer.input.shape[-1]
        elif cfg == "Dense":
            macs += layer.input.shape[-1] * layer.units
    return int(macs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="runs/base")
    ap.add_argument("--width", type=float, default=1.0, help="channel multiplier (1 = ~50k params)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--teacher-weight", type=float, default=0.0, help="weight of PESTO soft labels (0 = off)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--synth-frac", type=float, default=0.0,
                    help="add this fraction (of the MDB training frames) of synthetic near-pure tones "
                         "and noise-only frames (synth.py), e.g. 0.2")
    args = ap.parse_args()

    import tensorflow as tf
    from tensorflow import keras
    os.makedirs(args.out, exist_ok=True)
    tr = load_split(os.path.join(args.data, "train.npz"))
    va = load_split(os.path.join(args.data, "val.npz"))
    if args.teacher_weight > 0 and "t_f0" not in tr:
        raise SystemExit("teacher labels missing: rerun prepare_data.py with --teacher pesto")
    if args.synth_frac > 0:
        import synth
        n_syn = int(args.synth_frac * len(tr["f0"]))
        print(f"generating {n_syn} synthetic frames (pure tones + noise-only)...", flush=True)
        sy = synth.synth_frames(n_syn, np.random.default_rng(args.seed + 100))
        if "t_f0" in tr:                       # teacher label = ground truth for synthetic frames
            sy["t_f0"], sy["t_conf"] = sy["f0"].copy(), np.ones(len(sy["f0"]), np.float32)
        tr = {k: np.concatenate([tr[k], sy[k]]) for k in tr if k in sy}
        print(f"  kept {len(sy['f0'])} past the gate ({np.mean(sy['f0'] > 0) * 100:.0f}% tones)")
    xtr, xva = tr["x"].astype(np.float32), va["x"].astype(np.float32)
    ytr, wtr = targets(tr, args.teacher_weight)
    yva, wva = targets(va, 0.0)
    print(f"train {len(xtr)} frames, val {len(xva)} frames, inputs {F.N_IN}, classes {F.N_OUT}")

    model = build_model(args.width, args.seed)
    model.summary(print_fn=lambda s: None)
    params = model.count_params()
    macs = count_macs(model)
    print(f"model: {params} parameters (~{params / 1024:.0f} KB as INT8), {macs} MACs per frame")

    steps = int(np.ceil(len(xtr) / args.batch)) * args.epochs
    sched = keras.optimizers.schedules.CosineDecay(args.lr, steps, alpha=0.05)
    model.compile(optimizer=keras.optimizers.Adam(sched),
                  loss=keras.losses.CategoricalCrossentropy(from_logits=True))
    ckpt = os.path.join(args.out, "model.keras")
    t0 = time.time()
    hist = model.fit(xtr, ytr, sample_weight=wtr, validation_data=(xva, yva, wva),
                     epochs=args.epochs, batch_size=args.batch, verbose=2,
                     callbacks=[keras.callbacks.ModelCheckpoint(ckpt, save_best_only=True),
                                keras.callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    model = keras.models.load_model(ckpt)

    # quick validation scores (float model)
    keep = va["f0"] >= 0
    logits = model.predict(xva[keep], batch_size=4096, verbose=0)
    cm = va["cm"][keep].astype(np.float64)
    f_nn, v_nn = F.decode(logits, cm)
    f_y, v_y = F.yin_pick_batch(cm)
    s_nn = F.score(va["f0"][keep], f_nn, v_nn)
    s_y = F.score(va["f0"][keep], f_y, v_y)
    print(f"\nvalidation  {'':10s} RPA    RCA    VoxRec  FA     low    mid    high")
    for name, s in (("YIN", s_y), ("NN float", s_nn)):
        print(f"            {name:10s} " + "  ".join(f"{100 * s[k]:5.1f}" for k in
              ("rpa", "rca", "voicing_recall", "false_alarm", "rpa_low", "rpa_mid", "rpa_high")))
    info = dict(args=vars(args), params=params, macs=macs, train_seconds=round(time.time() - t0, 1),
                epochs_run=len(hist.history["loss"]), val_nn=s_nn, val_yin=s_y,
                history={k: [float(v) for v in vs] for k, vs in hist.history.items()})
    with open(os.path.join(args.out, "train_info.json"), "w") as f:
        json.dump(info, f, indent=2)
    print(f"saved {ckpt} and train_info.json")


if __name__ == "__main__":
    main()
