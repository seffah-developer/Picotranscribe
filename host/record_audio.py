"""Record audio from the Pico's INMP441 to a WAV file, and check the mic works.

Examples
    python record_audio.py --seconds 5 --out test.wav
    python record_audio.py --seconds 3 --tone 440 --out a4.wav    # DAC plays A4 into the mic

With --tone, the script reports the FFT peak of the recording: if the mic,
I2S capture and DAC are all wired correctly it lands within a few Hz of the tone.
"""
import argparse

import numpy as np
import soundfile as sf

from picolink import PicoLink

FS = 16000


def fft_peak(x, fs=FS, fmin=50.0):
    x = x.astype(np.float64) * np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x, n=1 << int(np.ceil(np.log2(len(x))) + 1)))
    freqs = np.fft.rfftfreq((len(spec) - 1) * 2, 1 / fs)
    spec[freqs < fmin] = 0
    k = int(np.argmax(spec))
    if 0 < k < len(spec) - 1:                    # parabolic refinement on log magnitude
        a, b, c = np.log(spec[k - 1:k + 2] + 1e-12)
        k = k + 0.5 * (a - c) / (a - 2 * b + c)
    return k * fs / ((len(spec) - 1) * 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--out", default="recording.wav")
    ap.add_argument("--tone", type=float, help="play a DAC tone (Hz) while recording")
    args = ap.parse_args()

    link = PicoLink(args.port)
    link.send("q")
    if args.tone:
        link.send(f"t {args.tone} 0")
    link.send("s")
    raw = link.read_stream(args.seconds)
    link.send("x")
    if args.tone:
        link.send("n")
    link.send("p")
    link.close()

    x = np.frombuffer(raw, dtype="<i2")
    if len(x) == 0:
        raise SystemExit("No audio received. Check the USB port and that the firmware is running.")
    sf.write(args.out, x, FS, subtype="PCM_16")
    secs = len(x) / FS
    rms_dbfs = 20 * np.log10(np.sqrt(np.mean((x / 32768.0) ** 2)) + 1e-12)
    print(f"saved {args.out}: {secs:.2f} s ({len(x)} samples, expected ~{args.seconds * FS:.0f}), "
          f"level {rms_dbfs:.1f} dBFS, peak {np.max(np.abs(x))}")
    if np.max(np.abs(x)) == 0:
        print("WARNING: all zeros -> check SD wiring, 3.3 V power, and L/R tied to GND.")
    if args.tone:
        tail = x[int(0.3 * FS):].astype(np.float64)     # skip the onset
        peak = fft_peak(tail)
        err_cents = 1200 * np.log2(peak / args.tone)
        print(f"FFT peak {peak:.2f} Hz vs tone {args.tone:.2f} Hz ({err_cents:+.1f} cents)")


if __name__ == "__main__":
    main()
