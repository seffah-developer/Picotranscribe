"""Serial link to the PicoTranscribe firmware (USB CDC)."""
import struct
import time

import serial
import serial.tools.list_ports

RPI_VID = 0x2E8A
MAGIC = b"\xA5\x5A"


DEBUG_PROBE_PID = 0x000C   # Raspberry Pi Debug Probe (CMSIS-DAP + UART) - not the firmware's port


def find_port():
    """Find the Pico's own USB serial port, skipping the Debug Probe."""
    picos, probes = [], []
    for p in serial.tools.list_ports.comports():
        if p.vid != RPI_VID:
            continue
        text = f"{p.description} {p.product or ''} {p.interface or ''}".lower()
        if p.pid == DEBUG_PROBE_PID or "debug" in text or "cmsis" in text:
            probes.append(p.device)
        else:
            picos.append(p.device)
    if len(picos) == 1:
        print(f"using Pico on {picos[0]}")
        return picos[0]
    if len(picos) > 1:
        raise SystemExit(f"Several Pico ports found {picos}; pass one with --port.")
    hint = f" (ignored Debug Probe port(s): {probes})" if probes else ""
    raise SystemExit("No Pico running the firmware found on USB" + hint + ". Pass --port explicitly "
                     "(e.g. /dev/tty.usbmodem* on macOS, COM5 on Windows, /dev/ttyACM0 on Linux).")


class PicoLink:
    def __init__(self, port=None, timeout=0.2):
        # write_timeout: if the Pico stops reading USB (crashed or hung firmware), fail instead of
        # blocking forever
        self.ser = serial.Serial(port or find_port(), 115200, timeout=timeout, write_timeout=3)
        time.sleep(0.2)
        self.ser.reset_input_buffer()

    def send(self, cmd):
        try:
            self.ser.write((cmd.strip() + "\n").encode())
            self.ser.flush()
        except serial.SerialTimeoutException:
            raise SystemExit("The Pico is not accepting commands (firmware hung or crashed). "
                             "Unplug/replug it and check the Serial Monitor for P lines.")

    def readline(self):
        line = self.ser.readline().decode(errors="replace").strip()
        return line or None

    def read_lines_for(self, seconds):
        """Collect text lines for `seconds`, each tagged with host receive time."""
        end = time.time() + seconds
        out = []
        while time.time() < end:
            line = self.readline()
            if line:
                out.append(line)
        return out

    def read_stream(self, seconds):
        """Read binary audio frames (after sending 's'). Returns int16 samples as bytes."""
        end = time.time() + seconds
        buf = bytearray()
        audio = bytearray()
        while time.time() < end:
            buf += self.ser.read(4096)
            while True:
                i = buf.find(MAGIC)
                if i < 0:
                    del buf[:-1]
                    break
                if len(buf) < i + 4:
                    break
                (n,) = struct.unpack_from("<H", buf, i + 2)
                need = i + 4 + 2 * n
                if n == 0 or n > 4096:
                    del buf[:i + 2]            # false sync, skip
                    continue
                if len(buf) < need:
                    break
                audio += buf[i + 4:need]
                del buf[:need]
        return bytes(audio)

    def close(self):
        self.ser.close()


def parse_line(line):
    """Parse one firmware text line into (kind, dict) or (None, None)."""
    parts = line.split(",")
    try:
        if parts[0] == "P" and len(parts) == 8:
            return "P", dict(t_us=int(parts[1]), frame=int(parts[2]), f0=float(parts[3]),
                             conf=float(parts[4]), voiced=int(parts[5]),
                             dbfs=float(parts[6]), proc_us=int(parts[7]))
        if parts[0] == "T" and len(parts) == 3:
            return "T", dict(t_us=int(parts[1]), freq=float(parts[2]))
        if parts[0] == "N" and len(parts) == 2:
            return "N", dict(t_us=int(parts[1]))
        if parts[0] == "S" and len(parts) == 6:
            return "S", dict(t_us=int(parts[1]), frames=int(parts[2]), overruns=int(parts[3]),
                             proc_mean_us=float(parts[4]), proc_max_us=int(parts[5]))
    except ValueError:
        pass
    return None, None
