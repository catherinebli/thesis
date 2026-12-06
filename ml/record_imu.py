#!/usr/bin/env python3
"""Record one piece from the 5-IMU suit (test/icm20948_mux5.ino) straight to a CSV.

Opens the Teensy's serial port, sends r<seconds>, and saves everything between
#REC_BEGIN and #REC_END as a clean CSV that multi_imu.load_session reads
directly (the # lines are dropped; the REC_BEGIN/REC_END info is kept in a
side file <name>.meta.txt).

    python ml/record_imu.py --subject S01 --piece P1                # 600 s
    python ml/record_imu.py --subject S01 --piece P1 --seconds 120
    python ml/record_imu.py --list                                  # show serial ports

Output: data/imu/<subject>_<piece>.csv (folders are created if missing).
Refuses to overwrite an existing file unless --force.
Close the Arduino Serial Monitor / Plotter first: only one program can hold the port.
Ctrl+C stops the recording early and keeps what was recorded.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

try:
    import serial
    from serial.tools import list_ports
except ImportError:
    sys.exit("pyserial is not installed: run  pip install pyserial")

ROOT = Path(__file__).resolve().parents[1]
TEENSY_VID = 0x16C0
MAX_S = 600                                   # REC_MAX_S in the sketch


def find_port() -> str:
    ports = list(list_ports.comports())
    teensy = [p for p in ports if p.vid == TEENSY_VID]
    if len(teensy) == 1:
        return teensy[0].device
    if not teensy:
        listing = "\n  ".join(f"{p.device}  {p.description}" for p in ports) or "(none)"
        sys.exit(f"No Teensy found. Is it plugged in? Serial ports:\n  {listing}\n"
                 "Pass the right one with --port.")
    sys.exit("Several Teensys found; pick one with --port: " + ", ".join(p.device for p in teensy))


def record(port: str, seconds: int, out: Path) -> int:
    meta = out.with_suffix(".meta.txt")
    try:
        ser = serial.Serial(port, 115200, timeout=1)
    except serial.SerialException as e:
        sys.exit(f"Could not open {port}: {e}\n(Is the Arduino Serial Monitor/Plotter still open?)")

    with ser:
        time.sleep(0.5)                        # opening the port can reset some boards
        ser.write(b"x")                        # end any recording left running
        time.sleep(0.2)
        ser.reset_input_buffer()               # drop plotter output
        ser.write(f"r{seconds}\n".encode())

        deadline = time.time() + 10
        begin = None
        while time.time() < deadline:          # skip plotter lines until REC_BEGIN
            line = ser.readline().decode(errors="replace").strip()
            if line.startswith("#REC_BEGIN"):
                begin = line
                break
        if begin is None:
            sys.exit("The Teensy never started recording (no #REC_BEGIN within 10 s). "
                     "Is icm20948_mux5.ino uploaded? Check the Serial Monitor for errors.")
        header = ser.readline().decode(errors="replace").strip()
        if not header.startswith("sample,t_s"):
            sys.exit(f"Unexpected header line: {header!r}")

        rows, end = 0, None
        print(f"Recording {seconds} s -> {out.relative_to(ROOT) if out.is_relative_to(ROOT) else out}"
              "   (Ctrl+C to stop early)")
        with open(out, "w", newline="") as f:
            f.write(header + "\n")
            try:
                last = time.time()
                while True:
                    line = ser.readline().decode(errors="replace").strip()
                    if not line:
                        if time.time() - last > 5:
                            print("\nNo data for 5 s; the Teensy may have been unplugged.")
                            break
                        continue
                    last = time.time()
                    if line.startswith("#REC_END"):
                        end = line
                        break
                    if line.startswith("#"):
                        continue
                    f.write(line + "\n")
                    rows += 1
                    if rows % 100 == 0:
                        print(f"\r  {rows / 100:6.0f} / {seconds} s", end="", flush=True)
            except KeyboardInterrupt:
                print("\nStopping early...")
                ser.write(b"x")
                t = time.time() + 3
                while time.time() < t:
                    line = ser.readline().decode(errors="replace").strip()
                    if line.startswith("#REC_END"):
                        end = line
                        break
                    if line and not line.startswith("#"):
                        f.write(line + "\n")
                        rows += 1
        print()

    meta.write_text(f"{begin}\n{end or '#REC_END missing'}\n")
    print(f"Saved {rows} rows ({rows / 100:.1f} s at 100 Hz) to {out}")
    if end:
        info = dict(kv.split("=", 1) for kv in end.split(",")[1:] if "=" in kv)
        print(f"  late frames {info.get('late')}, I2C errors {info.get('i2c_errors')}, "
              f"worst read {info.get('max_read_us')} us")
        if int(info.get("i2c_errors", 0) or 0) > 0:
            print("  WARNING: some IMU reads failed (logged as NaN); check the cables.")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--subject", help="e.g. S01")
    ap.add_argument("--piece", help="e.g. P1")
    ap.add_argument("--seconds", type=int, default=MAX_S, help=f"1-{MAX_S}, default {MAX_S}")
    ap.add_argument("--port", help="serial port; found automatically if omitted")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "imu")
    ap.add_argument("--force", action="store_true", help="overwrite an existing file")
    ap.add_argument("--list", action="store_true", help="list serial ports and exit")
    args = ap.parse_args(argv)

    if args.list:
        for p in list_ports.comports():
            tag = "  <- Teensy" if p.vid == TEENSY_VID else ""
            print(f"{p.device}  {p.description}{tag}")
        return 0
    if not (args.subject and args.piece):
        ap.error("--subject and --piece are required")
    if not 1 <= args.seconds <= MAX_S:
        ap.error(f"--seconds must be 1-{MAX_S} (the sketch's limit)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"{args.subject}_{args.piece}.csv"
    if out.exists() and not args.force:
        sys.exit(f"{out} already exists. Use a different --piece, or --force to overwrite.")
    return record(args.port or find_port(), args.seconds, out)


if __name__ == "__main__":
    sys.exit(main())
