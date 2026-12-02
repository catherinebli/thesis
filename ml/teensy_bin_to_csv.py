"""Convert the Teensy's SD log (raw_###.bin, Barry's firmware) to a CSV.

Binary layout (little-endian, packed; see docs/06_firmware_and_data_formats.md
on the Barry branch):

    header, 32 bytes:  char[4] magic "REE1", u16 version (1), u16 header_bytes (32),
                       u16 record_bytes, u8 n_ch, u8 n_imu, u16 fs_hz, u16 reserved,
                       u32 feature_hash, u32 session, u32 boot_ms, u8[4] pad
    records:           u32 n (sample index, +1 per tick), u32 t_us (micros(), wraps),
                       i16[n_ch] raw counts (ax ay az gx gy gz per IMU, sensor frame),
                       u8 err (bit i = IMU i read failed & value held,
                               bit 7 = missed tick, whole frame held)

Output CSV (one row per sample, physical units, segment frame):

    sample, t_s, t_us, err, <imu>_ax_mps2, <imu>_ay_mps2, <imu>_az_mps2,
                            <imu>_gx_rads, <imu>_gy_rads, <imu>_gz_rads, ...

Held samples (the logger repeats the last good value when a read fails) are
written as NaN so imu_preprocessing.clean_imu treats them as gaps rather than
as real flat-lined motion.

IMU names, full-scale ranges and mount matrices come from the firmware's
config/pipeline.yaml (--config), so units can't drift from what the Teensy was
built with. Without a config, the defaults below (the Barry-branch defaults)
are used.

    python ml/teensy_bin_to_csv.py raw_000.bin [-o raw_000.csv] [--config pipeline.yaml]
"""
from __future__ import annotations

import argparse
import struct
from pathlib import Path

import numpy as np
import pandas as pd

MAGIC = b"REE1"
VERSION = 1
HEADER_FMT = "<4sHHHBBHHIII4s"
HEADER_BYTES = struct.calcsize(HEADER_FMT)        # 32
ERR_GAP = 0x80

G0 = 9.80665
ACCEL_LSB_PER_G = {2: 16384.0, 4: 8192.0, 8: 4096.0, 16: 2048.0}
GYRO_LSB_PER_DPS = {250: 131.0, 500: 65.5, 1000: 32.8, 2000: 16.4}

DEFAULT_IMUS = ["forearm", "upper_arm", "chest", "thigh", "shank"]
DEFAULT_ACCEL_FS_G = 8
DEFAULT_GYRO_FS_DPS = 2000

AXES = ["ax_mps2", "ay_mps2", "az_mps2", "gx_rads", "gy_rads", "gz_rads"]


def record_dtype(n_ch: int) -> np.dtype:
    return np.dtype([("n", "<u4"), ("t_us", "<u4"), ("raw", "<i2", (n_ch,)), ("err", "u1")])


def _unwrap_u32(t: np.ndarray) -> np.ndarray:
    t = t.astype(np.int64)
    wraps = np.concatenate(([0], np.cumsum(np.diff(t) < 0)))
    return t + (wraps << 32)


def read_bin(path) -> dict:
    """Parse raw_###.bin. Returns header fields plus n, t_us, raw (counts), err."""
    data = Path(path).read_bytes()
    if len(data) < HEADER_BYTES:
        raise ValueError(f"{path}: too short for a header")
    (magic, version, header_bytes, record_bytes, n_ch, n_imu, fs_hz, _res,
     feature_hash, session, boot_ms, _pad) = struct.unpack_from(HEADER_FMT, data, 0)
    if magic != MAGIC:
        raise ValueError(f"{path}: bad magic {magic!r}; not a Teensy raw_###.bin log")
    if version != VERSION or header_bytes != HEADER_BYTES:
        raise ValueError(f"{path}: unsupported log version {version} / header {header_bytes} B")
    if n_ch != 6 * n_imu:
        raise ValueError(f"{path}: n_ch={n_ch} but n_imu={n_imu} (expected 6 per IMU)")
    dt = record_dtype(n_ch)
    if record_bytes != dt.itemsize:
        raise ValueError(f"{path}: record size {record_bytes} B, expected {dt.itemsize} B")

    body = data[HEADER_BYTES:]
    n_rec = len(body) // dt.itemsize
    rec = np.frombuffer(body[: n_rec * dt.itemsize], dtype=dt)
    # The firmware preallocates the file; a log that wasn't closed cleanly ends
    # in zeros / stale bytes. Keep records up to the first break in n.
    keep = n_rec
    if n_rec > 1:
        breaks = np.flatnonzero(np.diff(rec["n"].astype(np.int64)) != 1)
        if breaks.size:
            keep = int(breaks[0]) + 1
    rec = rec[:keep]
    return dict(path=str(path), version=version, n_ch=n_ch, n_imu=n_imu, fs_hz=fs_hz,
                feature_hash=feature_hash, session=session, boot_ms=boot_ms,
                n=rec["n"].astype(np.int64), t_us=_unwrap_u32(rec["t_us"]),
                raw=np.array(rec["raw"], dtype=np.int16), err=np.array(rec["err"], dtype=np.uint8),
                dropped_tail=n_rec - keep)


def load_hardware_config(path=None, n_imu: int | None = None) -> dict:
    """IMU names, scales and mount matrices from the firmware's pipeline.yaml."""
    if path is None:
        names = DEFAULT_IMUS if n_imu in (None, len(DEFAULT_IMUS)) else \
            [f"imu{i}" for i in range(n_imu)]
        return dict(imus=names, accel_fs_g=DEFAULT_ACCEL_FS_G, gyro_fs_dps=DEFAULT_GYRO_FS_DPS,
                    mount={n: np.eye(3) for n in names}, source="built-in defaults")
    import yaml
    cfg = yaml.safe_load(Path(path).read_text())
    names = [i["name"] for i in cfg["imus"]]
    icm = cfg.get("icm20948", {})
    mount_cfg = cfg.get("mount", {}) or {}
    mount = {}
    for n in names:
        m = np.asarray(mount_cfg.get(n, np.eye(3)), dtype=float)
        if m.shape != (3, 3) or not np.isclose(abs(np.linalg.det(m)), 1.0):
            raise ValueError(f"mount[{n}] must be a 3x3 rotation, got {m.tolist()}")
        mount[n] = m
    return dict(imus=names, accel_fs_g=int(icm.get("accel_fs_g", DEFAULT_ACCEL_FS_G)),
                gyro_fs_dps=int(icm.get("gyro_fs_dps", DEFAULT_GYRO_FS_DPS)),
                mount=mount, source=str(path))


def bin_to_frame(path, config=None) -> pd.DataFrame:
    """raw_###.bin -> wide DataFrame in physical units (see module docstring)."""
    log = read_bin(path)
    hw = load_hardware_config(config, log["n_imu"])
    if len(hw["imus"]) != log["n_imu"]:
        raise ValueError(f"log has {log['n_imu']} IMUs but config lists {len(hw['imus'])}")
    if hw["accel_fs_g"] not in ACCEL_LSB_PER_G or hw["gyro_fs_dps"] not in GYRO_LSB_PER_DPS:
        raise ValueError("unsupported ICM-20948 full-scale setting in config")
    acc_scale = G0 / ACCEL_LSB_PER_G[hw["accel_fs_g"]]                  # m/s^2 per count
    gyr_scale = np.deg2rad(1.0) / GYRO_LSB_PER_DPS[hw["gyro_fs_dps"]]   # rad/s per count

    n, raw, err = log["n"], log["raw"].astype(np.float64), log["err"]
    out = {"sample": n - n[0],
           "t_s": (n - n[0]) / float(log["fs_hz"]),
           "t_us": log["t_us"] - log["t_us"][0],
           "err": err.astype(int)}
    gap = (err & ERR_GAP) != 0
    for i, name in enumerate(hw["imus"]):
        block = raw[:, 6 * i: 6 * i + 6]
        R = hw["mount"][name]                       # sensor -> segment frame
        acc = block[:, 0:3] * acc_scale @ R.T
        gyr = block[:, 3:6] * gyr_scale @ R.T
        held = gap | ((err & (1 << i)) != 0)
        acc[held] = np.nan
        gyr[held] = np.nan
        for k, ax in enumerate(AXES):
            out[f"{name}_{ax}"] = (acc if k < 3 else gyr)[:, k % 3]
    df = pd.DataFrame(out)
    df.attrs.update(fs=float(log["fs_hz"]), imus=hw["imus"], config=hw["source"],
                    session=log["session"], feature_hash=log["feature_hash"],
                    dropped_tail=log["dropped_tail"])
    return df


def convert(path, out=None, config=None) -> tuple[Path, pd.DataFrame]:
    """Write the CSV; returns (csv path, frame)."""
    df = bin_to_frame(path, config)
    out = Path(out) if out else Path(path).with_suffix(".csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, float_format="%.7g")
    return out, df


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bin")
    ap.add_argument("-o", "--out", help="output CSV (default: next to the .bin)")
    ap.add_argument("--config", help="firmware config/pipeline.yaml (IMU names, ranges, mount)")
    a = ap.parse_args()
    out, df = convert(a.bin, a.out, a.config)
    held = int(df[[c for c in df if c.endswith("_ax_mps2")]].isna().any(axis=1).sum())
    print(f"{len(df)} samples ({len(df) / df.attrs['fs']:.1f} s at {df.attrs['fs']:.0f} Hz), "
          f"IMUs {df.attrs['imus']}, {held} samples with held/failed reads -> NaN, "
          f"{df.attrs['dropped_tail']} trailing records dropped; config: {df.attrs['config']}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
