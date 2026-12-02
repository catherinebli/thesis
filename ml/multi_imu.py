"""Multi-IMU sessions on top of the single-IMU tools.

imu_preprocessing / stroke_detection / erg_stroke_sync each work on one 6-DoF
frame. A Teensy session has several IMUs on one clock, so this module:

  1. load_session   : CSV (wide, "<imu>_ax_mps2" ...) or raw_###.bin -> one
                      canonical 6-DoF frame per IMU. A plain single-IMU CSV
                      loads as {"imu": frame}.
  2. clean_session  : imu_preprocessing.clean_imu per IMU, then every IMU is
                      put on one shared sample grid so a stroke's
                      start_idx/end_idx index all IMUs.
  3. strokes        : detected on one reference IMU -
                      sync_to_pm5()   training: PM5-guided (attaches watts)
                      detect()        prediction: IMU only, no PM5 needed
                      Both cut at the same event (catch = upward zero crossing
                      of the reference IMU's detection signal), so training and
                      prediction segment strokes the same way.
  4. features       : 30 bins per channel per IMU (stroke_detection.bin_strokes),
                      plus the constants mass, height and stroke duration.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

import erg_stroke_sync as es
import imu_preprocessing as ip
import stroke_detection as sd
from imu_preprocessing import SIGNALS

CONSTANTS = ["mass_kg", "height_m", "duration_s"]
_WIDE = re.compile(r"^(?P<imu>.+)_(?P<sig>[ag][xyz]_(?:mps2|rads))$")


# --------------------------------------------------------------------------- #
# 1. Loading
# --------------------------------------------------------------------------- #
def load_session(path, config=None, imus: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """raw_###.bin or CSV -> {imu_name: canonical frame (t_s + 6 signals)}.

    config: firmware pipeline.yaml, used only for .bin input.
    imus:   optional subset of IMU names to keep.
    """
    path = Path(path)
    if path.suffix.lower() == ".bin":
        import teensy_bin_to_csv as tb
        wide = tb.bin_to_frame(path, config)
    else:
        wide = pd.read_csv(path)

    groups: dict[str, list[str]] = {}
    for c in wide.columns:
        m = _WIDE.match(c)
        if m:
            groups.setdefault(m["imu"], []).append(m["sig"])
    multi = {k: v for k, v in groups.items() if set(v) == set(SIGNALS)}

    if not multi:                                   # ordinary single-IMU file
        frames = {"imu": ip.load_imu(wide)}
    else:
        if "t_s" not in wide:
            raise ValueError("multi-IMU CSV needs a t_s column")
        frames = {name: pd.DataFrame({"t_s": wide["t_s"].to_numpy(),
                                      **{s: wide[f"{name}_{s}"].to_numpy() for s in SIGNALS}})
                  for name in multi}
    if imus:
        missing = [i for i in imus if i not in frames]
        if missing:
            raise ValueError(f"IMUs {missing} not in {path.name}; available: {list(frames)}")
        frames = {i: frames[i] for i in imus}
    return frames


# --------------------------------------------------------------------------- #
# 2. Cleaning on a shared grid
# --------------------------------------------------------------------------- #
def clean_session(frames: dict[str, pd.DataFrame], fs: float | None = None,
                  **clean_kwargs) -> tuple[dict[str, pd.DataFrame], dict]:
    """clean_imu per IMU, then reindex all IMUs onto one grid.

    clean_imu re-grids from each IMU's own first/last good sample, so IMUs with
    failed reads at the edges would otherwise be offset from each other.
    Missing samples on the shared grid are NaN with segment = -1.
    """
    first = next(iter(frames.values()))
    fs = fs or ip.estimate_fs(first)
    t0 = min(f["t_s"].min() for f in frames.values())
    t1 = max(f["t_s"].max() for f in frames.values())
    n = int(round((t1 - t0) * fs)) + 1
    grid_t = t0 + np.arange(n) / fs

    out, info = {}, {"fs": fs, "imus": {}}
    for name, f in frames.items():
        c, inf = ip.clean_imu(f, fs=fs, **clean_kwargs)
        k = np.round((c["t_s"].to_numpy() - t0) * fs).astype(int)
        keep = (k >= 0) & (k < n)
        g = pd.DataFrame(index=np.arange(n), columns=c.columns, dtype=float)
        g.loc[k[keep]] = c.loc[keep].to_numpy()
        g["t_s"] = grid_t - t0
        g["segment"] = g["segment"].fillna(-1).astype(int)
        out[name] = g
        info["imus"][name] = {k_: v for k_, v in inf.items() if k_ != "fs"}
    return out, info


def default_ref_imu(frames) -> str:
    for cand in ("shank", "thigh"):
        if cand in frames:
            return cand
    return next(iter(frames))


def _ref_with_union_gaps(frames, ref: str) -> pd.DataFrame:
    """Reference frame whose 'segment' also breaks where any IMU has a gap, so
    strokes spanning another IMU's gap are flagged invalid by the detectors."""
    df = frames[ref].copy()
    bad = np.zeros(len(df), bool)
    for f in frames.values():
        bad |= f[SIGNALS].isna().any(axis=1).to_numpy()
    seg = np.cumsum(np.diff(np.concatenate([[1], bad.astype(int)])) == -1)
    df["segment"] = np.where(bad, -1, seg)
    return df


# --------------------------------------------------------------------------- #
# 3. Strokes
# --------------------------------------------------------------------------- #
def sync_to_pm5(frames, erg_path, ref_imu: str | None = None, offset_s: float | None = None,
                **sync_kwargs) -> tuple[pd.DataFrame, dict]:
    """PM5-guided strokes on the reference IMU (training). Rows carry PM5 watts."""
    ref = ref_imu or default_ref_imu(frames)
    erg = es.load_c2_strokes(erg_path)
    strokes, diag = es.sync_strokes(_ref_with_union_gaps(frames, ref), erg,
                                    offset_s=offset_s, **sync_kwargs)
    diag["ref_imu"] = ref
    return strokes, diag


def detect(frames, ref_imu: str | None = None, **detect_kwargs) -> pd.DataFrame:
    """IMU-only strokes on the reference IMU (prediction)."""
    ref = ref_imu or default_ref_imu(frames)
    strokes = sd.detect_strokes(_ref_with_union_gaps(frames, ref), event="catch", **detect_kwargs)
    strokes.attrs["ref_imu"] = ref
    return strokes


# --------------------------------------------------------------------------- #
# 4. Features
# --------------------------------------------------------------------------- #
def feature_names(imus: list[str], n_bins: int = sd.N_BINS) -> list[str]:
    return CONSTANTS + [f"{imu}_{s}_b{b:02d}" for imu in imus for s in SIGNALS for b in range(n_bins)]


def features(frames, strokes: pd.DataFrame, mass_kg: float, height_m: float,
             n_bins: int = sd.N_BINS, method: str = "resample") -> tuple[pd.DataFrame, pd.DataFrame]:
    """Feature table for the valid strokes (Slade layout, per-IMU blocks).

    Returns (X, used): X has feature_names(...) columns, one row per valid
    stroke; `used` is the matching rows of `strokes`, with a 'row' column
    giving each one's position in `strokes`.
    """
    strokes = strokes.reset_index(drop=True).assign(row=lambda d: np.arange(len(d)))
    blocks, used = [], None
    for name, f in frames.items():
        binned, used = sd.bin_strokes(f, strokes, SIGNALS, n_bins, method, only_valid=True)
        flat = sd.stroke_features(binned, SIGNALS)
        flat.columns = [f"{name}_{c}" for c in flat.columns]
        blocks.append(flat)
    X = pd.concat(blocks, axis=1)
    X.insert(0, "duration_s", used["duration_s"].to_numpy())
    X.insert(0, "height_m", float(height_m))
    X.insert(0, "mass_kg", float(mass_kg))
    X = X[feature_names(list(frames), n_bins)]
    ok = X.notna().all(axis=1).to_numpy()          # safety net: drop strokes with NaN bins
    return X[ok].reset_index(drop=True), used[ok].reset_index(drop=True)
