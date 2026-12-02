#!/usr/bin/env python3
"""Retroactive calories: IMU recording (+ trained model) -> kcal/hr per stroke and total kcal.

    python ml/run_session.py data/raw_000.bin --model models/ee_model.npz \\
        --mass 72 --height 1.83 --age 22 --sex M --plot

Input is the Teensy's raw_###.bin (converted on the fly) or a CSV from
teensy_bin_to_csv.py (or any single-IMU CSV, if the model was trained on one).
No PM5 data is needed. With --erg, the PM5-based stand-in label
(P_rest + 4 x watts) is computed on the same session and printed / plotted
next to the prediction for comparison.

Outputs <out-dir>/<name>_kcal.csv (one row per detected stroke: t_start,
t_end, duration_s, valid, P_hat_W, P_used_W, kcal_per_hr, kcal_stroke,
kcal_cum) and, with --plot, <name>_kcal.png.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import multi_imu as mi
from ee_model import EEModel
from energy import Subject, label_from_pm5, session_energy


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", help="raw_###.bin or IMU CSV")
    ap.add_argument("--model", required=True, help=".npz from train_model.py")
    ap.add_argument("--mass", type=float, required=True, help="kg")
    ap.add_argument("--height", type=float, required=True, help="m")
    ap.add_argument("--age", type=float, required=True)
    ap.add_argument("--sex", default="M")
    ap.add_argument("--erg", help="optional PM5 stroke CSV, for comparison only")
    ap.add_argument("--offset-s", type=float, help="manual PM5 sync (with --erg)")
    ap.add_argument("--config", help="firmware pipeline.yaml (for .bin input)")
    ap.add_argument("--out-dir", default="output")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    model = EEModel.load(args.model)
    m = model.meta
    subj = Subject(args.mass, args.height, args.age, args.sex)
    k_rest = m.get("k_rest", 1.0)

    frames = mi.load_session(args.input, config=args.config, imus=m["imus"])
    clean, _ = mi.clean_session(frames)
    t_end = float(next(iter(clean.values()))["t_s"].iloc[-1])

    strokes = mi.detect(clean, ref_imu=m["ref_imu"])
    X, used = mi.features(clean, strokes, subj.mass_kg, subj.height_m, n_bins=m["n_bins"])
    p_hat = np.full(len(strokes), np.nan)
    p_hat[used.row.to_numpy()] = model.predict(X)
    strokes = strokes.assign(valid=strokes.valid & ~np.isnan(p_hat))
    per_stroke, summary = session_energy(strokes, p_hat, subj, 0.0, t_end, k_rest=k_rest)

    ref = None
    if args.erg:
        synced, diag = mi.sync_to_pm5(clean, args.erg, ref_imu=m["ref_imu"], offset_s=args.offset_s)
        lab = label_from_pm5(synced, subj, m.get("met_ratio", 4.0), k_rest)
        ref_strokes, ref_sum = session_energy(synced, lab.where(synced.valid), subj, 0.0, t_end,
                                              k_rest=k_rest)
        ref = (ref_strokes, ref_sum, diag)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(args.input).stem
    csv = out_dir / f"{stem}_kcal.csv"
    per_stroke.to_csv(csv, index=False, float_format="%.4f")

    print(f"subject: {subj.mass_kg} kg, {subj.height_m} m, age {subj.age:.0f}, {subj.sex}  "
          f"-> resting {summary['rest_kcal_per_hr']:.0f} kcal/hr")
    print(f"model: {Path(args.model).name} (label {m.get('label_source')}, IMUs {m['imus']}, "
          f"ref {m['ref_imu']})")
    print(json.dumps({k: round(v, 2) if isinstance(v, float) else v for k, v in summary.items()}, indent=2))
    if ref:
        rs, rsum, diag = ref
        err = 100 * (summary["total_kcal"] - rsum["total_kcal"]) / rsum["total_kcal"]
        print(f"PM5 label (P_rest + {m.get('met_ratio', 4.0):g} x watts): {rsum['total_kcal']:.2f} kcal "
              f"-> model differs by {err:+.1f} %  (PM5 strokes matched {diag.get('reliable_matched')})")
        if diag.get("warning"):
            print(f"  sync WARNING: {diag['warning']}")
    print(f"per-stroke CSV: {csv}")

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
        a1.step(per_stroke.t_start, per_stroke.kcal_per_hr, where="post", label="IMU model")
        if ref:
            a1.step(ref[0].t_start, ref[0].kcal_per_hr, where="post", alpha=0.7,
                    label="PM5 label (rest + 4 x watts)")
        a1.axhline(summary["rest_kcal_per_hr"], color="grey", ls=":", lw=1, label="resting")
        a1.set_ylabel("kcal/hr")
        a1.legend(loc="lower right")
        a2.plot(per_stroke.t_end, per_stroke.kcal_cum, label="IMU model")
        if ref:
            a2.plot(ref[0].t_end, ref[0].kcal_cum, alpha=0.7, label="PM5 label")
        a2.set_ylabel("cumulative kcal")
        a2.set_xlabel("time (s)")
        a1.set_title(f"{stem}: {summary['total_kcal']:.1f} kcal total, "
                     f"{summary['mean_kcal_per_hr_rowing']:.0f} kcal/hr while rowing")
        fig.tight_layout()
        png = out_dir / f"{stem}_kcal.png"
        fig.savefig(png, dpi=120)
        print(f"plot: {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
