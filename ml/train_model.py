#!/usr/bin/env python3
"""Train the IMU -> metabolic power model from IMU + PM5 sessions.

Labels are the calorimetry stand-in  P_met = P_rest + 4 x PM5 watts  (see
energy.py); swap the label function when calorimetry data exists.

One session:
    python ml/train_model.py --imu data/raw_000.bin --erg data/pm5_000.csv \\
        --mass 72 --height 1.83 --age 22 --sex M -o models/ee_model.npz

Several sessions (CSV with columns imu, erg, subject_id, mass_kg, height_m,
age, sex and optionally offset_s; paths relative to the CSV):
    python ml/train_model.py --sessions sessions.csv -o models/ee_model.npz

CV groups: subjects if >= 2, else sessions if >= 2, else contiguous time
blocks of the single session. Single-session CV checks that the pipeline
works; it says little about accuracy on a new session or person.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import ee_model as em
import multi_imu as mi
from energy import K_REST, MET_RATIO, Subject, label_from_pm5
from stroke_detection import N_BINS


def build_session(imu, erg, subject: Subject, args, offset_s=None) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, dict]:
    frames = mi.load_session(imu, config=args.config, imus=args.imus)
    clean, _ = mi.clean_session(frames)
    strokes, diag = mi.sync_to_pm5(clean, erg, ref_imu=args.ref_imu, offset_s=offset_s)
    X, used = mi.features(clean, strokes, subject.mass_kg, subject.height_m, n_bins=args.n_bins)
    y = label_from_pm5(used, subject, args.met_ratio, args.k_rest)
    return X, y, used, {"imus": list(clean), "ref_imu": diag["ref_imu"], "diag": diag}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--imu", help="raw_###.bin or IMU CSV")
    src.add_argument("--sessions", help="CSV listing several sessions")
    ap.add_argument("--erg", help="PM5 stroke CSV (with --imu)")
    ap.add_argument("--mass", type=float, help="kg")
    ap.add_argument("--height", type=float, help="m")
    ap.add_argument("--age", type=float)
    ap.add_argument("--sex", default="M")
    ap.add_argument("--subject-id", default="S01")
    ap.add_argument("--offset-s", type=float, help="IMU time (s) when the PM5 timer read 0 (manual sync)")
    ap.add_argument("--config", help="firmware pipeline.yaml (for .bin input)")
    ap.add_argument("--imus", type=lambda s: s.split(","), help="subset of IMUs, e.g. shank,thigh")
    ap.add_argument("--ref-imu", help="IMU used for stroke detection (default shank/thigh/first)")
    ap.add_argument("--n-bins", type=int, default=N_BINS)
    ap.add_argument("--met-ratio", type=float, default=MET_RATIO)
    ap.add_argument("--k-rest", type=float, default=K_REST)
    ap.add_argument("--blocks", type=int, default=5, help="time blocks for single-session CV")
    ap.add_argument("-o", "--out", default="models/ee_model.npz")
    args = ap.parse_args()

    if args.imu:
        if not (args.erg and args.mass and args.height and args.age is not None):
            ap.error("--imu needs --erg, --mass, --height and --age")
        rows = [dict(imu=args.imu, erg=args.erg, subject_id=args.subject_id, mass_kg=args.mass,
                     height_m=args.height, age=args.age, sex=args.sex, offset_s=args.offset_s)]
    else:
        tab = pd.read_csv(args.sessions)
        base = Path(args.sessions).parent
        rows = [{**r, "imu": str(base / r["imu"]), "erg": str(base / r["erg"])}
                for r in tab.to_dict("records")]

    out = Path(args.out)
    Xs, ys, durs, subj_ids, sess_ids, imus_seen = [], [], [], [], [], None
    for k, r in enumerate(rows):
        subj = Subject(float(r["mass_kg"]), float(r["height_m"]), float(r["age"]), str(r["sex"]),
                       str(r["subject_id"]))
        off = r.get("offset_s")
        off = None if off is None or (isinstance(off, float) and np.isnan(off)) else float(off)
        X, y, used, info = build_session(r["imu"], r["erg"], subj, args, off)
        d = info["diag"]
        print(f"[{Path(r['imu']).name}] subject {subj.id}: IMUs {info['imus']} (ref {info['ref_imu']}), "
              f"PM5 reliable strokes matched {d.get('reliable_matched')}, "
              f"{len(X)} training strokes, label {y.mean():.0f} +/- {y.std():.0f} W "
              f"(P_rest {subj.rest_watts(args.k_rest):.0f} W)")
        if d.get("warning"):
            print(f"  WARNING: {d['warning']}")
        if imus_seen is not None and info["imus"] != imus_seen:
            raise SystemExit(f"IMU set differs between sessions: {imus_seen} vs {info['imus']}")
        imus_seen, ref_imu = info["imus"], info["ref_imu"]
        tab = pd.concat([used[["erg_stroke", "t_start", "duration_s", "watts"]],
                         y.rename("label_P_met_W"), X.drop(columns="duration_s")], axis=1)
        feat_path = out.parent / f"{Path(r['imu']).stem}_features.csv"
        feat_path.parent.mkdir(parents=True, exist_ok=True)
        tab.to_csv(feat_path, index=False)
        Xs.append(X); ys.append(y.to_numpy()); durs.append(used.duration_s.to_numpy())
        subj_ids += [subj.id] * len(X); sess_ids += [k] * len(X)

    X = pd.concat(Xs, ignore_index=True)
    y, dur = np.concatenate(ys), np.concatenate(durs)
    if len(set(subj_ids)) >= 2:
        groups, gtype = np.array(subj_ids), "subject"
    elif len(set(sess_ids)) >= 2:
        groups, gtype = np.array([f"session{s}" for s in sess_ids]), "session"
    else:
        groups = np.array([f"block{b}" for b in em.time_blocks(len(y), args.blocks)])
        gtype = "time_block"

    meta = dict(imus=imus_seen, ref_imu=ref_imu, n_bins=args.n_bins, bin_method="resample",
                met_ratio=args.met_ratio, k_rest=args.k_rest, label_source="pm5_watts",
                cv_groups=gtype, sessions=[Path(r["imu"]).name for r in rows])
    model, rep = em.fit_ee_model(X, y, groups, dur, meta=meta)
    model.save(out)

    print(f"\nCV by {gtype} ({len(np.unique(groups))} folds, {len(y)} strokes, {X.shape[1]} features):")
    print(pd.DataFrame(rep["folds"]).round(2).to_string(index=False))
    print(f"\nper-stroke MAE {rep['mae_W']:.1f} W ({rep['mape_pct']:.1f} %), R^2 {rep['r2']:.2f}; "
          f"mean |energy error| per fold {rep['mean_abs_energy_err_pct']:.1f} %")
    print(f"baseline (predict training mean) MAE {rep['baseline_mae_W']:.1f} W; "
          f"label spread (std) {rep['label_std_W']:.1f} W")
    if gtype == "time_block":
        print("NOTE: single-session CV shows the pipeline works, not how well the model "
              "generalises to a new session or person.")
    if rep["mae_W"] >= rep["baseline_mae_W"]:
        print("NOTE: the model does not beat predicting the mean - the labels may not vary "
              "enough (record several effort levels) or there is too little data.")
    print(f"\nmodel: {out}  (alpha {model.meta['alpha']:.3g})")
    print(json.dumps({k: model.meta[k] for k in ("imus", "ref_imu", "label_source", "met_ratio")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
