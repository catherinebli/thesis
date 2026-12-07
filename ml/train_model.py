#!/usr/bin/env python3
"""Train the IMU -> metabolic power model from IMU + PM5 sessions.

Labels are the calorimetry stand-in  P_met = P_rest + 4 x PM5 watts  (see
energy.py); swap the label function when calorimetry data exists.

One session:
    python ml/train_model.py --imu data/raw_000.bin --erg data/pm5_000.csv \\
        --mass 72 --height 1.83 --age 22 --sex M --name first_try

Several sessions (CSV with columns imu, erg, subject_id, mass_kg, height_m,
age, sex and optionally offset_s; paths relative to the CSV):
    python ml/train_model.py --sessions sessions.csv --name first_try

Each run gets its own folder, models/runs/<date-time>[_name]/, holding
  ee_model.npz          the final model (refit on all sessions)
  cv_predictions.csv    one row per stroke, predicted by the CV model that did
                        not see that stroke's group (P_met W and erg watts)
  summary.json          settings, code version, headline and per-fold results
  features/             the feature table of each session
and adds one line to models/runs/index.csv, to compare runs. --name labels a
run (e.g. --name upperarm_only); -o PATH saves to an exact path instead.

CV groups: subjects if >= 2, else sessions if >= 2, else contiguous time
blocks of the single session. Single-session CV checks that the pipeline
works; it says little about accuracy on a new session or person.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import ee_model as em
import multi_imu as mi
from energy import K_REST, MET_RATIO, Subject, label_from_pm5
from stroke_detection import N_BINS

ROOT = Path(__file__).resolve().parents[1]
RUNS = ROOT / "models" / "runs"


def git_version() -> str:
    """Short commit hash, with '+changes' if the working tree has edits."""
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "ml"], cwd=ROOT,
                               capture_output=True, text=True).stdout.strip()
        return h + ("+changes" if dirty else "")
    except Exception:
        return "unknown"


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
    ap.add_argument("--name", default="", help="short label for this run, e.g. upperarm_only")
    ap.add_argument("--runs-dir", type=Path, default=RUNS,
                    help="each run gets its own folder here (default models/runs)")
    ap.add_argument("-o", "--out", help="save the model to this exact path instead of a run folder")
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

    started = datetime.now()
    if args.out:
        out = Path(args.out)
        run_dir = out.parent
    else:
        stamp = started.strftime("%Y%m%d-%H%M%S")
        run_dir = args.runs_dir / (f"{stamp}_{args.name}" if args.name else stamp)
        out = run_dir / "ee_model.npz"
    run_dir.mkdir(parents=True, exist_ok=True)
    Xs, ys, durs, subj_ids, sess_ids, imus_seen = [], [], [], [], [], None
    info_rows = []      # per-stroke identifiers for cv_predictions.csv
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
        feat_path = run_dir / "features" / f"{Path(r['imu']).stem}_features.csv"
        feat_path.parent.mkdir(parents=True, exist_ok=True)
        tab.to_csv(feat_path, index=False)
        info_rows.append(pd.DataFrame({
            "subject": subj.id, "piece": r.get("piece", Path(r["imu"]).stem),
            "erg_stroke": used.erg_stroke.to_numpy(), "t_start": used.t_start.to_numpy(),
            "duration_s": used.duration_s.to_numpy(), "actual_watts": used.watts.to_numpy(),
            "label_P_met_W": y.to_numpy(), "P_rest_W": subj.rest_watts(args.k_rest)}))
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

    # Held-out predictions: each stroke predicted by the outer-CV model that did
    # not see its group (subject / session / time block).
    cv = pd.concat(info_rows, ignore_index=True)
    cv.insert(1, "cv_group", groups)
    cv["predicted_P_met_W"] = rep["cv_pred"]
    cv["predicted_watts"] = (cv.predicted_P_met_W - cv.P_rest_W) / args.met_ratio
    cv["error_watts"] = cv.predicted_watts - cv.actual_watts
    cv_path = run_dir / "cv_predictions.csv"
    cv.drop(columns="P_rest_W").round(2).to_csv(cv_path, index=False)

    # Run record: summary.json in the run folder + one line in runs/index.csv.
    err = cv.error_watts.abs()
    base_w = np.array([cv.actual_watts[groups != g].mean() for g in groups])
    ss_res = (cv.error_watts ** 2).sum()
    ss_tot = ((cv.actual_watts - cv.actual_watts.mean()) ** 2).sum()
    headline = dict(mae_watts=round(float(err.mean()), 2),
                    baseline_mae_watts=round(float(np.abs(base_w - cv.actual_watts).mean()), 2),
                    r2_watts=round(float(1 - ss_res / ss_tot), 3) if ss_tot > 0 else None,
                    mean_abs_energy_err_pct=round(rep["mean_abs_energy_err_pct"], 2))
    per_group = (cv.assign(abs_err=err).groupby("cv_group")
                 .agg(strokes=("abs_err", "size"), mae_watts=("abs_err", "mean"),
                      mean_error_watts=("error_watts", "mean")).round(2))
    summary = dict(run=run_dir.name, name=args.name, started=started.isoformat(timespec="seconds"),
                   code_version=git_version(), command=" ".join(sys.argv),
                   sessions=args.sessions or args.imu, n_sessions=len(rows),
                   subjects=sorted(set(subj_ids)), n_strokes=int(len(y)),
                   n_features=int(X.shape[1]), imus=imus_seen, ref_imu=ref_imu, cv_groups=gtype,
                   alpha_final=model.meta["alpha"], **headline,
                   per_group=per_group.reset_index().to_dict("records"),
                   folds=rep["folds"],
                   settings=dict(n_bins=args.n_bins, met_ratio=args.met_ratio, k_rest=args.k_rest))
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    if not args.out:
        idx = args.runs_dir / "index.csv"
        line = pd.DataFrame([{k: summary[k] for k in ("run", "name", "started", "code_version",
                                                       "n_sessions", "n_strokes", "n_features")}
                             | {"imus": ",".join(imus_seen), **headline}])
        line.to_csv(idx, mode="a", header=not idx.exists(), index=False)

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
    print(f"\nin erg watts: held-out MAE {headline['mae_watts']:.1f} W vs guess-the-average "
          f"{headline['baseline_mae_watts']:.1f} W, R^2 {headline['r2_watts']}")
    print(f"\nrun folder: {run_dir}")
    print(f"  model {out.name} (alpha {model.meta['alpha']:.3g}), cv_predictions.csv, summary.json, features/")
    print(json.dumps({k: model.meta[k] for k in ("imus", "ref_imu", "label_source", "met_ratio")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
