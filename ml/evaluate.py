"""Score a trained model on held-out sessions (the S06 test).

    .venv/bin/python ml/evaluate.py models/runs/<run>/ee_model.npz \
        --pieces P1,P2 --crop P2=180

The model is applied as-is (no refitting). Each piece is synced to its PM5 file
exactly as in training (first 10 s of erg strokes dropped), so the label is the
same P_rest + 4 x watts. --crop PIECE=SECONDS keeps only strokes that end before
that IMU time; use it where a sensor fails partway (S06 P2: the chest IMU
outputs zeros from 182.1 s, which the cleaning step does not catch). A t_end_s
column in the sessions CSV does the same.

Writes <run>/test_<name>/predictions.csv and summary.json next to the model.
The guess-the-average baseline predicts the mean erg watts of the training set.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import ee_model as em
import multi_imu as mi
from energy import J_PER_KCAL, Subject, label_from_pm5
from train_model import ROOT, git_version


def metrics(actual, pred, baseline) -> dict:
    err = pred - actual
    ss_res, ss_tot = np.sum(err ** 2), np.sum((actual - actual.mean()) ** 2)
    return {"strokes": int(len(actual)),
            "mae_watts": round(float(np.abs(err).mean()), 2),
            "mean_error_watts": round(float(err.mean()), 2),
            "baseline_mae_watts": round(float(np.abs(baseline - actual).mean()), 2),
            "r2_watts": round(float(1 - ss_res / ss_tot), 3) if ss_tot > 0 else None,
            "mean_actual_watts": round(float(actual.mean()), 1),
            "mean_predicted_watts": round(float(pred.mean()), 1)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", type=Path, help="ee_model.npz from a training run")
    ap.add_argument("--sessions", type=Path, default=ROOT / "data" / "test_sessions.csv")
    ap.add_argument("--pieces", type=lambda s: s.split(","), help="only these pieces, e.g. P1,P2")
    ap.add_argument("--crop", action="append", default=[], help="PIECE=SECONDS (IMU time), repeatable")
    ap.add_argument("--name", default="S06")
    args = ap.parse_args()

    model = em.EEModel.load(args.model)
    meta = model.meta
    run_dir = args.model.parent
    crops = {k: float(v) for k, v in (c.split("=") for c in args.crop)}

    train_cv = run_dir / "cv_predictions.csv"
    baseline_w = float(pd.read_csv(train_cv).actual_watts.mean()) if train_cv.exists() else np.nan

    tab = pd.read_csv(args.sessions)
    if args.pieces:
        tab = tab[tab.piece.isin(args.pieces)]
    base = args.sessions.parent
    rows, piece_rows = [], []
    for r in tab.to_dict("records"):
        subj = Subject(float(r["mass_kg"]), float(r["height_m"]), float(r["age"]), str(r["sex"]),
                       str(r["subject_id"]))
        off = r.get("offset_s")
        off = None if off is None or pd.isna(off) else float(off)
        frames = mi.load_session(base / r["imu"], imus=meta["imus"])
        clean, _ = mi.clean_session(frames)
        strokes, diag = mi.sync_to_pm5(clean, base / r["erg"], ref_imu=meta["ref_imu"], offset_s=off)
        X, used = mi.features(clean, strokes, subj.mass_kg, subj.height_m, n_bins=meta["n_bins"])
        t_end = crops.get(r["piece"], r.get("t_end_s"))
        t_end = None if t_end is None or pd.isna(t_end) else float(t_end)
        keep = np.ones(len(used), bool) if t_end is None else \
            (used.t_start + used.duration_s).to_numpy() <= t_end
        X, used = X[keep].reset_index(drop=True), used[keep].reset_index(drop=True)

        p_rest = subj.rest_watts(meta["k_rest"])
        y = label_from_pm5(used, subj, meta["met_ratio"], meta["k_rest"]).to_numpy()
        pred = model.predict(X)
        pw = (pred - p_rest) / meta["met_ratio"]
        df = pd.DataFrame({"subject": subj.id, "piece": r["piece"], "erg_stroke": used.erg_stroke,
                           "t_start": used.t_start, "duration_s": used.duration_s,
                           "actual_watts": used.watts.astype(float), "label_P_met_W": y,
                           "P_rest_W": p_rest, "predicted_P_met_W": pred.round(2),
                           "predicted_watts": pw.round(2)})
        df["error_watts"] = (df.predicted_watts - df.actual_watts).round(2)
        # per-stroke metabolic energy: P_met (W) x stroke duration (s) -> kcal
        df["actual_kcal"] = (y * df.duration_s / J_PER_KCAL).round(4)
        df["predicted_kcal"] = (pred * df.duration_s / J_PER_KCAL).round(4)
        rows.append(df)

        e_true, e_pred = np.sum(y * df.duration_s), np.sum(pred * df.duration_s)
        m = metrics(df.actual_watts.to_numpy(), pw, baseline_w)
        m.update(piece=r["piece"], t_end_s=t_end,
                 scored_span_s=round(float(df.t_start.iloc[-1] + df.duration_s.iloc[-1] - df.t_start.iloc[0]), 1),
                 energy_err_pct=round(float(100 * (e_pred - e_true) / e_true), 2),
                 sync=diag.get("sync"), warning=diag.get("warning"))
        piece_rows.append(m)
        print(f"[{r['piece']}] {len(df)} strokes{'' if t_end is None else f' (crop {t_end:.0f} s)'}, "
              f"actual {m['mean_actual_watts']:.0f} W, predicted {m['mean_predicted_watts']:.0f} W, "
              f"MAE {m['mae_watts']:.1f} W, energy error {m['energy_err_pct']:+.1f}%")
        if diag.get("warning"):
            print(f"  WARNING: {diag['warning']}")

    allp = pd.concat(rows, ignore_index=True)
    overall = metrics(allp.actual_watts.to_numpy(), allp.predicted_watts.to_numpy(), baseline_w)
    out = run_dir / f"test_{args.name}"
    out.mkdir(exist_ok=True)
    allp.to_csv(out / "predictions.csv", index=False)
    summary = {"model": str(args.model.relative_to(ROOT) if args.model.is_absolute() else args.model),
               "evaluated": datetime.now().isoformat(timespec="seconds"),
               "code_version": git_version(), "sessions": str(args.sessions),
               "pieces": list(tab.piece), "crops": crops,
               "baseline_watts": round(baseline_w, 1), "overall": overall, "per_piece": piece_rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nOverall: {overall['strokes']} strokes, MAE {overall['mae_watts']:.1f} W "
          f"(guess-the-average {overall['baseline_mae_watts']:.1f} W at {baseline_w:.0f} W), "
          f"R2 {overall['r2_watts']}, mean error {overall['mean_error_watts']:+.1f} W")
    print(f"Saved {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
