#!/usr/bin/env python3
"""Check plots for the IMU <-> PM5 stroke sync, one figure per piece.

For each piece it runs the same sync as train_model.py (multi_imu.sync_to_pm5)
and draws:

  1. Start of the piece: gyro magnitude (shows the still lead-in), the first
     movement, and the first drive (= PM5 timer zero; a rower waiting at the
     finish moves up the slide before the first drive).
  2. Start of the piece, zoomed: the IMU stroke signal, the catches the IMU
     detector found, and where each erg stroke is predicted to fall (numbered;
     grey = dropped as unreliable). If the labels are shifted by one stroke,
     the numbers sit one catch away from where they should be.
  3. Whole piece: timing residual of each matched catch (should be flat, near 0).
  4. Whole piece: erg watts per stroke as used for training, and the same
     labels shifted by one stroke, to show what a one-stroke error would cost.

Usage, from the repo root:
    .venv/bin/python ml/plot_sync_check.py                 # every subject in data/C2
    .venv/bin/python ml/plot_sync_check.py --subject S01   # one subject

Pieces are matched by sorting each subject's C2 files by name (lowest number =
P1). Output: figures/sync_check/<subject>_<piece>.png and summary.csv.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import erg_stroke_sync as es
import multi_imu as mi
import stroke_detection as sd
from imu_preprocessing import GYR

ROOT = Path(__file__).resolve().parents[1]
PIECES = ["P1", "P2", "P3"]


def find_pieces(data: Path, subjects: list[str] | None):
    for c2_dir in sorted((data / "C2").glob("S*")):
        s = c2_dir.name
        if subjects and s not in subjects:
            continue
        c2 = sorted(c2_dir.glob("*.csv"))
        for i, p in enumerate(PIECES[:len(c2)]):
            imu = data / "raw" / s / f"{s}_{p}_imu.csv"
            if imu.exists():
                yield s, p, imu, c2[i]
            else:
                print(f"{s} {p}: no IMU file ({imu.relative_to(ROOT)}), skipped")


def check_piece(imu_path, erg_path, ref_imu=None, offset_s=None):
    frames = mi.load_session(imu_path)
    clean, _ = mi.clean_session(frames)
    ref = ref_imu or mi.default_ref_imu(clean)
    ref_frame = mi._ref_with_union_gaps(clean, ref)
    strokes, diag = mi.sync_to_pm5(clean, erg_path, ref_imu=ref, offset_s=offset_s)
    erg = es.load_c2_strokes(erg_path)

    fs = strokes.attrs["fs"]
    imu, x = sd.detect_strokes(ref_frame, fs=fs, event="catch", return_signal=True)
    catches = np.r_[imu.t_start.to_numpy(), imu.t_end.iloc[-1:]]

    # Erg time -> IMU time, from the matched reliable strokes (same fit as the sync).
    m = strokes[strokes.reliable.astype(bool)]
    b, a = np.polyfit(m.t_erg, m.t_catch, 1)
    erg["t_pred"] = a + b * erg.t_erg
    erg["matched"] = erg.erg_stroke.isin(strokes.erg_stroke)

    g = np.column_stack([sd._fill_nans(ref_frame[c].to_numpy()) for c in GYR])
    gyro = pd.Series(np.linalg.norm(g, axis=1)).rolling(int(fs * 0.2), center=True,
                                                        min_periods=1).mean().to_numpy()
    return dict(t=ref_frame.t_s.to_numpy(), x=x, gyro=gyro, catches=catches, erg=erg,
                strokes=strokes, diag=diag, ref=ref)


def plot_piece(r, title, path):
    t, x, erg, st, d = r["t"], r["x"], r["erg"], r["strokes"], r["diag"]
    tau0 = d["tau0_s"]
    z_start = d.get("onset_s", tau0)
    first_rel = erg.loc[erg.reliable, "t_pred"].min()
    z0, z1 = z_start - 3, first_rel + 3 * d["imu_period_s"]

    fig, ax = plt.subplots(4, 1, figsize=(13, 12),
                           gridspec_kw=dict(height_ratios=[1, 2, 1, 1.2]))

    # 1. lead-in
    a = ax[0]
    sel = t <= z1
    a.plot(t[sel], r["gyro"][sel], lw=0.8, color="k")
    if "onset_s" in d:
        a.axvline(d["onset_s"], color="tab:purple", ls=":", lw=1.5,
                  label=f"first movement {d['onset_s']:.1f} s")
    a.axvline(tau0, color="tab:red", lw=1.5, label=f"first drive {tau0:.1f} s (PM5 t = 0)")
    a.set_ylabel(f"|gyro| {r['ref']}\n(rad/s)")
    a.set_title("Still lead-in, first movement and first drive")
    a.legend(loc="upper left", fontsize=8)

    # 2. first strokes, zoomed
    a = ax[1]
    sel = (t >= z0) & (t <= z1)
    a.plot(t[sel], x[sel], lw=0.8, color="tab:blue", label="IMU stroke signal")
    a.axhline(0, color="grey", lw=0.5)
    cz = r["catches"][(r["catches"] >= z0) & (r["catches"] <= z1)]
    for i, c in enumerate(cz):
        a.axvline(c, color="tab:blue", ls="--", lw=0.8, label="IMU catch" if i == 0 else None)
    a.axvline(tau0, color="tab:red", lw=1.5)
    ymax = np.nanmax(np.abs(x[sel])) if sel.any() else 1
    ez = erg[(erg.t_pred >= z0) & (erg.t_pred <= z1)]
    for _, e in ez.iterrows():
        col = "tab:orange" if e.reliable else "grey"
        a.plot(e.t_pred, 0.85 * ymax, "v", color=col, ms=9)
        w = "" if pd.isna(e.get("watts")) else f"\n{e.watts:.0f}W"
        a.annotate(f"{int(e.erg_stroke)}{w}", (e.t_pred, 0.85 * ymax), xytext=(0, 6),
                   textcoords="offset points", ha="center", fontsize=8, color=col)
    a.plot([], [], "v", color="tab:orange", label="erg stroke (used)")
    a.plot([], [], "v", color="grey", label="erg stroke (dropped: start / no rate)")
    scc = d.get("start_count_check", {})
    a.set_title(f"First strokes: erg stroke numbers should sit on the IMU catches  |  "
                f"start check: {scc.get('erg_strokes_before')} erg strokes vs "
                f"{scc.get('imu_catches_before')} IMU catches before first used stroke")
    a.set_xlim(z0, z1)
    a.legend(loc="lower left", fontsize=8, ncol=4)

    # 3. residuals
    a = ax[2]
    v = st[st.valid]
    a.plot(v.t_catch, 1e3 * v.catch_resid_s, ".", color="k")
    a.axhline(0, color="grey", lw=0.5)
    a.set_ylabel("catch - predicted\n(ms)")
    a.set_title(f"Timing residual per stroke (std {1e3 * d['resid_std_s']:.0f} ms, "
                f"erg logs {d['log_delay_s']:.2f} s after the catch, "
                f"drift {d['clock_drift_ppm']:.0f} ppm)")

    # 4. labels and one-stroke shift
    a = ax[3]
    w = erg.set_index("erg_stroke").watts
    a.plot(v.t_catch, v.watts, "o-", ms=3, label="watts used for training")
    a.plot(v.t_catch, w.reindex(v.erg_stroke + 1).to_numpy(), "x", ms=4, alpha=0.6,
           label="if shifted +1 stroke")
    a.plot(v.t_catch, w.reindex(v.erg_stroke - 1).to_numpy(), "+", ms=4, alpha=0.6,
           label="if shifted -1 stroke")
    a.set_ylabel("watts")
    a.set_xlabel("IMU time (s)")
    a.set_title(f"Labels: a one-stroke shift changes watts by {shift_cost(v, w):.1f} W "
                f"per stroke on average")
    a.legend(loc="lower right", fontsize=8)

    fig.suptitle(title, fontsize=13, weight="bold")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def shift_cost(v, w):
    nxt = w.reindex(v.erg_stroke + 1).to_numpy()
    return float(np.nanmean(np.abs(v.watts.to_numpy() - nxt)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=ROOT / "data")
    ap.add_argument("--out", type=Path, default=ROOT / "figures" / "sync_check")
    ap.add_argument("--subject", action="append")
    args = ap.parse_args(argv)

    rows = []
    for s, p, imu, erg in find_pieces(args.data, args.subject):
        try:
            r = check_piece(imu, erg)
        except Exception as e:
            print(f"{s} {p}: ERROR {type(e).__name__}: {e}")
            continue
        d, scc = r["diag"], r["diag"].get("start_count_check", {})
        v = r["strokes"][r["strokes"].valid]
        w = r["erg"].set_index("erg_stroke").watts
        out = args.out / f"{s}_{p}.png"
        plot_piece(r, f"{s} {p}  ({erg.name})", out)
        rows.append(dict(subject=s, piece=p, erg_file=erg.name, onset_s=round(d.get("onset_s", np.nan), 1),
                         first_drive_s=round(d["tau0_s"], 1),
                         log_delay_s=round(d["log_delay_s"], 2),
                         resid_std_ms=round(1e3 * d["resid_std_s"]),
                         matched=d["reliable_matched"], valid_strokes=len(v),
                         erg_before=scc.get("erg_strokes_before"),
                         imu_before=scc.get("imu_catches_before"),
                         mean_watts=round(v.watts.mean(), 1),
                         shift_cost_W=round(shift_cost(v, w), 1)))
        print(f"{s} {p}: {out.relative_to(ROOT)}")
    if rows:
        tab = pd.DataFrame(rows)
        tab.to_csv(args.out / "summary.csv", index=False)
        print("\n" + tab.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
