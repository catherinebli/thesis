"""Plot predicted vs actual erg watts per stroke for a held-out test (S06).

    .venv/bin/python ml/plot_test_predictions.py models/runs/<run>/test_S06

Left: predicted vs actual, one dot per stroke, with the perfect-prediction line.
Right: the same strokes over time in each piece (actual = line, predicted = dots).
Saves predicted_vs_actual.png in the test folder and a copy in figures/.
"""
import argparse
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
# ordinal blues, light -> dark = 140 / 180 / 220 W (same as figures/cv_initial_model.png)
COLORS = {"P1": "#84b9f3", "P2": "#257de0", "P3": "#0f4a96"}
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("test_dir", type=Path)
    args = ap.parse_args()
    d = pd.read_csv(args.test_dir / "predictions.csv")
    s = json.loads((args.test_dir / "summary.json").read_text())
    per = {p["piece"]: p for p in s["per_piece"]}
    subj = d.subject.iloc[0]

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 5.2), gridspec_kw={"width_ratios": [1, 1.5]})

    lo = np.floor(min(d.actual_watts.min(), d.predicted_watts.min()) / 10) * 10 - 5
    hi = np.ceil(max(d.actual_watts.max(), d.predicted_watts.max()) / 10) * 10 + 5
    ax.plot([lo, hi], [lo, hi], color=MUTED, lw=1, ls="--", zorder=1)
    ax.text(hi - 2, hi - 6, "perfect prediction", color=MUTED, ha="right", va="top", rotation=45,
            rotation_mode="anchor", fontsize=8.5)
    for piece, g in d.groupby("piece"):
        m = per[piece]
        ax.scatter(g.actual_watts, g.predicted_watts, s=34, color=COLORS.get(piece, "#888"),
                   edgecolor="white", linewidth=1, zorder=3,
                   label=f"{piece}, target {round(m['mean_actual_watts'], -1):.0f} W  "
                         f"(MAE {m['mae_watts']:.1f} W, n={m['strokes']})")
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel="Actual erg watts (PM5)",
           ylabel="Predicted watts (IMU model)", aspect="equal")
    ax.legend(loc="upper left", frameon=False, fontsize=8.5)
    ax.set_title("Predicted vs actual, one dot per stroke", loc="left", fontsize=11, color=INK)

    for piece, g in d.groupby("piece"):
        c = COLORS.get(piece, "#888")
        bx.plot(g.t_start, g.actual_watts, color=c, lw=2, zorder=2)
        bx.scatter(g.t_start, g.predicted_watts, s=22, color=c, edgecolor="white", linewidth=0.8,
                   zorder=3)
        crop = per[piece].get("t_end_s")
        end = f", cut at {crop:.0f} s (chest IMU failure)" if crop else ""
        bx.annotate(f"{piece}{end}", (g.t_start.iloc[-1], g.actual_watts.iloc[-5:].mean()),
                    xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5, color=INK)
    bx.plot([], [], color=MUTED, lw=2, label="actual (PM5)")
    bx.scatter([], [], s=22, color=MUTED, label="predicted (IMU model)")
    bx.legend(loc="upper left", frameon=False, fontsize=8.5)
    bx.set(xlabel="Time in recording (s)", ylabel="Watts")
    bx.set_xlim(right=d.t_start.max() + 75)
    bx.set_title("Per stroke over each piece", loc="left", fontsize=11, color=INK)

    for a in (ax, bx):
        a.grid(color=GRID, lw=0.8)
        a.set_axisbelow(True)
        a.spines[["top", "right"]].set_visible(False)

    o = s["overall"]
    fig.suptitle(f"{subj} held-out test: MAE {o['mae_watts']:.1f} W "
                 f"(guess-the-average {o['baseline_mae_watts']:.1f} W), R² {o['r2_watts']:.2f}, "
                 f"{o['strokes']} strokes", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    out = args.test_dir / "predicted_vs_actual.png"
    fig.savefig(out, dpi=200)
    copy = ROOT / "figures" / f"{subj.lower()}_test_predicted_vs_actual.png"
    shutil.copy(out, copy)
    print(f"Saved {out}\n      {copy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
