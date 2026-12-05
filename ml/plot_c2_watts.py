"""Plot Concept2 per-stroke wattage for the 12.1.2026 C2 Watt test.

Grid: rows = subjects, columns = pieces (140 / 180 / 220 W). Each panel shows
a 30 s window centred on the middle of the piece, matching the IMU figure
("30 s from mid-piece").

Usage: python ml/plot_c2_watts.py [--window 30] [--out figures/c2_watts_midpiece.png]
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "12.1.2026 C2 Watt test"
SUBJECTS = ["Alberto", "Doug", "Herbie"]  # S01, S02, S03 per README
TARGETS = [140, 180, 220]
TOL_W = 5


def load_piece(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={"Time (seconds)": "t", "Stroke Rate": "spm"})
    # PM5 exports end with an all-zero summary row; drop it and any empty rows.
    return df[df["Watts"].notna() & (df["t"] > 0)].reset_index(drop=True)


def subject_pieces(subject: str) -> list[pd.DataFrame]:
    # Result IDs are assigned sequentially, so sorted order == piece order.
    files = sorted((DATA / subject).glob("concept2-result-*.csv"))
    if len(files) != 3:
        raise ValueError(f"{subject}: expected 3 files, found {len(files)}")
    return [load_piece(f) for f in files]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", type=float, default=30.0, help="window length (s)")
    ap.add_argument("--out", type=Path, default=ROOT / "figures" / "c2_watts_midpiece.png")
    args = ap.parse_args()

    fig, axes = plt.subplots(len(SUBJECTS), 3, figsize=(15, 8.5), sharey=True)
    fig.suptitle(f"Concept2 watts per stroke, {args.window:g} s from mid-piece",
                 x=0.01, ha="left", fontsize=12)

    for i, subj in enumerate(SUBJECTS):
        for j, (piece, target) in enumerate(zip(subject_pieces(subj), TARGETS)):
            ax = axes[i, j]
            mid = (piece["t"].iloc[0] + piece["t"].iloc[-1]) / 2
            lo, hi = mid - args.window / 2, mid + args.window / 2
            w = piece[(piece["t"] >= lo) & (piece["t"] <= hi)]

            ax.axhspan(target - TOL_W, target + TOL_W, color="0.85", lw=0, zorder=0)
            ax.axhline(target, color="0.55", lw=0.8, ls="--", zorder=1)
            ax.plot(w["t"], w["Watts"], "-o", color="#2f6fdb", ms=4, lw=1.2, zorder=2)
            mean_w = w["Watts"].mean()
            ax.text(0.98, 0.04, f"mean {mean_w:.0f} W · {w['spm'].mean():.0f} spm · {len(w)} strokes",
                    transform=ax.transAxes, ha="right", va="bottom", fontsize=8, color="0.3")

            ax.set_xlim(lo, hi)
            ax.grid(alpha=0.3, lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            if i == 0:
                ax.set_title(f"Piece {j + 1} · {target}W")
            if j == 0:
                ax.set_ylabel(f"Subject {i + 1}\nW")
            if i == len(SUBJECTS) - 1:
                ax.set_xlabel("time in piece (s)")

    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    handles = [
        Line2D([], [], color="#2f6fdb", marker="o", ms=4, lw=1.2, label="one stroke (PM5 watts)"),
        Line2D([], [], color="0.55", lw=0.8, ls="--", label="target"),
        Patch(color="0.85", label=f"target ±{TOL_W} W"),
    ]
    fig.legend(handles=handles, loc="upper right", ncol=3, frameon=False, fontsize=9)

    axes[0, 0].set_ylim(110, 250)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
