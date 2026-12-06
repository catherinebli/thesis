"""Raw accelerometer traces, one figure per subject: a row per IMU, a column per
intensity (lowest wattage left). By default a short excerpt from mid-piece.

    python ml/acc_plot_test.py                 # every subject, 30 s from mid-piece
    python ml/acc_plot_test.py S01 --window 5  # one subject, 5 s window
    python ml/acc_plot_test.py --full          # whole piece

Saves out/figures/raw_imu/<subject>_acc_mid.png (or _acc.png with --full).
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import multi_imu as mi  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA, OUT = ROOT / "data", ROOT / "out" / "figures" / "raw_imu"
CH = {"ax_mps2": ("x", "#257de0"), "ay_mps2": ("y", "#f47230"), "az_mps2": ("z", "#00b894")}
NORM_COLOR, GRID = "#333333", "#e6e6e6"
WINDOW_S = 30.0                          # default excerpt length


def excerpt_mask(t: pd.Series, lead: float, window: float) -> pd.Series:
    """window seconds centred on the middle of the rowing (after the still lead-in)."""
    mid = (lead + t.iloc[-1]) / 2
    return (t >= mid - window / 2) & (t <= mid + window / 2)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("subjects", nargs="*", help="e.g. S01 S02 (default: all)")
    ap.add_argument("--window", type=float, default=WINDOW_S, help="excerpt length in s (default %(default)g)")
    ap.add_argument("--full", action="store_true", help="plot the whole piece instead of an excerpt")
    return ap.parse_args()


def subject_pieces(pieces: pd.DataFrame, subj: str) -> pd.DataFrame:
    p = pieces[pieces.subject == subj].copy()
    p["watts"] = pd.to_numeric(p.intensity.str.extract(r"(\d+)")[0], errors="coerce")
    return p.sort_values(["watts", "piece"])


def plot_subject(subj: str, pieces: pd.DataFrame, window: float | None = WINDOW_S):
    p = subject_pieces(pieces, subj)
    segs = list(mi.SEGMENTS)
    fig, axes = plt.subplots(len(segs), len(p), figsize=(5.5 * len(p), 2.0 * len(segs)),
                             sharex=window is None, sharey="row", squeeze=False, constrained_layout=True)
    for j, (_, row) in enumerate(p.iterrows()):
        raw = mi.load_suit(DATA / row.imu_file)
        meta = json.loads((DATA / row.imu_file).with_suffix(".json").read_text())
        lead = meta.get("lead_in_s", 10)
        axes[0, j].set_title(f"Piece {row.piece.lstrip('Pp')} · {row.intensity or '?'}", fontsize=11)
        for i, seg in enumerate(segs):
            ax, df = axes[i, j], raw[seg]
            if window is None:
                ax.axvspan(0, lead, color="#f2f2f2", lw=0)
            else:
                df = df[excerpt_mask(df.t_s, lead, window)]
            for c, (name, color) in CH.items():
                ax.plot(df.t_s, df[c], lw=0.5, color=color, label=name)
            norm = np.linalg.norm(df[list(CH)].to_numpy(), axis=1)
            ax.plot(df.t_s, norm, lw=0.6, color=NORM_COLOR, label="|a|")
            ax.grid(color=GRID, lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            if j == 0:
                ax.set_ylabel(f"{seg}\nm/s²")
        for i in range(len(segs)):
            axes[i, j].tick_params(labelsize=8)
        axes[-1, j].set_xlabel("time in piece (s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncol=4, frameon=False)
    fig.suptitle(f"{subj} accelerometer" + (" (shaded = still lead-in)" if window is None else f", {window:g} s from mid-piece"), x=0.01, ha="left")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{subj}_acc{'' if window is None else '_mid'}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    args = parse_args()
    pieces = pd.read_csv(DATA / "pieces.csv", dtype=str, keep_default_na=False)
    pieces = pieces[pieces.subject.str.fullmatch(r"S\d+") & (pieces.use == "1")]
    for subj in args.subjects or sorted(pieces.subject.unique()):
        plot_subject(subj, pieces, None if args.full else args.window)
