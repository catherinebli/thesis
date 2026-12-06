"""Raw gyroscope traces, one figure per subject: a row per IMU, a column per
intensity (lowest wattage left). By default a short excerpt from mid-piece. Prints each piece's
quality warnings.

    python ml/gyro_plot_test.py                 # every subject, 30 s from mid-piece
    python ml/gyro_plot_test.py S01 --window 5  # one subject, 5 s window
    python ml/gyro_plot_test.py --full          # whole piece

Saves out/figures/raw_imu/<subject>_gyro_mid.png (or _gyro.png with --full).
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import multi_imu as mi  # noqa: E402
from acc_plot_test import DATA, GRID, OUT, WINDOW_S, excerpt_mask, parse_args, subject_pieces  # noqa: E402

CH = {"gx_rads": ("x", "#257de0"), "gy_rads": ("y", "#f47230"), "gz_rads": ("z", "#00b894")}


def plot_subject(subj: str, pieces: pd.DataFrame, window: float | None = WINDOW_S):
    p = subject_pieces(pieces, subj)
    segs = list(mi.SEGMENTS)
    fig, axes = plt.subplots(len(segs), len(p), figsize=(5.5 * len(p), 2.0 * len(segs)),
                             sharex=window is None, sharey="row", squeeze=False, constrained_layout=True)
    for j, (_, row) in enumerate(p.iterrows()):
        raw = mi.load_suit(DATA / row.imu_file)
        meta = json.loads((DATA / row.imu_file).with_suffix(".json").read_text())
        lead = meta.get("lead_in_s", 10)
        for seg, rep in mi.piece_quality(raw).items():
            if rep["warnings"]:
                print(f"  {subj} {row.piece} {seg}: {rep['warnings']}")
        axes[0, j].set_title(f"Piece {row.piece.lstrip('Pp')} · {row.intensity or '?'}", fontsize=11)
        for i, seg in enumerate(segs):
            ax, df = axes[i, j], raw[seg]
            if window is None:
                ax.axvspan(0, lead, color="#f2f2f2", lw=0)
            else:
                df = df[excerpt_mask(df.t_s, lead, window)]
            for c, (name, color) in CH.items():
                ax.plot(df.t_s, df[c], lw=0.5, color=color, label=name)
            ax.grid(color=GRID, lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
            if j == 0:
                ax.set_ylabel(f"{seg}\nrad/s")
        axes[-1, j].set_xlabel("time in piece (s)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper right", ncol=3, frameon=False)
    fig.suptitle(f"{subj} gyroscope" + (" (shaded = still lead-in)" if window is None else f", {window:g} s from mid-piece"), x=0.01, ha="left")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{subj}_gyro{'' if window is None else '_mid'}.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(path)


if __name__ == "__main__":
    args = parse_args()
    pieces = pd.read_csv(DATA / "pieces.csv", dtype=str, keep_default_na=False)
    pieces = pieces[pieces.subject.str.fullmatch(r"S\d+") & (pieces.use == "1")]
    for subj in args.subjects or sorted(pieces.subject.unique()):
        plot_subject(subj, pieces, None if args.full else args.window)
