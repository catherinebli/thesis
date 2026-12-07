"""Heatmap of a trained model's weights, laid out like Slade et al. 2021 (Fig. 2a).

    .venv/bin/python ml/plot_model_weights.py models/runs/<run>

ee_model.npz stores weights in raw units (normalisation folded in), which can't
be compared across signals. This undoes the folding: the ridge weight on the
normalised feature is w_raw * scale, where scale is the per-signal pooled std
the SladeScaler used. The scales are recomputed from the run's features/ folder
(the same training strokes), so that folder must exist.

Rows = IMU signal, columns = % of the stroke (catch to catch), colour = weight
(W of metabolic power per 1 SD of that signal). Rows are sorted by their share
of the total absolute weight; the right panel shows that share, the bottom panel
shows the share per stroke segment.
Writes model_weights.png and model_weights.csv in the run folder, plus a copy of
the png in figures/.
"""
import argparse
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import TwoSlopeNorm

import ee_model as em

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e4e4e4"
BAR = "#5b6b7f"
SIG = {"ax": "accel X", "ay": "accel Y", "az": "accel Z", "gx": "gyro X", "gy": "gyro Y", "gz": "gyro Z"}


def normalised_weights(run: Path) -> tuple[pd.Series, float]:
    model = em.EEModel.load(run / "ee_model.npz")
    feats = sorted((run / "features").glob("*_features.csv"))
    if not feats:
        raise SystemExit(f"no feature tables in {run / 'features'}; rerun training to rebuild them")
    X = pd.concat([pd.read_csv(f) for f in feats], ignore_index=True)[model.feature_names]
    sc = em.SladeScaler(model.feature_names).fit(X)
    return pd.Series(model.w * sc.scale_, index=model.feature_names), model.b


def label(name: str) -> str:
    imu, sig = name.split("_")[:2]
    return f"{imu.capitalize()} {SIG.get(sig, sig)}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--segments", type=int, default=5, help="stroke segments in the bottom panel")
    args = ap.parse_args()

    w, _ = normalised_weights(args.run)
    const = w[~w.index.str.contains(r"_b\d+$")]
    bins = w[w.index.str.contains(r"_b\d+$")]
    keys = bins.index.str.replace(r"_b\d+$", "", regex=True)
    W = pd.DataFrame({k: bins[keys == k].to_numpy() for k in dict.fromkeys(keys)}).T
    n_bins = W.shape[1]

    total = W.abs().to_numpy().sum()
    row_pct = 100 * W.abs().sum(axis=1) / total
    order = row_pct.sort_values(ascending=False).index
    W, row_pct = W.loc[order], row_pct.loc[order]
    col_pct = 100 * W.abs().sum(axis=0).to_numpy() / total
    imu_pct = row_pct.groupby(row_pct.index.str.split("_").str[0]).sum().sort_values(ascending=False)

    out = pd.DataFrame(W.to_numpy(), index=[label(k) for k in W.index],
                       columns=[f"bin{b:02d}" for b in range(n_bins)])
    out.insert(0, "pct_of_total_weight", row_pct.to_numpy().round(2))
    out.to_csv(args.run / "model_weights.csv")

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED,
                         "ytick.color": INK, "axes.labelcolor": INK})
    fig = plt.figure(figsize=(11, 9.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.035, 1, 0.13], width_ratios=[1, 0.16],
                          hspace=0.12, wspace=0.03)
    cax, ax, rax, bax = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0]), \
        fig.add_subplot(gs[1, 1]), fig.add_subplot(gs[2, 0])

    lim = float(np.abs(W.to_numpy()).max())
    im = ax.imshow(W.to_numpy(), aspect="auto", cmap="RdBu", interpolation="nearest",
                   norm=TwoSlopeNorm(0, -lim, lim), extent=(0, 100, len(W), 0))
    ax.set_yticks(np.arange(len(W)) + 0.5, [label(k) for k in W.index])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.tick_params(labelbottom=False, length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cax.xaxis.set_ticks_position("top")
    cax.set_title("Model weight (W of metabolic power per 1 SD of the signal)", fontsize=9, color=INK)
    cb.outline.set_visible(False)

    y = np.arange(len(W)) + 0.5
    rax.barh(y, row_pct.to_numpy(), height=0.7, color=BAR)
    rax.set_ylim(len(W), 0)
    rax.set_yticks([])
    for yi, v in zip(y, row_pct):
        rax.text(v + 0.15, yi, f"{v:.1f}", va="center", fontsize=7.5, color=INK)
    rax.set_xlim(0, row_pct.max() * 1.45)
    rax.set_xlabel("% of total weight")
    rax.spines[["top", "right", "left"]].set_visible(False)

    edges = np.linspace(0, n_bins, args.segments + 1).round().astype(int)
    x = (np.arange(n_bins) + 0.5) * 100 / n_bins
    bax.bar(x, col_pct, width=100 / n_bins * 0.8, color=BAR)
    for a, b in zip(edges[:-1], edges[1:]):
        lo, hi = a * 100 / n_bins, b * 100 / n_bins
        bax.annotate("", (lo + 0.6, -0.42), (hi - 0.6, -0.42), xycoords=("data", "axes fraction"),
                     arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
        bax.text((lo + hi) / 2, -0.62, f"{col_pct[a:b].sum():.0f}%", transform=bax.get_xaxis_transform(),
                 ha="center", va="top", fontsize=8.5, color=INK)
    bax.set_xlim(0, 100)
    bax.set_xticks([0, 25, 50, 75, 100])
    bax.set_xlabel("Stroke (%), catch to catch", labelpad=34)
    bax.set_ylabel("% of\nweight")
    bax.spines[["top", "right"]].set_visible(False)

    imus = ", ".join(f"{k} {v:.0f}%" for k, v in imu_pct.items())
    consts = ", ".join(f"{k} {v:+.0f}" for k, v in const.items())
    fig.suptitle(f"Model weights: {args.run.name}", x=0.06, ha="left", fontsize=12, color=INK, y=0.995)
    fig.text(0.06, 0.965, f"Share of weight by IMU: {imus}.   Constant features (not shown): {consts} W/SD.",
             fontsize=8.5, color=MUTED)
    png = args.run / "model_weights.png"
    fig.savefig(png, dpi=200, bbox_inches="tight")
    copy = ROOT / "figures" / "model_weights.png"
    shutil.copy(png, copy)
    print(f"By IMU: {imus}\nConstants: {consts}\nSaved {png}\n      {copy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
