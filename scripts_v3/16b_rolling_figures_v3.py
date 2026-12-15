import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
import config_v3 as C

R = C.RESULTS3 / "modelling" / "rolling"
ORDER = ["F-1", "F-7", "F-9", "F-10", "F-11", "F-12", "F-14", "F-15"]
BLUE, ORANGE, GREEN, GREY = "#2979D6", "#EC6835", "#1AAF79", "#8C8C8C"
CUT = -3.0

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y",
                     "grid.color": "#DDDDDD", "grid.linewidth": 0.8, "axes.axisbelow": True})


def r2_bars():
    o = pd.read_csv(R / "rolling_nested.csv").set_index("family").loc[ORDER]
    series = [("zero_shot_R2", "Model (zero-shot)", BLUE), ("calibrated_R2", "Calibrated (first 150 m)", ORANGE),
              ("rolling_R2", "Rolling recalibration (30 m)", GREEN), ("trailing_mean_R2", "Trailing mean (30 m)", GREY)]
    fig, ax = plt.subplots(figsize=(11, 5.2))
    x = np.arange(len(ORDER))
    w = 0.2
    for i, (c, lab, col) in enumerate(series):
        v = o[c].to_numpy()
        xs = x + (i - 1.5) * w
        ax.bar(xs, np.maximum(v, CUT), w * 0.92, color=col, label=lab)
        for xi, vi in zip(xs, v):
            if vi < CUT:
                ax.text(xi, CUT + 0.08, f"{vi:.1f}", rotation=90, ha="center", va="bottom", fontsize=8.5,
                        color="#222222")
    ax.axhline(0, color="#555555", lw=1)
    ax.set_ylim(CUT, 1.0)
    ax.set_xticks(x, ORDER)
    ax.set_xlabel("Held-out family (v3 LightGBM outer fold)")
    ax.set_ylabel("Per-well R²")
    ax.legend(ncol=4, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=10)
    fig.tight_layout()
    fig.savefig(R / "R1_r2_per_family_rolling.png", dpi=200)
    plt.close(fig)


def tracks():
    p = pd.read_csv(R / "rolling_predictions.csv")
    wells = ["15/9-F-1", "15/9-F-12", "15/9-F-15 A", "15/9-F-10"]
    fig, axes = plt.subplots(1, len(wells), figsize=(12, 7.5), sharey=False)
    for ax, wb in zip(axes, wells):
        g = p[p["wellbore"] == wb].sort_values("depth_m")
        d0 = g["depth_m"].min()
        ax.axhspan(d0, d0 + 150, color="#EEEEEE", zorder=0)
        ax.plot(g["rop"], g["depth_m"], color="#9A9A9A", lw=0.8, label="Actual")
        ax.plot(g["zero_shot"], g["depth_m"], color=BLUE, lw=1.1, label="Model (zero-shot)")
        ev = g[g["is_eval"]]
        ax.plot(ev["rolling"], ev["depth_m"], color=GREEN, lw=1.1, label="Rolling recalibration")
        ax.invert_yaxis()
        ax.set_title(wb.replace("15/9-", ""), fontsize=11)
        ax.set_xlabel("ROP (m/h)")
        ax.grid(axis="x", color="#DDDDDD", lw=0.8)
    axes[0].set_ylabel("Measured depth (m)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.0), fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(R / "R2_depth_tracks_rolling.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    r2_bars()
    tracks()
    print("wrote", R / "R1_r2_per_family_rolling.png", R / "R2_depth_tracks_rolling.png")
