"""v3 step 15 (presentation only): final copy of Figure F4_1 for the thesis, drawn from the SAVED F-4 predictions.
No model is loaded, nothing is predicted or evaluated again; f4_predictions_v3.csv and f4_locked_test_v3.json are
read (MD5 checked against the locked F-4 report) and the F-4 lock and report are not touched. Changes vs
F4_1_depth_vs_rop_v3.png: the cap note is placed below the axes (no overlap with points) and the legend outside the
data area. Writes results_v3/modelling/F4_1_depth_vs_rop_v3_final.png/.pdf."""
import hashlib
import json
import re
import sys

sys.dont_write_bytecode = True
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

import config_v3 as C  # noqa: E402

MOD = C.RESULTS3 / "modelling"
OUT = MOD / "F4_1_depth_vs_rop_v3_final.png"


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def main():
    rep = (MOD / "F4_LOCKED_TEST_v3.md").read_text(encoding="utf-8")
    rec = dict(re.findall(r"\| `([^`]+)` \| `([0-9a-f]{32})` \|", rep))
    for f in ("f4_predictions_v3.csv", "f4_locked_test_v3.json"):
        if md5(MOD / f) != rec[f]:
            sys.exit(f"STOP: {f} differs from F4_LOCKED_TEST_v3.md")
    r = json.loads((MOD / "f4_locked_test_v3.json").read_text(encoding="utf-8"))
    p = pd.read_csv(MOD / "f4_predictions_v3.csv")
    d0, K, method = r["d0"], r["K_m"], r["method"]
    plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42})
    fig, (ax, axn) = plt.subplots(2, 1, figsize=(16 / 2.54, 22 / 2.54), layout="constrained",
                                  gridspec_kw=dict(height_ratios=[19, 2.6]))
    ax.axhspan(d0, d0 + K, color="#cccccc", alpha=0.6, label=f"early segment (first {K} m, used to adapt)")
    ax.plot(p["actual_rop"], p["depth_m"], ".", ms=3, color="#000000", label="actual ROP")
    ax.plot(p["zero_shot"], p["depth_m"], "-", lw=1.2, color="#0072B2", label="zero-shot prediction")
    ax.plot(p["adapted"], p["depth_m"], "-", lw=1.2, color="#D55E00", label=f"adapted ({method}, K = {K} m)")
    ax.axvline(200, color="#999999", ls="--", lw=1, label="G5 cap 200 m/h")
    ax.invert_yaxis()
    ax.set_xlim(0, 210)
    ax.set_xlabel("ROP (m/h)")
    ax.set_ylabel("Measured depth (m)")
    ax.grid(alpha=0.3)
    ax.set_title("Figure F4_1. F-4: ROP vs depth, final v3 model", fontsize=10, fontweight="bold")
    axn.axis("off")  # legend and notes in their own row below the data area
    axn.legend(*ax.get_legend_handles_labels(), loc="upper center", ncol=2, fontsize=8, frameon=False)
    note = f"{r['cap_note']}.\n" + r["label"].replace("model - never", "model - never\n", 1)  # label text kept
    axn.text(0.5, 0.0, note, ha="center", va="bottom", fontsize=7.5, color="#444444", transform=axn.transAxes)
    fig.savefig(OUT, dpi=300)
    fig.savefig(OUT.with_suffix(".pdf"))
    plt.close(fig)
    print(f"wrote {OUT} (+ .pdf) from f4_predictions_v3.csv {md5(MOD / 'f4_predictions_v3.csv')}")


if __name__ == "__main__":
    main()
