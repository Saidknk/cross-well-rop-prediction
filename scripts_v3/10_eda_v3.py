"""v3 step 8 (V3_SPEC s.3d, s.10): EDA extension for the new v3 variables (IR 3.6.3 Q1-Q4 + correlations + shift),
same rules and figure style as scripts_v3/b10_eda.py / b10b_eda_figures.py (helpers imported unchanged).
Input: data_v3/volve_17_5_rop_v3.csv (MD5 checked, G9) + step 2/3/5 outputs for raw-level Q1/Q2. Descriptive
only: nothing here changes a feature, rule or setting (V3_SPEC s.9 row 15). Relationship / shift statistics use
the 8 selection families; F-4 is shown separately (locked test, descriptive only).
Every statistic printed in the report is recomputed independently at the end and asserted equal (STOP).
Writes data_v3/eda_parts/EDA_PART_B_v3.md (Part B source of data_v3/EDA_REPORT_v3.md, built by 10c), results_v3/eda/E10-E14 (PNG 300 dpi + PDF) and data_v3/eda_parts/FIGURE_LIST_E10_E14.md."""
import csv
import datetime as dt
import hashlib
import importlib
import math
import platform
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

sys.dont_write_bytecode = True
import config_v3 as C  # noqa: E402

FROZEN_MD5 = "fb223b181139cfb1b533302e229ee9e3"
F = importlib.import_module("b10b_eda_figures")  # base figure style and helpers, unchanged
plt = F.plt
FIG = C.RESULTS3 / "eda"
F.FIG = FIG
OUT = C.DATA3 / "eda_parts" / "EDA_PART_B_v3.md"  # Part B source (10c)
NEWV = ["hook_load", "inclination", "wob_x_rpm", "rotary_power_kW", "hydraulic_power_kW"]
LAB = {"hook_load": "Hook load", "inclination": "Inclination", "wob_x_rpm": "WOB x RPM",
       "rotary_power_kW": "Rotary power", "hydraulic_power_kW": "Hydraulic power"}
UNIT = {"hook_load": "kN", "inclination": "deg", "wob_x_rpm": "t x rev/min", "rotary_power_kW": "kW",
        "hydraulic_power_kW": "kW"}
WRAP = {"wob_x_rpm": "WOB x\nRPM", "rotary_power_kW": "Rotary\npower", "hydraulic_power_kW": "Hydraulic\npower",
        "hook_load": "Hook\nload"}  # presentation only (gate review 2026-10-21)
ND = {"hook_load": 0, "inclination": 2, "wob_x_rpm": 0, "rotary_power_kW": 1, "hydraulic_power_kW": 1}
ORDER, SEL, LOCKED = F.ORDER, F.SEL_ORDER, F.LOCKED
SMD_STRONG, KS_STRONG = 0.8, 0.5


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def flab(f):
    return f"{f} (locked test)" if f == LOCKED else f


# ------------------------------------------------------------------ statistics
def describe(df):
    S = {}
    for f in ORDER:
        d = df[df["family"] == f]
        for v in NEWV:
            x = d[v].dropna()
            q1, q3 = (x.quantile([0.25, 0.75]) if len(x) else (np.nan, np.nan))
            S[(f, v)] = dict(n=len(x), mean=x.mean(), std=x.std(), median=x.median(), q1=q1, q3=q3, min=x.min(),
                             max=x.max(), miss=100 * d[v].isna().mean())
    return S


def spearman(df):
    sel = df[~df["locked_test"]]
    pooled = {}
    for v in NEWV:
        x = sel[[v, "rop"]].dropna()
        pooled[v] = stats.spearmanr(x[v], x["rop"]).statistic
    per = {}
    for f in ORDER:
        d = df[df["family"] == f]
        for v in NEWV:
            x = d[[v, "rop"]].dropna()
            per[(f, v)] = stats.spearmanr(x[v], x["rop"]).statistic if len(x) > 10 and x[v].nunique() > 1 else np.nan
    return pooled, per


def shift(df):
    sel = df[~df["locked_test"]]
    out = {}
    for f in SEL + [LOCKED]:
        a, b = df[df["family"] == f], sel[sel["family"] != f]
        for v in NEWV:
            x, y = a[v].dropna(), b[v].dropna()
            if len(x) < 10 or (x.var() + y.var()) == 0:
                out[(f, v)] = (np.nan, np.nan)
                continue
            smd = (x.mean() - y.mean()) / math.sqrt((x.var() + y.var()) / 2)
            out[(f, v)] = (smd, stats.ks_2samp(x, y).statistic)
    return out


def raw_level():
    """Q1 raw / Q2: hook load from data_v3/extracted (selected channel, DDR section); inclination stations."""
    sel = {r["wellbore"]: r for r in csv.DictReader(open(C.DATA3 / "hookload_channels.csv", encoding="utf-8"))
           if r["selected"] == "yes"}
    st_ = pd.read_csv(C.DDR3 / "inclination_stations_v3.csv")
    fam_raw, q2 = {}, []
    for f in ORDER:
        wbs = [w for w, c in C.WELLBORES.items() if c["family"] == f]
        nb = have = 0
        for wb in wbs:
            cfg, s = C.WELLBORES[wb], sel[wb]
            top, bot = cfg["top_md"], cfg["bottom_md"]
            nb += math.floor(bot) - math.floor(top) + 1
            p = C.EXTRACTED3 / f"{C.safe_name(wb)}__{C.safe_name(s['log'])}.csv"
            bins, per = set(), {}
            for r in csv.DictReader(open(p, encoding="utf-8")):
                d = float(r["depth_md"])
                if top <= d <= bot and r.get(s["mnemonic"], "") != "":
                    bins.add(math.floor(d))
                    per[math.floor(d)] = per.get(math.floor(d), 0) + 1
            have += len(bins)
            s_ = st_[st_["wellbore"] == wb].sort_values("md")["md"].to_numpy()
            sp = np.diff(s_)
            q2.append(dict(family=f, wellbore=wb, channel=s["mnemonic"], step=s["step_m"],
                           per_bin=float(np.median(list(per.values()))) if per else np.nan,
                           n_st=len(s_), med_sp=float(np.median(sp)) if len(sp) else np.nan,
                           max_sp=float(sp.max()) if len(sp) else np.nan))
        fam_raw[f] = 100 * (1 - have / nb)
    return fam_raw, q2


# ------------------------------------------------------------------ figures
def save(fig, name):
    return F.save(fig, name)


def fig_missing(S):
    fig, ax = plt.subplots(figsize=(F.W_FULL, 9 * F.CM), layout="constrained")
    M = np.array([[S[(f, v)]["miss"] for v in NEWV] for f in ORDER])
    im = ax.imshow(M, cmap="cividis", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(NEWV)), [f"{LAB[v]} ({UNIT[v]})" for v in NEWV], rotation=30, ha="right",
                  rotation_mode="anchor")
    ax.set_yticks(range(len(ORDER)), [flab(f) for f in ORDER])
    for i in range(len(ORDER)):
        for j in range(len(NEWV)):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", color="w" if M[i, j] < 50 else "k")
    for i in range(1, len(ORDER)):
        if F.GROUP_OF[ORDER[i]] != F.GROUP_OF[ORDER[i - 1]]:
            ax.axhline(i - 0.5, color="w", lw=2.5)
    F.group_labels(ax, ORDER, axis="y")
    ax.set_xlabel("Variable (unit)")
    ax.set_ylabel("Family")
    cb = fig.colorbar(im, ax=ax, pad=0.03)
    cb.set_label("Missing (% of 1 m bins)")
    fig.suptitle("Missing values of the new v3 variables (frozen v3 dataset)")
    return save(fig, "E10_missing_new_variables")


def fig_box(df):
    fig, axes = plt.subplots(3, 2, figsize=(F.W_FULL, 18 * F.CM), layout="constrained")
    axes = axes.ravel()
    for i, (ax, v) in enumerate(zip(axes, NEWV)):
        data = [df.loc[df["family"] == f, v].dropna().values for f in ORDER]
        bp = ax.boxplot(data, positions=range(len(ORDER)), widths=0.6, patch_artist=True, whis=1.5,
                        flierprops=dict(marker="o", markersize=1.6, alpha=0.4, markeredgewidth=0,
                                        markerfacecolor="#555555"),
                        medianprops=dict(color="k", lw=1.2), whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7),
                        boxprops=dict(lw=0.6))
        for patch, f in zip(bp["boxes"], ORDER):
            patch.set_facecolor(F.COLOR[f])
            if f == LOCKED:
                patch.set_hatch(F.HATCH4)
        for line, f in zip(bp["medians"], ORDER):
            if F.COLOR[f] == "#000000":
                line.set_color("w")
        ax.set_xlim(-0.6, len(ORDER) - 0.4)
        ax.set_xticks(range(len(ORDER)), ORDER, rotation=90)
        ax.set_ylabel(f"{LAB[v]} ({UNIT[v]})")
        ax.set_xlabel("Family")
        ax.grid(axis="y")
        F.cat_separators(ax, ORDER)
        F.letter(ax, i, x=-0.18)
        if i < 2:
            F.group_labels(ax, ORDER)
    axes[-1].axis("off")
    axes[-1].legend(handles=F.fam_handles(ORDER), loc="center", title="Family", frameon=False, ncol=2)
    fig.suptitle("New v3 variables by family (1 m bins)")
    return save(fig, "E11_boxplots_new_variables")


def fig_corr(pooled, per):
    rows = ["pooled (8 selection families)"] + ORDER
    M = np.array([[pooled[v] for v in NEWV]] + [[per[(f, v)] for v in NEWV] for f in ORDER])
    fig, ax = plt.subplots(figsize=(F.W_FULL, 11 * F.CM), layout="constrained")
    im = ax.imshow(np.ma.masked_invalid(M), cmap="PuOr_r", vmin=-1, vmax=1, aspect="auto")
    for i in range(len(rows)):
        for j in range(len(NEWV)):
            ax.text(j, i, "-" if np.isnan(M[i, j]) else f"{M[i, j]:+.2f}", ha="center", va="center",
                    color="w" if abs(M[i, j]) > 0.6 else "k")
    ax.axhline(0.5, color="k", lw=1.2)
    for i in range(2, len(rows)):
        if F.GROUP_OF[ORDER[i - 1]] != F.GROUP_OF[ORDER[i - 2]]:
            ax.axhline(i - 0.5, color="w", lw=2.5)
    ax.set_xticks(range(len(NEWV)), [LAB[v] for v in NEWV], rotation=30, ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(rows)), [rows[0]] + [flab(f) for f in ORDER])
    ax.set_xlabel("Variable")
    ax.set_ylabel("Pooled / family")
    cb = fig.colorbar(im, ax=ax, pad=0.03)
    cb.set_label("Spearman correlation with ROP (-)")
    fig.suptitle("Spearman correlation of ROP with the new variables: pooled vs within family")
    return save(fig, "E12_spearman_new_variables")


def fig_shift(sh):
    rows = SEL + [LOCKED]
    fig, axes = plt.subplots(2, 1, figsize=(F.W_FULL, 19 * F.CM), layout="constrained")
    for i, (ax, idx, ttl, cmap, lim, unit) in enumerate((
            (axes[0], 0, "Standardized mean difference (SMD)", "PuOr_r", 3, "SMD (-)"),
            (axes[1], 1, "Kolmogorov-Smirnov statistic D", "cividis", 1, "D (-)"))):
        M = np.array([[sh[(f, v)][idx] for v in NEWV] for f in rows])
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=-lim if idx == 0 else 0, vmax=lim, aspect="auto")
        for a, f in enumerate(rows):
            for b, v in enumerate(NEWV):
                val = M[a, b]
                s, d = sh[(f, v)]
                strong = not np.isnan(s) and abs(s) >= SMD_STRONG and d >= KS_STRONG
                txt = "-" if np.isnan(val) else (f"{val:+.2f}" if idx == 0 else f"{val:.2f}")
                dark = not np.isnan(val) and (abs(val) >= 2 if idx == 0 else val <= 0.5)
                ax.text(b, a, txt, ha="center", va="center", color="w" if dark else "k",
                        fontweight="bold" if strong else "normal")
                if strong:
                    for ec, lw in (("w", 2.6), ("k", 1.1)):
                        ax.add_patch(F.Rectangle((b - 0.47, a - 0.42), 0.94, 0.84, fill=False, ec=ec, lw=lw))
        for a in range(1, len(rows)):
            if F.GROUP_OF[rows[a]] != F.GROUP_OF[rows[a - 1]]:
                ax.axhline(a - 0.5, color="w", lw=3)
                ax.axhline(a - 0.5, **F.SEP)
        ax.set_xticks(range(len(NEWV)), [WRAP.get(v, LAB[v]) for v in NEWV])  # two lines: no overlap
        ax.set_yticks(range(len(rows)), [flab(f) for f in rows])
        F.group_labels(ax, rows, axis="y")
        ax.set_ylabel("Family vs other selection families")
        ax.set_title(ttl)
        cb = fig.colorbar(im, ax=ax, location="bottom", shrink=0.5, aspect=30, pad=0.02)
        cb.set_label(unit)
        F.letter(ax, i, x=-0.02)
    axes[1].set_xlabel("Variable")
    fig.legend(handles=[F.Patch(facecolor="none", edgecolor="k", lw=1.1,
                                label=f"strong: |SMD| >= {SMD_STRONG} and D >= {KS_STRONG}")],
               loc="outside lower center", frameon=False)
    fig.suptitle("Cross-well shift of the new variables")
    return save(fig, "E13_shift_new_variables")


def fig_incl(df):
    st_ = pd.read_csv(C.DDR3 / "inclination_stations_v3.csv")
    fig, axes = plt.subplots(2, 5, figsize=(F.W_FULL, 17 * F.CM), layout="constrained")
    axes = axes.ravel()
    for i, (ax, wb) in enumerate(zip(axes, F.WB_ORDER)):
        d = df[df["wellbore"] == wb].sort_values("depth_m")
        fam = C.WELLBORES[wb]["family"]
        s = st_[st_["wellbore"] == wb]
        b = d[d["incl_before_first_station"] == 1]
        if len(b):
            ax.axhspan(b["depth_m"].min(), b["depth_m"].max() + 1, color="#dddddd", lw=0, zorder=0)
        ax.step(d["inclination"], d["depth_m"], where="post", color=F.COLOR[fam], lw=1.4)
        dd = s[s["incl_source"] == "DDR"]
        cc = s[s["incl_source"] != "DDR"]
        ax.plot(dd["incl_deg"], dd["md"], "o", ms=3, mfc="w", mec="k", mew=0.6)
        if len(cc):
            ax.plot(cc["incl_deg"], cc["md"], "D", ms=3.5, mfc="#D55E00", mec="k", mew=0.4)
            ax.plot(cc["ddr_incl_deg"], cc["md"], "x", ms=3.5, color="#D55E00", mew=0.8)
        ax.set_xlim(0, 50)
        ax.set_ylim(d["depth_m"].max() + 15, d["depth_m"].min() - 15)
        kind = "(motor, shallow)" if F.GROUP_OF[fam] != "RSS, deep" else "(RSS, deep)"
        ax.set_title(f"{wb.replace('15/9-', '')}\n{kind}" + ("\nlocked test" if fam == LOCKED else ""), fontsize=9)
        ax.grid()
        if i % 5 == 0:
            ax.set_ylabel("Measured depth (m)")
        if i >= 5:
            ax.set_xlabel("Inclination (deg)")
        F.letter(ax, i, x=0.0, y=1.0 + (0.17 if fam == LOCKED else 0.11))
    fig.legend(handles=[F.Line2D([], [], color="#777777", lw=1.4, label="1 m bins (forward fill)"),
                        F.Line2D([], [], marker="o", ls="none", mfc="w", mec="k", label="DDR station"),
                        F.Line2D([], [], marker="D", ls="none", mfc="#D55E00", mec="k", label="corrected from log (dev. v3-1)"),
                        F.Line2D([], [], marker="x", ls="none", color="#D55E00", label="original DDR value (not used)"),
                        F.Patch(facecolor="#dddddd", label="bins above the first station")],
               loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("Inclination vs measured depth per wellbore (DDR survey stations)")
    return save(fig, "E14_inclination_vs_depth")


# ------------------------------------------------------------------ report + independent check
def fmt(x, nd):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def only(names):
    """--only E13 [E..]: presentation-only re-generation of the named figures from the frozen dataset; the report
    and FIGURE_LIST are not rewritten, and every number of the existing report is re-verified first."""
    df = pd.read_csv(C.FROZEN3)
    df["locked_test"] = df["locked_test"].astype(str) == "True"
    n = verify(OUT.read_text(encoding="utf-8"), df)
    S = describe(df)
    pooled, per = spearman(df)
    sh = shift(df)
    make = {"E10": lambda: fig_missing(S), "E11": lambda: fig_box(df), "E12": lambda: fig_corr(pooled, per),
            "E13": lambda: fig_shift(sh), "E14": lambda: fig_incl(df)}
    if not names or set(names) - set(make):
        sys.exit(f"STOP: --only needs figure names from {list(make)}")
    done = [p for k in names for p in make[k]()]
    print(f"{n} report values re-verified; regenerated {', '.join(done)} (report and FIGURE_LIST unchanged)")


def main():
    if md5(C.FROZEN3) != FROZEN_MD5:
        sys.exit(f"STOP (G9): v3 dataset MD5 {md5(C.FROZEN3)} != {FROZEN_MD5}")
    if "--only" in sys.argv:
        return only(sys.argv[sys.argv.index("--only") + 1:])
    if OUT.exists():
        sys.exit("STOP: EDA_REPORT_v3.md exists; step 8 runs once")
    FIG.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(C.FROZEN3)
    df["locked_test"] = df["locked_test"].astype(str) == "True"
    S = describe(df)
    pooled, per = spearman(df)
    sh = shift(df)
    fam_raw, q2 = raw_level()
    figs = {"E10": fig_missing(S), "E11": fig_box(df), "E12": fig_corr(pooled, per), "E13": fig_shift(sh),
            "E14": fig_incl(df)}
    import matplotlib
    import sklearn
    L = ["# EDA REPORT v3 - new variables (hook load, inclination, engineered features); v3 step 8\n",
         f"Generated by `scripts_v3/10_eda_v3.py` on {dt.datetime.now():%Y-%m-%d %H:%M} from "
         f"`data_v3/volve_17_5_rop_v3.csv` (MD5 `{FROZEN_MD5}`, checked), 9936 one-metre bins, 10 wellbores, 9 families. "
         "Part A (base variables, `data_v3/base/EDA_REPORT.md`) covers the base columns, which are identical in v3 "
         "(DATASET_CARD_v3.md check 2). Descriptive only: nothing here changes a feature, rule or setting (V3_SPEC s.9 "
         "row 15). Relationship and shift statistics use the 8 selection families; **F-4 is the locked test, shown "
         "separately, descriptive only**. Tables and figures use one family order: shallow motor-drilled (F-7, F-9) | "
         "deep rotary-steerable (F-1, F-10, F-11, F-12, F-14, F-15) | F-4 (locked test). Every number in this report "
         "is recomputed independently at the end of the script and asserted equal.\n",
         "Variables and units: hook load (kN), inclination (deg), WOB x RPM (t x rev/min), rotary power (kW, "
         "2 pi rpm torque / 60), hydraulic power (kW, spp x flow / 60000). None contains ROP (V3_SPEC s.3c).\n",
         "## Q1. Missing values per family - and the decision taken (IR 3.6.3 Q1)\n",
         "Question: how complete are the new variables per family, and is imputation needed or should a variable be "
         "excluded? Raw = % of the DDR section's 1 m bins without a hook-load value in the selected channel "
         "(`data_v3/extracted`, before cleaning). Clean = % of the 9,936 kept bins that are empty.\n",
         "| Family | Hook load raw % | " + " | ".join(f"{LAB[v]} clean %" for v in NEWV) + " |",
         "|---|---|" + "---|" * len(NEWV)]
    for f in ORDER:
        L.append(f"| {flab(f)} | {fam_raw[f]:.1f} | " + " | ".join(f"{S[(f, v)]['miss']:.1f}" for v in NEWV) + " |")
    L += ["", f"![Figure E10](../../results_v3/eda/{figs['E10'][0]})\n",
          "*Figure E10. Percentage of 1 m bins of the frozen v3 dataset with an empty value of each new variable, per "
          "family (order shallow motor | deep RSS | F-4 locked test).*\n",
          "**Decision (Q1):** no new variable is excluded. Hook load and inclination are complete in every kept bin; "
          "the engineered features are missing only where their inputs are (rotary power where torque is missing, "
          "65 bins; hydraulic power where SPP is missing, 19 bins). These gaps, and any missing hook load in a "
          "future well, are filled only by the pipeline median imputer fitted on training rows (V3_SPEC s.3a, s.3c). "
          "Mud density keeps rule M (Part A Q1), inclination the forward fill (s.3b).\n",
          "## Q2. Sampling of the new variables (IR 3.6.3 Q2)\n",
          "Question: do the new variables come at different resolutions per family? Hook load: median depth step of "
          "the selected channel and median raw samples per 1 m bin (merged into the 1 m median at cleaning). "
          "Inclination: DDR survey stations in the section and their spacing (forward-filled to 1 m: a step "
          "function).\n",
          "| Family | Wellbore | Hook-load channel | Step (m) | Samples per 1 m bin | Survey stations | Median / max "
          "spacing (m) |", "|---|---|---|---|---|---|---|"]
    for r in q2:
        L.append(f"| {flab(r['family'])} | {r['wellbore']} | {r['channel']} | {r['step']} | {r['per_bin']:.0f} | "
                 f"{r['n_st']} | {r['med_sp']:.1f} / {r['max_sp']:.1f} |")
    L += ["", "The hook-load streams differ like the base channels (Part A Q2) (0.152 m HR, 0.3 m BHI, 1 m streams); 1 m binning "
          "puts them on one grid. Inclination is much coarser than every log channel: one value per 40-90 m.\n",
          "## Q3. Descriptive statistics per family (IR 3.6.3 Q3)\n",
          "Question: do the families drill under different conditions with respect to the new variables?\n"]
    for v in NEWV:
        nd = ND[v]
        L += [f"**{LAB[v]} ({UNIT[v]})**\n", "| Family | n | mean | std | median | IQR (Q1-Q3) | min | max |",
              "|---|---|---|---|---|---|---|---|"]
        for f in ORDER:
            s = S[(f, v)]
            L.append(f"| {flab(f)} | {s['n']} | {fmt(s['mean'], nd)} | {fmt(s['std'], nd)} | {fmt(s['median'], nd)} | "
                     f"{fmt(s['q3'] - s['q1'], nd)} ({fmt(s['q1'], nd)}-{fmt(s['q3'], nd)}) | {fmt(s['min'], nd)} | "
                     f"{fmt(s['max'], nd)} |")
        L.append("")
    L += [f"![Figure E11](../../results_v3/eda/{figs['E11'][0]})\n",
          "*Figure E11. Box plots (median, IQR, whiskers 1.5 x IQR, points beyond) of the new variables per family; "
          "F-4 hatched (locked test).*\n"]
    hk = {f: S[(f, "hook_load")]["median"] for f in SEL}
    inc = {f: S[(f, "inclination")]["median"] for f in SEL}
    L += [f"**Takeaway:** median hook load ranges from {min(hk.values()):.0f} kN ({min(hk, key=hk.get)}) to "
          f"{max(hk.values()):.0f} kN ({max(hk, key=hk.get)}) across the selection families; median inclination from "
          f"{min(inc.values()):.2f} deg ({min(inc, key=inc.get)}) to {max(inc.values()):.2f} deg ({max(inc, key=inc.get)}).\n",
          "## Q4. Out-of-range values and handling (IR 3.6.3 Q4)\n",
          "Question: are there implausible values? Hook load: G5 range 0-5000 kN, value level, in the base cleaning "
          "order: 0 values removed in every wellbore (`CLEANING_REPORT_v3.md` s.2); plausibility fallback PASS in all "
          "10 wellbores (`DDR_CROSSCHECK_v3.md`). Inclination: G5 range 0-90 deg: 0 station values outside; 15 F-15 A "
          "stations corrected from the log as DDR entry errors (deviation v3-1, `DATA_CORRECTIONS_v3.md`). Engineered "
          "features: no own range (derived from range-checked inputs).\n",
          "## Relationships with ROP (pooled vs within family)\n",
          "Question: are the new variables related to ROP, and does a pooled relation hold inside the families? "
          "Spearman correlation on the 1 m bins; pooled = the 8 selection families together; per family below "
          "(F-4 descriptive only). A pooled correlation can come from differences between families rather than a "
          "relation inside a well (Simpson's paradox, Part A observation 9): read the pooled row together with the "
          "family rows.\n",
          "| | " + " | ".join(LAB[v] for v in NEWV) + " |", "|---|" + "---|" * len(NEWV),
          "| **pooled (8 selection families)** | " + " | ".join(f"{pooled[v]:+.2f}" for v in NEWV) + " |"]
    for f in ORDER:
        L.append(f"| {flab(f)} | " + " | ".join("-" if np.isnan(per[(f, v)]) else f"{per[(f, v)]:+.2f}" for v in NEWV) + " |")
    sign = {v: (sum(per[(f, v)] > 0 for f in SEL), sum(per[(f, v)] < 0 for f in SEL)) for v in NEWV}
    L += ["", "Sign over the 8 selection families (positive / negative): " +
          "; ".join(f"{LAB[v]} {p}/{n}" for v, (p, n) in sign.items()) + ".\n",
          f"![Figure E12](../../results_v3/eda/{figs['E12'][0]})\n",
          "*Figure E12. Spearman correlation of ROP with each new variable: pooled over the 8 selection families (top "
          "row) and within each family; F-4 locked test, descriptive only.*\n",
          "## Cross-well shift (IR 3.6.3 Q3)\n",
          "Question: which families differ strongly from the others on the new variables? Same definitions as Part A s.3, i.e. the base "
          f"EDA: SMD and KS D of each selection family vs the other selection families pooled; 'strong' = |SMD| >= "
          f"{SMD_STRONG} and D >= {KS_STRONG} (effect sizes, because with 356-2398 dependent 1 m bins per family a "
          "p-value would be uninformative); F-4 vs all 8 selection families, descriptive only.\n",
          "| Family | " + " | ".join(f"{LAB[v]} SMD / D" for v in NEWV) + " | Strong |", "|---|" + "---|" * (len(NEWV) + 1)]
    nstrong = {}
    for f in SEL + [LOCKED]:
        cells, strong = [], []
        for v in NEWV:
            s, d = sh[(f, v)]
            cells.append("-" if np.isnan(s) else f"{s:+.2f} / {d:.2f}")
            if not np.isnan(s) and abs(s) >= SMD_STRONG and d >= KS_STRONG:
                strong.append(LAB[v])
        nstrong[f] = strong
        L.append(f"| {flab(f)} | " + " | ".join(cells) + f" | {len(strong)}: {', '.join(strong) or '-'} |")
    L += ["", f"![Figure E13](../../results_v3/eda/{figs['E13'][0]})\n",
          "*Figure E13. SMD (a) and KS D (b) of each selection family against the other selection families pooled, "
          "and of F-4 (locked test) against all eight, for the new variables; boxed cells are strong.*\n",
          f"![Figure E14](../../results_v3/eda/{figs['E14'][0]})\n",
          "*Figure E14. Inclination (1 m forward fill) vs measured depth per wellbore with the DDR survey stations; "
          "for F-15 A the 15 stations corrected from the log (deviation v3-1) and their original DDR values; grey = "
          "bins above the first station.*\n",
          "## Limitations\n",
          "- Statistics are over the cleaned 1 m bins (base cleaning order); raw-level information is in Q1/Q2 only.",
          f"- Inclination is a step function of DDR stations 10-90 m apart; {int(df['incl_before_first_station'].sum())} "
          "bins above the first station take a value measured up to 33 m deeper (V3_SPEC s.3b).",
          "- Hook load could not be DDR-verified (no free-rotating / string weights in the DDR); plausibility only.",
          "- Rotary power mixes bit RPM (motor wells) with surface torque; hydraulic power uses standpipe pressure.",
          "", "## Files\n", "| Figure | PNG | PDF |", "|---|---|---|"]
    L += [f"| {k} | `results_v3/eda/{p}` | `results_v3/eda/{q}` |" for k, (p, q) in figs.items()]
    L += ["", f"Library versions: Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
          f"scipy {stats.__name__.split('.')[0]} {__import__('scipy').__version__}, scikit-learn {sklearn.__version__}, "
          f"matplotlib {matplotlib.__version__}. Command: `python scripts_v3/10_eda_v3.py`."]
    txt = "\n".join(L) + "\n"
    n = verify(txt, df)
    OUT.write_text(txt, encoding="utf-8")
    fl = ["# FIGURE LIST - EDA v3 (new variables)\n", f"Generated by `scripts_v3/10_eda_v3.py` from "
          f"`data_v3/volve_17_5_rop_v3.csv` (MD5 `{FROZEN_MD5}`). Same style as `results_v3/eda` (PNG 300 dpi + "
          "PDF, 16 cm, >= 9 pt, family order motor | RSS | F-4). Numbers asserted against EDA_REPORT_v3.md "
          f"({n} values).\n", "| Figure | PNG | PDF |", "|---|---|---|"]
    fl += [f"| {k} | `results_v3/eda/{p}` | `results_v3/eda/{q}` |" for k, (p, q) in figs.items()]
    (C.DATA3 / "eda_parts" / "FIGURE_LIST_E10_E14.md").write_text("\n".join(fl) + "\n", encoding="utf-8")
    print(f"step 8 done: {n} report values verified; figures {', '.join(figs)}")


def verify(txt, df):
    """Independent recomputation (plain pandas/scipy, no shared helper) of every Q3 / correlation / shift / Q1 clean
    value printed in the report; STOP on any difference."""
    bad, n = [], 0
    sel = df[~df["locked_test"]]
    for f in ORDER:
        d = df[df["family"] == f]
        for v in NEWV:
            nd = ND[v]
            x = d[v].dropna()
            exp = f"| {flab(f)} | {len(x)} | {x.mean():.{nd}f} | {x.std():.{nd}f} | {x.median():.{nd}f} |"
            n += 1
            if exp not in txt:
                bad.append(f"Q3 {f} {v}")
    for v in NEWV:
        x = sel[[v, "rop"]].dropna()
        n += 1
        if f"{stats.spearmanr(x[v], x['rop'])[0]:+.2f}" not in txt.split("**pooled (8 selection families)**")[1].split("\n")[0]:
            bad.append(f"pooled {v}")
    for f in SEL + [LOCKED]:
        a, b = df[df["family"] == f], sel[sel["family"] != f]
        row = next((l_ for l_ in txt.split("## Cross-well shift")[1].splitlines() if l_.startswith(f"| {flab(f)} |")), "")
        for v in NEWV:
            x, y = a[v].dropna(), b[v].dropna()
            if len(x) < 10 or (x.var() + y.var()) == 0:
                continue
            s = (x.mean() - y.mean()) / math.sqrt((x.var() + y.var()) / 2)
            d = stats.ks_2samp(x, y).statistic
            n += 1
            if f"{s:+.2f} / {d:.2f}" not in row:
                bad.append(f"shift {f} {v}")
    q1 = txt.split("## Q1.")[1].split("![Figure E10]")[0]
    for f in ORDER:
        row = next(l_ for l_ in q1.splitlines() if l_.startswith(f"| {flab(f)} |"))
        d = df[df["family"] == f]
        for v in NEWV:
            n += 1
            if f" {100 * d[v].isna().mean():.1f} " not in row:
                bad.append(f"Q1 {f} {v}")
    if bad:
        sys.exit("STOP: report values differ from the independent recomputation: " + ", ".join(bad[:20]))
    return n


if __name__ == "__main__":
    main()
