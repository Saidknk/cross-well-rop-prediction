"""Step 1.6b: report-quality redraw of the EDA figures E1-E8 (presentation only).
Input: data_v3/base/clean/volve_17_5_clean_base.csv (MD5 checked, G9) - the same input as b10_eda.py - and
data_v3/base/EDA_REPORT.md (read only). No data, rule, number or existing file is changed: every statistic drawn
is recomputed exactly as in b10_eda.py and asserted equal to the value printed in EDA_REPORT.md (value
formatted as in the report, tolerance 1e-6); the script stops on any mismatch.
Family order everywhere: shallow motor-drilled (F-7, F-9) | deep rotary-steerable (F-1, F-10, F-11, F-12,
F-14, F-15) | F-4 (locked test, G8). Okabe-Ito colour per family as in b10_eda.py; F-4 grey and hatched.
E9 alone reads the FROZEN dataset data_v3/base/volve_17_5_rop_base.csv (MD5 checked) to show mud density after
rule M; its fill counts and DDR values are asserted against DATASET_CARD.md and against the clean input.
Writes results_v3/eda/E*.png (300 dpi) + E*.pdf (vector) and results_v3/eda/FIGURE_LIST.md."""
import hashlib
import math
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from scipy import stats  # noqa: E402

sys.dont_write_bytecode = True
import config_v3 as C  # noqa: E402

DATASET = C.DATA / "clean" / "volve_17_5_clean_base.csv"
DATASET_MD5 = "88caa60ae917e94fce75f38676c10c77"
FROZEN = C.DATA / "volve_17_5_rop_base.csv"
FROZEN_MD5 = "1bfb27ec4550804532eef8e333d7aa99"
CARD = C.DATA / "DATASET_CARD.md"
REPORT = C.DATA / "EDA_REPORT.md"
FIG = C.ROOT / "results_v3" / "eda"
LIST = C.DATA3 / "eda_parts" / "FIGURE_LIST_E1_E9.md"  # part list; 10c writes results_v3/eda/FIGURE_LIST.md
DPI = 300
CM = 1 / 2.54
W_FULL = 16 * CM
TOL = 1e-6
VARS = list(C.TARGET_UNITS)
PRED = [v for v in VARS if v != "rop"]
LABEL = {"rop": "ROP", "wob": "WOB", "rpm": "RPM (bit)", "torque": "Torque", "spp": "SPP", "flow": "Flow",
         "mud_density": "Mud density"}
UNIT = {v: ("rev/min" if v == "rpm" else u) for v, u in C.TARGET_UNITS.items()}
ND = {v: 0 if v in ("spp", "flow") else 3 if v == "mud_density" else 1 for v in VARS}  # report decimals
EARLY_K = (30, 60, 100, 150)
REST_FROM = 150
REP_LO, REP_HI = 0.75, 1.33
SMD_STRONG, KS_STRONG = 0.8, 0.5
ROLL_M = 25  # rolling-median window (m) in E4
LOCKED = C.LOCKED_FAMILY
LOCKED_LBL = f"{LOCKED} (locked test)"

# same colour assignment as b10_eda.py (selection families in numeric order -> Okabe-Ito order)
OKABE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]
_NUMERIC = sorted({c["family"] for c in C.WELLBORES.values()}, key=lambda f: int(f.split("-")[1]))
COLOR = dict(zip([f for f in _NUMERIC if f != LOCKED], OKABE))
COLOR[LOCKED] = "#999999"
HATCH4 = "////"
POOLED = OKABE[4]  # pooled selection colour in E3, as in b10_eda.py

GROUPS = [("motor, shallow", ["F-7", "F-9"]),
          ("RSS, deep", ["F-1", "F-10", "F-11", "F-12", "F-14", "F-15"]),
          ("locked test", [LOCKED])]
ORDER = [f for _, fs in GROUPS for f in fs]
SEL_ORDER = [f for f in ORDER if f != LOCKED]
GROUP_OF = {f: g for g, fs in GROUPS for f in fs}
SEP = dict(color="#4d4d4d", lw=0.8, ls="-")

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "legend.fontsize": 9, "legend.title_fontsize": 9, "figure.titlesize": 10, "axes.grid": False,
    "grid.color": "#d9d9d9", "grid.linewidth": 0.5, "axes.linewidth": 0.6, "axes.axisbelow": True,
    "pdf.fonttype": 42, "ps.fonttype": 42, "hatch.linewidth": 0.6, "savefig.dpi": DPI,
})


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def short(wb):
    return wb.replace("15/9-", "")


def flab(f):
    return LOCKED_LBL if f == LOCKED else f


# ------------------------------------------------------------------ report parsing + assertions
def md_tables(txt, heading):
    sec = txt.split(heading, 1)[1]
    sec = re.split(r"\n## ", sec, maxsplit=1)[0]
    tables, cur = [], []
    for line in sec.splitlines() + [""]:
        if line.startswith("|"):
            cur.append([c.strip().strip("*").strip() for c in line.strip().strip("|").split("|")])
        elif cur:
            tables.append([dict(zip(cur[0], r)) for r in cur[2:]])
            cur = []
    return tables


def fam_of_row(cell):
    return cell.split(" (")[0]


class Checker:
    def __init__(self, source="EDA_REPORT.md"):
        self.n, self.fail, self.source = 0, [], source

    def eq(self, what, computed, reported, fmt):
        """computed value, formatted as the report formats it, must equal the reported number."""
        self.n += 1
        if reported in ("-", "") or computed is None or (isinstance(computed, float) and math.isnan(computed)):
            ok = reported in ("-", "") and (computed is None or math.isnan(computed))
        else:
            ok = abs(float(format(computed, fmt)) - float(reported)) <= TOL
        if not ok:
            self.fail.append(f"{what}: computed {computed!r} vs report {reported!r}")

    def same(self, what, a, b):
        self.n += 1
        if a != b:
            self.fail.append(f"{what}: computed {a!r} vs report {b!r}")

    def stop_if_failed(self):
        if self.fail:
            sys.exit(f"STOP: figure statistics differ from {self.source}:\n  " + "\n  ".join(self.fail))
        print(f"all {self.n} checked statistics equal {self.source} (tolerance {TOL})")


# ------------------------------------------------------------------ statistics (exactly as b10_eda.py)
def compute(df):
    sel, f4 = df[~df["locked_test"]], df[df["locked_test"]]
    S = {"sel": sel, "f4": f4}
    S["miss"] = {(f, v): 100 * df.loc[df["family"] == f, v].isna().mean() for f in ORDER for v in VARS}
    S["median"] = {}
    for f in ORDER:
        for v in VARS:
            x = df.loc[df["family"] == f, v].dropna()
            S["median"][(f, v)] = x.median() if len(x) else float("nan")
    S["pooled_median"] = {v: sel[v].median() for v in VARS}
    S["f4_median"] = {v: f4[v].median() if f4[v].notna().any() else float("nan") for v in VARS}
    S["cor"] = {m: sel[VARS].corr(method=m) for m in ("pearson", "spearman")}
    shift = {}
    for fam in SEL_ORDER + [LOCKED]:
        a, b = df[df["family"] == fam], sel[sel["family"] != fam]
        for v in VARS:
            x, y = a[v].dropna(), b[v].dropna()
            if len(x) < 10:
                shift[(fam, v)] = (float("nan"), float("nan"))
                continue
            smd = (x.mean() - y.mean()) / math.sqrt((x.var() + y.var()) / 2)
            shift[(fam, v)] = (smd, stats.ks_2samp(x, y).statistic)
    S["shift"] = shift
    S["strong"] = {k: (not math.isnan(s)) and abs(s) >= SMD_STRONG and d >= KS_STRONG
                   for k, (s, d) in shift.items()}
    ratios, first = {}, {}
    for wb in SEL_WBS:
        d = df[df["wellbore"] == wb].sort_values("depth_m")
        d0 = d["depth_m"].min()
        first[wb] = d0
        rest = d[d["depth_m"] >= d0 + REST_FROM]
        for k in EARLY_K:
            e = d[d["depth_m"] < d0 + k]["rop"].dropna()
            ratios[(wb, k)] = e.median() / rest["rop"].median() if len(e) and rest["rop"].median() > 0 \
                else float("nan")
    S["ratio"], S["first"] = ratios, first
    return S


def check_against_report(S, txt):
    K = Checker()
    # E1: missing % after cleaning (Q1 table, "raw / clean")
    for r in md_tables(txt, "### Q1.")[0]:
        f = fam_of_row(r["Family"])
        for v in VARS:
            K.eq(f"E1 missing {f} {v}", S["miss"][(f, v)], r[f"{LABEL[v]} raw / clean %"].split("/")[1].strip(),
                 ".1f")
    # E2/E3/E5: per-family medians (Q3 tables, one per variable, in VARS order)
    q3 = md_tables(txt, "### Q3.")[:len(VARS)]
    for v, tab in zip(VARS, q3):
        for r in tab:
            f = fam_of_row(r["Family"])
            K.eq(f"median {f} {v}", S["median"][(f, v)], r["median"], f".{ND[v]}f")
            if f == LOCKED:  # E3 F-4 median line
                K.eq(f"E3 F-4 median {v}", S["f4_median"][v], r["median"], f".{ND[v]}f")
    # E2 takeaway ratio, E3 pooled ROP median
    m = re.search(r"Median ROP differs by a factor ([\d.]+) across the selection families \((\S+) ([\d.]+) m/h "
                  r"to (\S+) ([\d.]+) m/h\)", txt)
    sm = {f: S["median"][(f, "rop")] for f in SEL_ORDER}
    lo, hi = min(sm, key=sm.get), max(sm, key=sm.get)
    K.eq("E2 ROP median ratio", sm[hi] / sm[lo], m.group(1), ".1f")
    K.same("E2 slowest / fastest family", (lo, hi), (m.group(2), m.group(4)))
    m = re.search(r"Pooled selection ROP is right-skewed \(skewness [\d.]+, median ([\d.]+) m/h, mean [\d.]+ m/h\), "
                  r"and F-4 ROP lies mostly above it \(median ([\d.]+) m/h\)", txt)
    K.eq("E3 pooled selection ROP median", S["pooled_median"]["rop"], m.group(1), ".1f")
    K.eq("E3 F-4 ROP median", S["f4_median"]["rop"], m.group(2), ".1f")
    # E5 takeaway: strongest pooled Spearman with ROP
    m = re.search(r"strongest pooled monotonic relation is ROP vs (.+?) \(Spearman ([+-][\d.]+)\)", txt)
    sp = S["cor"]["spearman"]["rop"].drop("rop")
    best = sp.abs().idxmax()
    K.same("E5 strongest pooled Spearman variable", LABEL[best], m.group(1))
    K.eq("E5 strongest pooled Spearman", sp[best], m.group(2), "+.2f")
    # E6: the correlation values printed in the report
    m = re.search(r"Pooled ROP correlates most with (.+?) \(Pearson ([+-][\d.]+), Spearman ([+-][\d.]+)\); all "
                  r"other \|Pearson r\| with ROP are <= (\d+\.\d+)", txt)
    pr = S["cor"]["pearson"]["rop"].drop("rop")
    top = pr.abs().idxmax()
    K.same("E6 strongest Pearson variable", LABEL[top], m.group(1))
    K.eq("E6 Pearson ROP-top", pr[top], m.group(2), "+.2f")
    K.eq("E6 Spearman ROP-top", S["cor"]["spearman"].loc["rop", top], m.group(3), "+.2f")
    K.eq("E6 max other |Pearson| with ROP", pr.drop(top).abs().max(), m.group(4), ".2f")
    for v in VARS:  # diagonal sanity
        K.eq(f"E6 diag {v}", S["cor"]["pearson"].loc[v, v], "1", ".6f")
    # E7: SMD / D table + strong variables
    for r in md_tables(txt, "## 3.")[0]:
        f = fam_of_row(r["Family"])
        for v in VARS:
            cell = r[f"{LABEL[v]} SMD / D"]
            s, d = S["shift"][(f, v)]
            if cell == "-":
                K.eq(f"E7 SMD {f} {v}", s, "-", "+.2f")
                continue
            rs, rd = [c.strip() for c in cell.split("/")]
            K.eq(f"E7 SMD {f} {v}", s, rs, "+.2f")
            K.eq(f"E7 D {f} {v}", d, rd, ".2f")
        n_str, names = r["Strong variables"].split(":", 1)
        mine = [LABEL[v] for v in VARS if S["strong"][(f, v)]]
        K.same(f"E7 strong {f}", mine, [] if names.strip() == "-" else [x.strip() for x in names.split(",")])
        K.same(f"E7 n strong {f}", len(mine), int(n_str))
    # E8: early/rest ROP ratios + first kept bin
    for r in md_tables(txt, "## 4.")[0]:
        wb = r["Wellbore"]
        K.eq(f"E8 first bin {wb}", S["first"][wb], r["First kept bin (m)"], "g")
        for k in EARLY_K:
            K.eq(f"E8 ratio {wb} K={k}", S["ratio"][(wb, k)], r[f"ROP K={k}"].strip("*"), ".3f")
    m = re.search(r"grey band = ([\d.]+)-([\d.]+)\.", txt)
    K.same("E8 band", (REP_LO, REP_HI), (float(m.group(1)), float(m.group(2))))
    K.stop_if_failed()
    return K.n


def check_frozen(fz, df, S, card, txt):
    """E9: frozen dataset vs clean input, DATASET_CARD.md (s.2 counts, s.5 DDR values) and EDA_REPORT.md Q1."""
    K = Checker("the clean input / DATASET_CARD.md / EDA_REPORT.md")
    key = ["wellbore", "depth_m"]
    m = df.merge(fz, on=key, how="outer", suffixes=("_c", ""), indicator=True)
    K.same("E9 same rows in clean and frozen", int((m["_merge"] != "both").sum()), 0)
    for v in [c for c in df.columns if c not in key + ["mud_density"]]:
        a, b = m[f"{v}_c"], m[v]
        if a.dtype.kind == "f":  # float CSV round-trip differs in the last digit (<= 1e-15 relative)
            same = np.isclose(a, b, rtol=1e-12, atol=0) | (a.isna() & b.isna())
        else:
            same = a == b
        K.same(f"E9 column {v} unchanged by the freeze", int((~same).sum()), 0)
    K.same("E9 mud_imputed = 1 exactly where clean mud is empty",
           int((m["mud_imputed"].astype(bool) != m["mud_density_c"].isna()).sum()), 0)
    meas = m[m["mud_imputed"] == 0]
    K.same("E9 measured mud equal to clean", int((~np.isclose(meas["mud_density"], meas["mud_density_c"],
                                                               rtol=0, atol=TOL)).sum()), 0)
    K.same("E9 mud complete", int(fz["mud_density"].isna().sum()), 0)
    for r in md_tables(card, "## 2. Rows per wellbore")[0]:
        if r["Wellbore"] in C.WELLBORES:
            K.same(f"E9 imputed rows {r['Wellbore']}", int(fz.loc[fz["wellbore"] == r["Wellbore"], "mud_imputed"].sum()),
                   int(r["mud_imputed rows"]))
    ddr = {wb: float(v) for wb, v in re.findall(r"\*\*(15/9-F-\S+): ([\d.]+) g/cm3\*\*", card)}
    mb = [wb for wb in C.WELLBORES if (fz.loc[fz["wellbore"] == wb, "mud_imputed"] == 1).all()]
    K.same("E9 rule M(b) wellbores", sorted(mb), sorted(ddr))
    for wb in mb:
        vals = fz.loc[fz["wellbore"] == wb, "mud_density"].unique()
        K.same(f"E9 DDR value {wb}", [round(float(x), 6) for x in vals], [ddr[wb]])
    q1 = {fam_of_row(r["Family"]): r["Mud density raw / clean %"].split("/")[1].strip()
          for r in md_tables(txt, "### Q1.")[0]}
    for f in ORDER:
        K.eq(f"E9 % filled {f} = E1 missing %", 100 * fz.loc[fz["family"] == f, "mud_imputed"].mean(), q1[f], ".1f")
    K.stop_if_failed()
    return K.n, ddr


def takeaways(txt):
    out = {}
    for m in re.finditer(r"!\[Figure (E\d)\]\([^)]*\)\n\n\*Figure E\d\. .*?\*\n\n\*\*Takeaway:\*\* (.*)", txt):
        out[m.group(1)] = m.group(2).strip()
    return out


# ------------------------------------------------------------------ figure helpers
def letter(ax, i, x=-0.02, y=1.02):
    ax.text(x, y, f"({chr(97 + i)})", transform=ax.transAxes, ha="right", va="bottom", fontweight="bold",
            fontsize=10)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=DPI, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return f"{name}.png", f"{name}.pdf"


def cat_separators(ax, order, axis="x"):
    """thin lines between the groups of a categorical axis whose positions are 0..len(order)-1."""
    for i in range(1, len(order)):
        if GROUP_OF[order[i]] != GROUP_OF[order[i - 1]]:
            (ax.axvline if axis == "x" else ax.axhline)(i - 0.5, **SEP)


def group_labels(ax, order, axis="x", offset=1.01):
    """group names centred on their categories, outside the axes (above for x, right of the axes for y)."""
    for g, fs in GROUPS:
        idx = [i for i, f in enumerate(order) if f in fs]
        if not idx:
            continue
        c = (min(idx) + max(idx)) / 2
        txt = g if g != "locked test" else "locked\ntest"
        if axis == "x":
            ax.text(c, offset, txt.replace(", ", ",\n") if len(idx) < 3 else txt,
                    transform=ax.get_xaxis_transform(), ha="center", va="bottom", color="#333333")
        else:
            ax.text(offset, c, txt.replace("\n", " "), transform=ax.get_yaxis_transform(), ha="left",
                    va="center", rotation=-90 if len(idx) > 2 else 0, color="#333333")


def fam_handles(fams):
    return [Patch(facecolor=COLOR[f], edgecolor="k", lw=0.5, hatch=HATCH4 if f == LOCKED else None,
                  label=flab(f)) for f in fams]


def legend_groups_text():
    return ("Groups: motor, shallow = F-7, F-9; RSS, deep = F-1, F-10, F-11, F-12, F-14, F-15; "
            "F-4 = locked test")


# ------------------------------------------------------------------ figures
def e1(S):
    fig, ax = plt.subplots(figsize=(W_FULL, 9.5 * CM), layout="constrained")
    M = np.array([[S["miss"][(f, v)] for v in VARS] for f in ORDER])
    im = ax.imshow(M, cmap="cividis", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(VARS)), [f"{LABEL[v]} ({UNIT[v]})" for v in VARS], rotation=35, ha="right",
                  rotation_mode="anchor")
    ax.set_yticks(range(len(ORDER)), [flab(f) for f in ORDER])
    for i in range(len(ORDER)):
        for j in range(len(VARS)):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", color="w" if M[i, j] < 50 else "k")
    for i in range(1, len(ORDER)):
        if GROUP_OF[ORDER[i]] != GROUP_OF[ORDER[i - 1]]:
            ax.axhline(i - 0.5, color="w", lw=2.5)
    group_labels(ax, ORDER, axis="y")
    ax.set_xlabel("Variable (unit)")
    ax.set_ylabel("Family")
    cb = fig.colorbar(im, ax=ax, pad=0.03)
    cb.set_label("Missing (% of kept 1 m bins)")
    fig.suptitle("Missing values after cleaning")
    return save(fig, "E1_missingness_heatmap")


def e2(df, S):
    fig, axes = plt.subplots(4, 2, figsize=(W_FULL, 22 * CM), layout="constrained")
    axes = axes.ravel()
    for i, (ax, v) in enumerate(zip(axes, VARS)):
        data = [df.loc[df["family"] == f, v].dropna().values for f in ORDER]
        pos = [k for k, d in enumerate(data) if len(d)]
        bp = ax.boxplot([data[k] for k in pos], positions=pos, widths=0.6, patch_artist=True, whis=1.5,
                        flierprops=dict(marker="o", markersize=1.6, alpha=0.4, markeredgewidth=0,
                                        markerfacecolor="#555555"),
                        medianprops=dict(color="k", lw=1.2), whiskerprops=dict(lw=0.7), capprops=dict(lw=0.7),
                        boxprops=dict(lw=0.6))
        for patch, k in zip(bp["boxes"], pos):
            patch.set_facecolor(COLOR[ORDER[k]])
            if ORDER[k] == LOCKED:
                patch.set_hatch(HATCH4)
        for line, k in zip(bp["medians"], pos):
            if COLOR[ORDER[k]] == "#000000":  # keep the median visible on the black F-15 box
                line.set_color("w")
        for k in set(range(len(ORDER))) - set(pos):
            ax.text(k, 0.5, "no data", transform=ax.get_xaxis_transform(), rotation=90, ha="center",
                    va="center", color="#555555")
        ax.set_xlim(-0.6, len(ORDER) - 0.4)
        ax.set_xticks(range(len(ORDER)), ORDER, rotation=90)
        ax.set_ylabel(f"{LABEL[v]} ({UNIT[v]})")
        ax.set_xlabel("Family")
        ax.grid(axis="y")
        cat_separators(ax, ORDER)
        letter(ax, i, x=-0.18)
        if i < 2:
            group_labels(ax, ORDER)
    axes[-1].axis("off")
    axes[-1].legend(handles=fam_handles(ORDER), loc="center", title="Family", frameon=False, ncol=2)
    fig.suptitle("ROP and predictors by family (1 m bins)")
    return save(fig, "E2_boxplots_by_family")


def e3(S):
    sel, f4 = S["sel"], S["f4"]
    fig, axes = plt.subplots(4, 2, figsize=(W_FULL, 22 * CM), layout="constrained")
    axes = axes.ravel()
    pending = []
    for i, (ax, v) in enumerate(zip(axes, VARS)):
        xs, x4 = sel[v].dropna(), f4[v].dropna()
        lo = min(xs.min(), x4.min()) if len(x4) else xs.min()
        hi = max(xs.max(), x4.max()) if len(x4) else xs.max()
        bins = np.linspace(lo, hi, 40)  # same 40 bins as b10_eda.py
        ax.hist(xs, bins=bins, density=True, color=POOLED, alpha=0.55, lw=0)
        if len(x4):
            ax.hist(x4, bins=bins, density=True, histtype="step", color="#555555", lw=1.1, hatch=HATCH4)
        ytop = ax.get_ylim()[1]
        ax.set_ylim(0, ytop * 1.5)  # bars stay below 2/3 of the height; median labels go above them
        meds = [(S["pooled_median"][v], POOLED, "selection")]
        if len(x4):
            meds.append((S["f4_median"][v], "#555555", "F-4"))
        for m, col, _ in meds:
            ax.axvline(m, color=col, ls="--", lw=1.1)
        pending.append((ax, [(m, f"{m:.{ND[v]}f}", col) for m, col, _ in meds]))  # value, coloured as its line
        if not len(x4):
            ax.text(0.03, 0.45, "F-4: no data", transform=ax.transAxes, color="#555555")
        e = math.floor(math.log10(ytop))  # scale in the axis label instead of an offset text
        if e <= -3:
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _, e=e: f"{y / 10 ** e:g}"))
            scale = rf"$\times10^{{{e}}}$ "
        else:
            scale = ""
        ax.set_xlabel(f"{LABEL[v]} ({UNIT[v]})")
        ax.set_ylabel(f"Probability density\n({scale}per {UNIT[v]})")
        ax.grid()
        letter(ax, i, x=-0.16)
    axes[-1].axis("off")
    axes[-1].legend(handles=[Patch(facecolor=POOLED, alpha=0.55, label="Selection families (pooled)"),
                             Patch(facecolor="none", edgecolor="#555555", hatch=HATCH4, label=LOCKED_LBL),
                             Line2D([], [], color=POOLED, ls="--", label="median, selection pooled\n(value in blue)"),
                             Line2D([], [], color="#555555", ls="--", label="median, F-4 (value in grey)")],
                    loc="center", frameon=False)
    fig.suptitle("Distributions: selection families pooled vs F-4")
    fig.canvas.draw()  # final layout first, then place the labels in display units
    for ax, items in pending:
        place_median_labels(ax, items)
    return save(fig, "E3_histograms")


def place_median_labels(ax, items, gap=4, margin=3):
    """put each median value beside its own line, in one of two rows above the bars, at the first position that
    stays inside the axes and keeps `margin` px from every median line and every other label."""
    rend = ax.figure.canvas.get_renderer()
    lines_px = [ax.transData.transform((m, 0))[0] for m, _, _ in items]
    box = ax.bbox
    placed = []
    for (m, label, col), xd in zip(items, lines_px):
        t = ax.text(0, 0, label, color=col, va="top", ha="left", fontweight="bold")
        w = t.get_window_extent(rend).width
        h = t.get_window_extent(rend).height
        for row in (0.97, 0.84):
            y1 = box.y0 + row * box.height
            ok = None
            for left in (xd + gap, xd - gap - w):
                right = left + w
                if left < box.x0 + 2 or right > box.x1 - 2:
                    continue
                if any(left - margin <= lx <= right + margin for lx in lines_px):
                    continue
                if any(not (right + margin < a or left - margin > b or y1 - h > d or y1 < c)
                       for a, b, c, d in placed):
                    continue
                ok = left
                break
            if ok is not None:
                break
        if ok is None:
            sys.exit(f"STOP: no free position for the E3 median label '{label}'")
        x_data = ax.transData.inverted().transform((ok, 0))[0]
        t.set_transform(ax.get_xaxis_transform())
        t.set_position((x_data, row))
        placed.append((ok, ok + w, y1 - h, y1))


def rolling_median(depth, val, window):
    out = np.full(len(depth), np.nan)
    lo = np.searchsorted(depth, depth - window / 2, side="left")
    hi = np.searchsorted(depth, depth + window / 2, side="left")
    for i, (a, b) in enumerate(zip(lo, hi)):
        w = val[a:b]
        w = w[~np.isnan(w)]
        if len(w) >= 5:
            out[i] = np.median(w)
    return out


def e4(df, S):
    fig, axes = plt.subplots(2, 5, figsize=(W_FULL, 17 * CM), layout="constrained", sharex=True)
    axes = axes.ravel()
    for i, (ax, wb) in enumerate(zip(axes, WB_ORDER)):
        d = df[df["wellbore"] == wb].sort_values("depth_m")
        fam = C.WELLBORES[wb]["family"]
        z, r = d["depth_m"].to_numpy(float), d["rop"].to_numpy(float)
        if wb in S["first"]:
            ax.axhspan(S["first"][wb], S["first"][wb] + 150, color="#ffe9b3", alpha=0.6, lw=0, zorder=0)
        ax.scatter(r, z, s=9, alpha=0.45, color=COLOR[fam], edgecolors="none", rasterized=True)
        ax.plot(rolling_median(z, r, ROLL_M), z, color="k", lw=1.3, zorder=3,
                path_effects=[pe.withStroke(linewidth=3.8, foreground="w")])
        ax.set_xlim(0, 200)
        ax.set_xticks([0, 100, 200])
        ax.set_ylim(z.max() + 15, z.min() - 15)
        kind = "(motor, shallow)" if GROUP_OF[fam] != "RSS, deep" else "(RSS, deep)"
        ax.set_title(f"{short(wb)}\n{kind}" + ("\nlocked test" if fam == LOCKED else ""), fontsize=9)
        ax.grid()
        if i % 5 == 0:
            ax.set_ylabel("Measured depth (m)")
        if i >= 5:
            ax.set_xlabel("ROP (m/h)")
        letter(ax, i, x=0.0, y=1.0 + (0.17 if fam == LOCKED else 0.11))
    fig.legend(handles=[Line2D([], [], marker="o", ls="none", color="#777777", alpha=0.5, label="1 m bin"),
                        Line2D([], [], color="k", lw=1.1, label=f"{ROLL_M} m rolling median"),
                        Patch(facecolor="#ffe9b3", alpha=0.6, label="early segment K = 150 m (selection)")],
               loc="outside lower center", ncol=3, frameon=False)
    fig.suptitle("ROP vs measured depth per wellbore")
    fig.get_layout_engine().set(wspace=0.06)
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for a, b in ((1, 2), (8, 9)):  # F-9 | F-1 and F-15 A | F-4: between the spine and the tick labels
        x = (axes[a].bbox.x1 + axes[b].yaxis.get_tightbbox(rend).x0) / 2 / fig.bbox.width
        p = axes[b].get_position()
        fig.add_artist(Line2D([x, x], [p.y0, p.y1], transform=fig.transFigure, **SEP))
    return save(fig, "E4_rop_vs_depth")


def e5(S):
    sel = S["sel"]
    fig, axes = plt.subplots(3, 2, figsize=(W_FULL, 20 * CM), layout="constrained")
    axes = axes.ravel()
    markers = dict(zip(SEL_ORDER, ["o", "s", "^", "v", "D", "P", "X", "*"]))
    hb = None
    for i, (ax, v) in enumerate(zip(axes, PRED)):
        x = sel[[v, "rop"]].dropna()
        hb = ax.hexbin(x[v], x["rop"], gridsize=32, cmap="Greys", norm=LogNorm(vmin=1, vmax=300), mincnt=1,
                       linewidths=0.1, rasterized=True)
        for f in SEL_ORDER:
            mx, my = S["median"][(f, v)], S["median"][(f, "rop")]
            if math.isnan(mx):
                continue
            ax.plot(mx, my, marker=markers[f], ms=7 if markers[f] != "*" else 9, color=COLOR[f], mec="w",
                    mew=0.8, ls="none")
        ax.set_xlabel(f"{LABEL[v]} ({UNIT[v]})")
        ax.set_ylabel("ROP (m/h)")
        ax.grid()
        letter(ax, i, x=-0.14)
    cb = fig.colorbar(hb, ax=axes, location="right", shrink=0.5, pad=0.02)
    cb.set_label("1 m bins per hexagon (log scale)")
    fig.legend(handles=[Line2D([], [], marker=markers[f], color=COLOR[f], mec="w" if f != "F-15" else "k",
                               mew=0.8, ls="none", ms=7, label=f) for f in SEL_ORDER],
               title="Family median (predictor, ROP)", loc="outside lower center", ncol=8, frameon=False,
               handletextpad=0.1, columnspacing=0.8)
    fig.suptitle("ROP vs each predictor, selection families (F-4 not shown)")
    return save(fig, "E5_rop_vs_predictors")


def e6(S):
    fig, axes = plt.subplots(2, 1, figsize=(W_FULL, 21 * CM), layout="constrained")
    rows, cols = VARS[1:], VARS[:-1]
    im = None
    for i, (ax, meth) in enumerate(zip(axes, ("pearson", "spearman"))):
        cm = S["cor"][meth]
        M = np.full((len(rows), len(cols)), np.nan)
        for a, rv in enumerate(rows):
            for b, cv in enumerate(cols):
                if VARS.index(cv) < VARS.index(rv):
                    M[a, b] = cm.loc[rv, cv]
        im = ax.imshow(np.ma.masked_invalid(M), cmap="PuOr_r", vmin=-1, vmax=1)
        for a in range(len(rows)):
            for b in range(len(cols)):
                if not np.isnan(M[a, b]):
                    ax.text(b, a, f"{M[a, b]:+.2f}", ha="center", va="center", fontsize=9,
                            color="w" if abs(M[a, b]) > 0.6 else "k")
        ax.set_xticks(range(len(cols)), [LABEL[v] for v in cols], rotation=45, ha="right",
                      rotation_mode="anchor")
        ax.set_yticks(range(len(rows)), [LABEL[v] for v in rows])
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"({chr(97 + i)}) {meth.capitalize()}", loc="left", fontweight="bold", fontsize=10)
    cb = fig.colorbar(im, ax=axes, shrink=0.6)
    cb.set_label("Correlation coefficient (-)")
    fig.suptitle("Correlations, selection families pooled (F-4 excluded)")
    return save(fig, "E6_correlation_heatmaps")


def e7(S):
    rows = SEL_ORDER + [LOCKED]
    boxed = []
    fig, axes = plt.subplots(2, 1, figsize=(W_FULL, 20 * CM), layout="constrained")
    for i, (ax, idx, ttl, cmap, lim, unit) in enumerate((
            (axes[0], 0, "Standardized mean difference (SMD)", "PuOr_r", 3, "SMD (-)"),
            (axes[1], 1, "Kolmogorov-Smirnov statistic D", "cividis", 1, "D (-)"))):
        M = np.array([[S["shift"][(f, v)][idx] for v in VARS] for f in rows])
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=-lim if idx == 0 else 0, vmax=lim, aspect="auto")
        for a, f in enumerate(rows):
            for b, v in enumerate(VARS):
                val = M[a, b]
                txt = "-" if np.isnan(val) else (f"{val:+.2f}" if idx == 0 else f"{val:.2f}")
                dark = not np.isnan(val) and (abs(val) >= 2 if idx == 0 else val <= 0.5)
                t = ax.text(b, a, txt, ha="center", va="center", color="w" if dark else "k",
                            fontweight="bold" if S["strong"][(f, v)] else "normal")
                if S["strong"][(f, v)]:  # inset border (white halo + black line), inside the cell
                    for ec, lw in (("w", 2.6), ("k", 1.1)):
                        r = ax.add_patch(Rectangle((b - 0.47, a - 0.42), 0.94, 0.84, fill=False, ec=ec, lw=lw))
                    boxed.append((t, r, f"{f} {v}"))
        for a in range(1, len(rows)):
            if GROUP_OF[rows[a]] != GROUP_OF[rows[a - 1]]:
                ax.axhline(a - 0.5, color="w", lw=3)
                ax.axhline(a - 0.5, **SEP)
        ax.set_xticks(range(len(VARS)), [LABEL[v].replace(" ", "\n", 1) for v in VARS])
        ax.set_yticks(range(len(rows)), [flab(f) for f in rows])
        group_labels(ax, rows, axis="y")
        ax.set_ylabel("Family vs other selection families")
        ax.set_title(ttl)
        cb = fig.colorbar(im, ax=ax, location="bottom", shrink=0.5, aspect=30, pad=0.02)
        cb.set_label(unit)
        letter(ax, i, x=-0.02)
    axes[1].set_xlabel("Variable")
    fig.legend(handles=[Patch(facecolor="none", edgecolor="k", lw=1.1,
                              label=f"strong: |SMD| >= {SMD_STRONG} and D >= {KS_STRONG}")],
               loc="outside lower center", frameon=False)
    fig.suptitle("Cross-well distribution shift")
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    for t, r, what in boxed:  # every boxed number must clear the inner edge of its border by >= 3 px
        tb, rb = t.get_window_extent(rend), r.get_window_extent(rend)
        inner = r.get_linewidth() * fig.dpi / 72 / 2
        gap = min(tb.x0 - rb.x0, rb.x1 - tb.x1, tb.y0 - rb.y0, rb.y1 - tb.y1) - inner
        if gap < 3:
            sys.exit(f"STOP: E7 number in cell {what} is {gap:.1f} px from its border (< 3 px); "
                     f"x {tb.x0 - rb.x0:.1f}/{rb.x1 - tb.x1:.1f} y {tb.y0 - rb.y0:.1f}/{rb.y1 - tb.y1:.1f} inner {inner:.1f}")
    return save(fig, "E7_shift_heatmaps")


def e8(S):
    wbs = [wb for wb in WB_ORDER if wb in S["first"]]
    fams = [C.WELLBORES[wb]["family"] for wb in wbs]
    fig, ax = plt.subplots(figsize=(W_FULL, 9.5 * CM), layout="constrained")
    width, hatches = 0.2, ["", "..", "//", "xx"]
    for i, k in enumerate(EARLY_K):
        ax.bar(np.arange(len(wbs)) + (i - 1.5) * width, [S["ratio"][(wb, k)] for wb in wbs], width,
               color=[COLOR[f] for f in fams], edgecolor="#555555", lw=0.5, hatch=hatches[i], zorder=2)
    ax.axhspan(REP_LO, REP_HI, color="#cccccc", alpha=0.45, lw=0, zorder=0)
    ax.axhline(1, color="k", lw=0.8, zorder=1)
    ax.set_xlim(-0.6, len(wbs) + 0.9)
    ax.text(len(wbs) + 0.25, (1 + REP_HI) / 2, f"band\n{REP_LO}-{REP_HI}", ha="center", va="center",
            color="#333333")
    ax.set_xticks(range(len(wbs)), [short(wb) for wb in wbs], rotation=30, ha="right", rotation_mode="anchor")
    cat_separators(ax, fams)
    group_labels(ax, fams)
    ax.set_xlabel("Selection wellbore (bar colour = family)")
    ax.set_ylabel("Median ROP early / rest (-)")
    ax.grid(axis="y")
    fig.legend(handles=[Patch(facecolor="white", edgecolor="#555555", hatch=h, label=f"first {k} m")
                        for h, k in zip(hatches, EARLY_K)],
               title="Early segment K", ncol=4, loc="outside lower center", frameon=False)
    fig.suptitle("Early-segment vs rest-of-well median ROP")
    return save(fig, "E8_early_vs_rest_rop")


def e9(fz, ddr):
    """frozen dataset: measured (mud_imputed 0) vs rule-M filled (mud_imputed 1) mud density per family."""
    fig, (ax, at) = plt.subplots(2, 1, figsize=(W_FULL, 13 * CM), layout="constrained",
                                 gridspec_kw=dict(height_ratios=[4, 1.15]))
    rng = np.random.default_rng(0)  # jitter only (presentation)
    styles = {0: (-0.18, dict(marker="o", s=7, alpha=0.35, edgecolors="none")),
              1: (+0.18, dict(marker="D", s=9, facecolors="none", edgecolors="#333333", linewidths=0.5,
                              alpha=0.5))}
    rows = {}
    for k, f in enumerate(ORDER):
        d = fz[fz["family"] == f]
        for imp, (dx, kw) in styles.items():
            y = d.loc[d["mud_imputed"] == imp, "mud_density"].to_numpy(float)
            if len(y):
                extra = dict(color=COLOR[f]) if imp == 0 else {}
                ax.scatter(k + dx + rng.uniform(-0.11, 0.11, len(y)), y, rasterized=True, zorder=2, **kw, **extra)
        if not (d["mud_imputed"] == 0).any():
            ax.text(k + styles[0][0], 0.5, "no measured\nvalue", transform=ax.get_xaxis_transform(), rotation=90,
                    ha="center", va="center", color="#555555")
        pct = 100 * d["mud_imputed"].mean()
        wbs_b = sorted({wb for wb in d["wellbore"] if wb in ddr})
        src = "-" if pct == 0 else (f"DDR\n{ddr[wbs_b[0]]:.2f}" if wbs_b else "forward\nfill")
        rows[f] = (f"{pct:.1f}", src)
    ax.set_xlim(-0.6, len(ORDER) - 0.4)
    ax.set_xticks(range(len(ORDER)), ORDER)
    ax.set_xlabel("Family")
    ax.set_ylabel("Mud density (g/cm3)")
    ax.grid(axis="y")
    cat_separators(ax, ORDER)
    group_labels(ax, ORDER)
    # above the plot (clear of the two-line group labels), under the title
    ax.legend(handles=[Line2D([], [], marker="o", ls="none", color="#777777", alpha=0.6,
                              label="measured (mud_imputed = 0)"),
                       Line2D([], [], marker="D", ls="none", mfc="none", mec="#333333",
                              label="filled by rule M (mud_imputed = 1)")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), borderaxespad=3.2, ncol=2, frameon=False)
    ax.set_ylim(fz["mud_density"].min() - 0.04, fz["mud_density"].max() + 0.04)
    # table under the plot, columns aligned with the families
    at.set_xlim(ax.get_xlim())
    at.set_ylim(0, 2.2)
    at.axis("off")
    for y, name in ((1.75, "Filled (%)"), (0.75, "Fill source\n(DDR in g/cm3)")):
        at.text(-0.75, y, name, ha="right", va="center")
    for k, f in enumerate(ORDER):
        at.text(k, 1.75, rows[f][0], ha="center", va="center")
        at.text(k, 0.75, rows[f][1], ha="center", va="center", linespacing=1.0)
    at.axhline(2.2, color="#4d4d4d", lw=0.6)
    at.axhline(1.3, color="#d9d9d9", lw=0.5)
    cat_separators(at, ORDER)
    fig.suptitle("Mud density after rule M")
    return save(fig, "E9_mud_density_rule_m"), rows


# ------------------------------------------------------------------ figure list
CAPTIONS = {
    "E1": "Percentage of kept 1 m bins with an empty value after cleaning, per family (rows, grouped shallow "
          "motor-drilled | deep rotary-steerable | F-4 locked test) and variable (columns).",
    "E2": "Box plots (median, IQR, whiskers 1.5 x IQR, points beyond) of ROP and each predictor per family in the "
          "order shallow motor-drilled | deep rotary-steerable | F-4 (locked test, hatched); 'no data' marks a "
          "family without values of that variable.",
    "E3": "Probability-density histograms (40 bins) of ROP and each predictor for the eight selection families "
          "pooled (filled) and F-4 (locked test, hatched outline), with each median as a dashed line and its value.",
    "E4": "ROP of each 1 m bin against measured depth per wellbore (common ROP axis 0-200 m/h, depth increasing "
          "downward) with a 25 m rolling median and, for the selection wells, the first 150 m of kept data shaded.",
    "E5": "Hexagonal-bin density of ROP against each predictor for the 1 m bins of the eight selection families "
          "(log colour scale), with each family's median (predictor, ROP) as a coloured marker; F-4 not shown.",
    "E6": "Lower-triangle Pearson (a, top) and Spearman (b, bottom) correlation coefficients between all variables for the "
          "eight selection families pooled (pairwise complete 1 m bins; F-4 excluded).",
    "E7": "Standardized mean difference (a) and Kolmogorov-Smirnov D (b) of each selection family against the other "
          "selection families pooled, and of F-4 (locked test) against all eight; boxed cells meet |SMD| >= 0.8 "
          "and D >= 0.5.",
    "E8": "Ratio of the median ROP in the first K = 30, 60, 100 and 150 m of kept data to the median ROP more than "
          "150 m below the first kept bin, per selection wellbore; the grey band is 0.75-1.33.",
    "E9": "Mud density in the frozen dataset after the rule-M fill; compare with E1 (missing before the fill).",
}
MUD_NOTE = ("Mud density shown before the rule-M fill (DATASET_CARD.md s.5); F-4 and F-9 have no measured mud "
            "density.")
for _n in ("E1", "E2", "E3"):
    CAPTIONS[_n] += " " + MUD_NOTE
E5_CHOICE = ("E5 uses a 2D density (hexbin) of all selection families per predictor, overlaid with each "
             "family's median marker, instead of small multiples per family: small multiples would need "
             "8 families x 6 predictors = 48 panels (about 2 cm each on an A4 page, unreadable at 9 pt), whereas "
             "the hexbin removes the overplotting of 8979 points in 6 readable panels and the median markers keep "
             "the family identity that the takeaway (family-specific clusters) is about.")


def write_list(files, take, n_checked, n_frozen):
    L = ["# FIGURE LIST - EDA figures E1-E9, base variables (part list; see results_v3/eda/FIGURE_LIST.md)\n",
         "Generated by `scripts_v3/b10b_eda_figures.py`. E1-E8 from `data_v3/base/clean/volve_17_5_clean_base.csv` (MD5 "
         f"`{DATASET_MD5}`, checked), same statistics as `data_v3/base/EDA_REPORT.md` (step 1.6). E9 only from the "
         f"frozen `data_v3/base/volve_17_5_rop_base.csv` (MD5 `{FROZEN_MD5}`, checked). "
         "The image links of `data_v3/base/EDA_REPORT.md` and `data_v3/EDA_REPORT_v3.md` point to these files. PNG 300 dpi + vector PDF, 16 cm wide, "
         "fonts >= 9 pt at that size. Family order: shallow motor-drilled (F-7, F-9) | deep rotary-steerable "
         "(F-1, F-10, F-11, F-12, F-14, F-15) | F-4 (locked test).\n",
         "| Figure | PNG | PDF | Suggested caption | Takeaway (E1-E8 from EDA_REPORT.md; E9 from DATASET_CARD.md s.6) |",
         "|---|---|---|---|---|"]
    esc = lambda s: s.replace("|", "\\|")  # noqa: E731  (pipes inside a table cell)
    for num, (png, pdf) in files.items():
        L.append(f"| Figure {num} | `results_v3/eda/{png}` | `results_v3/eda/{pdf}` | {esc(CAPTIONS[num])} | "
                 f"{esc(take[num])} |")
    L += ["", "## Notes\n",
          f"- **E5 design choice.** {E5_CHOICE}",
          f"- **Verification.** {n_checked} statistics shown in the figures were recomputed as in `b10_eda.py` and "
          f"asserted equal to EDA_REPORT.md (value formatted as printed there, tolerance {TOL}): E1 all missing %, "
          "E2/E5 all family medians, E3 F-4 medians and the pooled ROP median, E5/E6 the correlations quoted in "
          "the report, E7 all SMD / D values and strong cells, E8 all ROP ratios.",
          f"- **E9 verification.** {n_frozen} checks on the frozen dataset: same rows and same non-mud columns as "
          "the clean input (floats equal within 1e-12 relative: the CSV round-trip changes some values in the "
          "last digit, at most 2.4e-16 relative); mud_imputed = 1 exactly where the clean mud density is empty; measured values "
          "unchanged; imputed rows per wellbore equal DATASET_CARD.md s.2; F-4 and F-9 constant at the DDR values "
          "of DATASET_CARD.md s.5 (1.03 and 1.05 g/cm3); % filled per family equal to the E1 missing % "
          "(EDA_REPORT.md Q1). 'forward fill' = rule M(a): forward fill in depth within the wellbore, a leading "
          "gap takes the first measured value. Points in E9 are jittered horizontally for visibility only.",
          "- **Values shown but not printed in EDA_REPORT.md** (so not checkable against it; computed with the "
          "same code on the same rows): E3 pooled-selection medians of WOB, RPM, Torque, SPP, Flow, Mud density; "
          "E6 correlation cells other than ROP-Mud density (the report quotes only those and the max other "
          "|Pearson| with ROP, both checked).",
          "- F-4 is grey and hatched wherever it is a filled area (E2 box, E3 histogram); in heatmaps and E4 it "
          "is labelled 'F-4 (locked test)'. E4 shades the K = 150 m early segment for the selection wells only "
          "(section 4 of the report is selection-only); F-4 is drawn without it.",
          ""]
    LIST.write_text("\n".join(L), encoding="utf-8")


# ------------------------------------------------------------------ main
def main():
    if md5(DATASET) != DATASET_MD5:
        sys.exit(f"STOP (G9): {DATASET.name} MD5 {md5(DATASET)} != {DATASET_MD5}")
    df = pd.read_csv(DATASET)
    df["locked_test"] = df["locked_test"].astype(str) == "True"
    txt = REPORT.read_text(encoding="utf-8")
    S = compute(df)
    n_checked = check_against_report(S, txt)
    take = takeaways(txt)
    if sorted(take) != [f"E{i}" for i in range(1, 9)]:
        sys.exit(f"STOP: takeaways found for {sorted(take)} only")
    if md5(FROZEN) != FROZEN_MD5:
        sys.exit(f"STOP (G9): {FROZEN.name} MD5 {md5(FROZEN)} != {FROZEN_MD5}")
    fz = pd.read_csv(FROZEN)
    fz["locked_test"] = fz["locked_test"].astype(str) == "True"
    card = CARD.read_text(encoding="utf-8")
    n_frozen, ddr = check_frozen(fz, df, S, card, txt)
    m = re.search(r"\*\*Rule M:\*\* (.+)", card)
    take["E9"] = m.group(1).strip()
    FIG.mkdir(parents=True, exist_ok=True)
    make = {"E1": lambda: e1(S), "E2": lambda: e2(df, S), "E3": lambda: e3(S), "E4": lambda: e4(df, S),
            "E5": lambda: e5(S), "E6": lambda: e6(S), "E7": lambda: e7(S), "E8": lambda: e8(S),
            "E9": lambda: e9(fz, ddr)[0]}
    # --only E9 [E7 ...]: all checks still run, but only these figures are rewritten (FIGURE_LIST.md kept)
    only = sys.argv[sys.argv.index("--only") + 1:] if "--only" in sys.argv else list(make)
    if not only or set(only) - set(make):
        sys.exit(f"STOP: --only needs figure numbers from {list(make)}, got {only}")
    files = {n: make[n]() for n in only}
    if len(files) == len(make):
        write_list(files, take, n_checked, n_frozen)
        print("wrote", len(files), "figures (PNG + PDF) and", LIST)
    else:
        print("wrote", ", ".join(f for pair in files.values() for f in pair), "(FIGURE_LIST.md unchanged)")


WB_ORDER = [wb for f in ORDER for wb, c in C.WELLBORES.items() if c["family"] == f]
SEL_WBS = [wb for wb, c in C.WELLBORES.items() if c["family"] != LOCKED]

if __name__ == "__main__":
    main()
