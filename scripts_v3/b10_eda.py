"""Step 1.6: exploratory data analysis (IR 3.6.3) of the cleaned 17.5 in dataset.
Input: data_v3/base/clean/volve_17_5_clean_base.csv (MD5 checked, G9); data_v3/base/converted/*.csv for raw-level
missingness and sampling intervals; CLEANING_REPORT.md and DATA_CORRECTIONS.md for removal counts and BHA
drive; data_v3/base/ddr/activities.csv for the drilling year. Descriptive only: no data, rule or setting changes.
Relationship / shift / early-vs-rest statistics use the 8 selection families only; F-4 (locked test, G8)
is always shown separately and labelled "locked test - descriptive only, no decision".
Writes results_v3/eda/*.png (150 dpi) and data_v3/base/EDA_REPORT.md."""
import collections
import csv
import datetime as dt
import hashlib
import math
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

sys.dont_write_bytecode = True
import config_v3 as C  # noqa: E402

DATASET = C.DATA / "clean" / "volve_17_5_clean_base.csv"
DATASET_MD5 = "88caa60ae917e94fce75f38676c10c77"
CONVERTED = C.DATA / "converted"
CLEANING = C.DATA / "CLEANING_REPORT.md"
CORRECTIONS = C.DATA / "DATA_CORRECTIONS.md"
FIG = C.DATA3 / "eda_parts" / "drafts_150dpi"  # draft figures (intermediate); final E1-E9: b10b
OUT = C.DATA / "EDA_REPORT.md"
DPI = 150
VARS = list(C.TARGET_UNITS)
PRED = [v for v in VARS if v != "rop"]
LABEL = {"rop": "ROP", "wob": "WOB", "rpm": "RPM (bit)", "torque": "Torque", "spp": "SPP", "flow": "Flow",
         "mud_density": "Mud density"}
UNIT = {v: ("rev/min" if v == "rpm" else u) for v, u in C.TARGET_UNITS.items()}
LOCKED_TXT = "locked test - descriptive only, no decision"
EARLY_K = (30, 60, 100, 150)
REST_FROM = 150  # "rest of the well" = bins deeper than first bin + 150 m
REP_LO, REP_HI = 0.75, 1.33  # early/rest ratio band (same band as the DDR cross-check)
SMD_STRONG, KS_STRONG = 0.8, 0.5  # |SMD| >= 0.8 (Cohen's "large") and KS >= 0.5

# Okabe-Ito palette, one fixed colour per family; F-4 neutral grey (locked test)
OKABE = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7", "#000000"]
FAMILIES = sorted({c["family"] for c in C.WELLBORES.values()}, key=lambda f: int(f.split("-")[1]))
SELECTION = [f for f in FAMILIES if f != C.LOCKED_FAMILY]
COLOR = dict(zip(SELECTION, OKABE))
COLOR[C.LOCKED_FAMILY] = "#999999"
plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.labelsize": 11, "legend.fontsize": 9,
                     "figure.titlesize": 13})


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def famlabel(f):
    return f"{f} ({LOCKED_TXT})" if f == C.LOCKED_FAMILY else f


def short(wb):
    return wb.replace("15/9-", "")


def md_tables(path, heading):
    """All markdown tables of the section that starts with `heading` -> list of list-of-dict."""
    txt = path.read_text(encoding="utf-8")
    sec = txt.split(heading, 1)[1]
    sec = re.split(r"\n## ", sec, maxsplit=1)[0]
    tables, cur = [], []
    for line in sec.splitlines() + [""]:
        if line.startswith("|"):
            cur.append([c.strip().strip("*").strip() for c in line.strip().strip("|").split("|")])
        elif cur:
            hdr = cur[0]
            tables.append([dict(zip(hdr, r)) for r in cur[2:]])
            cur = []
    return tables


def ints(s):
    return [int(x) for x in re.findall(r"\d+", s.split("(")[0])]


# ------------------------------------------------------------------ data
def load():
    if md5(DATASET) != DATASET_MD5:
        sys.exit(f"STOP (G9): {DATASET.name} MD5 {md5(DATASET)} != {DATASET_MD5}")
    df = pd.read_csv(DATASET)
    df["locked_test"] = df["locked_test"].astype(str) == "True"
    df["wb"] = df["wellbore"].map(short)
    return df


def section_of(wb):
    cfg = C.WELLBORES[wb]
    return cfg["top_md"], min(cfg["bottom_md"], C.LOG_END_MD.get(wb, math.inf))


def raw_level():
    """converted files, inside the DDR section: per wellbore x variable the set of 1 m bins with a value,
    and per (log, stream) the rows and median depth step."""
    have, steps = {}, []
    for wb, cfg in C.WELLBORES.items():
        top, bot = cfg["top_md"], cfg["bottom_md"]  # full DDR section (F-9 log ends earlier: shows as missing)
        rows = list(csv.DictReader(open(CONVERTED / f"{C.safe_name(wb)}.csv", encoding="utf-8")))
        rows = [r for r in rows if top <= float(r["depth_md"]) <= bot]
        nb = math.floor(bot) - math.floor(top) + 1
        have[wb] = dict(n_bins=nb, bins={v: {math.floor(float(r["depth_md"])) for r in rows if r[v] != ""}
                                         for v in VARS})
        by = collections.defaultdict(list)
        for r in rows:
            by[(r["log"], r["stream"])].append(r)
        for (lg, s), rs in sorted(by.items()):
            d = sorted({float(r["depth_md"]) for r in rs})
            dif = np.diff(d)
            carried = [v for v in VARS if any(r[v] != "" for r in rs)]
            per_bin = collections.Counter(math.floor(x) for x in d)
            steps.append(dict(wellbore=wb, family=cfg["family"], log=lg, stream=s, rows=len(rs),
                              step=float(np.median(dif)) if len(dif) else float("nan"),
                              per_bin=float(np.median(list(per_bin.values()))), vars=carried))
    return have, steps


def drive_and_year():
    drive = {r["Wellbore"]: r["Drive while drilling 17.5 in"]
             for r in md_tables(CORRECTIONS, "## 1. RPM definition")[0]}
    acts = list(csv.DictReader(open(C.DDR_OUT / "activities.csv", encoding="utf-8")))
    year = {}
    for wb in C.WELLBORES:
        a = [x for x in acts if x["wellbore"] == wb and x["mdDiaHoleStart"]]
        first = min(float(x["mdDiaHoleStart"]) for x in a)
        year[wb] = min(x["report_date"][:4] for x in a if float(x["mdDiaHoleStart"]) == first)
    return drive, year


def removals():
    """Q4: per wellbore counts from CLEANING_REPORT.md and DATA_CORRECTIONS.md."""
    t1, tg = md_tables(CLEANING, "## 1. Removed per wellbore and rule")[:2]
    rop_t = md_tables(CLEANING, "## 2. High ROP values")[0]
    corr = md_tables(CORRECTIONS, "## 2. Applied corrections")[0]
    files = md_tables(CORRECTIONS, "## 5. Files")[-1]
    R = collections.defaultdict(lambda: collections.Counter())
    for r in t1:
        wb = r["Wellbore"]
        R[wb]["section clip (rows)"] = int(r["Removed: section clip (rows)"])
        R[wb]["row-level on-bottom (rows)"] = int(r["Removed: row-level on-bottom (rows)"])
        R[wb]["bin-level on-bottom (bins)"] = int(r["Removed: bin-level on-bottom (bins)"])
    for r in tg:
        for k, v in r.items():
            if k == "Wellbore":
                continue
            lo, hi = ints(v)[:2]
            var = k.split(" (")[0]
            if lo:
                R[r["Wellbore"]][f"G5 {var} below range (values)"] = lo
            if hi:
                R[r["Wellbore"]][f"G5 {var} above range (values)"] = hi
    for r in rop_t:
        R[r["Wellbore"]]["rop > 150 m/h before cap (values, kept if <= 200)"] = int(r["> 150 m/h"])
    for r in corr:
        iss = r["Issue"]
        if iss in ("K1", "K7a") or iss.startswith("flat-mud"):
            name = {"K1": "K1 ppg->g/cm3 rescaled (values)", "K7a": "K7a psi->kPa rescaled (values)"}.get(
                iss, "flat mud placeholder emptied (values)")
            R[r["Wellbore"]][name] = int(r["Rows affected"])
    for r in files:
        wb = next(w for w in C.WELLBORES if f"converted/{C.safe_name(w)}.csv" == r["Output"].strip("`"))
        co, un, _ = ints(r["Excluded stream rows (coincident / unassigned / empty)"])
        R[wb]["coincident/unassigned stream rows (rows)"] = co + un
    return R


HANDLING = {
    "section clip (rows)": "1.5a: rows outside the DDR 17.5 in section (F-9: beyond the log end 633.5 m) dropped",
    "coincident/unassigned stream rows (rows)": "1.4b: rows carrying values of two streams at once (G4) not written",
    "flat mud placeholder emptied (values)": "1.4b flat-mud rule (K4 F-4 1.28, F-9 1.03): set to empty, not imputed",
    "K1 ppg->g/cm3 rescaled (values)": "1.4b K1: F-15 A GS_MWTI x 1/8.345 (DDR ratio 8.35 -> 1.00)",
    "K7a psi->kPa rescaled (values)": "1.4b K7a: F-12 SPPA x 6.894757 (DDR ratio 0.17 -> 1.20)",
    "row-level on-bottom (rows)": "1.5b: row dropped if a present ROP/WOB/RPM <= 0 (incl. F-10/F-12 negative WOB, "
                                  "F-7 ROP spikes at RPM 0 (K3), F-11 T2 negative RPM (K7c))",
    "bin-level on-bottom (bins)": "1.5e: 1 m bin dropped unless ROP, WOB and RPM medians all present and > 0",
    "rop > 150 m/h before cap (values, kept if <= 200)": "not removed if <= 200 m/h; reported (CLEANING_REPORT s.2)",
}


def handling_of(rule):
    if rule in HANDLING:
        return HANDLING[rule]
    if rule.startswith("G5"):
        return "1.5c: value outside the G5 range set to empty (value level)"
    return ""


# ------------------------------------------------------------------ figures
class Figs:
    def __init__(self):
        self.n, self.items = 0, []

    def save(self, fig, name, caption, takeaway):
        self.n += 1
        num = f"E{self.n}"
        fig.suptitle(f"Figure {num}. {fig._suptitle_text}", fontweight="bold")
        path = FIG / f"{num}_{name}.png"
        fig.savefig(path, dpi=DPI, bbox_inches="tight")
        plt.close(fig)
        self.items.append(dict(num=num, path=path, caption=caption, takeaway=takeaway))
        return num

    def md(self, num):
        it = next(i for i in self.items if i["num"] == num)
        rel = "../../results_v3/eda/" + it["path"].name  # the final 300 dpi figures of b10b (same names)
        return (f"![Figure {num}]({rel})\n\n*Figure {num}. {it['caption']}*\n\n**Takeaway:** {it['takeaway']}\n")


def mkfig(nr, nc, title, figsize, **kw):
    fig, axes = plt.subplots(nr, nc, figsize=figsize, layout="constrained", **kw)
    fig._suptitle_text = title
    return fig, np.atleast_1d(axes).ravel()


def fam_legend_handles(fams):
    from matplotlib.patches import Patch
    return [Patch(facecolor=COLOR[f], edgecolor="k", label=famlabel(f) if f != C.LOCKED_FAMILY else
                  f"{f} ({LOCKED_TXT})") for f in fams]


# ------------------------------------------------------------------ main
def main():
    FIG.mkdir(parents=True, exist_ok=True)
    df = load()
    sel = df[~df["locked_test"]]
    f4 = df[df["locked_test"]]
    have, steps = raw_level()
    drive, year = drive_and_year()
    R = removals()
    F = Figs()
    L = []
    w = L.append

    w("# EDA REPORT - step 1.6 (IR 3.6.3)\n")
    w(f"Generated by `scripts_v3/b10_eda.py` on {dt.datetime.now():%Y-%m-%d %H:%M}. Dataset: "
      f"`data_v3/base/clean/volve_17_5_clean_base.csv` (MD5 `{DATASET_MD5}`, checked), {len(df)} one-metre bins, "
      f"{df['wellbore'].nunique()} wellbores, {df['family'].nunique()} families. Raw-level numbers come from "
      "`data_v3/base/converted/*.csv` (step 1.4b, before cleaning) and from CLEANING_REPORT.md / DATA_CORRECTIONS.md; "
      "the drilling year from `data_v3/base/ddr/activities.csv` (first 17.5 in DDR report).\n")
    w("Conventions:")
    w(f"- Units: " + ", ".join(f"{LABEL[v]} {UNIT[v]}" for v in VARS) + ". RPM is bit RPM (DATA_CORRECTIONS.md "
      "section 1): surface RPM in the rotary-steerable wells, surface + motor in the motor wells F-4, F-7, F-9.")
    w(f"- **F-4 is the locked test family (G8)**: always shown separately, labelled '{LOCKED_TXT}'. Every "
      "statistic describing relationships, shift or early-vs-rest is computed on the 8 selection families "
      "only (" + ", ".join(SELECTION) + ").")
    w("- Colours: Okabe-Ito palette, one fixed colour per family in every figure; F-4 in grey.")
    w("- Statistics are over 1 m bins (each bin = median of the raw values in that metre, step 1.5).\n")

    # ---------------- Section 0
    w("## 0. Dataset overview\n")
    w("| Wellbore | Family | Role | Vendor | Drilling year | BHA drive (17.5 in) | Section used (m MD) | "
      "1 m bins kept | Mud density missing % |")
    w("|---|---|---|---|---|---|---|---|---|")
    for wb, cfg in C.WELLBORES.items():
        d = df[df["wellbore"] == wb]
        top, bot = section_of(wb)
        vendor = "SLB/Geoservices" if cfg["vendor"] == "slb" else "Baker Hughes"
        role = f"**{LOCKED_TXT}**" if cfg["family"] == C.LOCKED_FAMILY else "selection"
        note = " (DDR section to 919; log ends at 633.5)" if wb in C.LOG_END_MD else ""
        w(f"| {wb} | {cfg['family']} | {role} | {vendor} | {year[wb]} | {drive[wb]} | {top:g}-{bot:g}{note} | "
          f"{len(d)} | {100 * d['mud_density'].isna().mean():.1f} |")
    w(f"| **Total** | {df['family'].nunique()} families | 8 selection + 1 locked | SLB 7 / BHI 3 wellbores | "
      f"{min(year.values())}-{max(year.values())} | motor 3 / rotary(-steerable) 7 | | **{len(df)}** "
      f"(selection {len(sel)}, F-4 {len(f4)}) | {100 * df['mud_density'].isna().mean():.1f} |")
    w("")

    # ---------------- Q1 missingness
    w("## 1. IR 3.6.3 questions per family\n")
    w("### Q1. Missing values per variable per family\n")
    w("Raw level = `data_v3/base/converted` (after unit conversion/corrections, before cleaning), inside the full DDR "
      "section: % of the section's 1 m depth bins without any value of the variable (rows of different streams "
      "carry different variables, so a per-row % would only reflect the stream mix). After cleaning = % of kept "
      "bins where the variable is empty.\n")
    w("| Family | Section bins (raw) | " + " | ".join(f"{LABEL[v]} raw / clean %" for v in VARS) + " |")
    w("|---|---|" + "---|" * len(VARS))
    miss_clean = {}
    for fam in FAMILIES:
        wbs = [wb for wb, c in C.WELLBORES.items() if c["family"] == fam]
        nb = sum(have[wb]["n_bins"] for wb in wbs)
        d = df[df["family"] == fam]
        cells = []
        for v in VARS:
            raw = 100 * (1 - sum(len(have[wb]["bins"][v]) for wb in wbs) / nb)
            cl = 100 * d[v].isna().mean()
            miss_clean[(fam, v)] = cl
            cells.append(f"{raw:.1f} / {cl:.1f}")
        w(f"| {famlabel(fam)} | {nb} | " + " | ".join(cells) + " |")
    w("")
    # heatmap
    fig, ax = mkfig(1, 1, "Missing values after cleaning (% of kept 1 m bins), family x variable", (9, 5.2))
    ax = ax[0]
    M = np.array([[miss_clean[(f, v)] for v in VARS] for f in FAMILIES])
    im = ax.imshow(M, cmap="cividis", vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(VARS)), [f"{LABEL[v]}\n({UNIT[v]})" for v in VARS], fontsize=9)
    ax.set_yticks(range(len(FAMILIES)), [f + (" (locked test)" if f == C.LOCKED_FAMILY else "") for f in FAMILIES])
    for i in range(len(FAMILIES)):
        for j in range(len(VARS)):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", color="w" if M[i, j] < 50 else "k", fontsize=9)
    ax.set_xlabel("Variable")
    ax.set_ylabel("Family")
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("Missing (% of kept bins)")
    worst = max(((f, v) for f in FAMILIES for v in VARS), key=lambda k: miss_clean[k])
    drill_max = max(miss_clean[(f, v)] for f in FAMILIES for v in C.ELIGIBLE_VARS)
    n = F.save(fig, "missingness_heatmap",
               "Percentage of kept 1 m bins with an empty value, per family and variable, after cleaning "
               f"(the legend bar gives the scale). F-4 is the {LOCKED_TXT}.",
               f"The six drilling variables are at most {drill_max:.1f} % missing in any family, while mud density "
               f"is 100 % missing in F-4 and F-9 and {miss_clean[('F-12', 'mud_density')]:.0f} % in F-12 "
               f"(largest gap: {worst[0]} {LABEL[worst[1]]} {miss_clean[worst]:.0f} %).")
    w(F.md(n))

    # ---------------- Q2 sampling
    w("### Q2. Raw sampling interval per family and the effect of 1 m binning\n")
    w("From `data_v3/base/converted` inside the DDR section, per log and record stream (G4): rows, median depth "
      "step between consecutive raw samples, and the median number of raw samples that fall into one 1 m bin.\n")
    w("| Family | Wellbore | Log | Stream | Variables carried | Raw rows | Median depth step (m) | "
      "Median samples per 1 m bin |")
    w("|---|---|---|---|---|---|---|---|")
    for s in steps:
        w(f"| {famlabel(s['family']) if s['family'] == C.LOCKED_FAMILY else s['family']} | {s['wellbore']} | "
          f"{s['log']} | {s['stream']} | {', '.join(LABEL[v] for v in s['vars'])} | {s['rows']} | "
          f"{s['step']:.3f} | {s['per_bin']:.0f} |")
    w("")
    fam_step = collections.defaultdict(list)
    for s in steps:
        fam_step[s["family"]].append(s["step"])
    w("Median raw depth step per family (finest stream / coarsest stream, m): " +
      "; ".join(f"{f} {min(fam_step[f]):.3f} / {max(fam_step[f]):.3f}" for f in FAMILIES) + ". ")
    w("1 m binning puts every family on the same 1 m grid: a high-resolution stream (~0.15 m, about 6-7 samples "
      "per metre) is reduced to its per-metre median (smoothing, fewer rows); the 1 m streams keep about one "
      "sample per bin; the BHI logs (~0.3 m, about 3 per metre) are in between. Streams of one log merge in "
      "the bin (e.g. F-4: ROP from the 0.15 m stream, the other drilling variables from the 1 m stream).\n")

    # ---------------- Q3 descriptive stats
    w("### Q3. Descriptive statistics per family (1 m bins)\n")
    for v in VARS:
        w(f"**{LABEL[v]} ({UNIT[v]})**\n")
        w("| Family | n | mean | std | median | IQR (Q1-Q3) | min | max |")
        w("|---|---|---|---|---|---|---|---|")
        nd = 0 if v in ("spp", "flow") else 3 if v == "mud_density" else 1
        for fam in FAMILIES:
            x = df.loc[df["family"] == fam, v].dropna()
            if len(x) == 0:
                w(f"| {famlabel(fam)} | 0 | - | - | - | - | - | - |")
                continue
            q1, q3 = x.quantile([0.25, 0.75])
            w(f"| {famlabel(fam)} | {len(x)} | {x.mean():.{nd}f} | {x.std():.{nd}f} | {x.median():.{nd}f} | "
              f"{q3 - q1:.{nd}f} ({q1:.{nd}f}-{q3:.{nd}f}) | {x.min():.{nd}f} | {x.max():.{nd}f} |")
        w("")
    # boxplots
    fig, axes = mkfig(2, 4, "Distribution of ROP and each predictor by family (1 m bins)", (18, 9))
    for ax, v in zip(axes, VARS):
        data = [df.loc[df["family"] == f, v].dropna().values for f in FAMILIES]
        pos = [i for i, d_ in enumerate(data) if len(d_)]
        bp = ax.boxplot([data[i] for i in pos], positions=pos, widths=0.6, patch_artist=True, showfliers=True,
                        flierprops=dict(marker=".", markersize=2, alpha=0.4))
        for patch, i in zip(bp["boxes"], pos):
            patch.set_facecolor(COLOR[FAMILIES[i]])
            if FAMILIES[i] == C.LOCKED_FAMILY:
                patch.set_hatch("//")
        for med in bp["medians"]:
            med.set_color("k")
        ax.set_xticks(range(len(FAMILIES)), FAMILIES, rotation=45)
        ax.set_title(LABEL[v])
        ax.set_ylabel(f"{LABEL[v]} ({UNIT[v]})")
        ax.set_xlabel("Family")
        ax.grid(axis="y", alpha=0.3)
    axes[-1].axis("off")
    axes[-1].legend(handles=fam_legend_handles(FAMILIES), loc="center", title="Family", frameon=False)
    med = df.groupby("family")["rop"].median()
    sm = med[SELECTION]
    n = F.save(fig, "boxplots_by_family",
               "Box plots (median, IQR, whiskers 1.5 x IQR, points beyond) of ROP and each predictor per family; "
               f"F-4 hatched ({LOCKED_TXT}). Families without mud density (F-4, F-9) have no box in that panel.",
               f"Median ROP differs by a factor {sm.max() / sm.min():.1f} across the selection families "
               f"({sm.idxmin()} {sm.min():.1f} m/h to {sm.idxmax()} {sm.max():.1f} m/h).")
    w(F.md(n))
    # histograms
    fig, axes = mkfig(2, 4, "Histograms of ROP and each predictor (selection families pooled vs F-4)", (18, 9))
    for ax, v in zip(axes, VARS):
        xs = sel[v].dropna()
        x4 = f4[v].dropna()
        lo = min(xs.min(), x4.min()) if len(x4) else xs.min()
        hi = max(xs.max(), x4.max()) if len(x4) else xs.max()
        bins = np.linspace(lo, hi, 40)
        ax.hist(xs, bins=bins, density=True, color=OKABE[4], alpha=0.6, label="Selection families (pooled)")
        if len(x4):
            ax.hist(x4, bins=bins, density=True, histtype="step", color="#555555", lw=2, ls="--",
                    label=f"F-4 ({LOCKED_TXT})")
        ax.set_title(LABEL[v])
        ax.set_xlabel(f"{LABEL[v]} ({UNIT[v]})")
        ax.set_ylabel("Density (1/unit)")
        ax.grid(alpha=0.3)
    axes[-1].axis("off")
    h, lab = axes[0].get_legend_handles_labels()
    axes[-1].legend(h, lab, loc="center", frameon=False)
    sk = stats.skew(sel["rop"].dropna())
    n = F.save(fig, "histograms",
               f"Density histograms (40 bins) of ROP and each predictor: the 8 selection families pooled (filled) "
               f"and F-4 (dashed outline, {LOCKED_TXT}).",
               f"Pooled selection ROP is right-skewed (skewness {sk:.2f}, median {sel['rop'].median():.1f} m/h, "
               f"mean {sel['rop'].mean():.1f} m/h), and F-4 ROP lies mostly above it (median "
               f"{f4['rop'].median():.1f} m/h).")
    w(F.md(n))

    # ---------------- Q4 anomalies
    w("### Q4. Out-of-range and anomalous values: counts and handling\n")
    w("Counts per family (sum over its wellbores) from CLEANING_REPORT.md sections 1-2 and DATA_CORRECTIONS.md "
      "sections 2 and 5. Unit errors (label conversion) are not anomalies and are not listed.\n")
    rules = []
    for wb in C.WELLBORES:
        for k in R[wb]:
            if k not in rules:
                rules.append(k)
    order = ["coincident/unassigned stream rows (rows)", "K1 ppg->g/cm3 rescaled (values)",
             "K7a psi->kPa rescaled (values)", "flat mud placeholder emptied (values)", "section clip (rows)",
             "row-level on-bottom (rows)"]
    rules = [r for r in order if r in rules] + sorted(r for r in rules if r.startswith("G5")) + \
        [r for r in ("rop > 150 m/h before cap (values, kept if <= 200)", "bin-level on-bottom (bins)") if r in rules]
    w("| Rule | " + " | ".join(FAMILIES) + " | How it was handled |")
    w("|---|" + "---|" * len(FAMILIES) + "---|")
    for rule in rules:
        cnt = [sum(R[wb][rule] for wb, c in C.WELLBORES.items() if c["family"] == f) for f in FAMILIES]
        if not any(cnt):
            continue
        w(f"| {rule} | " + " | ".join(str(c) if c else "" for c in cnt) + f" | {handling_of(rule)} |")
    w("")
    w(f"F-4 column = {LOCKED_TXT}. Its 289 ROP values > 200 m/h (4.0 %) are removed by the pre-declared G5 cap "
      "(limitation recorded in PROJECT_STATUS.md).\n")

    # ---------------- Section 2 relationships
    w("## 2. Relationships\n")
    wbs = list(C.WELLBORES)
    fig, axes = mkfig(2, 5, "ROP vs depth per wellbore (1 m bins, depth increasing downward)", (20, 11))
    for ax, wb in zip(axes, wbs):
        d = df[df["wellbore"] == wb]
        fam = C.WELLBORES[wb]["family"]
        ax.plot(d["rop"], d["depth_m"], ".", ms=2, color=COLOR[fam], label=famlabel(fam))
        ax.set_xlim(0, 200)
        ax.invert_yaxis()
        ax.set_title(short(wb) + ("\n(locked test - descriptive only)" if fam == C.LOCKED_FAMILY else ""))
        ax.set_xlabel("ROP (m/h)")
        ax.set_ylabel("Measured depth (m)")
        ax.grid(alpha=0.3)
    fig.legend(handles=fam_legend_handles(FAMILIES), loc="outside lower center", ncol=5, title="Family")
    shallow = df[df["family"].isin(["F-7", "F-9"])]["rop"].median()
    deep = sel[~sel["family"].isin(["F-7", "F-9"])]["rop"].median()
    n = F.save(fig, "rop_vs_depth",
               "ROP of each 1 m bin against measured depth for every wellbore (same x-scale 0-200 m/h; depth "
               f"increases downward). F-4 is the {LOCKED_TXT}.",
               f"The shallow motor-drilled selection wells F-7 and F-9 drill faster (median ROP {shallow:.1f} m/h) "
               f"than the deeper rotary-steerable selection wells (median {deep:.1f} m/h).")
    w(F.md(n))
    # scatter
    fig, axes = mkfig(2, 3, "ROP vs each predictor (selection families, 1 m bins)", (18, 10))
    for ax, v in zip(axes, PRED):
        for fam in SELECTION:
            d = sel[sel["family"] == fam]
            ax.scatter(d[v], d["rop"], s=4, alpha=0.4, color=COLOR[fam], label=fam, edgecolors="none")
        ax.set_xlabel(f"{LABEL[v]} ({UNIT[v]})")
        ax.set_ylabel("ROP (m/h)")
        ax.set_title(f"ROP vs {LABEL[v]}")
        ax.grid(alpha=0.3)
    fig.legend(handles=fam_legend_handles(SELECTION), loc="outside lower center", ncol=8, title="Family")
    sp = {v: stats.spearmanr(sel[[v, "rop"]].dropna()[v], sel[[v, "rop"]].dropna()["rop"])[0] for v in PRED}
    best = max(sp, key=lambda v: abs(sp[v]))
    n = F.save(fig, "rop_vs_predictors",
               "Scatter of ROP against each predictor, 1 m bins of the 8 selection families, coloured by family "
               "(F-4 not shown).",
               f"The points form family-specific clusters rather than one common trend; the strongest pooled "
               f"monotonic relation is ROP vs {LABEL[best]} (Spearman {sp[best]:+.2f}).")
    w(F.md(n))
    # correlation heatmaps
    fig, axes = mkfig(1, 2, "Correlation matrices, selection families pooled (1 m bins, pairwise complete)",
                      (16, 6.8))
    cors = {}
    for ax, meth in zip(axes, ("pearson", "spearman")):
        cm = sel[VARS].corr(method=meth)
        cors[meth] = cm
        im = ax.imshow(cm.values, cmap="PuOr_r", vmin=-1, vmax=1)
        ax.set_xticks(range(len(VARS)), [LABEL[v] for v in VARS], rotation=45, ha="right")
        ax.set_yticks(range(len(VARS)), [LABEL[v] for v in VARS])
        for i in range(len(VARS)):
            for j in range(len(VARS)):
                ax.text(j, i, f"{cm.values[i, j]:.2f}", ha="center", va="center", fontsize=9,
                        color="w" if abs(cm.values[i, j]) > 0.6 else "k")
        ax.set_title(meth.capitalize())
        ax.set_xlabel("Variable")
        ax.set_ylabel("Variable")
        cb = fig.colorbar(im, ax=ax, fraction=0.046)
        cb.set_label(f"{meth.capitalize()} correlation coefficient (-)")
    pr = cors["pearson"]["rop"].drop("rop")
    n = F.save(fig, "correlation_heatmaps",
               "Pearson (left) and Spearman (right) correlation coefficients between all variables, 1 m bins of "
               "the 8 selection families pooled (pairwise complete observations; F-4 excluded).",
               f"Pooled ROP correlates most with {LABEL[pr.abs().idxmax()]} (Pearson {pr[pr.abs().idxmax()]:+.2f}, "
               f"Spearman {cors['spearman'].loc['rop', pr.abs().idxmax()]:+.2f}); all other |Pearson r| with ROP "
               f"are <= {pr.drop(pr.abs().idxmax()).abs().max():.2f}.")
    w(F.md(n))
    w("Spearman correlation of ROP with each predictor **per family** (1 m bins; '-' = variable missing):\n")
    w("| Family | n bins | " + " | ".join(LABEL[v] for v in PRED) + " |")
    w("|---|---|" + "---|" * len(PRED))
    spf = {}
    for fam in SELECTION + [C.LOCKED_FAMILY]:
        d = df[df["family"] == fam]
        cells = []
        for v in PRED:
            x = d[[v, "rop"]].dropna()
            r = stats.spearmanr(x[v], x["rop"])[0] if len(x) > 10 and x[v].nunique() > 1 else float("nan")
            if fam != C.LOCKED_FAMILY:
                spf[(fam, v)] = r
            cells.append("-" if math.isnan(r) else f"{r:+.2f}")
        w(f"| {famlabel(fam)} | {len(d)} | " + " | ".join(cells) + " |")
    w("")
    sign = {v: (sum(spf[(f, v)] > 0 for f in SELECTION if not math.isnan(spf[(f, v)])),
                sum(spf[(f, v)] < 0 for f in SELECTION if not math.isnan(spf[(f, v)]))) for v in PRED}
    w("Sign consistency over the 8 selection families (positive / negative Spearman): " +
      "; ".join(f"{LABEL[v]} {p}/{m}" for v, (p, m) in sign.items()) + ". A relation with mixed signs is not "
      "consistent across wells.\n")

    # ---------------- Section 3 shift
    w("## 3. Cross-well distribution shift (IR 1.4)\n")
    w(f"For each selection family vs all other selection families pooled (1 m bins): standardized mean "
      f"difference SMD = (mean_family - mean_others) / sqrt((sd_family^2 + sd_others^2)/2) and the two-sample "
      f"Kolmogorov-Smirnov statistic D. Declared reading: 'strong' on a variable if |SMD| >= {SMD_STRONG} "
      f"(Cohen's large effect) and D >= {KS_STRONG}. F-4 vs the 8 selection families is shown last, "
      f"{LOCKED_TXT}.\n")
    shift = {}
    rows = SELECTION + [C.LOCKED_FAMILY]
    for fam in rows:
        a = df[df["family"] == fam]
        b = sel[sel["family"] != fam]
        for v in VARS:
            x, y = a[v].dropna(), b[v].dropna()
            if len(x) < 10:
                shift[(fam, v)] = (float("nan"), float("nan"))
                continue
            smd = (x.mean() - y.mean()) / math.sqrt((x.var() + y.var()) / 2)
            shift[(fam, v)] = (smd, stats.ks_2samp(x, y).statistic)
    w("| Family | " + " | ".join(f"{LABEL[v]} SMD / D" for v in VARS) + " | Strong variables |")
    w("|---|" + "---|" * len(VARS) + "---|")
    strong = {}
    for fam in rows:
        cells, st_ = [], []
        for v in VARS:
            s, k = shift[(fam, v)]
            if math.isnan(s):
                cells.append("-")
                continue
            cells.append(f"{s:+.2f} / {k:.2f}")
            if abs(s) >= SMD_STRONG and k >= KS_STRONG:
                st_.append(LABEL[v])
        strong[fam] = st_
        w(f"| {famlabel(fam)} | " + " | ".join(cells) + f" | {len(st_)}: {', '.join(st_) or '-'} |")
    w("")
    fig, axes = mkfig(1, 2, "Cross-well shift: each family vs the other selection families pooled", (17, 6.5))
    for ax, idx, ttl, cmap, lim in ((axes[0], 0, "Standardized mean difference (SMD)", "PuOr_r", 3),
                                    (axes[1], 1, "Kolmogorov-Smirnov statistic D", "cividis", 1)):
        M = np.array([[shift[(f, v)][idx] for v in VARS] for f in rows])
        im = ax.imshow(np.ma.masked_invalid(M), cmap=cmap, vmin=-lim if idx == 0 else 0, vmax=lim, aspect="auto")
        ax.set_xticks(range(len(VARS)), [LABEL[v] for v in VARS], rotation=45, ha="right")
        ax.set_yticks(range(len(rows)), [f + (" (locked test)" if f == C.LOCKED_FAMILY else "") for f in rows])
        ax.axhline(len(SELECTION) - 0.5, color="k", lw=2)
        for i in range(len(rows)):
            for j in range(len(VARS)):
                ax.text(j, i, "-" if np.isnan(M[i, j]) else f"{M[i, j]:.2f}", ha="center", va="center",
                        fontsize=8, color="k" if np.isnan(M[i, j]) or idx == 0 and abs(M[i, j]) < 2
                        or idx == 1 and M[i, j] > 0.5 else "w")
        ax.set_title(ttl)
        ax.set_xlabel("Variable")
        ax.set_ylabel("Family (vs other selection families)")
        cb = fig.colorbar(im, ax=ax, fraction=0.046)
        cb.set_label("SMD (-)" if idx == 0 else "D (-)")
    nstrong = {f: len(strong[f]) for f in SELECTION}
    top = max(nstrong, key=nstrong.get)
    n = F.save(fig, "shift_heatmaps",
               "SMD (left, sign = family above/below the others) and Kolmogorov-Smirnov D (right) of each "
               "selection family against the other 7 selection families pooled; the row below the black line is "
               f"F-4 against all 8 selection families ({LOCKED_TXT}). '-' = variable missing.",
               f"{sum(1 for f in SELECTION if nstrong[f] > 0)} of 8 selection families are strongly different "
               f"(|SMD| >= {SMD_STRONG} and D >= {KS_STRONG}) on at least one variable; {top} on the most "
               f"({nstrong[top]} of 7).")
    w(F.md(n))
    w("Per family:")
    for fam in rows:
        s, k = shift[(fam, "rop")]
        txt = (f"**strongly different** on {len(strong[fam])} of 7 variables ({', '.join(strong[fam])})"
               if strong[fam] else "not strongly different on any variable")
        w(f"- {famlabel(fam)}: {txt}; ROP SMD {s:+.2f}, D {k:.2f}.")
    w("")

    # ---------------- Section 4 early vs rest
    w("## 4. Early segment vs rest of the well (IR 1.4.3-1.4.4, descriptive)\n")
    w(f"Selection wellbores only. Early K = 1 m bins within the first K m of kept data (from the first kept bin); "
      f"rest = bins more than {REST_FROM} m below the first kept bin. Ratio = median(early K) / median(rest). "
      f"Outside {REP_LO}-{REP_HI} = early segment not representative of the rest (same band as the DDR "
      "cross-check). No adaptation setting is changed here.\n")
    w("| Wellbore | First kept bin (m) | Rest: bins / median ROP m/h | " +
      " | ".join(f"ROP K={k}" for k in EARLY_K) + " | " + " | ".join(f"WOB K={k}" for k in EARLY_K) + " | " +
      " | ".join(f"RPM K={k}" for k in EARLY_K) + " |")
    w("|---|---|---|" + "---|" * (3 * len(EARLY_K)))
    ratios = {}
    sel_wbs = [wb for wb, c in C.WELLBORES.items() if c["family"] != C.LOCKED_FAMILY]
    for wb in sel_wbs:
        d = df[df["wellbore"] == wb].sort_values("depth_m")
        d0 = d["depth_m"].min()
        rest = d[d["depth_m"] >= d0 + REST_FROM]
        cells = []
        for v in ("rop", "wob", "rpm"):
            for k in EARLY_K:
                e = d[d["depth_m"] < d0 + k][v].dropna()
                r = e.median() / rest[v].median() if len(e) and rest[v].median() > 0 else float("nan")
                ratios[(wb, v, k)] = r
                cells.append(f"**{r:.3f}**" if not (REP_LO <= r <= REP_HI) else f"{r:.3f}")
        w(f"| {wb} | {d0} | {len(rest)} / {rest['rop'].median():.1f} | " + " | ".join(cells) + " |")
    w("")
    edge = [f"{short(k[0])} {LABEL[k[1]]} K={k[2]} = {r:.5f}" for k, r in ratios.items()
            if not (REP_LO <= r <= REP_HI) and round(r, 3) in (REP_LO, REP_HI)]
    w(f"Bold = outside {REP_LO}-{REP_HI}; the comparison uses the unrounded ratio" +
      (f" (edge cases: {', '.join(edge)})" if edge else "") + ".\n")
    fig, axes = mkfig(1, 1, "Early-segment / rest-of-well ratio of median ROP per wellbore (selection families)",
                      (13, 5.8))
    ax = axes[0]
    width = 0.2
    hatches = ["", "..", "//", "xx"]
    for i, k in enumerate(EARLY_K):
        vals = [ratios[(wb, "rop", k)] for wb in sel_wbs]
        ax.bar(np.arange(len(sel_wbs)) + (i - 1.5) * width, vals, width,
               color=[COLOR[C.WELLBORES[wb]["family"]] for wb in sel_wbs], edgecolor="#808080", hatch=hatches[i])
    ax.axhspan(REP_LO, REP_HI, color="#cccccc", alpha=0.4, zorder=0, label=f"band {REP_LO}-{REP_HI}")
    ax.axhline(1, color="k", lw=1)
    ax.set_xticks(range(len(sel_wbs)), [short(wb) for wb in sel_wbs])
    ax.set_xlabel("Wellbore (bar colour = family)")
    ax.set_ylabel("Median ROP early / median ROP rest (-)")
    ax.grid(axis="y", alpha=0.3)
    from matplotlib.patches import Patch
    handles = [Patch(facecolor="white", edgecolor="#555555", hatch=h, label=f"first {k} m")
               for h, k in zip(hatches, EARLY_K)] + [Patch(facecolor="#cccccc", alpha=0.6,
                                                         label=f"representative band {REP_LO}-{REP_HI}")]
    fig.legend(handles=handles, title="Early segment K (hatch); bar colour = family", ncol=5,
               loc="outside lower center")
    out_any = [wb for wb in sel_wbs if any(not (REP_LO <= ratios[(wb, "rop", k)] <= REP_HI) for k in EARLY_K)]
    out_all = [wb for wb in sel_wbs if all(not (REP_LO <= ratios[(wb, "rop", k)] <= REP_HI) for k in EARLY_K)]
    n = F.save(fig, "early_vs_rest_rop",
               f"Ratio of the median ROP in the first K = 30, 60, 100, 150 m of kept data to the median ROP more "
               f"than {REST_FROM} m below the first kept bin, per selection wellbore; grey band = {REP_LO}-{REP_HI}.",
               f"{len(out_any)} of {len(sel_wbs)} selection wellbores have an early-ROP ratio outside "
               f"{REP_LO}-{REP_HI} for at least one K, and {len(out_all)} ({', '.join(short(w_) for w_ in out_all) or 'none'}) "
               "for every K.")
    w(F.md(n))
    w("Wells whose early segment is not representative of the rest (ROP ratio outside the band):")
    for wb in sel_wbs:
        ks = [k for k in EARLY_K if not (REP_LO <= ratios[(wb, "rop", k)] <= REP_HI)]
        other = [f"{LABEL[v]} K={k} {ratios[(wb, v, k)]:.3f}" for v in ("wob", "rpm") for k in EARLY_K
                 if not (REP_LO <= ratios[(wb, v, k)] <= REP_HI)]
        if ks:
            w(f"- {wb}: ROP outside for K = {', '.join(map(str, ks))} (ratios " +
              ", ".join(f"{ratios[(wb, 'rop', k)]:.3f}" for k in ks) + ")" +
              (f"; also {'; '.join(other)}" if other else "") + ".")
    ok = [short(wb) for wb in sel_wbs if wb not in out_any]
    w(f"- Representative for every K (ROP): {', '.join(ok) or 'none'}.\n")

    # ---------------- Section 5 observations
    w("## 5. Observations (facts only, no actions)\n")
    shallow_f = ["F-7", "F-9"]
    deep_sel = [f for f in SELECTION if f not in shallow_f]
    sh = sel[sel["family"].isin(shallow_f)]
    dp = sel[sel["family"].isin(deep_sel)]
    w(f"1. **Shallow motor wells vs deep rotary-steerable wells.** The selection set contains two shallow, "
      f"motor-drilled families (F-7, F-9; 210-915 m) and six deep rotary-steerable families (1086-2616 m). "
      f"Shallow vs deep medians: ROP {sh['rop'].median():.1f} vs {dp['rop'].median():.1f} m/h, bit RPM "
      f"{sh['rpm'].median():.0f} vs {dp['rpm'].median():.0f} rev/min, SPP {sh['spp'].median():.0f} vs "
      f"{dp['spp'].median():.0f} kPa, torque {sh['torque'].median():.1f} vs {dp['torque'].median():.1f} kN.m. "
      f"F-4 ({LOCKED_TXT}) is also shallow and motor-drilled (260-1360 m, median ROP {f4['rop'].median():.1f} m/h).")
    t12 = df.loc[df["family"] == "F-12", "torque"].median()
    t_oth = sel.loc[sel["family"] != "F-12", "torque"].median()
    w(f"2. **F-12 torque level.** Median torque in F-12 is {t12:.1f} kN.m vs {t_oth:.1f} kN.m in the other "
      f"selection families pooled (x{t12 / t_oth:.1f}); the DDR cross-check gave ratio 1.31 (w25 15 %) and the "
      "kft.lbf hypothesis (K7b) was rejected, so the level is kept as recorded.")
    rng = df.groupby("family")["rop"].agg(lambda x: x.max() - x.min())
    iqr = df.groupby("family")["rop"].agg(lambda x: x.quantile(0.75) - x.quantile(0.25))
    r15 = df.loc[df["family"] == "F-15", "rop"]
    w(f"3. **F-15 A and F-10 ROP range.** ROP in F-15 A spans only {r15.min():.1f}-{r15.max():.1f} m/h "
      f"(range {rng['F-15']:.1f} m/h, the {'narrowest' if rng.idxmin() == 'F-15' else 'not the narrowest'} "
      "min-max range of all families); the DDR describes ROP controlled by cuttings handling ('Controlled ROP "
      f"to 12/15/18 m/hrs'). The narrowest IQR is {iqr.idxmin()} ({iqr.min():.1f} m/h, median "
      f"{df.loc[df['family'] == iqr.idxmin(), 'rop'].median():.1f} m/h), consistent with the DDR 'ROP 15-17 m/hr' "
      "written for most F-10 intervals.")
    w(f"4. **Mud density missingness.** Mud density is empty in 100 % of F-4 and F-9 bins (flat placeholders, "
      f"1.4b), {miss_clean[('F-12', 'mud_density')]:.0f} % of F-12 and {miss_clean[('F-10', 'mud_density')]:.0f} % "
      f"of F-10 bins (sparse 1 m mud stream); overall {100 * df['mud_density'].isna().mean():.1f} % of bins.")
    w("5. **F-4 200 m/h cap (limitation).** 4.0 % of F-4 ROP values (> 200 m/h: 324.9-326.6 m (12 values) and 943.5-1077.3 m (277 values), genuine fast "
      "drilling) are removed by the pre-declared G5 cap; the F-4 stress test excludes its fastest intervals.")
    rpm_lo = df[df["rpm"] < 30].groupby("wellbore").size()
    w(f"6. **Bit RPM definition.** In the motor wells bit RPM is high (F-7/F-9 median "
      f"{sh['rpm'].median():.0f} rev/min) although the DDR string RPM was 40-80 rev/min; RPM is not comparable "
      f"to surface RPM. Bins with RPM < 30 rev/min: " +
      (", ".join(f"{short(k)} {v}" for k, v in rpm_lo.items()) if len(rpm_lo) else "none") + ".")
    wob_lo = df[df["wob"] < 0.5].groupby("wellbore").size()
    w(f"7. **Low WOB.** Bins with WOB < 0.5 t (on bottom by the RPM/ROP/WOB > 0 rule, but very light): " +
      (", ".join(f"{short(k)} {v}" for k, v in wob_lo.items()) if len(wob_lo) else "none") +
      "; the DDR cross-check rated WOB low for F-1, F-4 and F-12 (ratios 0.70-0.75, no allowed factor).")
    w(f"8. **Data volume per family.** Kept bins range from {df.groupby('family').size()[SELECTION].min()} "
      f"({df.groupby('family').size()[SELECTION].idxmin()}, partial log) to "
      f"{df.groupby('family').size()[SELECTION].max()} ({df.groupby('family').size()[SELECTION].idxmax()}, two "
      "wellbores) in the selection set.")
    wf = [spf[(f, "mud_density")] for f in SELECTION if not math.isnan(spf[(f, "mud_density")])]
    w(f"9. **Pooled vs within-family correlation.** The strongest pooled relation, ROP vs mud density "
      f"(Spearman {cors['spearman'].loc['rop', 'mud_density']:+.2f}), does not hold inside the families "
      f"(within-family Spearman {min(wf):+.2f} to {max(wf):+.2f}): it reflects that the fast shallow wells "
      "were drilled with lighter mud, i.e. a between-family difference, not a within-well relation.\n")

    # ---------------- Section 6 files
    w("## 6. Files (G9)\n")
    w("| Figure | File |")
    w("|---|---|")
    for it in F.items:
        w(f"| Figure {it['num']} | `results_v3/eda/{it['path'].name}` |")
    w("")
    w("| Input dataset | Rows | SHA-256 | MD5 |")
    w("|---|---|---|---|")
    w(f"| `data_v3/base/clean/{DATASET.name}` | {len(df)} | `{hashlib.sha256(DATASET.read_bytes()).hexdigest()}` | "
      f"`{md5(DATASET)}` |")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT, "figures", len(F.items))


if __name__ == "__main__":
    main()
