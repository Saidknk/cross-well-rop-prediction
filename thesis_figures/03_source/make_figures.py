"""Main-text thesis figures in ONE design system (thesis_style.py), redrawn from the frozen data/result files.
EDA: T1, T2, T3, E1, E6 (Spearman), E8, E12, T4.  Results: R1-R8.
Every plotted number is read from a file (never typed); the numbers given in the prompt or printed in another frozen
file appear only as 'expected' in the checks. Runs the live QA (thesis_qa) on every figure, saves PNG + PDF into
figures/main/, then checks the files. Writes main/checks_main.csv and main/qa_results.csv.

thesis_figures/03_source version: reads the submission (DATA_ROOT, the one config line below) and the
packaged inputs/ of this folder (byte-identical copies of the six files that exist only in the original project;
inputs/INPUTS_MD5.csv); writes Fig01_..Fig16_ (PNG 300 dpi + PDF) to --out (default ../01_main_text); scope labels
of docs/analysis/results_registry.md on the result figures; R7 macro label on one line with more space.
Usage: python make_figures.py [--data <submission root>] [--out <folder>] [--qa <folder for the QA CSVs>]"""
import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import thesis_style as S  # noqa: E402
import thesis_qa as Q  # noqa: E402

DATA_ROOT = "../.."  # CONFIG: the submission root (data_v3, results_v3, app/static), relative to this folder

_ap = argparse.ArgumentParser()
_ap.add_argument("--data", default=None, help="submission root (default: DATA_ROOT relative to this folder)")
_ap.add_argument("--out", default=str(HERE.parent / "01_main_text"), help="output folder for the figures")
_ap.add_argument("--qa", default=None, help="folder for checks_main.csv / qa_results.csv (default: not written)")
ARGS = _ap.parse_args()
FS = Path(ARGS.data).resolve() if ARGS.data else (HERE / DATA_ROOT).resolve()
INP = HERE / "inputs"  # byte-identical copies of files that exist only in the original project (INPUTS_MD5.csv)
OUT = Path(ARGS.out)
DATA = S.need_md5(FS / "data_v3/volve_17_5_rop_v3.csv", "fb223b181139cfb1b533302e229ee9e3")
CLEAN = S.need_md5(INP / "volve_17_5_clean_base.csv", "88caa60ae917e94fce75f38676c10c77")
EDA_BASE = INP / "EDA_REPORT.md"
EDA_V3 = INP / "EDA_REPORT_v3.md"
CLEAN_MD = INP / "CLEANING_REPORT.md"
FIGLIST = INP / "FIGURE_LIST.md"
OOR = INP / "c4_shift_out_of_range.csv"
MOD = FS / "results_v3/modelling"
ROLL = MOD / "rolling"
NF = S.need_md5(MOD / "nested_full.csv", "08830fcaba09b2bfd8fb8ac0f192afb0")
NPT = S.need_md5(MOD / "nested_per_type.csv", "8ea6e233305cee94aa3163515b52afeb")
OP = S.need_md5(MOD / "outer_predictions.csv", "89954a1a14a31a544ff2b50bf2b17b11")
F4J = S.need_md5(MOD / "f4_locked_test_v3.json", "c0a4c27d4b173654efc759366bebe91f")
F4P = S.need_md5(MOD / "f4_predictions_v3.csv", "6ccfe380e3c2aad04c7e2299fab5796e")
SNAP = FS / "app/static/validation_snapshot.json"
SMO = INP / "smoothing_summary.csv"
B10B = FS / "scripts_v3/b10b_eda_figures.py"
K150 = 150.0
CHECKS = []

VARS = ["rop", "wob", "rpm", "torque", "spp", "flow", "mud_density"]
LABEL = {"rop": "ROP", "wob": "WOB", "rpm": "RPM (bit)", "torque": "Torque", "spp": "SPP", "flow": "Flow",
         "mud_density": "Mud density"}
UNIT = {"rop": "m/h", "wob": "t", "rpm": "rev/min", "torque": "kN.m", "spp": "kPa", "flow": "L/min",
        "mud_density": "g/cm3"}
TWO = {"rop": "ROP", "wob": "WOB", "rpm": "RPM\n(bit)", "torque": "Torque", "spp": "SPP", "flow": "Flow",
       "mud_density": "Mud\ndensity"}
NEWV = ["hook_load", "inclination", "wob_x_rpm", "rotary_power_kW", "hydraulic_power_kW"]
NEWLAB = {"hook_load": "Hook load", "inclination": "Inclination", "wob_x_rpm": "WOB x RPM",
          "rotary_power_kW": "Rotary power", "hydraulic_power_kW": "Hydraulic power"}


def check(fid, what, expected, got, nd=2):
    if expected is None:
        CHECKS.append((fid, what, "-", got if isinstance(got, str) else round(float(got), 4), "info"))
        return
    ok = round(float(got), nd) == round(float(expected), nd)
    CHECKS.append((fid, what, expected, round(float(got), 4), "OK" if ok else "DIFF"))


def short(wb):
    return wb.replace("15/9-", "")


def fam_of(wb):
    return re.match(r"15/9-(F-\d+)", wb).group(1)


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


def read_locked(p):
    df = pd.read_csv(p)
    df["locked_test"] = df["locked_test"].astype(str) == "True"
    return df


def wellbores(df):
    return [wb for f in S.ORDER for wb in sorted(df.loc[df["family"] == f, "wellbore"].unique())]


def scored_rows():
    nf = pd.read_csv(NF)
    ch = nf[nf["is_full_nested_choice"]][["outer", "type"]]
    op = pd.read_csv(OP).merge(ch, on=["outer", "type"])
    sel = op[op["is_eval"]].rename(columns={"outer": "family"})[["family", "wellbore", "depth_m", "rop"]]
    f4 = pd.read_csv(F4P)
    f4 = f4[f4["is_eval"]].assign(family="F-4", wellbore="15/9-F-4").rename(columns={"actual_rop": "rop"})
    return pd.concat([sel, f4[["family", "wellbore", "depth_m", "rop"]]], ignore_index=True)


def r2(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def hbar(ax, y, w, left=0.0, h=0.6, color=None, hatch=None, hatchcolor=None, **kw):
    kw2 = dict(height=h, left=left, color=color, edgecolor=S.AXIS, lw=S.LW_MARK, hatch=hatch, zorder=2)
    if hatchcolor:
        kw2["hatchcolor"] = hatchcolor
    kw2.update(kw)
    return ax.barh(y, w, **kw2)[0]


def vbar(ax, x, h, width=0.6, color=None, hatch=None, hatchcolor=None, **kw):
    kw2 = dict(width=width, color=color, edgecolor=S.AXIS, lw=S.LW_MARK, hatch=hatch, zorder=2)
    if hatchcolor:
        kw2["hatchcolor"] = hatchcolor
    kw2.update(kw)
    return ax.bar(x, h, **kw2)[0]


def hatchcolor_for(c):
    return S.WHITE if S._seq_l(c) < 0.25 else S.AXIS


# ================================================================== EDA
def t1():
    df = pd.read_csv(DATA)
    sc = scored_rows()
    wbs = wellbores(df)
    fams = [fam_of(wb) for wb in wbs]
    fig, (a, b) = S.new_fig("full", "L", 1, 2, gridspec_kw=dict(width_ratios=[1.3, 1]))
    for i, (wb, f) in enumerate(zip(wbs, fams)):
        d = df.loc[df["wellbore"] == wb, "depth_m"]
        lo, hi = float(d.min()), float(d.max())
        bar = hbar(a, i, hi - lo, left=lo, color=S.FAMILY[f], hatch=S.HATCH_F4 if f == S.LOCKED else None)
        ns = hbar(a, i, K150, left=lo, color=S.WHITE, hatch=S.HATCH_NOT_SCORED)
        n = int((sc["wellbore"] == wb).sum())
        S.value_label(fig, a, hi, i, f"{n:,}", targets=[bar, ns], where="right")
        check("T1", f"{wb}: depth {lo:.0f}-{hi:.0f} m, scored 1 m bins", None, n)
    for f in S.ORDER:
        check("T1", f"{f} scored bins (sum of wellbores)", None, int((sc["family"] == f).sum()))
    check("T1", "selection scored bins total", 7710, int((sc["family"] != "F-4").sum()), 0)
    check("T1", "F-4 scored bins = f4 json n_eval", S.load_json(F4J)["n_eval"], int((sc["family"] == "F-4").sum()), 0)
    S.family_axis(fig, a, "y", fams, labels=[S.flab(f) if f == S.LOCKED else short(wb) for wb, f in zip(wbs, fams)],
                  groups=False)
    a.set_ylim(len(wbs) - 0.5, -0.5)
    a.set_xlim(0, 3600)
    a.set_xlabel("Measured depth (m); number = scored 1 m bins")
    S.value_axis(a, "x")
    data = [sc.loc[sc["family"] == f, "rop"].to_numpy() for f in S.ORDER]
    S.boxes(fig, b, data, S.ORDER, positions=range(len(S.ORDER)), horizontal=True, widths=0.6)
    S.family_axis(fig, b, "y", S.ORDER)
    b.set_ylim(len(S.ORDER) - 0.5, -0.5)
    b.set_xlabel("ROP on scored depths (m/h)")
    S.value_axis(b, "x")
    S.panel_letters(fig, [a, b])
    S.legend_below(fig, [Patch(facecolor=S.WHITE, edgecolor=S.AXIS, hatch=S.HATCH_NOT_SCORED, lw=S.LW_MARK,
                               label="first 150 m of each wellbore (calibration window, not scored)")])
    return fig


def parse_cleaning():
    txt = CLEAN_MD.read_text(encoding="utf-8")
    sec = txt.split("## 1. Removed per wellbore and rule", 1)[1]
    rows, started = [], False
    for line in sec.splitlines():
        if line.startswith("| Wellbore | Rows in |"):
            started = True
            continue
        if started and line.startswith("|---"):
            continue
        if started and not line.startswith("|"):
            break
        if started:
            c = [x.strip().strip("*") for x in line.strip().strip("|").split("|")]
            rows.append(dict(wellbore=c[0], rows_in=int(c[1]), clip=int(c[2]), onbottom=int(c[3]), g5=int(c[4]),
                             bins=int(c[5]), bin_onbottom=int(c[6]), kept=int(c[7])))
    t = pd.DataFrame(rows)
    t["family"] = t["wellbore"].map(fam_of)
    return t


def t2():
    t = parse_cleaning()
    per_wb = pd.read_csv(DATA).groupby("wellbore").size()
    for _, r in t.iterrows():
        check("T2", f"{r.wellbore} bins kept: CLEANING_REPORT = dataset rows", r.kept, int(per_wb[r.wellbore]), 0)
        check("T2", f"{r.wellbore} bins formed - bin off-bottom = kept", r.kept, r.bins - r.bin_onbottom, 0)
    check("T2", "bins kept total = dataset rows", int(per_wb.sum()), int(t["kept"].sum()), 0)
    g = t.groupby("family")[["rows_in", "clip", "onbottom", "g5", "bins", "bin_onbottom", "kept"]].sum().loc[S.ORDER]
    g["kept_rows"] = g["rows_in"] - g["clip"] - g["onbottom"] - g["g5"]
    for f in S.ORDER:
        check("T2", f"{f}: rows in / bins kept", None, f"{g.loc[f, 'rows_in']} / {g.loc[f, 'kept']}")
    order = list(g.index)
    y = np.arange(len(order))
    fig, (a, b) = S.new_fig("full", "L", 1, 2, gridspec_kw=dict(width_ratios=[1.1, 1]))
    steps = [("kept_rows", "kept", S.GRID, None), ("clip", "outside 17.5 in section", S.AXIS, None),
             ("onbottom", "off bottom", S.NEUTRAL, "xxx"), ("g5", "all values out of range", S.WHITE, "\\\\\\")]
    left = np.zeros(len(g))
    handles, kept_bars = [], []
    for col, lab, colr, h in steps:
        share = (100 * g[col] / g["rows_in"]).to_numpy()
        bars = [hbar(a, yi, s, left=l0, color=colr, hatch=h) for yi, s, l0 in zip(y, share, left)]
        if col == "kept_rows":
            kept_bars = bars
        handles.append(Patch(facecolor=colr, edgecolor=S.AXIS, hatch=h, lw=S.LW_MARK, label=lab))
        S.series(fig, a, lab, colr, hatch=h)
        left += share
    for i, f in enumerate(order):
        S.value_label(fig, a, 0, i, f"{g.loc[f, 'rows_in']:,} rows in", targets=[kept_bars[i]], where="right")
    a.set_xlim(0, 100)
    a.set_xlabel("Converted rows (%)")
    S.family_axis(fig, a, "y", order, groups=False)
    a.set_ylim(len(order) - 0.5, -0.5)
    S.value_axis(a, "x")
    for i, f in enumerate(order):
        kb = hbar(b, i, g.loc[f, "kept"], color=S.FAMILY[f], hatch=S.HATCH_F4 if f == S.LOCKED else None)
        rb = hbar(b, i, g.loc[f, "bin_onbottom"], left=g.loc[f, "kept"], color=S.NEUTRAL, hatch="xxx")
        S.value_label(fig, b, g.loc[f, "bins"], i, f"{g.loc[f, 'kept']:,}", targets=[kb, rb], where="right")
    b.set_xlim(0, g["bins"].max() * 1.45)
    b.set_xlabel("1 m bins kept (count)")
    S.family_axis(fig, b, "y", order)
    b.set_ylim(len(order) - 0.5, -0.5)
    S.value_axis(b, "x")
    S.panel_letters(fig, [a, b])
    S.legend_below(fig, handles)
    return fig


def t3():
    df = pd.read_csv(DATA)
    data = [df.loc[df["family"] == f, "rop"].dropna().to_numpy() for f in S.ORDER]
    fig, ax = S.new_fig("full", "M")
    S.boxes(fig, ax, data, S.ORDER, positions=range(len(S.ORDER)), widths=0.6)
    S.family_axis(fig, ax, "x", S.ORDER, group_offset=16)
    ax.set_xlim(-0.6, len(S.ORDER) - 0.4)
    ax.set_ylim(0, max(d.max() for d in data) * 1.03)
    ax.set_ylabel("ROP (m/h)")
    S.value_axis(ax, "y")
    for i, (f, d) in enumerate(zip(S.ORDER, data)):
        m = float(np.median(d))
        ax.annotate(f"{m:.1f}", xy=(i, 1), xycoords=ax.get_xaxis_transform(), xytext=(0, 3),
                    textcoords="offset points", ha="center", va="bottom")
        check("T3", f"{f} median ROP (m/h), n = {len(d)}", None, m)
    ax.annotate("median (m/h)", xy=(0, 1), xycoords="axes fraction", xytext=(-6, 3), textcoords="offset points",
                ha="right", va="bottom", color=S.AXIS)
    mm = re.search(r"F-10 ([\d.]+) m/h to F-9 ([\d.]+) m/h", FIGLIST.read_text(encoding="utf-8"))
    check("T3", "F-10 median vs FIGURE_LIST", float(mm.group(1)), np.median(data[S.ORDER.index("F-10")]), 1)
    check("T3", "F-9 median vs FIGURE_LIST", float(mm.group(2)), np.median(data[S.ORDER.index("F-9")]), 1)
    m4 = re.search(r"F-4 ROP lies mostly above it \(median ([\d.]+) m/h\)", FIGLIST.read_text(encoding="utf-8"))
    check("T3", "F-4 median vs FIGURE_LIST", float(m4.group(1)), np.median(data[-1]), 1)
    return fig


def e1():
    df = read_locked(CLEAN)
    M = np.array([[100 * df.loc[df["family"] == f, v].isna().mean() for v in VARS] for f in S.ORDER])
    rep = {r["Family"].split(" (")[0]: r for r in md_tables(EDA_BASE.read_text(encoding="utf-8"), "### Q1.")[0]}
    for i, f in enumerate(S.ORDER):
        for j, v in enumerate(VARS):
            check("E1", f"{f} {LABEL[v]} missing % = EDA_REPORT Q1", float(
                rep[f][f"{LABEL[v]} raw / clean %"].split("/")[1]), M[i, j], 1)
    fig, ax = S.new_fig("full", "L")
    norm = Normalize(0, 100)
    im = ax.imshow(M, cmap=S.SEQ, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            S.cell_text(fig, ax, j, i, f"{M[i, j]:.1f}", M[i, j], S.SEQ, norm, im)
    S.heat_axes(ax)
    ax.set_xticks(range(len(VARS)), [f"{TWO[v]}\n({UNIT[v]})" for v in VARS])
    S.family_axis(fig, ax, "y", S.ORDER)
    ax.set_xlabel("Variable (mud density before the rule-M fill)")
    S.colorbar(fig, ax, im, "Missing (% of kept 1 m bins)", ticks=[0, 25, 50, 75, 100])
    return fig


def e6():
    df = read_locked(CLEAN)
    sel = df[~df["locked_test"]]
    cm = sel[VARS].corr(method="spearman")
    rows, cols = VARS[1:], VARS[:-1]
    M = np.full((len(rows), len(cols)), np.nan)
    for a_, rv in enumerate(rows):
        for b_, cv in enumerate(cols):
            if VARS.index(cv) < VARS.index(rv):
                M[a_, b_] = cm.loc[rv, cv]
                x = sel[[rv, cv]].dropna()
                check("E6", f"Spearman {LABEL[rv]} - {LABEL[cv]} (pandas = scipy)",
                      stats.spearmanr(x[rv], x[cv]).statistic, M[a_, b_], 6)
    m = re.search(r"Pooled ROP correlates most with (.+?) \(Pearson ([+-][\d.]+), Spearman ([+-][\d.]+)\)",
                  EDA_BASE.read_text(encoding="utf-8"))
    check("E6", "Spearman ROP - mud density = EDA_REPORT", float(m.group(3)), cm.loc["mud_density", "rop"], 2)
    fig, ax = S.new_fig("full", "L")
    norm = Normalize(-1, 1)
    im = ax.imshow(np.ma.masked_invalid(M), cmap=S.DIV, norm=norm, aspect="equal")
    for a_ in range(len(rows)):
        for b_ in range(len(cols)):
            if not np.isnan(M[a_, b_]):
                S.cell_text(fig, ax, b_, a_, f"{M[a_, b_]:+.2f}", M[a_, b_], S.DIV, norm, im)
    S.heat_axes(ax)
    ax.set_xticks(range(len(cols)), [TWO[v] for v in cols])
    ax.set_yticks(range(len(rows)), [LABEL[v] for v in rows])
    S.colorbar(fig, ax, im, "Spearman correlation (-)", ticks=[-1, -0.5, 0, 0.5, 1])
    return fig


def e8():
    df = read_locked(CLEAN)
    wbs = [wb for wb in wellbores(df) if fam_of(wb) != S.LOCKED]
    fams = [fam_of(wb) for wb in wbs]
    ks = (30, 60, 100, 150)
    ratio, first = {}, {}
    for wb in wbs:
        d = df[df["wellbore"] == wb].sort_values("depth_m")
        d0 = d["depth_m"].min()
        first[wb] = d0
        rest = d[d["depth_m"] >= d0 + 150]["rop"].median()
        for k in ks:
            ratio[(wb, k)] = d[d["depth_m"] < d0 + k]["rop"].dropna().median() / rest
    rep = {r["Wellbore"]: r for r in md_tables(EDA_BASE.read_text(encoding="utf-8"), "## 4.")[0]}
    for wb in wbs:
        check("E8", f"{short(wb)} first kept bin = EDA_REPORT", float(rep[wb]["First kept bin (m)"]), first[wb], 0)
        for k in ks:
            check("E8", f"{short(wb)} ratio K={k} = EDA_REPORT", float(rep[wb][f"ROP K={k}"]), ratio[(wb, k)], 3)
    lo_b, hi_b = map(float, re.search(r"grey band = ([\d.]+)-([\d.]+)\.", EDA_BASE.read_text(encoding="utf-8"))
                     .groups())
    n_out = sum(any(not (lo_b <= ratio[(wb, k)] <= hi_b) for k in ks) for wb in wbs)
    mt = re.search(r"(\d+) of (\d+) selection wellbores have an early-ROP ratio outside",
                   FIGLIST.read_text(encoding="utf-8"))
    check("E8", "wellbores outside the band for at least one K = FIGURE_LIST", int(mt.group(1)), n_out, 0)
    fig, ax = S.new_fig("full", "M")
    w = 0.2
    hatches = ["", "...", "\\\\\\", "xxx"]
    S.bg(fig, ax.axhspan(lo_b, hi_b, color=S.GRID, lw=0, zorder=0))
    S.bg(fig, ax.axhline(1, color=S.AXIS, lw=0.6, zorder=1))
    for j, (k, h) in enumerate(zip(ks, hatches)):
        for i, (wb, f) in enumerate(zip(wbs, fams)):
            vbar(ax, i + (j - 1.5) * w, ratio[(wb, k)], width=w, color=S.FAMILY[f], hatch=h,
                 hatchcolor=hatchcolor_for(S.FAMILY[f]))
        S.series(fig, ax, f"K = {k} m", S.WHITE, hatch=h)
    S.family_axis(fig, ax, "x", fams, labels=[short(wb) for wb in wbs])
    ax.set_xlim(-0.6, len(wbs) - 0.4)
    ax.set_ylabel("Median ROP, early / rest (-)")
    ax.set_xlabel("Selection wellbore (bar colour = family)")
    S.value_axis(ax, "y")
    handles = [Patch(facecolor=S.WHITE, edgecolor=S.AXIS, hatch=h, lw=S.LW_MARK, label=f"first {k} m")
               for k, h in zip(ks, hatches)]
    handles.append(Patch(facecolor=S.GRID, edgecolor="none", label=f"{lo_b:g}-{hi_b:g} band"))
    S.legend_below(fig, handles)
    return fig


def e12():
    df = read_locked(DATA)
    sel = df[~df["locked_test"]]
    pooled = {v: stats.spearmanr(*sel[[v, "rop"]].dropna().T.values).statistic for v in NEWV}
    per = {}
    for f in S.ORDER:
        d = df[df["family"] == f]
        for v in NEWV:
            x = d[[v, "rop"]].dropna()
            per[(f, v)] = stats.spearmanr(x[v], x["rop"]).statistic if len(x) > 10 and x[v].nunique() > 1 else np.nan
    M = np.array([[pooled[v] for v in NEWV]] + [[per[(f, v)] for v in NEWV] for f in S.ORDER])
    txt = EDA_V3.read_text(encoding="utf-8")
    tl = txt.splitlines()
    i0 = next(i for i, ln in enumerate(tl) if ln.startswith("| **pooled (8 selection families)**"))
    lines = {ln.split("|")[1].strip().strip("*"): [float(c) for c in ln.strip().strip("|").split("|")[1:]]
             for ln in tl[i0:i0 + 10]}
    keys = ["pooled (8 selection families)"] + [S.flab(f) for f in S.ORDER]
    for i, kk in enumerate(keys):
        for j, v in enumerate(NEWV):
            check("E12", f"{kk} {NEWLAB[v]} = EDA_REPORT_v3", lines[kk][j], M[i, j], 2)
    npos = {v: sum(per[(f, v)] > 0 for f in S.SEL) for v in NEWV}
    nneg = {v: sum(per[(f, v)] < 0 for f in S.SEL) for v in NEWV}
    sline = re.search(r"Sign over the 8 selection families \(positive / negative\): (.+)\.", txt).group(1)
    rep_sign = {k.strip(): v.strip() for k, v in (p.rsplit(" ", 1) for p in sline.split(";"))}
    for v in NEWV:
        check("E12", f"{NEWLAB[v]} sign count +/- = EDA_REPORT_v3", float(rep_sign[NEWLAB[v]].split("/")[0]),
              npos[v], 0)
        check("E12", f"{NEWLAB[v]} negative count = EDA_REPORT_v3", float(rep_sign[NEWLAB[v]].split("/")[1]),
              nneg[v], 0)
    fig, ax = S.new_fig("full", "L")
    norm = Normalize(-1, 1)
    im = ax.imshow(np.ma.masked_invalid(M), cmap=S.DIV, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            if np.isnan(M[i, j]):
                continue
            t = S.cell_text(fig, ax, j, i, f"{M[i, j]:+.2f}", M[i, j], S.DIV, norm, im)
            if i > 0 and np.sign(M[i, j]) != np.sign(M[0, j]) and M[i, j] != 0:
                box = ax.add_patch(Rectangle((j - 0.46, i - 0.42), 0.92, 0.84, fill=False, ec=S.TEXT, lw=1.3,
                                             zorder=3))
                fig._ts["targets"][t].append(box)
    S.heat_axes(ax)
    wrap = {"hook_load": "Hook\nload", "inclination": "Inclination\n", "wob_x_rpm": "WOB x\nRPM",
            "rotary_power_kW": "Rotary\npower", "hydraulic_power_kW": "Hydraulic\npower"}
    ax.set_xticks(range(len(NEWV)), [f"{wrap[v]}\n{npos[v]}+ / {nneg[v]}−" for v in NEWV])
    S.family_axis(fig, ax, "y", [None] + S.ORDER, labels=["Pooled (8 families)"] +
                  [S.flab(f) for f in S.ORDER])
    ax.set_xlabel("Variable (selection families with a positive / negative correlation)")
    S.colorbar(fig, ax, im, "Spearman correlation with ROP (-)", ticks=[-1, -0.5, 0, 0.5, 1])
    S.legend_below(fig, [Patch(facecolor=S.WHITE, edgecolor=S.TEXT, lw=1.3,
                               label="sign opposite to the pooled correlation")])
    return fig


NAMES = {"depth_m": "Depth", "wob": "WOB", "rpm": "RPM", "torque": "Torque", "spp": "SPP", "flow": "Flow",
         "mud_density": "Mud density", "hook_load": "Hook load", "inclination": "Inclination",
         "wob_x_rpm": "WOB x RPM", "rotary_power_kW": "Rotary power", "hydraulic_power_kW": "Hydraulic power",
         "any feature": "Any input"}


def t4():
    so = pd.read_csv(OOR)
    so["family"] = so["Held-out"].str.replace(" (locked)", "", regex=False)
    so = so.set_index("family").loc[S.ORDER]
    cols = [c for c in so.columns if c != "Held-out"]
    M = so[cols].to_numpy(float).T
    j = S.load_json(F4J)
    ca = j["coverage_any"]
    check("T4", "F-4 any input % = f4 json 465/824",
          100 * ca["n_eval_outside"] / (ca["n_eval_inside"] + ca["n_eval_outside"]), so.loc["F-4", "any feature"], 6)
    wob = [c for c in j["coverage"] if c["feature"] == "wob"][0]
    check("T4", "F-4 WOB % = f4 json", 100 * wob["out_p1p99_eval"] / wob["n_eval"], so.loc["F-4", "wob"], 6)
    for f in S.ORDER:
        check("T4", f"{f} any input outside (%)", None, so.loc[f, "any feature"])
    fig, ax = S.new_fig("full", "L")
    norm = Normalize(0, 100)
    im = ax.imshow(M, cmap=S.SEQ, norm=norm, aspect="auto")
    for i in range(M.shape[0]):
        for jj in range(M.shape[1]):
            S.cell_text(fig, ax, jj, i, f"{M[i, jj]:.1f}", M[i, jj], S.SEQ, norm, im, bold=(i == M.shape[0] - 1))
    S.heat_axes(ax)
    ax.set_yticks(range(len(cols)), [NAMES[c] for c in cols])
    S.bg(fig, ax.axhline(len(cols) - 1.5, color=S.AXIS, lw=S.LW_SEP))
    S.family_axis(fig, ax, "x", S.ORDER)
    S.colorbar(fig, ax, im, "Scored depths outside the training p1-p99 range (%)", ticks=[0, 25, 50, 75, 100])
    return fig


# ================================================================== results
NF_DF = pd.read_csv(NF)
HEAD = NF_DF[NF_DF["is_full_nested_choice"]].set_index("outer").loc[S.SEL]
NPT_DF = pd.read_csv(NPT)
F4 = S.load_json(F4J)
RS = S.load_json(ROLL / "rolling_summary.json")
SN = S.load_json(SNAP)
RN = pd.read_csv(ROLL / "rolling_nested.csv").set_index("family").loc[S.SEL]
MACRO_POS = len(S.SEL) + 0.6


def r1():
    types = ["Dummy", "Ridge", "Random Forest", "LightGBM"]
    m = {t: NPT_DF.loc[NPT_DF["type"] == t, "zero_shot_MAE"].mean() for t in types}
    headline = HEAD["zero_shot_MAE"].mean()
    for t, e in zip(types, (15.18, 9.76, 12.53, 9.59)):
        check("R1", f"macro zero-shot MAE {t} (prompt)", e, m[t])
        check("R1", f"{t} = validation_snapshot", SN["per_type"][t], m[t], 6)
    check("R1", "nested headline (prompt)", 9.48, headline)
    check("R1", "headline = f4 json context_full_nested", F4["context_full_nested"]["zero_shot"], headline, 6)
    fig, ax = S.new_fig("full", "S")
    lab = {"Dummy": "Dummy (training mean)"}
    for i, t in enumerate(types):
        b = hbar(ax, i, m[t], h=0.6, color=S.BASELINE if t == "Dummy" else S.ZERO_SHOT,
                 hatch=S.HATCH_BASELINE if t == "Dummy" else None)
        S.value_label(fig, ax, m[t], i, f"{m[t]:.2f}", targets=[b], where="right")
    ln = S.bg(fig, ax.axvline(headline, color=S.TEXT, ls="--", lw=1.0, zorder=3))
    ax.annotate(f"nested procedure (type chosen per fold): {headline:.2f}", xy=(headline, 1),
                xycoords=ax.get_xaxis_transform(), xytext=(0, 3), textcoords="offset points", ha="center",
                va="bottom")
    ax.set_yticks(range(len(types)), [lab.get(t, t) for t in types])
    ax.set_ylim(len(types) - 0.5, -0.5)
    ax.set_xlim(0, max(m.values()) * 1.15)
    ax.set_xlabel("Macro MAE (m/h); bars: model comparison, type fixed per fold")
    S.value_axis(ax, "x")
    del ln
    return fig


def r2_fig():
    zs, ad, em = HEAD["zero_shot_MAE"], HEAD["adapted_MAE"], HEAD["early_mean_MAE"]
    helped = [f for f in S.SEL if ad[f] < zs[f]]
    check("R2", "macro zero-shot (prompt)", 9.48, zs.mean())
    check("R2", "macro calibrated = snapshot", SN["macro"]["adapted"], ad.mean(), 6)
    check("R2", "macro baseline = snapshot", SN["macro"]["early_mean"], em.mean(), 6)
    check("R2", f"calibration helped ({', '.join(helped)}) = snapshot", SN["calibration_helped"]["n"],
          len(helped), 0)
    for f in S.SEL:
        sr = [r for r in SN["families"] if r["family"] == f][0]
        for nm, v, key in (("zero-shot", zs, "zero_shot"), ("calibrated", ad, "adapted"),
                           ("baseline", em, "early_mean")):
            check("R2", f"{f} {nm} = snapshot", sr[key], v[f], 6)
    fig, ax = S.new_fig("full", "L")
    pos = list(range(len(S.SEL))) + [MACRO_POS]
    h = 0.27
    ser = [(zs, S.ZERO_SHOT, None, "zero-shot"), (ad, S.CALIBRATED, None, "calibrated, first 150 m"),
           (em, S.BASELINE, S.HATCH_BASELINE, "early-mean baseline")]
    macro_bars = []
    for k, (v, c, hat, lab) in enumerate(ser):
        vals = list(v.to_numpy()) + [v.mean()]
        for p, val in zip(pos, vals):
            b = hbar(ax, p + (k - 1) * h, val, h=h, color=c, hatch=hat)
            if p == MACRO_POS:
                macro_bars.append(b)
        S.series(fig, ax, lab, c, hatch=hat)
    S.value_label(fig, ax, max(zs.mean(), ad.mean(), em.mean()), MACRO_POS,
                  f"{zs.mean():.2f} / {ad.mean():.2f} / {em.mean():.2f}", targets=macro_bars, where="right")
    top = max(zs.max(), ad.max(), em.max())
    for f in helped:
        i = S.SEL.index(f)
        ax.plot(max(zs[f], ad[f], em[f]) + top * 0.05, i, marker="<", ms=6, color=S.CALIBRATED, mec=S.AXIS,
                mew=0.5, ls="none")
    labels = [f"{f} ({HEAD.loc[f, 'type']})" for f in S.SEL] + ["Macro (8 families)"]
    S.family_axis(fig, ax, "y", S.SEL + [None], labels=labels, positions=pos)
    for t, f in zip(ax.get_yticklabels(), S.SEL + [None]):
        if f in helped:
            t.set_fontweight("bold")
    ax.set_ylim(MACRO_POS + 0.55, -0.55)
    ax.set_xlim(0, top * 1.12)
    ax.set_xlabel("MAE on scored depths (m/h); model type chosen in each fold in brackets")
    nested_note = "nested procedure"
    S.value_axis(ax, "x")
    hs = [Patch(facecolor=c, edgecolor=S.AXIS, hatch=hat, lw=S.LW_MARK, label=lab) for _, c, hat, lab in ser]
    hs.append(Line2D([], [], marker="<", ms=6, color=S.CALIBRATED, mec=S.AXIS, mew=0.5, ls="none",
                     label="calibration helped"))
    S.legend_below(fig, hs, note=nested_note, ncol=3)
    return fig


def r3():
    zs, ad, em = F4["zero_shot"]["MAE"], F4["adapted"]["MAE"], F4["early_mean"]["MAE"]
    rf = RS["f4"]
    check("R3", "F-4 zero-shot (prompt)", 41.67, zs)
    check("R3", "F-4 calibrated (prompt)", 37.76, ad)
    check("R3", "F-4 baseline (prompt)", 32.64, em)
    check("R3", "F-4 rolling (prompt)", 22.21, rf["rolling_MAE"])
    check("R3", "F-4 trailing mean (prompt)", 23.36, rf["trailing_mean_MAE"])
    check("R3", "F-4 scored depths (prompt)", 824, F4["n_eval"], 0)
    check("R3", "rolling study uses the same depths", F4["n_eval"], rf["n_eval"], 0)
    fp = pd.read_csv(ROLL / "f4_rolling_predictions.csv")
    ev = fp[fp["is_eval"]]
    check("R3", "rolling MAE recomputed from predictions", rf["rolling_MAE"], np.mean(np.abs(ev["rop"] - ev["rolling"])),
          6)
    check("R3", "trailing MAE recomputed from predictions", rf["trailing_mean_MAE"],
          np.mean(np.abs(ev["rop"] - ev["trailing_mean"])), 6)
    fig, (a, b) = S.new_fig("full", "M", 1, 2, sharey=True, gridspec_kw=dict(width_ratios=[3, 2]))
    for ax, items in ((a, [("Model,\nzero-shot", zs, S.ZERO_SHOT, None),
                           ("Calibrated\n(first 150 m)", ad, S.CALIBRATED, None),
                           ("Early-mean\nbaseline", em, S.BASELINE, S.HATCH_BASELINE)]),
                      (b, [("Rolling\nrecalibration\n(30 m)", rf["rolling_MAE"], S.ROLLING, None),
                           ("Trailing\nmean\n(30 m)", rf["trailing_mean_MAE"], S.TRAILING, None)])):
        for i, (lab, v, c, hat) in enumerate(items):
            bar = vbar(ax, i, v, width=0.6, color=c, hatch=hat)
            S.value_label(fig, ax, i, v, f"{v:.2f}", targets=[bar], where="top")
            S.series(fig, ax, lab.replace("\n", " "), c, hatch=hat)
        ax.set_xticks(range(len(items)), [it[0] for it in items])
        ax.set_xlim(-0.6, len(items) - 0.4)
        S.value_axis(ax, "y")
    b.tick_params(labelleft=False)
    a.set_ylabel("F-4 MAE (m/h)")
    a.set_xlabel(f"Locked test, frozen model,\n{F4['n_eval']} scored depths")
    b.set_xlabel(f"Post-freeze extension,\nsame {F4['n_eval']} depths")
    a.set_ylim(0, zs * 1.15)
    S.panel_letters(fig, [a, b])
    S.legend_below(fig, [], note=S.post_freeze("(b)"))
    return fig


def r4():
    ca = F4["coverage_any"]
    check("R4", "MAE inside (prompt)", 17.18, ca["mae_zs_inside"])
    check("R4", "depths inside (prompt)", 359, ca["n_eval_inside"], 0)
    check("R4", "MAE outside (prompt)", 60.58, ca["mae_zs_outside"])
    check("R4", "depths outside (prompt)", 465, ca["n_eval_outside"], 0)
    n_ev = int(pd.read_csv(F4P)["is_eval"].sum())
    check("R4", "inside + outside = scored rows in f4_predictions", n_ev, ca["n_eval_inside"] + ca["n_eval_outside"], 0)
    check("R4", "weighted mean = zero-shot MAE", F4["zero_shot"]["MAE"],
          (ca["mae_zs_inside"] * ca["n_eval_inside"] + ca["mae_zs_outside"] * ca["n_eval_outside"]) / n_ev, 6)
    ratio = ca["mae_zs_outside"] / ca["mae_zs_inside"]
    check("R4", "ratio outside / inside", None, ratio)
    fig, ax = S.new_fig("full", "S")
    rows = [(f"All inputs inside the\ntypical range ({ca['n_eval_inside']} depths)", ca["mae_zs_inside"], None),
            (f"At least one input outside\n({ca['n_eval_outside']} depths)", ca["mae_zs_outside"], S.HATCH_OUTSIDE)]
    for i, (lab, v, hat) in enumerate(rows):
        b = hbar(ax, i, v, h=0.55, color=S.ZERO_SHOT, hatch=hat, hatchcolor=S.TEXT if hat else None)
        S.value_label(fig, ax, v, i, f"{v:.2f}" + (f" ({ratio:.1f} \u00d7 inside)" if hat else ""), targets=[b],
                      where="right")
        S.series(fig, ax, lab, S.ZERO_SHOT, hatch=hat)
    ax.set_yticks([0, 1], [r[0] for r in rows])
    ax.set_ylim(1.5, -0.5)
    ax.set_xlim(0, ca["mae_zs_outside"] * 1.45)
    ax.set_xlabel("F-4 zero-shot MAE on scored depths (m/h); locked test, frozen model")
    S.value_axis(ax, "x")
    return fig


def r5():
    op = pd.read_csv(OP)
    lg = op[(op["type"] == "LightGBM") & (op["is_eval"])]
    per = {f: r2(g["rop"], g["pred_zero_shot"]) for f, g in lg.groupby("outer")}
    mean_pw = np.mean([per[f] for f in S.SEL])
    pooled = r2(lg["rop"], lg["pred_zero_shot"])
    check("R5", "mean per-well R2, LightGBM zero-shot (prompt)", -1.04, mean_pw)
    check("R5", "= rolling_summary macro zero_shot R2", RS["macro"]["zero_shot"]["R2"], mean_pw, 6)
    check("R5", "pooled R2, LightGBM zero-shot (prompt)", 0.33, pooled)
    check("R5", "= rolling_summary R2_pooled", RS["macro"]["zero_shot"]["R2_pooled"], pooled, 6)
    check("R5", "reference: headline nested mean per-well R2", None, HEAD["zero_shot_R2"].mean())
    for f in S.SEL:
        check("R5", f"{f} per-well R2", None, per[f])
    fig, (a, b) = S.new_fig("full", "M", 1, 2, sharey=True)
    y = np.arange(len(S.SEL))
    vals = np.array([per[f] for f in S.SEL])
    bars = [hbar(a, i, v, h=0.6, color=S.ZERO_SHOT) for i, v in enumerate(vals)]
    S.bg(fig, a.axvline(0, color=S.AXIS, lw=0.6, zorder=1))
    S.bg(fig, a.axvline(mean_pw, color=S.TEXT, ls="--", lw=1.0, zorder=3))
    S.bg(fig, a.axvline(pooled, color=S.TEXT, ls="-", lw=1.0, zorder=3))
    a.annotate(S.minus(f"mean per-well {mean_pw:.2f}"), xy=(mean_pw, 1), xycoords=a.get_xaxis_transform(), xytext=(-2, 3),
               textcoords="offset points", ha="right", va="bottom")
    a.annotate(f"pooled {pooled:+.2f}", xy=(pooled, 1), xycoords=a.get_xaxis_transform(), xytext=(2, 3),
               textcoords="offset points", ha="left", va="bottom")
    for i, v in enumerate(vals):
        if v < mean_pw * 2:
            S.value_label(fig, a, v, i, f"{v:.2f}", targets=[bars[i]], where="right")
    a.set_xlim(vals.min() * 1.1, 1.0)
    a.set_xlabel("R\u00b2, deployed LightGBM (zero-shot) (-)")
    S.family_axis(fig, a, "y", S.SEL, groups=False)
    a.set_ylim(len(S.SEL) - 0.5, -0.5)
    S.value_axis(a, "x")
    st = lg.groupby("outer").agg(ya=("rop", "mean"), sd=("rop", "std"), yp=("pred_zero_shot", "mean")).loc[S.SEL]
    b.barh(y, 2 * st["sd"], left=st["ya"] - st["sd"], height=0.5, color=S.GRID, edgecolor="none", zorder=1)
    for i, f in enumerate(S.SEL):
        b.plot([st.loc[f, "ya"], st.loc[f, "yp"]], [i, i], color=S.AXIS, lw=0.8, zorder=2)
        check("R5", f"{f}: mean actual / mean model / SD", None,
              f"{st.loc[f, 'ya']:.2f} / {st.loc[f, 'yp']:.2f} / {st.loc[f, 'sd']:.2f}")
    b.plot(st["ya"], y, "o", color=S.ACTUAL, ms=5, zorder=3, ls="none")
    b.plot(st["yp"], y, "D", color=S.ZERO_SHOT, mec=S.AXIS, mew=0.5, ms=5, zorder=3, ls="none")
    S.series(fig, b, "actual", S.ACTUAL, marker="o")
    S.series(fig, b, "model", S.ZERO_SHOT, marker="D")
    S.family_axis(fig, b, "y", S.SEL, ticks=False)
    b.tick_params(labelleft=False)
    b.set_xlabel("ROP on scored depths (m/h)")
    S.value_axis(b, "x")
    S.panel_letters(fig, [a, b])
    S.legend_below(fig, [Line2D([], [], marker="o", ls="none", color=S.ACTUAL, label="family mean, actual"),
                         Line2D([], [], marker="D", ls="none", color=S.ZERO_SHOT, mec=S.AXIS, mew=0.5,
                                label="family mean, deployed LightGBM"),
                         Patch(facecolor=S.GRID, label="actual mean \u00b1 1 SD")])
    return fig


def r6():
    sm = pd.read_csv(SMO)
    sb = sm[sm["set"] == "B_LightGBM"]
    res = [1, 10, 30]

    def get(mode, col):
        return [float(sb[(sb["mode"] == mode) & (sb["resolution_m"] == r)][col].iloc[0]) for r in res]

    check("R6", "1 m zero-shot r = rolling_summary", RS["macro"]["zero_shot"]["r"], get("zero_shot", "mean_r")[0], 6)
    check("R6", "1 m zero-shot mean R2 = rolling_summary", RS["macro"]["zero_shot"]["R2"],
          get("zero_shot", "mean_R2")[0], 6)
    check("R6", "1 m calibrated mean R2 = rolling_summary", RS["macro"]["calibrated"]["R2"],
          get("calibrated", "mean_R2")[0], 6)
    check("R6", "1 m zero-shot pooled R2 = rolling_summary", RS["macro"]["zero_shot"]["R2_pooled"],
          get("zero_shot", "pooled_R2")[0], 6)
    fig, axes = S.new_fig("full", "M", 1, 3)
    x = np.arange(len(res))
    spec = [("mean_r", "Mean within-well r (-)", (0.25, 0.5)), ("mean_R2", "Mean per-well R\u00b2 (-)", None),
            ("pooled_R2", "Pooled R\u00b2 (-)", (0.0, 0.5))]
    for ax, (col, ylab, lim) in zip(axes, spec):
        v = {m: get(m, col) for m in ("zero_shot", "calibrated")}
        upper = "zero_shot" if np.mean(v["zero_shot"]) > np.mean(v["calibrated"]) else "calibrated"
        for mode, c in (("zero_shot", S.ZERO_SHOT), ("calibrated", S.CALIBRATED)):
            ln, = ax.plot(x, v[mode], "-o", color=c, ms=4, lw=1.2, zorder=3)
            S.series(fig, ax, mode, c)
            for i, vi in enumerate(v[mode]):
                check("R6", f"{mode} {col} at {res[i]} m", None, vi)
                S.value_label(fig, ax, i, vi, f"{vi:.2f}", targets=[ln], where="top" if mode == upper else "bottom",
                              color=c)
        ax.set_xticks(x, [str(r) for r in res])
        ax.set_xlim(-0.4, len(res) - 0.6)
        ax.set_xlabel("Averaging length (m)")
        ax.set_ylabel(ylab)
        if lim:
            ax.set_ylim(*lim)
        else:
            lo = min(min(v["zero_shot"]), min(v["calibrated"]))
            ax.set_ylim(lo * 1.18, 0)
        S.value_axis(ax, "y")
    S.panel_letters(fig, list(axes))
    S.legend_below(fig, [Line2D([], [], color=S.ZERO_SHOT, marker="o", ms=4, label="deployed LightGBM, zero-shot"),
                         Line2D([], [], color=S.CALIBRATED, marker="o", ms=4,
                                label="deployed LightGBM, calibrated (first 150 m)")])
    return fig


def r7():
    w = RS["wilcoxon_rolling_vs_trailing_mean"]["G=0"]
    check("R7", "macro MAE rolling (prompt)", 5.18, RN["rolling_MAE"].mean())
    check("R7", "macro MAE trailing (prompt)", 5.13, RN["trailing_mean_MAE"].mean())
    check("R7", "Wilcoxon p MAE (prompt)", 0.64, w["MAE"]["p"])
    check("R7", "macro MAE rolling = rolling_summary", RS["macro"]["rolling"]["MAE"], RN["rolling_MAE"].mean(), 6)
    check("R7", "macro R2 rolling", None, RN["rolling_R2"].mean())
    check("R7", "macro R2 trailing", None, RN["trailing_mean_R2"].mean())
    check("R7", "Wilcoxon p R2", None, w["R2"]["p"])
    for f in S.SEL:
        check("R7", f"{f} MAE diff = rolling_summary", w["MAE"]["diff_per_family"][f],
              RN.loc[f, "rolling_MAE"] - RN.loc[f, "trailing_mean_MAE"], 6)
    fig, (a, b) = S.new_fig("full", "M", 1, 2, sharey=True)
    mpos = len(S.SEL) + 1.25  # more space between the separator and the macro row
    pos = list(range(len(S.SEL))) + [mpos]
    h = 0.38
    for ax, col, xlab, fmt in ((a, "MAE", "MAE on scored depths (m/h)", "{:.2f}"),
                               (b, "R2", "Per-well R\u00b2 (-)", "{:.2f}")):
        mb = []
        for k, (src, c, lab) in enumerate(((f"rolling_{col}", S.ROLLING, "rolling"),
                                           (f"trailing_mean_{col}", S.TRAILING, "trailing"))):
            vals = list(RN[src].to_numpy()) + [RN[src].mean()]
            for p, v in zip(pos, vals):
                bar = hbar(ax, p + (k - 0.5) * h, v, h=h, color=c)
                if p == mpos:
                    mb.append(bar)
            S.series(fig, ax, lab, c)
        mr, mt = RN[f"rolling_{col}"].mean(), RN[f"trailing_mean_{col}"].mean()
        S.value_label(fig, ax, max(mr, mt), mpos,
                      f"{fmt.format(mr)} vs {fmt.format(mt)}\np = {w[col]['p']:.2f}", targets=mb, where="right")
        ax.set_xlabel(xlab)
        S.value_axis(ax, "x")
    S.family_axis(fig, a, "y", S.SEL + [None], labels=S.SEL + ["Macro (Wilcoxon, n = 8)"], positions=pos,
                  groups=False)
    S.family_axis(fig, b, "y", S.SEL + [None], positions=pos, ticks=False)
    b.tick_params(labelleft=False)
    a.set_ylim(mpos + 0.95, -0.55)
    a.set_xlim(0, max(RN["rolling_MAE"].max(), RN["trailing_mean_MAE"].max()) * 1.5)
    S.bg(fig, b.axvline(0, color=S.AXIS, lw=0.6, zorder=1))
    b.set_xlim(min(RN["rolling_R2"].min(), RN["trailing_mean_R2"].min(), 0) - 0.1, 1.3)
    S.panel_letters(fig, [a, b])
    S.legend_below(fig, [Patch(facecolor=S.ROLLING, edgecolor=S.AXIS, lw=S.LW_MARK,
                               label="rolling recalibration (30 m)"),
                         Patch(facecolor=S.TRAILING, edgecolor=S.AXIS, lw=S.LW_MARK, label="trailing mean (30 m)")],
                   note=S.post_freeze())
    return fig


def r8():
    p = pd.read_csv(ROLL / "rolling_predictions.csv")
    single = [f for f in S.SEL if p.loc[p["family"] == f, "wellbore"].nunique() == 1]
    gain = (RN["zero_shot_MAE"] - RN["rolling_MAE"]).loc[single].sort_values(ascending=False)
    wells = list(gain.index[:2])
    check("R8", f"wells = 2 largest zero-shot -> rolling gains: {wells}", None, gain.iloc[0])
    fig, axes = S.new_fig("full", "XL", 1, 4)
    axes[1].sharey(axes[0])
    axes[3].sharey(axes[2])
    for k, f in enumerate(wells):
        g = p[p["family"] == f].sort_values("depth_m")
        ev = g[g["is_eval"]]
        for col, name in (("zero_shot", "zero_shot_MAE"), ("rolling", "rolling_MAE"),
                          ("trailing_mean", "trailing_mean_MAE")):
            check("R8", f"{f} {col} MAE recomputed = rolling_nested", RN.loc[f, name],
                  np.mean(np.abs(ev["rop"] - ev[col])), 6)
        d0, dmax, first_eval = g["depth_m"].min(), g["depth_m"].max(), ev["depth_m"].min()
        xm = np.nanpercentile(np.r_[g["rop"], g["zero_shot"], g["rolling"]], 99.5) * 1.08
        for j, ax in enumerate(axes[2 * k: 2 * k + 2]):
            S.bg(fig, ax.axhspan(d0, first_eval, color=S.GRID, lw=0, zorder=0))
            ax.plot(g["rop"], g["depth_m"], color=S.ACTUAL, lw=0.6, zorder=2)
            S.series(fig, ax, "actual", S.ACTUAL)
            if j == 0:
                ax.plot(g["zero_shot"], g["depth_m"], color=S.ZERO_SHOT, lw=1.0, zorder=3)
                S.series(fig, ax, "zero-shot", S.ZERO_SHOT)
                ax.set_ylabel("Measured depth (m)")
                ax.annotate(f, xy=(1, 1), xycoords="axes fraction", xytext=(4, 22), textcoords="offset points",
                            ha="center", va="bottom", fontsize=S.FS_LABEL, fontweight="bold")
            else:
                ax.plot(g["trailing_mean"], g["depth_m"], color=S.TRAILING, lw=1.0, zorder=3)
                ax.plot(g["rolling"], g["depth_m"], color=S.ROLLING, lw=1.0, zorder=4)
                S.series(fig, ax, "trailing", S.TRAILING)
                S.series(fig, ax, "rolling", S.ROLLING)
                ax.tick_params(labelleft=False)
            ax.set_ylim(dmax + 5, d0 - 5)
            ax.set_xlim(0, xm)
            ax.set_xlabel("ROP (m/h)")
            S.value_axis(ax, "x")
    S.panel_letters(fig, list(axes))
    S.legend_below(fig, [Line2D([], [], color=S.ACTUAL, lw=0.8, label="actual ROP"),
                         Line2D([], [], color=S.ZERO_SHOT, lw=1.2, label="deployed LightGBM, zero-shot"),
                         Line2D([], [], color=S.ROLLING, lw=1.2, label="rolling recalibration (30 m)"),
                         Line2D([], [], color=S.TRAILING, lw=1.2, label="trailing mean (30 m)"),
                         Patch(facecolor=S.GRID, label="first 150 m (not scored)")],
                   note=S.post_freeze(), ncol=3)
    return fig


FIGS = [("T1", "Fig01_wells_overview", t1), ("T2", "Fig02_cleaning_steps", t2), ("T3", "Fig03_rop_by_family", t3),
        ("E1", "Fig04_missing_values", e1), ("E6", "Fig05_spearman_correlations", e6),
        ("E8", "Fig06_early_vs_rest_rop", e8), ("E12", "Fig07_spearman_by_family", e12),
        ("T4", "Fig08_out_of_range", t4), ("R1", "Fig09_model_comparison", r1),
        ("R2", "Fig10_per_family_calibration", r2_fig), ("R3", "Fig11_f4_locked_test", r3),
        ("R4", "Fig12_reliability_flag", r4), ("R5", "Fig13_r2_per_well_vs_pooled", r5), ("R6", "Fig14_smoothing", r6),
        ("R7", "Fig15_rolling_vs_trailing", r7), ("R8", "Fig16_rolling_tracks", r8)]


def shown_texts(fig):
    """every text drawn in the figure except tick labels (for the registry number check)."""
    from matplotlib.text import Text
    ticks = {id(t) for ax in fig.axes for t in ax.get_xticklabels() + ax.get_yticklabels()}
    return [t.get_text() for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip() and id(t) not in ticks]


if __name__ == "__main__":
    only = []
    print("font:", S.FONT, "| family colours = b10b_eda_figures.py:", S.check_family_source(B10B))
    print("data:", FS, "| out:", OUT)
    rows, shown = [], []
    for fid, name, fn in FIGS:
        fig = fn()
        S.finalize(fig)
        shown += [(name, t.replace("\n", " ")) for t in shown_texts(fig)]
        live = Q.run_live(fig)
        w_cm, h_cm = (v * 2.54 for v in fig.get_size_inches())
        png, pdf = S.save(fig, name, OUT)
        live["files"] = Q.check_files(png, pdf, w_cm, h_cm)
        mine = [c for c in CHECKS if c[0] == fid]
        nd = sum(c[4] == "DIFF" for c in mine)
        live["numbers"] = (nd == 0 and len(mine) > 0, f"{len(mine)} checks, {nd} DIFF")
        for chk, (ok, det) in live.items():
            rows.append((name, chk, "pass" if ok else "FAIL", det))
        print(f"{name}: {w_cm:.1f} x {h_cm:.1f} cm | " + " | ".join(
            f"{k} {'ok' if v[0] else 'FAIL'}" for k, v in live.items()))
        for k, v in live.items():
            if not v[0]:
                print(f"    {k}: {v[1]}")
    print("\nNUMBER CHECKS")
    for c in CHECKS:
        print(f"  {c[0]} | {c[1]} | expected {c[2]} | file {c[3]} | {c[4]}")
    if ARGS.qa:
        qd = Path(ARGS.qa)
        qd.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(CHECKS, columns=["figure", "item", "expected", "from_file", "status"]).to_csv(
            qd / "checks_main.csv", index=False)
        pd.DataFrame(rows, columns=["figure", "check", "result", "detail"]).to_csv(qd / "qa_results.csv", index=False)
        pd.DataFrame(shown, columns=["figure", "text"]).to_csv(qd / "shown_texts.csv", index=False)
    print("DIFF:", sum(c[4] == "DIFF" for c in CHECKS), "| QA FAIL:", sum(r[2] == "FAIL" for r in rows))
