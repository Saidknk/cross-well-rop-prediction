"""v3 step 15 (V3_SPEC s.8; EDA_REVIEW C1, M1-M7, m1-m15): the one consolidated EDA report for the thesis.
Builds data_v3/EDA_REPORT_v3.md and results_v3/eda/FIGURE_LIST.md (E1-E14) from the two script-generated parts,
without hand edits:
  Part A (base variables, E1-E9) = data_v3/base/EDA_REPORT.md (b10_eda.py) + the figures and captions of
         b10b_eda_figures.py; Part B (new variables, E10-E14) = data_v3/eda_parts/EDA_PART_B_v3.md (10_eda_v3.py).
Every text change is an asserted substitution; every number of both parts is re-asserted against the data in this run
(b10b check_against_report + check_frozen, 10_eda_v3 verify), and every number this script adds is computed here
(F-4 cap spans, depth ranges, n range, pooled medians, missing maxima, family counts). Text and presentation only.
One command for the whole EDA: see COMMAND."""
import datetime as dt
import hashlib
import importlib
import math
import platform
import re
import sys

sys.dont_write_bytecode = True
import matplotlib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402

import config_v3 as C  # noqa: E402

F = importlib.import_module("b10b_eda_figures")  # Part A checks, captions, family order
V = importlib.import_module("10_eda_v3")  # Part B verification
M9 = importlib.import_module("b09_clean")  # F-4 > 200 m/h values before the cap

PART_A = C.DATA / "EDA_REPORT.md"
PART_B = C.DATA3 / "eda_parts" / "EDA_PART_B_v3.md"
OUT = C.DATA3 / "EDA_REPORT_v3.md"
LIST = C.RESULTS3 / "eda" / "FIGURE_LIST.md"
CARD_A = C.DATA / "DATASET_CARD.md"
COMMAND = ("python scripts_v3/b10_eda.py && python scripts_v3/b10b_eda_figures.py && python scripts_v3/10_eda_v3.py "
           "&& python scripts_v3/10c_eda_report_v3.py")
TODAY = dt.date.today().isoformat()
MARK = (f"*Text-only correction on {TODAY}, no number changed (v3 step 15: Part A and Part B consolidated; "
        "EDA_REVIEW fixes applied, see the last section; M4 and m7 replace two misstated text ranges (F-4 cap span, "
        "depth ranges in observation 1) by values computed from the data; no data or result changed).*")
DRILL = ["rop", "wob", "rpm", "torque", "spp", "flow"]
LOCK_TXT = "locked test - descriptive only, no decision"
CAP_GAP_M = 100.0  # F-4 > 200 m/h values less than this apart form one span (report wording)


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def sub(txt, old, new, n=1, regex=False):
    k = len(re.findall(old, txt)) if regex else txt.count(old)
    if k != n:
        sys.exit(f"STOP: expected {n} x {old[:70]!r}, found {k}")
    return re.sub(old, new, txt) if regex else txt.replace(old, new)


def section(txt, start, end=None):
    i = txt.index(start)
    j = txt.index(end, i) if end else len(txt)
    return txt[i:j]


def f4_cap_spans():
    """F-4 rop values > 200 m/h before the G5 cap (b09 clean_wellbore on the base converted file): spans + counts."""
    wb = next(w for w, c in C.WELLBORES.items() if c["family"] == C.LOCKED_FAMILY)
    _, S, ropx, _, _ = M9.clean_wellbore(wb, C.WELLBORES[wb])
    d = sorted(ropx["gt200"])
    out, cur = [], [d[0]]
    for x in d[1:]:
        if x - cur[-1] > CAP_GAP_M:
            out.append(cur)
            cur = [x]
        else:
            cur.append(x)
    out.append(cur)
    return len(d), ropx["n"], out


def main():
    a_src, b_src = PART_A.read_text(encoding="utf-8"), PART_B.read_text(encoding="utf-8")
    if md5(F.DATASET) != F.DATASET_MD5 or md5(F.FROZEN) != F.FROZEN_MD5 or md5(C.FROZEN3) != C.V3_DATASET_MD5:
        sys.exit("STOP (G9): input dataset MD5")
    df = pd.read_csv(F.DATASET)
    df["locked_test"] = df["locked_test"].astype(str) == "True"
    fz = pd.read_csv(F.FROZEN)
    fz["locked_test"] = fz["locked_test"].astype(str) == "True"
    d3 = pd.read_csv(C.FROZEN3)
    d3["locked_test"] = d3["locked_test"].astype(str) == "True"
    card_a = CARD_A.read_text(encoding="utf-8")
    S = F.compute(df)
    take = F.takeaways(a_src)
    sel = df[~df["locked_test"]]

    # ---- computed numbers added by this script
    n_wb, n_fam = df["wellbore"].nunique(), df["family"].nunique()
    sel_fams = sorted(sel["family"].unique(), key=lambda f: int(f.split("-")[1]))
    multi = {f: sorted(df.loc[df["family"] == f, "wellbore"].unique()) for f in sel_fams}
    multi = {f: w for f, w in multi.items() if len(w) > 1}
    n_by_fam = sel.groupby("family").size()
    miss_max = max(S["miss"][(f, v)] for f in F.ORDER for v in DRILL)
    assert f"at most {miss_max:.1f} % missing" in take["E1"]
    shallow, deep = ["F-7", "F-9"], [f for f in sel_fams if f not in ("F-7", "F-9")]
    rng = lambda fs: (int(sel.loc[sel["family"].isin(fs), "depth_m"].min()),  # noqa: E731
                      int(sel.loc[sel["family"].isin(fs), "depth_m"].max()))
    (s_lo, s_hi), (d_lo, d_hi) = rng(shallow), rng(deep)
    n_cap, n_rop4, spans = f4_cap_spans()
    span_txt = (" and ".join(f"{s[0]:.1f}-{s[-1]:.1f} m ({len(s)} values)" for s in spans)
                + f"; gaps < {CAP_GAP_M:g} m merged")
    pm = ", ".join(f"{F.LABEL[v]} {S['pooled_median'][v]:.{F.ND[v]}f} {F.UNIT[v]}" for v in F.VARS if v != "rop")
    vers = (f"Python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, scipy "
            f"{scipy.__version__}, matplotlib {matplotlib.__version__}")

    # ---- Part A: from "Conventions:" to the end of the observations (s.6 Files is replaced by the common table)
    a = section(a_src, "Conventions:", "## 6. Files (G9)").rstrip() + "\n"
    a = sub(a, r"!\[Figure (E\d)\]\(\.\./\.\./results_v3/eda/", r"![Figure \1](../results_v3/eda/", 8, regex=True)
    caps = dict(F.CAPTIONS)
    for k in ("E1", "E2", "E3"):  # m13: rule M is defined in s.4, its DDR evidence is s.5
        caps[k] = sub(caps[k], "(DATASET_CARD.md s.5)", "(rule M: `data_v3/base/DATASET_CARD.md` s.4; DDR values s.5)")
    caps["E6"] += (" Pooled across families: read it with the per-family table below and observation 9 (Simpson's "
                   "paradox).")  # m4
    caps["E8"] = sub(caps["E8"], "the grey band is 0.75-1.33.", "grey band = 0.75-1.33.")  # wording read by the E8 check
    for k in [f"E{i}" for i in range(1, 9)]:  # M1: captions of the figures actually shown
        a = sub(a, rf"\*Figure {k}\. .*?\*\n", f"*Figure {k}. {caps[k]}*\n", 1, regex=True)
    a = sub(a, "- Colours: Okabe-Ito palette, one fixed colour per family in every figure; F-4 in grey.",
            "- Colours: Okabe-Ito palette, one fixed colour per family in every figure; F-4 in grey.\n"
            "- Order (m1): the Part A tables list the families in numeric order (F-4 after F-1); the figures use "
            "shallow motor-drilled (F-7, F-9) | deep rotary-steerable | F-4.")
    e1_take = f"**Takeaway:** {take['E1']}"
    a = sub(a, e1_take,
            e1_take + "\n\n"
            f"**Decision (Q1, IR 3.6.3; M5):** no variable is excluded. The six drilling variables are at most "
            f"{miss_max:.1f} % missing in any family; their few gaps are filled only by the median imputer inside "
            "the model pipeline, fitted on the training rows (MODELLING_SPEC s.3). Mud density is kept and filled by "
            "rule M (PLAN rule M; `data_v3/base/DATASET_CARD.md` s.4-5), flagged by `mud_imputed`; E9 shows the "
            "result.\n\n"
            "![Figure E9](../results_v3/eda/E9_mud_density_rule_m.png)\n\n"
            f"*Figure E9. {caps['E9']}*\n\n"
            "**Takeaway:** " + re.search(r"\*\*Rule M:\*\* (.+)", card_a).group(1).strip())
    a = sub(a, "the median number of raw samples that fall into one 1 m bin.",
            "the median number of raw samples that fall into one 1 m bin. Remaining difference (m10): a "
            "high-resolution stream enters each bin as the median of several samples, a 1 m stream as a single "
            "sample, so binned values of high-resolution wells are smoother; this is the remaining resolution "
            "difference between families that could bias a LOWO comparison (IR 3.6.3 Q2).")
    a = sub(a, f"**Takeaway:** {take['E3']}",
            f"**Takeaway:** {take['E3']}\n\nPooled selection medians of the predictors (the dashed lines of E3; m15): "
            f"{pm}.")
    a = sub(a, "Unit errors (label conversion) are not anomalies and are not listed.",
            "Unit errors (label conversion) are not anomalies and are not listed: the unit-consistency checks (IR "
            "3.2.3, m11) were done before cleaning in the DDR cross-check (`data_v3/base/DDR_CROSSCHECK_base.md`, "
            "corrections `data_v3/base/DATA_CORRECTIONS.md`; hook load `data_v3/DDR_CROSSCHECK_v3.md`).")
    a = sub(a, "(limitation recorded in PROJECT_STATUS.md)", "(limitation: observation 5 and Limitations)")
    a = sub(a, "## 2. Relationships\n",
            "## 2. Relationships\n\nQuestion (m2): which predictors relate to ROP, and does a pooled relation hold "
            "inside the families?\n")
    a = sub(a, "## 3. Cross-well distribution shift (IR 1.4)", "## 3. Cross-well distribution shift (IR 3.6.3 Q3)")
    n_lo, n_hi = int(n_by_fam.min()), int(n_by_fam.max())
    a = sub(a, "and D >= 0.5. F-4 vs the 8 selection families is shown last",
            f"and D >= 0.5 (m6: effect sizes instead of hypothesis tests for the IR's 'significantly different', "
            f"because with {n_lo}-{n_hi} dependent 1 m bins per family almost every difference would be "
            "'significant'). F-4 vs the 8 selection families is shown last")
    a = sub(a, "(F-7, F-9; 210-915 m)", f"(F-7, F-9; kept bins {s_lo}-{s_hi} m)")
    a = sub(a, "families (1086-2616 m)", f"families (kept bins {d_lo}-{d_hi} m)")
    plain = " and ".join(f"{s[0]:.1f}-{s[-1]:.1f} m ({len(s)} values)" for s in spans)  # source text (post-audit)
    a = sub(a, f"(> 200 m/h: {plain}, genuine fast drilling)", f"(> 200 m/h: {span_txt}, genuine fast drilling)")
    assert f"{100 * n_cap / n_rop4:.1f} % of F-4 ROP values" in a
    # Part A numbers re-asserted on the final text
    n_a = F.check_against_report(S, a)
    n_e9, _ = F.check_frozen(fz, df, S, card_a, a)

    # ---- Part B: from "Variables and units" to its Limitations (merged below)
    gen_b = re.search(r"Generated by `scripts_v3/10_eda_v3.py`.*\n", b_src).group(0)
    b = section(b_src, "Variables and units:", "## Limitations")
    b = sub(b, "](../../results_v3/eda/", "](../results_v3/eda/", 5)
    lim_b = [l_ for l_ in section(b_src, "## Limitations", "## Files").splitlines()
             if l_.startswith("- ") and not l_.startswith("- Statistics")]
    n_b = V.verify(b, d3)
    ab3 = d3[d3["incl_before_first_station"] == 1]  # FINAL_AUDIT MAJOR-1 counts, computed from the dataset
    ab_m = float((ab3["incl_station_md"] - ab3["depth_m"]).max())
    f4d = d3[d3["locked_test"]]
    n_f4e = int(((f4d["incl_before_first_station"] == 1) & (f4d["depth_m"] < f4d["depth_m"].min() + 150)).sum())
    assert int(f4d["mud_imputed"].sum()) == len(f4d)

    # ---- header, deviations, limitations, files, review items
    L = [f"# EDA REPORT v3 - Volve 17.5 in section, all variables (IR 3.6.3)\n", MARK + "\n",
         f"Generated by `scripts_v3/10c_eda_report_v3.py` on {dt.datetime.now():%Y-%m-%d %H:%M} from two "
         "script-generated parts, without hand edits: **Part A** (base variables ROP, WOB, RPM, torque, SPP, flow, mud "
         "density; figures E1-E9) from `data_v3/base/EDA_REPORT.md` (`b10_eda.py`) with the figures and captions of "
         "`b10b_eda_figures.py`; **Part B** (new variables hook load, inclination and the engineered features; "
         "figures E10-E14) from `data_v3/eda_parts/EDA_PART_B_v3.md` (`10_eda_v3.py`). Numbers re-asserted against "
         f"the data in this run: Part A {n_a} + E9 {n_e9}, Part B {n_b}; the numbers added below are computed here. "
         f"Inputs: `data_v3/base/clean/volve_17_5_clean_base.csv` (MD5 `{F.DATASET_MD5}`), "
         f"`data_v3/base/volve_17_5_rop_base.csv` (MD5 `{F.FROZEN_MD5}`), `data_v3/volve_17_5_rop_v3.csv` (MD5 "
         f"`{C.V3_DATASET_MD5}`). Library versions: {vers}. One command for the whole EDA (M7): `{COMMAND}`. "
         "Figure list: `results_v3/eda/FIGURE_LIST.md`.\n",
         "## Deviations from the IR (EDA_REVIEW C1, C2, M6, m8, m9, m11)\n",
         "| # | Topic | IR | This study and reason |", "|---|---|---|---|",
         f"| 1 | Families (C1) | 10 well families, 9 for nested LOWO + F-4 locked (IR 3.6.1) | The {n_wb} eligible "
         f"wellbores of IR 1.5.2 form {n_fam} families, because the IR's own sidetrack rule (3.6.1) puts "
         + "; ".join(f"the sidetrack {', '.join(w[1:])} into family {f} with {w[0]}" for f, w in multi.items()) +
         f": {len(sel_fams)} selection families + F-4. Effect: nested LOWO has n = {len(sel_fams)} outer folds, not 9 "
         "(`CLEANING_REPORT_v3.md` s.3, `DATASET_CARD_v3.md` s.2). |",
         "| 2 | ROP (m9) | computed from depth and time measurements (Table 6) | the on-bottom log ROP channel, as "
         "recorded and cross-checked against the DDR (`data_v3/base/DDR_CROSSCHECK_base.md`) |",
         "| 3 | Depth (m8) | not in Table 6; an input of the application (IR 3.5.1, survey IR 3.4.3) | `depth_m` is "
         "the first model feature (V3_SPEC s.4), so the application asks for the same input |",
         "| 4 | Hook load, inclination (C2) | predictors (Table 6; inclination 'where sufficiently available') | "
         "included in v3 with coverage evidence (`docs/evidence/EXTRA_FEATURES_COVERAGE.md`, V3_SPEC s.3a-3b); "
         "Part B |",
         "| 5 | Engineered features (M6) | 'Engineered Feature Set' (IR 3.2.3 Sprint 1) | delivered in v3: "
         "`wob_x_rpm`, `rotary_power_kW`, `hydraulic_power_kW` (V3_SPEC s.3c); Part B |",
         "| 6 | RPM | rotational speed at the surface | bit RPM: surface + motor RPM in the motor wells F-4, F-7, F-9 "
         "(`data_v3/base/DATA_CORRECTIONS.md` s.1) |",
         "| 7 | Order of work | explore the raw data, mark out-of-range values, then clean (IR 3.6.3) | cleaning "
         "(PLAN 1.5) before the EDA; Q1 and Q2 also at the raw level; Q4 counts from the cleaning reports |",
         "| 8 | Q3 'significantly different' | comparison of mean / std / IQR | plus effect sizes (SMD, KS D) with a "
         "declared rule instead of tests (Part A s.3, m6) |",
         "| 9 | Unit checks (m11) | listed under EDA (IR 3.2.3) | done before cleaning in the DDR cross-check "
         "(Part A Q4) |",
         "| 10 | F-4 in the EDA | locked post-hoc stress test | profiled descriptively only; no decision is taken on "
         "it (G8) |",
         "| 11 | Hole size (MINOR-2) | predictor, fixed at 17.5 in (Table 6) | not a feature: constant over the section "
         "(V3_SPEC s.4; MODELLING_SPEC s.1; PLAN 2.1) |",
         f"| 12 | Chronological safety (IR 1.4.3; FINAL_AUDIT MAJOR-1) | adaptation uses only an early, chronologically "
         f"bounded segment | adaptation uses only early-segment ROP. Two inputs can carry information recorded deeper in "
         f"the same well: inclination is forward-filled from DDR survey stations, and {len(ab3)} bins ({n_f4e} of them "
         f"in F-4's early segment) take a value from a station up to {ab_m:.1f} m deeper; mud density is filled by rule "
         f"M ({int(d3['mud_imputed'].sum())} bins; all of F-4 is the constant DDR value). The chronological-safety claim "
         "therefore holds for the ROP target, not fully for these two inputs. |", "",
         "# Part A - base variables (ROP, WOB, RPM, torque, SPP, flow, mud density; E1-E9)\n", a,
         "# Part B - new variables (hook load, inclination, engineered features; E10-E14)\n", gen_b, b.rstrip() + "\n",
         "## Limitations\n",
         "- Statistics are over the cleaned 1 m bins (base cleaning order, `data_v3/base/CLEANING_REPORT.md`); "
         "raw-level information is in Q1/Q2 only.",
         "- Mud density is described before the rule-M fill in Part A Q1/Q3; the model uses the filled values (E9, "
         "`mud_imputed`).",
         "- RPM is bit RPM; in the motor wells it is not comparable with surface RPM.",
         f"- F-9 covers its section only to the end of its log ({C.LOG_END_MD['15/9-F-9']:g} m).",
         f"- F-4: {n_cap} of {n_rop4} ROP values ({100 * n_cap / n_rop4:.1f} %) above the 200 m/h cap are removed "
         f"({span_txt}), so the F-4 test excludes its fastest intervals.",
         *lim_b,
         "- Full lists: `data_v3/base/DATASET_CARD.md` s.6 and `data_v3/DATASET_CARD_v3.md` s.4.", "",
         "## Files\n", "| Figure | PNG | PDF |", "|---|---|---|"]
    figs = {}
    for p in sorted(C.RESULTS3.joinpath("eda").glob("E*.png"), key=lambda p: int(p.stem[1:].split("_")[0])):
        figs[p.stem.split("_")[0]] = p
        assert p.with_suffix(".pdf").exists()
        L.append(f"| {p.stem.split('_')[0]} | `results_v3/eda/{p.name}` | `results_v3/eda/{p.with_suffix('.pdf').name}` |")
    assert list(figs) == [f"E{i}" for i in range(1, 15)]
    L += ["", "## EDA_REVIEW items (`docs/evidence/EDA_REVIEW.md`)\n", "| Item | Where / status |", "|---|---|",
          "| C1 family count | Deviations row 1 |", "| C2 hook load, inclination | resolved in v3 (Part B; Deviations row 4) |",
          "| M1 captions | Part A captions = the figures shown (b10b captions) |", "| M2 E9 | Part A Q1, after E1 |",
          "| M3 stale figure paths | all links point to `results_v3/eda/` |", "| M4 F-4 > 200 m/h spans | observation 5 "
          "and Limitations (computed) |", "| M5 Q1 decision | Part A Q1 'Decision' |",
          "| M6 engineered features | delivered (Part B; Deviations row 5) |",
          "| M7 reproducible EDA | one command and library versions in the header; the report is script-built |",
          "| m1 order, m2 question, m3 IR citation, m4 E6 caveat, m6 effect sizes, m7 depth ranges, m8 depth, m9 ROP, "
          "m10 smoothing, m11 unit checks, m13 rule-M reference, m15 E3 medians | applied (Part A / Deviations) |",
          "| m5 limitations | Limitations section |", "| m12 F-10 yellow edge | not applied (optional; figures unchanged) |",
          "| m14 eda_v2.zip | not applicable (no such file) |", "| m15 E6 matrices | not printed (optional); E6 cells "
          "come from the same code |"]
    txt = "\n".join(L) + "\n"
    # the final text still passes every check (Part A and Part B substrings unchanged after assembly)
    assert a in txt and b.rstrip() in txt
    OUT.write_text(txt, encoding="utf-8")

    # ---- one FIGURE_LIST for E1-E14
    take_a = dict(take, E9=re.search(r"\*\*Rule M:\*\* (.+)", card_a).group(1).strip())  # as b10b
    caps_b = {m.group(1): m.group(2) for m in re.finditer(r"\*Figure (E1[0-4])\. (.*?)\*", b)}
    take_b = {k: "" for k in caps_b}
    m = re.search(r"!\[Figure E11\].*?\*\*Takeaway:\*\* (.*?)\n", b, re.S)
    take_b["E11"] = m.group(1)
    esc = lambda s: s.replace("|", "\\|")  # noqa: E731
    FL = ["# FIGURE LIST - EDA figures E1-E14 (data_v3/EDA_REPORT_v3.md)\n", MARK + "\n",
          f"Generated by `scripts_v3/10c_eda_report_v3.py`. E1-E9 (Part A, base variables) by `b10b_eda_figures.py`, "
          "E10-E14 (Part B, new variables) by `10_eda_v3.py`. PNG 300 dpi + vector PDF, 16 cm wide, fonts >= 9 pt; "
          "family order shallow motor-drilled (F-7, F-9) | deep rotary-steerable | F-4 (locked test). "
          f"Numbers asserted: Part A {n_a} + E9 {n_e9}, Part B {n_b}. Library versions: {vers}. Command: `{COMMAND}`.\n",
          "| Figure | PNG | PDF | Caption | Takeaway |", "|---|---|---|---|---|"]
    for k, p in figs.items():
        cap = caps.get(k) or caps_b[k]
        tk = take_a.get(k, take_b.get(k, ""))
        FL.append(f"| {k} | `results_v3/eda/{p.name}` | `results_v3/eda/{p.with_suffix('.pdf').name}` | {esc(cap)} | "
                  f"{esc(tk)} |")
    FL += ["", "## Notes\n", f"- **E5 design choice.** {F.E5_CHOICE}",
           "- E1-E3 show mud density before the rule-M fill; E9 shows it after the fill.",
           "- F-4 is grey and hatched wherever it is a filled area; elsewhere it is labelled 'F-4 (locked test)'.",
           "- E1-E9 are written by `b10b_eda_figures.py`, E10-E14 by `10_eda_v3.py`; this list is built by "
           "`10c_eda_report_v3.py`.", ""]
    LIST.write_text("\n".join(FL), encoding="utf-8")
    print(f"wrote {OUT} (Part A {n_a} + E9 {n_e9}, Part B {n_b} numbers asserted) and {LIST} ({len(figs)} figures)")


if __name__ == "__main__":
    main()
