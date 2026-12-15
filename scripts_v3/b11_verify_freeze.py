"""Step 1.7: rule M (mud density fill), independent verification and freeze.
a) apply PLAN rule M to data_v3/base/clean/volve_17_5_clean_base.csv (MD5 checked) and add mud_imputed;
b) independent checks, each PASS/FAIL with numbers (incl. a bin-level DDR re-check with the 07 method,
   compared with the DATA_CORRECTIONS.md AFTER ratios);
c) only if every check passes: write data_v3/base/volve_17_5_rop_base.csv and data_v3/base/DATASET_CARD.md.
If a check fails nothing is written; the verification table is printed either way."""
import collections
import csv
import datetime as dt
import hashlib
import importlib
import math
import re
import sys

import pandas as pd

sys.dont_write_bytecode = True
import config_v3 as C  # noqa: E402

X = importlib.import_module("b07_ddr_crosscheck")

CLEAN = C.DATA / "clean" / "volve_17_5_clean_base.csv"
CLEAN_MD5 = "88caa60ae917e94fce75f38676c10c77"
CLEANING = C.DATA / "CLEANING_REPORT.md"
CORRECTIONS = C.DATA / "DATA_CORRECTIONS.md"
FROZEN = C.DATA / "volve_17_5_rop_base.csv"
CARD = C.DATA / "DATASET_CARD.md"
VARS = list(C.TARGET_UNITS)
COLUMNS = ["wellbore", "family", "depth_m"] + VARS + ["mud_imputed", "locked_test"]
DISPLACEMENT = re.compile(r"displac\w*[^.]{0,80}?\bto\s+(?:[\d,.]+\s*m3\s+)?(\d+[.,]\d+)\s*sg", re.I)
RATIO_TOL = 0.15  # bin-level vs AFTER ratio: agree if within +/-15 % (relative) and same verdict
# Check 9 differences explained (per-interval diagnosis of the 2026-10-20 run; accepted by the user under
# PLAN 1.7 "DDR cross-check all OK or explained"). Freezing is allowed only if the differing cells are
# exactly these; any other difference stops the freeze.
EXPLAINED = {
    ("15/9-F-1", "wob"): "Same data; at 2438-2602 m the median of the 1 m bin medians is higher than the median "
                         "of the raw samples (0.72 -> 0.76), crossing the 0.75 threshold with n = 3 intervals.",
    ("15/9-F-7", "torque"): "Interval 215-266 m dropped: its 7 raw values (torque 0.01 kN.m, RPM 0) were removed "
                            "by the on-bottom filter; at 280-307 m off-bottom and below-range (negative) torque "
                            "values were removed (interval ratio 0.49 -> 0.69). Verdict unchanged (SUSPECT).",
    ("15/9-F-9", "rpm"): "The 2 m interval 227-229 m has only 2 one-metre bins, below the 07 minimum of 3 values, "
                         "so the ratio is the median of 2 intervals instead of 3. Verdict unchanged (SUSPECT).",
    ("15/9-F-9", "torque"): "Same cause as F-9 rpm (227-229 m interval dropped, n 3 -> 2), plus the 515-652 m "
                            "interval ratio 1.41 -> 1.53 after cleaning; the median of 2 intervals (1.30, 1.53) "
                            "is 1.41, crossing the 1.33 threshold.",
    ("15/9-F-9", "spp"): "Same cause as F-9 rpm (227-229 m interval dropped, n 3 -> 2); 0.75 -> 0.88.",
}
EXPLAINED_RESULT = ("FAIL vs +/-15 % - all 5 differences explained (cleaning removed off-bottom values / "
                    "n <= 3 intervals; none is a unit or data error)")


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def md_table(path, heading, idx=0):
    sec = re.split(r"\n## ", path.read_text(encoding="utf-8").split(heading, 1)[1], maxsplit=1)[0]
    tables, cur = [], []
    for line in sec.splitlines() + [""]:
        if line.startswith("|"):
            cur.append([c.strip().strip("*").strip() for c in line.strip().strip("|").split("|")])
        elif cur:
            tables.append([dict(zip(cur[0], r)) for r in cur[2:]])
            cur = []
    return tables[idx]


# ------------------------------------------------------------------ rule M
def rule_m_b(wb, items):
    """M(b): DDR fluid density while drilling the 17.5 in section, excluding the displacement mud named
    at section TD. Returns (value, evidence dict); STOP if not exactly one value remains."""
    acts = list(csv.DictReader(open(C.DDR_OUT / "activities.csv", encoding="utf-8")))
    first = min(float(a["mdDiaHoleStart"]) for a in acts if a["wellbore"] == wb and a["mdDiaHoleStart"])
    run = [a for a in acts if a["wellbore"] == wb and a["mdDiaHoleStart"] and float(a["mdDiaHoleStart"]) == first]
    its = [i for i in items if i["wellbore"] == wb]
    d0 = min(i["start"][:10] for i in its)
    d1 = max((i["end"] or i["start"])[:10] for i in its)
    disp = []
    for a in run:
        if d0 <= a["start"][:10] <= d1:
            for m in DISPLACEMENT.finditer(a["comment"]):
                disp.append((a["start"][:16], float(m.group(1).replace(",", ".")),
                             re.sub(r"\s+", " ", a["comment"][max(0, m.start() - 10):m.end() + 25]).strip()))
    files = {a["report_file"] for a in run}
    samples = [f for f in csv.DictReader(open(C.DDR_OUT / "fluids.csv", encoding="utf-8"))
               if f["wellbore"] == wb and f["report_file"] in files and d0 <= f["dTim"][:10] <= d1]
    excl = {round(v, 3) for _, v, _ in disp}
    kept = sorted({round(float(f["density"]), 3) for f in samples} - excl)
    ev = dict(dates=(d0, d1), samples=sorted(samples, key=lambda f: f["dTim"]), displacement=disp,
              excluded=sorted(excl), remaining=kept)
    if len(kept) != 1:
        sys.exit(f"STOP (rule M(b)): {wb}: {len(kept)} densities remain after excluding the displacement mud "
                 f"{sorted(excl)}: {kept}. Ask the user.")
    return kept[0], ev


def apply_rule_m(df, items):
    out, mb = [], {}
    for wb, d in df.groupby("wellbore", sort=False):
        d = d.sort_values("depth_m").copy()
        measured = d["mud_density"].notna()
        if measured.any():  # M(a): forward fill in depth; leading gap takes the first measured value
            d["mud_density"] = d["mud_density"].ffill().bfill()
        else:  # M(b)
            val, ev = rule_m_b(wb, items)
            d["mud_density"] = val
            mb[wb] = (val, ev)
        d["mud_imputed"] = (~measured).astype(int)
        out.append(d)
    return pd.concat(out), mb


# ------------------------------------------------------------------ checks
def run_checks(df, mb, items, muds):
    R = []

    def add(name, ok, numbers):
        R.append(dict(check=name, result="PASS" if ok else "FAIL", numbers=numbers))

    dup = df.duplicated(["wellbore", "depth_m"]).sum()
    add("1 One row per wellbore x depth_m", dup == 0, f"{len(df)} rows, {dup} duplicates")

    bad = {v: int(((df[v] < lo) | (df[v] > hi)).sum()) for v, (lo, hi) in C.G5_RANGES.items()}
    add("2 All values inside the G5 ranges", sum(bad.values()) == 0,
        "outside: " + ", ".join(f"{v} {n}" for v, n in bad.items()))

    nonpos = {v: int((df[v].isna() | (df[v] <= 0)).sum()) for v in C.ON_BOTTOM_VARS}
    add("3 rop, wob, rpm present and > 0 in every row", sum(nonpos.values()) == 0,
        ", ".join(f"{v} missing or <= 0: {n}" for v, n in nonpos.items()))

    elig = {r["Wellbore"]: (int(r["Bins kept"]), int(r["Bins with all 6 non-null"]))
            for r in md_table(CLEANING, "## 3. PLAN 1.2 eligibility")}
    miss_rows = df[list(C.ELIGIBLE_VARS)].isna().any(axis=1).groupby(df["wellbore"]).sum()
    diffs = {wb: (int(miss_rows.get(wb, 0)), k - a6) for wb, (k, a6) in elig.items()}
    per_var = {v: int(df[v].isna().sum()) for v in C.ELIGIBLE_VARS}
    add("4 Missing drilling values equal the reported counts (CLEANING_REPORT s.3: bins kept - bins with all 6)",
        all(a == b for a, b in diffs.values()),
        "bins with a missing drilling value, found / reported: " +
        ", ".join(f"{wb.replace('15/9-', '')} {a}/{b}" for wb, (a, b) in diffs.items() if a or b) +
        "; per variable: " + ", ".join(f"{v} {n}" for v, n in per_var.items()))

    nm = int(df["mud_density"].isna().sum())
    add("5 Mud density complete after rule M", nm == 0,
        f"missing {nm}; imputed {int(df['mud_imputed'].sum())} of {len(df)} "
        f"(M(a) {int(df.loc[~df['wellbore'].isin(mb), 'mud_imputed'].sum())}, "
        f"M(b) {int(df.loc[df['wellbore'].isin(mb), 'mud_imputed'].sum())})")

    out_sec = {}
    for wb, cfg in C.WELLBORES.items():
        lo = math.floor(cfg["top_md"])
        hi = math.floor(min(cfg["bottom_md"], C.LOG_END_MD.get(wb, math.inf)))
        d = df[df["wellbore"] == wb]["depth_m"]
        out_sec[wb] = (int(((d < lo) | (d > hi)).sum()), d.min(), d.max(), lo, hi)
    add("6 Every bin inside its DDR 17.5 in section (F-9: log end)", all(v[0] == 0 for v in out_sec.values()),
        "; ".join(f"{wb.replace('15/9-', '')} {v[1]}-{v[2]} in {v[3]}-{v[4]}" for wb, v in out_sec.items()))

    fam_bad = sum(int((df.loc[df["wellbore"] == wb, "family"] != c["family"]).sum()) for wb, c in C.WELLBORES.items())
    lock_bad = int((df["locked_test"] != (df["family"] == C.LOCKED_FAMILY)).sum())
    locked = sorted(df.loc[df["locked_test"], "wellbore"].unique())
    unknown = sorted(set(df["wellbore"]) - set(C.WELLBORES))
    add("7 family and locked_test correct (only F-4 locked)", fam_bad == 0 and lock_bad == 0 and not unknown
        and locked == ["15/9-F-4"], f"family mismatches {fam_bad}, locked_test mismatches {lock_bad}, "
        f"locked wellbores {locked}, unknown wellbores {unknown}")

    cnt = df.groupby("wellbore").size()
    bc = {wb: (int(cnt.get(wb, 0)), k) for wb, (k, _) in elig.items()}
    add("8 Bin counts equal CLEANING_REPORT.md", all(a == b for a, b in bc.values()) and len(bc) == len(C.WELLBORES),
        f"total {len(df)} / {sum(k for k, _ in elig.values())}; mismatches: " +
        (", ".join(f"{wb} {a}/{b}" for wb, (a, b) in bc.items() if a != b) or "none"))

    recheck = ddr_recheck(df, items, muds)
    disagree = [r for r in recheck if not r["agree"]]
    add("9 Bin-level DDR re-check agrees with DATA_CORRECTIONS.md AFTER (same verdict, ratio within "
        f"+/-{RATIO_TOL:.0%})", not disagree,
        f"{len(recheck)} wellbore x variable cells compared; {len(recheck) - len(disagree)} agree; "
        f"{len(disagree)} differ" + (": " + "; ".join(f"{r['wb']} {r['var']} {r['after']}->{r['bin']}"
                                                         for r in disagree) if disagree else ""))
    if disagree and {(r["wb"], r["var"]) for r in disagree} == set(EXPLAINED):
        R[-1]["result"] = EXPLAINED_RESULT
        R[-1]["explained"] = True
    return R, recheck


def ddr_recheck(df, items, muds):
    """07 method on the 1 m bins (bin depth = depth_m + 0.5); mud only on measured values (mud_imputed 0)."""
    after = {(r["Wellbore"], r["Variable"]): r for r in md_table(CORRECTIONS, "## 4. Final source")}
    by_wb = collections.defaultdict(list)
    for it in items + muds:
        by_wb[it["wellbore"]].append(it)
    out = []
    for wb in C.WELLBORES:
        d = df[df["wellbore"] == wb].sort_values("depth_m")
        for var in VARS:
            dd = d if var != "mud_density" else d[d["mud_imputed"] == 0]
            dd = dd[dd[var].notna()]
            s = dict(d=list(dd["depth_m"] + 0.5), v=list(dd[var]))
            r = X.compare(s, by_wb[wb], var) if s["d"] else None
            a = after[(wb, var)]
            a_ratio = None if a["AFTER ratio"] == "-" else float(a["AFTER ratio"])
            b_ratio = None if r is None or math.isnan(r["ratio"]) else r["ratio"]
            b_verd = X.verdict(var, r)
            if a_ratio is None and b_ratio is None:
                agree = True
            elif a_ratio is None or b_ratio is None:
                agree = False
            else:
                agree = a["AFTER verdict"] == b_verd and abs(b_ratio / a_ratio - 1) <= RATIO_TOL
            out.append(dict(wb=wb, var=var, after=f"{a['AFTER ratio']} {a['AFTER verdict']} (n {a['AFTER n']})",
                            bin=f"{X.fmt(b_ratio)} {b_verd} (n {r['n'] if r else 0})", agree=agree,
                            a_ratio=a_ratio, b_ratio=b_ratio, a_verd=a["AFTER verdict"], b_verd=b_verd,
                            w25=r["w25"] if r else None))
    return out


def table(R):
    lines = ["| Check | Result | Numbers |", "|---|---|---|"]
    lines += [f"| {r['check']} | **{r['result']}** | {r['numbers']} |" for r in R]
    return "\n".join(lines)


# ------------------------------------------------------------------ main
def main():
    if md5(CLEAN) != CLEAN_MD5:
        sys.exit(f"STOP (G9): {CLEAN.name} MD5 {md5(CLEAN)} != {CLEAN_MD5}")
    df = pd.read_csv(CLEAN)
    df["locked_test"] = df["locked_test"].astype(str) == "True"
    items, _, first_run = X.ddr_items()
    muds, _ = X.mud_items(items, first_run)
    df, mb = apply_rule_m(df, items)
    R, recheck = run_checks(df, mb, items, muds)
    print(table(R))
    if any(r["result"] != "PASS" and not r.get("explained") for r in R):
        print("\nAt least one check FAILED: nothing frozen, DATASET_CARD.md not written.")
        for r in recheck:
            print(f"  {r['wb']:13} {r['var']:12} AFTER {r['after']:28} bin {r['bin']:28} {'ok' if r['agree'] else 'DIFF'}")
        sys.exit(1)
    df = df.sort_values(["wellbore", "depth_m"])[COLUMNS]
    df.to_csv(FROZEN, index=False, lineterminator="\n")
    write_card(df, mb, R, recheck)
    print(f"\nfrozen {FROZEN} rows {len(df)} MD5 {md5(FROZEN)} SHA-256 {sha256(FROZEN)}")


def write_card(df, mb, R, recheck):
    L = []
    w = L.append
    w("# DATASET CARD - base data, volve_17_5_rop_base (base variables)\n")
    w(f"Frozen by `scripts_v3/b11_verify_freeze.py` on {dt.datetime.now():%Y-%m-%d %H:%M} (PLAN step 1.7, end of "
      "Sprint 1). Volve field (Equinor open data), 17.5 in hole section, cross-well ROP prediction.\n")
    w("| File | Rows | MD5 | SHA-256 |")
    w("|---|---|---|---|")
    w(f"| `data_v3/base/{FROZEN.name}` | {len(df)} | `{md5(FROZEN)}` | `{sha256(FROZEN)}` |")
    w(f"| input `data_v3/base/clean/{CLEAN.name}` | {len(df)} | `{CLEAN_MD5}` | `{sha256(CLEAN)}` |")
    w("\nEvery later step must check the MD5 above and stop on a mismatch (G9).\n")

    w("## 1. Columns\n")
    w("| Column | Unit | Meaning |")
    w("|---|---|---|")
    desc = {
        "wellbore": ("-", "NPD wellbore name, e.g. 15/9-F-1 C"),
        "family": ("-", "well family (sidetracks with their main bore); all wellbores of a family are held out "
                        "together"),
        "depth_m": ("m MD", "1 m bin = floor(measured depth); values are the medians of the raw samples in "
                            "[depth_m, depth_m + 1)"),
        "rop": ("m/h", "rate of penetration (target), on-bottom log ROP"),
        "wob": ("t", "weight on bit (1 t = 1000 kgf = 9.80665 kN)"),
        "rpm": ("rev/min", "BIT RPM: surface RPM in rotary-steerable wells, surface + motor RPM in the motor "
                           "wells F-4, F-7, F-9"),
        "torque": ("kN.m", "surface torque"),
        "spp": ("kPa", "standpipe pressure"),
        "flow": ("L/min", "flow rate in"),
        "mud_density": ("g/cm3", "mud density in; complete after rule M (see mud_imputed)"),
        "mud_imputed": ("0/1", "1 = mud_density filled by rule M (forward fill or DDR value), 0 = measured"),
        "locked_test": ("bool", "True only for family F-4, the locked post-hoc stress test (G8): never used "
                                "for any decision"),
    }
    for c in COLUMNS:
        w(f"| `{c}` | {desc[c][0]} | {desc[c][1]} |")
    w("")

    w("## 2. Rows per wellbore\n")
    w("| Wellbore | Family | Role | Vendor | Section (m MD) | Rows (1 m bins) | depth_m range | mud_imputed rows |")
    w("|---|---|---|---|---|---|---|---|")
    for wb, cfg in C.WELLBORES.items():
        d = df[df["wellbore"] == wb]
        top, bot = cfg["top_md"], min(cfg["bottom_md"], C.LOG_END_MD.get(wb, math.inf))
        role = "locked test (G8)" if cfg["family"] == C.LOCKED_FAMILY else "selection"
        w(f"| {wb} | {cfg['family']} | {role} | {'SLB/Geoservices' if cfg['vendor'] == 'slb' else 'Baker Hughes'} | "
          f"{top:g}-{bot:g} | {len(d)} | {d['depth_m'].min()}-{d['depth_m'].max()} | {int(d['mud_imputed'].sum())} |")
    w(f"| **Total** | {df['family'].nunique()} families | 8 selection + F-4 | | | **{len(df)}** | | "
      f"{int(df['mud_imputed'].sum())} |")
    w("")

    w("## 3. Sources\n")
    w("- Logs: Volve WITSML realtime drilling data (`Volve_WITSML Realtime drilling data (2).zip`), depth-indexed "
      "logs, read in place; log per wellbore in `scripts_v3/config_v3.py` (step 1.3, `data_v3/base/EXTRACTION_REPORT.md`).")
    w("- Daily Drilling Reports (DDR, WITSML drillReport XML, `Volve_Well_technical_data (3)`): 17.5 in section "
      "limits, activity comments (drilling parameters), fluid samples, bit records (steps 1.1, 1.3; "
      "`data_v3/base/ddr/`).")
    w("- Pipeline: 01-04 raw data map -> 05/06 extraction -> 07 DDR cross-check -> 08 conversion/corrections "
      "-> 09 cleaning -> 10 EDA -> 11 rule M, verification, freeze (all in `scripts_v3/`).\n")

    w("## 4. Corrections and rules (with evidence)\n")
    w("| Item | What | Evidence |")
    w("|---|---|---|")
    rules = [
        ("G1 unit map", "one shared mnemonic/unit file `config_v3.py`; label-based conversion of every channel to "
                        "the target units (BHI SI units: m/s, N, c/s, N.m, Pa, m3/s, kg/m3)",
         "`DATA_CORRECTIONS.md` s.2 rows 1-21; `units.csv`"),
        ("G2 DDR cross-check", "every wellbore x variable compared with DDR comment values", "`DDR_CROSSCHECK_base.md`"),
        ("G3 curve choice", "best DDR-agreeing candidate per wellbore x variable", "`DDR_CROSSCHECK_base.md` s.3, "
                                                                                    "`DATA_CORRECTIONS.md` s.4"),
        ("G4 streams", "interleaved record streams detected and kept separate until the 1 m medians",
         "`DDR_CROSSCHECK_base.md` s.1"),
        ("K1", "F-15 A GS_MWTI ppg labelled g/cm3: x 1/8.345 (ratio 8.35 -> 1.00)", "`DATA_CORRECTIONS.md` s.2"),
        ("K2", "F-15 A WOB from GS_SWOB (0.95) not SWOB (0.50)", "`DATA_CORRECTIONS.md` s.2"),
        ("K3", "F-7 corrupt ROP spikes (RPM 0) removed by the on-bottom filter; ROP5 not used",
         "`DDR_CROSSCHECK_base.md` K3, `CLEANING_REPORT.md`"),
        ("K4 / flat-mud rule", "F-4 MWTI flat 1.28 and F-9 MWTI flat 1.03 placeholders emptied (then rule M(b))",
         "`DATA_CORRECTIONS.md` s.2"),
        ("K5", "F-10 drilling channels from the 12.25 in log, GS_MWTI from the 17.5 in log",
         "`DDR_CROSSCHECK_base.md` K5, `DATA_CORRECTIONS.md`"),
        ("K6", "F-9 A (2009 sidetrack) never used for F-9", "`config_v3.py`, `RED_FLAGS.md`"),
        ("K7a", "F-12 SPPA psi labelled kPa: x 6.894757 (ratio 0.17 -> 1.20)", "`DATA_CORRECTIONS.md` s.2"),
        ("K7b", "F-12 TQA kft.lbf hypothesis REJECTED (1.31 without vs 1.77 with factor): kept in kN.m",
         "`DATA_CORRECTIONS.md` s.3"),
        ("K7c", "F-11 T2 RPM outliers removed by G5 / on-bottom", "`CLEANING_REPORT.md`"),
        ("RPM definition", "rpm = bit RPM for all wells", "`DATA_CORRECTIONS.md` s.1"),
        ("1.5 cleaning", "section clip -> row-level on-bottom -> G5 ranges -> 1 m medians -> bin-level on-bottom "
                         "(PLAN order; order evidence F-10/F-12 negative WOB)", "`CLEANING_REPORT.md`"),
        ("G5 ranges", ", ".join(f"{v} {lo:g}-{hi:g}" for v, (lo, hi) in C.G5_RANGES.items()), "`config_v3.py`, "
                                                                                               "`CLEANING_REPORT.md`"),
        ("PLAN 1.2 eligibility", ">= 300 bins with all 6 drilling variables: all 10 wellbores pass",
         "`CLEANING_REPORT.md` s.3"),
        ("Rule M", "mud density fill: (a) forward fill in depth within a wellbore + leading gap = first value; "
                   "(b) DDR drilling-fluid density for wellbores without measured mud; (c) mud_imputed flag",
         "`PLAN.md` rule M; s.5 below"),
    ]
    for r in rules:
        w(f"| {r[0]} | {r[1]} | {r[2]} |")
    w("")

    w("## 5. Rule M(b) evidence per wellbore\n")
    w("Rule M(b): DDR density of the fluid used while drilling the 17.5 in section, from `fluids.csv` samples "
      "within the section drilling dates, excluding the displacement mud named in the DDR comments at section TD.\n")
    for wb, (val, ev) in mb.items():
        w(f"**{wb}: {val:g} g/cm3** (section drilling dates {ev['dates'][0]} .. {ev['dates'][1]}; excluded "
          f"displacement mud {', '.join(f'{x:g}' for x in ev['excluded'])} g/cm3)\n")
        w("| Sample time | md (m) | Location | Type | Density g/cm3 | Used |")
        w("|---|---|---|---|---|---|")
        for f in ev["samples"]:
            used = "yes" if round(float(f["density"]), 3) in ev["remaining"] else "no (displacement mud)"
            w(f"| {f['dTim'][:16]} | {f['md']} | {f['sample_location']} | {f['mud_type']} ({f['mud_class']}) | "
              f"{f['density']} | {used} |")
        w("")
        w("DDR comment text at section TD: " + "; ".join(f"[{t}] \"...{c}...\"" for t, _, c in ev["displacement"]))
        w("")
    w("Context (DDR comments while drilling): F-4 \"Pumped 30 m3 hi-vis per stand\", \"sweeps of 30 m3 hi-vis, "
      "30 m3 seawater\"; F-9 \"Pumped 10 m3 hi-vis sweep for every singel drilled\", \"30 m3 hi-vis pill followed "
      "by 30 m3 SW\": both sections were drilled with seawater and spud-mud (hi-vis) sweeps.\n")

    w("## 6. Known limitations\n")
    lim = [
        "**F-9 partial section:** the source log ends at 633.5 m (one 10,000-row chunk); the DDR section is "
        "226-919 m, so F-9 covers 226-633 m only (365 bins).",
        "**F-4 200 m/h cap:** 4.0 % of F-4 ROP values (> 200 m/h: 324.9-326.6 m (12 values) and 943.5-1077.3 m (277 values), genuine fast drilling) are removed "
        "by the pre-declared cap; the F-4 stress test excludes its fastest intervals.",
        "**Bit RPM definition:** rpm is bit RPM. In the motor wells F-4, F-7, F-9 the log records surface + motor "
        "RPM (F-9 log/DDR 'Bit RPM' 1.00, 0.99); the F-4 and F-7 DDRs do not write bit RPM, so for them it rests on "
        "the motor evidence. RPM is not comparable with surface RPM across the two well groups.",
        f"**Rule M:** {int(df['mud_imputed'].sum())} of {len(df)} mud_density values ({100 * df['mud_imputed'].mean():.1f} %) "
        "are filled, flagged by mud_imputed. F-4 and F-9 are entirely DDR values (1.03 and 1.05 g/cm3, constant "
        "over the section); F-12 is 51 % and F-10 23 % forward-filled.",
        "**F-12 torque level:** median 29.2 kN.m, x2.3 the other selection families; DDR ratio 1.31 (w25 15 %), "
        "kft.lbf rejected; kept as recorded.",
        "**WOB suspects:** DDR ratio 0.72 (F-1, n = 3), 0.70 (F-4), 0.75 (F-12); no allowed factor fits; kept as "
        "recorded. Also SUSPECT, no factor: F-7 torque 0.61, F-9 SPP 0.75 (n = 3).",
        "**Mud density as a feature:** it separates shallow (seawater/spud mud) from deep (OBM) wells; within "
        "families it is weakly related to ROP (EDA_REPORT observation 9).",
    ]
    for x in lim:
        w(f"- {x}")
    w("")

    w("## 7. Verification (step 1.7)\n")
    w(table(R))
    w("")
    w("Checks 1-8 PASS. Check 9 keeps its pre-declared criterion (same verdict and ratio within +/-15 %) and is "
      "reported as FAIL against it; PLAN 1.7 requires the DDR cross-check to be 'all OK or explained', and all "
      "5 differing cells are explained below (accepted by the user before freezing). The freeze proceeds only "
      "because the differing cells are exactly these 5.\n")
    w("| Cell | AFTER (raw rows) | Bin level | Explanation |")
    w("|---|---|---|---|")
    for r in recheck:
        if not r["agree"]:
            w(f"| {r['wb']} {r['var']} | {r['after']} | {r['bin']} | {EXPLAINED[(r['wb'], r['var'])]} |")
    w("")
    w("Full bin-level DDR re-check (07 method on the 1 m bins, bin depth = depth_m + 0.5; mud on measured "
      "values only) vs DATA_CORRECTIONS.md section 4 AFTER (raw rows):\n")
    w("| Wellbore | Variable | AFTER ratio verdict (n) | Bin-level ratio verdict (n) | Relative difference | Agree |")
    w("|---|---|---|---|---|---|")
    for r in recheck:
        rel = (f"{100 * (r['b_ratio'] / r['a_ratio'] - 1):+.1f} %" if r["a_ratio"] and r["b_ratio"] else "-")
        w(f"| {r['wb']} | {r['var']} | {r['after']} | {r['bin']} | {rel} | {'yes' if r['agree'] else '**no**'} |")
    w("")
    CARD.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
