"""Step 1.4b: label-based unit conversion + the DDR-evidenced corrections only.
Per wellbore x variable the source is the best candidate of DDR_CROSSCHECK_base.md section 3 (G3),
except K5 (F-10 drilling channels from the 12.25 in log, PLAN K5). Corrections: K1, K2, K5, K7a and
the flat-mud rule; nothing else. Rows of different streams stay separate rows; NOT section-clipped,
NOT range-filtered, NOT binned (step 1.5). Streams, DDR parsing and the cross-check method are
imported from b07_ddr_crosscheck.py (one implementation).
Writes data_v3/base/converted/<wellbore>.csv and data_v3/base/DATA_CORRECTIONS.md."""
import collections
import csv
import datetime as dt
import hashlib
import importlib
import re
import statistics as st
import sys

sys.dont_write_bytecode = True
import config_v3 as C  # noqa: E402

X = importlib.import_module("b07_ddr_crosscheck")

CONVERTED = C.DATA / "converted"
OUT = C.DATA / "DATA_CORRECTIONS.md"
CROSSCHECK = C.DATA / "DDR_CROSSCHECK_base.md"
VARS = X.VARS
EXCLUDED_LABELS = ("empty", "coincident", "unassigned")

# Corrections on top of the label-based conversion (factor from config_v3.ALLOWED_CORRECTIONS only)
CORRECTIONS = [
    dict(issue="K1", wellbore="15/9-F-15 A", variable="mud_density", mnemonics=("GS_MWTI", "GS_MDOA"),
         allowed="ppg->g/cm3", evidence="DDR_CROSSCHECK_base K1: ratio 8.35 -> 1.00, w25 100 %"),
    dict(issue="K7a", wellbore="15/9-F-12", variable="spp", mnemonics=("SPPA",),
         allowed="psi->kPa", evidence="DDR_CROSSCHECK_base K7: ratio 0.17 -> 1.20, w25 100 %"),
]
K5_WELLBORE, K5_DRILL_LOG = "15/9-F-10", "12.25 log"
NOT_APPLIED = [
    ("K7b", "15/9-F-12", "torque", "TQA", "REJECTED by DDR: ratio 1.31 without vs 1.77 with kft.lbf->kN.m "
     "(w25 15 % -> 0 %); kept in kN.m as labelled"),
    ("SUSPECT", "15/9-F-1", "wob", "WOB_AVG", "ratio 0.72, n = 3 only; kN->t gives 0.07; no allowed factor works"),
    ("SUSPECT", "15/9-F-4", "wob", "SWOB", "ratio 0.70 (n = 6); kN->t gives 0.07; no allowed factor works"),
    ("SUSPECT", "15/9-F-12", "wob", "SWOB", "ratio 0.75 (n = 21); kN->t gives 0.08; no allowed factor works"),
    ("SUSPECT", "15/9-F-7", "torque", "TQA", "ratio 0.61 (n = 8); kft.lbf->kN.m gives 0.83 but w25 only 25 %: "
     "weak evidence, not applied"),
    ("SUSPECT", "15/9-F-9", "spp", "SPPA", "ratio 0.75 (n = 3); psi->kPa gives 5.16, bar->kPa 74.8; no allowed "
     "factor works"),
    ("K3", "15/9-F-7", "rop", "ROP / ROP5", "not a unit issue: corrupt values (ROP5 ~190-290 m/h at 210-310 m, "
     "ROP up to 7059 m/h at 210-225 m) are removed by the G5 range filter in step 1.5 (ROP 0-200 m/h)"),
    ("K7c", "15/9-F-11 T2", "rpm", "SURF_RPM", "not a unit issue (ratio 1.00): 8 values > 210 rev/min up to "
     "2.7e6 and 3 negative are removed by the G5 range filter in step 1.5 (RPM 0-300 rev/min)"),
    ("RPM SUSPECT", "15/9-F-4, F-7, F-9", "rpm", "RPM", "log RPM is bit RPM (mud motor, PART 0); no factor; the "
     "feature is defined as bit RPM (section 1)"),
]


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def check_inputs():
    """G9: every input must have the MD5 recorded in EXTRACTION_REPORT.md section 5."""
    txt = C.EXTRACTION_REPORT.read_text(encoding="utf-8")
    rec = dict(re.findall(r"\| `([^`]+)` \| \d+ \| `[0-9a-f]{64}` \| `([0-9a-f]{32})` \|", txt))
    files = sorted(C.EXTRACTED.glob("*.csv")) + [C.DDR_OUT / "activities.csv", C.DDR_OUT / "fluids.csv"]
    out = []
    for p in files:
        key = p.relative_to(C.DATA).as_posix()
        if rec.get(key) != md5(p):
            sys.exit(f"STOP (G9): {key} MD5 {md5(p)} differs from EXTRACTION_REPORT ({rec.get(key)})")
        out.append((key, rec[key]))
    return out


def best_from_crosscheck():
    """DDR_CROSSCHECK_base.md section 3 -> {(wellbore, var): (log short, mnemonic, stream) or None}."""
    txt = CROSSCHECK.read_text(encoding="utf-8")
    sec = txt.split("## 3. Summary")[1].split("\n## 4.")[0]
    best = {}
    for line in sec.splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) < 9 or cells[0] not in C.WELLBORES:
            continue
        m = re.fullmatch(r"(\S+) \[(\w+)\](?: \((.+ log)\))?", cells[2])
        best[(cells[0], cells[1])] = (m.group(3) or "log", m.group(1), m.group(2)) if m else None
        best[(cells[0], cells[1], "row")] = cells
    return best


def label_rows(rows, cands, names):
    """Stream label per row with the stream signatures found by 07 inside the section (same rules)."""
    majors = list(names)
    out = []
    for r in rows:
        s = frozenset(m for m in cands if r[m] != "")
        if not s:
            out.append("empty")
        elif s in names:
            out.append(names[s])
        else:
            sup = [m for m in majors if s <= m]
            sub = [m for m in majors if m <= s]
            out.append(names[sup[0]] if len(sup) == 1 else "coincident" if len(sub) >= 2 else "unassigned")
    return out


def main():
    inputs = check_inputs()
    units = X.load_units()
    items, _, first_run = X.ddr_items()
    muds, _ = X.mud_items(items, first_run)
    by_wb = collections.defaultdict(list)
    for it in items + muds:
        by_wb[it["wellbore"]].append(it)
    logs, series07 = X.load_logs(units)
    best = best_from_crosscheck()

    # source per wellbore x variable
    src, src_note = {}, {}
    for wb in C.WELLBORES:
        for var in VARS:
            b = best.get((wb, var))
            if b is None:  # NO DATA in the cross-check: use the only candidate, if there is exactly one
                cands = [c for c in series07 if c[0] == wb and c[1] == var]
                cs = sorted({k for c in cands for k in series07[c]})
                if len(cs) != 1:
                    sys.exit(f"STOP: {wb} {var} has no best candidate and {len(cs)} candidates")
                b = cs[0]
                src_note[(wb, var)] = "only candidate; no DDR reference (NO DATA in cross-check)"
            if wb == K5_WELLBORE and var != "mud_density" and b[0] != K5_DRILL_LOG:
                src_note[(wb, var)] = (f"K5: section 3 picked {X.cand_name(b)}; taken from the 12.25 log "
                                       "(identical values at common depths, more rows)")
                b = (K5_DRILL_LOG, b[1], b[2])
            src[(wb, var)] = b

    # convert
    CONVERTED.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    out_files, after_series, flat = [], {}, {}
    for wb, cfg in C.WELLBORES.items():
        rows_out = []
        for lg in [l_ for l_ in logs if l_["wellbore"] == wb]:
            path = C.extracted_csv(wb, lg["log"])
            rows = list(csv.DictReader(open(path, encoding="utf-8")))
            labels = label_rows(rows, lg["cands"], lg["names"]) if lg["vendor"] == "slb" else ["all"] * len(rows)
            sec_labels = [lab for r, lab in zip(rows, labels) if cfg["top_md"] <= float(r["depth_md"]) <= cfg["bottom_md"]]
            if sec_labels != lg["labels"]:
                sys.exit(f"STOP: stream labels differ from 07 for {wb} {lg['log']}")
            used = {var: s for var, s in ((v, src[(wb, v)]) for v in VARS) if s[0] == lg["short"]}
            for r, lab in zip(rows, labels):
                if lab in EXCLUDED_LABELS:
                    stats[(wb, f"rows excluded ({lab})")] += 1
                    continue
                row = {"depth_md": r["depth_md"], "log": lg["short"], "stream": lab}
                anyv = False
                for var in VARS:
                    s = used.get(var)
                    row[var], row[f"{var}_src"] = "", ""
                    if not s or s[2] != lab or r.get(s[1], "") == "":
                        continue
                    try:
                        v = float(r[s[1]])
                    except ValueError:
                        stats[(wb, f"{var} non-numeric -> empty")] += 1
                        continue
                    f = C.UNIT_LABEL_FACTOR[var][units[(wb, lg["log"], s[1])]]
                    for k in CORRECTIONS:
                        if k["wellbore"] == wb and k["variable"] == var and s[1] in k["mnemonics"]:
                            f *= C.ALLOWED_CORRECTIONS[k["allowed"]]["factor"]
                            stats[(wb, var, k["issue"])] += 1
                    row[var] = repr(v * f)
                    row[f"{var}_src"] = f"{s[1]}[{s[2]}]" + (f"({s[0]})" if s[0] != "log" else "")
                    anyv = True
                if anyv:
                    rows_out.append(row)
        # flat-mud rule: one distinct value inside the section -> placeholder -> empty
        sec_mud = {float(r["mud_density"]) for r in rows_out
                   if r["mud_density"] != "" and cfg["top_md"] <= float(r["depth_md"]) <= cfg["bottom_md"]}
        flat[wb] = (len(sec_mud), sorted(sec_mud)[:1])
        if len(sec_mud) == 1:
            for r in rows_out:
                if r["mud_density"] != "":
                    stats[(wb, "mud_density", "flat")] += 1
                    r["mud_density"], r["mud_density_src"] = "", "flat placeholder -> empty"
            rows_out = [r for r in rows_out if any(r[v] != "" for v in VARS)]
        rows_out.sort(key=lambda r: (float(r["depth_md"]), r["log"], r["stream"]))
        p = CONVERTED / f"{C.safe_name(wb)}.csv"
        fields = ["depth_md", "log", "stream"] + [x for v in VARS for x in (v, f"{v}_src")]
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows_out)
        out_files.append((p, len(rows_out)))
        for var in VARS:  # AFTER series, read back from the written file, section rows only (as in 07)
            pts = sorted((float(r["depth_md"]), float(r[var])) for r in csv.DictReader(open(p, encoding="utf-8"))
                         if r[var] != "" and cfg["top_md"] <= float(r["depth_md"]) <= cfg["bottom_md"])
            after_series[(wb, var)] = dict(d=[a for a, _ in pts], v=[b for _, b in pts], n_all=sum(
                1 for r in rows_out if r[var] != ""))
        print(f"{wb:13} rows {len(rows_out):6} -> {p.name}")

    write_report(inputs, src, src_note, series07, by_wb, after_series, stats, flat, out_files, best)


def res07(series07, by_wb, wb, var, c, factor=1.0):
    s = series07.get((wb, var), {}).get(c)
    return X.compare(s, by_wb[wb], var, factor) if s else None


def rf(r):
    return (f"{X.fmt(r['ratio'])} / {r['w25']:.0f} %" if r else "- / -")


def write_report(inputs, src, src_note, series07, by_wb, after, stats, flat, out_files, best):
    after_res = {k: X.compare(s, by_wb[k[0]], k[1]) if s["d"] else None for k, s in after.items()}
    L = []
    w = L.append
    w("# DATA CORRECTIONS - step 1.4b\n")
    w(f"Generated by `scripts_v3/b08_convert_correct.py` on {dt.datetime.now():%Y-%m-%d %H:%M}. Evidence: "
      "`data_v3/base/DDR_CROSSCHECK_base.md` (step 1.4a). Output: `data_v3/base/converted/<wellbore>.csv`, in target units "
      "(" + ", ".join(f"{v} {u}" for v, u in C.TARGET_UNITS.items()) + "). NOT section-clipped (rows of the "
      f"1.3 extraction window, section +/- {C.WINDOW_M:g} m), NOT range-filtered, NOT binned: that is step 1.5. "
      "Rows of different streams stay separate rows (`log`, `stream` columns); stream rows labelled "
      "coincident/unassigned/empty by the 07 stream rules are not written.\n")
    w("Ratio log/DDR and w25 (% of DDR intervals with the log median within +/-25 % of the DDR midpoint) are "
      "computed with the 07 method (`b07_ddr_crosscheck.compare`, same DDR intervals and mud samples). BEFORE = "
      "extracted channel with label-based conversion only (for the label-conversion rows: the raw value); "
      "AFTER = recomputed from the written converted file (section rows).\n")

    # 1. RPM definition
    w("## 1. RPM definition (PART 0)\n")
    w("Drive type of the 17.5 in BHA per wellbore, from `data_v3/base/ddr/activities.csv` comments and "
      "`data_v3/base/ddr/bits.csv` (text as written, <= 150 characters):\n")
    w("| Wellbore | Deep / top-hole | Drive while drilling 17.5 in | Evidence |")
    w("|---|---|---|---|")
    for wb, depth, drive, ev in PART0:
        w(f"| {wb} | {depth} | {drive} | {ev} |")
    w("")
    w("'PDM' in F-1 C, F-14 and F-15 A comments is rig equipment ('Changed head on PDM', 'service on PDM and "
      "HTS' during rig maintenance and casing runs), not a downhole motor. F-14 'xceed/motor' (2008-05-20) is "
      "the 12 1/4 in BHA, picked up after the 17.5 in BHA ('Powerdrive X5') was laid down on 2008-05-15.\n")
    f9 = bit_rpm_check(series07, by_wb)
    w("**Decision: no deep well used a motor, so the rpm feature is defined as bit RPM for all wells.** "
      "The log RPM is used as recorded: in the deep wells (rotary steerable or rotary) bit RPM = surface RPM; in "
      "the motor-driven top-hole wells F-4, F-7 and F-9 the log RPM channel already records bit RPM "
      f"(F-9: log RPM / DDR 'Bit RPM' = {f9}; log RPM / DDR string RPM = 1.39 F-4, 2.46 F-7, 2.65 F-9 in "
      "DDR_CROSSCHECK_base). No factor is applied. Limitation (PLAN 1.5): the F-4 and F-7 DDRs do not write bit "
      "RPM, so for them the bit-RPM reading rests on the motor evidence and on F-4 'Increased RPM to 140 during "
      "rotary drilling (string RPM 55)' against log medians 130-174 rev/min.\n")

    # 2. applied corrections
    w("## 2. Applied corrections\n")
    w("| # | Issue | Wellbore | Variable | Mnemonic [stream] | Factor | Rows affected | BEFORE ratio / w25 | "
      "AFTER ratio / w25 | Evidence |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    n = 0
    # label-based conversion (factor != 1)
    for wb in C.WELLBORES:
        for var in VARS:
            c = src[(wb, var)]
            s = series07.get((wb, var), {}).get(c)
            if not s or s["factor"] == 1.0:
                continue
            n += 1
            before = res07(series07, by_wb, wb, var, c, 1 / s["factor"])
            w(f"| {n} | label conversion | {wb} | {var} | {X.cand_name(c)} | {s['label']} -> "
              f"{C.TARGET_UNITS[var]} x{s['factor']:.6g} | {after[(wb, var)]['n_all']} | {rf(before)} | "
              f"{rf(after_res[(wb, var)])} | unit label in XML header (`units.csv`) |")
    for k in CORRECTIONS:
        wb, var = k["wellbore"], k["variable"]
        c = src[(wb, var)]
        f = C.ALLOWED_CORRECTIONS[k["allowed"]]["factor"]
        n += 1
        w(f"| {n} | {k['issue']} | {wb} | {var} | {X.cand_name(c)} | {k['allowed']} x{f:.6g} | "
          f"{stats[(wb, var, k['issue'])]} | {rf(res07(series07, by_wb, wb, var, c))} | "
          f"{rf(after_res[(wb, var)])} | {k['evidence']} |")
    # K2
    wb = "15/9-F-15 A"
    n += 1
    w(f"| {n} | K2 (G3 curve choice) | {wb} | wob | SWOB [HR] -> {X.cand_name(src[(wb, 'wob')])} | - | "
      f"{after[(wb, 'wob')]['n_all']} | {rf(res07(series07, by_wb, wb, 'wob', ('log', 'SWOB', 'HR')))} (SWOB) | "
      f"{rf(after_res[(wb, 'wob')])} | DDR_CROSSCHECK_base K2; GS_SWOB label t |")
    # K5
    wb = K5_WELLBORE
    for var in VARS:
        if var == "mud_density":
            continue
        c = src[(wb, var)]
        alt = ("17.5 log", c[1], c[2])
        n += 1
        w(f"| {n} | K5 | {wb} | {var} | {X.cand_name(c)} | - | {after[(wb, var)]['n_all']} | "
          f"{rf(res07(series07, by_wb, wb, var, alt))} (17.5 log) | {rf(after_res[(wb, var)])} | "
          "identical values at common depths; 12.25 log has more rows (DDR_CROSSCHECK_base K5) |")
    c = src[(wb, "mud_density")]
    n += 1
    w(f"| {n} | K5 | {wb} | mud_density | {X.cand_name(c)} | - | {after[(wb, 'mud_density')]['n_all']} | - "
      f"(empty in the 12.25 log) | {rf(after_res[(wb, 'mud_density')])} | GS_MWTI only in the 17.5 log; rows kept "
      "separate, merged by 1 m medians in 1.5 |")
    # flat mud
    for wb in C.WELLBORES:
        if flat[wb][0] == 1:
            n += 1
            c = src[(wb, "mud_density")]
            w(f"| {n} | flat-mud rule{' (K4)' if wb == '15/9-F-4' else ''} | {wb} | mud_density | "
              f"{X.cand_name(c)} | set to empty | {stats[(wb, 'mud_density', 'flat')]} | "
              f"{rf(res07(series07, by_wb, wb, 'mud_density', c))} | - (empty) | 1 distinct value "
              f"({flat[wb][1][0]:g} g/cm3) inside the section |")
    w("")
    w("Flat-mud rule applied to every wellbore the same way (distinct mud_density values inside the section, "
      "after conversion): " + ", ".join(f"{wb.replace('15/9-', '')} {flat[wb][0]}" for wb in C.WELLBORES) + ".\n")

    # 3. not applied
    w("## 3. Not applied (with reason)\n")
    w("| Item | Wellbore | Variable | Mnemonic | Reason |")
    w("|---|---|---|---|---|")
    for it in NOT_APPLIED:
        w("| " + " | ".join(it) + " |")
    w("")

    # 4. final sources
    w("## 4. Final source per wellbore x variable\n")
    w("Source = best candidate of DDR_CROSSCHECK_base section 3 (G3) unless noted. AFTER = recomputed on the "
      "converted file; values in section = non-null rows inside the DDR section.\n")
    w("| Wellbore | Variable | Source mnemonic [stream] (log) | Unit label | Total factor | Values in section | "
      "AFTER n | AFTER ratio | AFTER w25 % | AFTER verdict | Note |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    for wb in C.WELLBORES:
        for var in VARS:
            c = src[(wb, var)]
            s = series07[(wb, var)][c]
            f = s["factor"]
            for k in CORRECTIONS:
                if k["wellbore"] == wb and k["variable"] == var and c[1] in k["mnemonics"]:
                    f *= C.ALLOWED_CORRECTIONS[k["allowed"]]["factor"]
            r = after_res[(wb, var)]
            note = src_note.get((wb, var), "")
            if flat[wb][0] == 1 and var == "mud_density":
                note = (note + "; " if note else "") + "flat placeholder -> empty"
            w(f"| {wb} | {var} | {X.cand_name(c)} | {s['label']} | x{f:.6g} | {len(after[(wb, var)]['d'])} | "
              f"{r['n'] if r else 0} | {X.fmt(r['ratio']) if r else '-'} | {X.fmt(r['w25'], 0) if r else '-'} | "
              f"{X.verdict(var, r)} | {note} |")
    w("")
    w("AFTER verdicts still SUSPECT are the items of section 3 (no allowed factor / bit RPM); they are carried "
      "to 1.7 as 'explained'.\n")

    # 5. files
    w("## 5. Files (G9)\n")
    w("Inputs (MD5 checked against EXTRACTION_REPORT.md section 5; the script stops on a mismatch):\n")
    w("| Input | MD5 |")
    w("|---|---|")
    for k, m in inputs:
        w(f"| `{k}` | `{m}` |")
    w("")
    w("| Output | Rows | Excluded stream rows (coincident / unassigned / empty) | SHA-256 | MD5 |")
    w("|---|---|---|---|---|")
    for p, nrows in out_files:
        wb = next(wb for wb in C.WELLBORES if C.safe_name(wb) == p.stem)
        ex = " / ".join(str(stats[(wb, f"rows excluded ({lab})")]) for lab in EXCLUDED_LABELS[1:] + EXCLUDED_LABELS[:1])
        w(f"| `converted/{p.name}` | {nrows} | {ex} | `{hashlib.sha256(p.read_bytes()).hexdigest()}` | `{md5(p)}` |")
    other = [(k, v) for k, v in stats.items() if "non-numeric" in k[1]] if stats else []
    if other:
        w("\nNon-numeric values set to empty: " + ", ".join(f"{k[0]} {k[1]}: {v}" for k, v in other))
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT)


def bit_rpm_check(series07, by_wb):
    """F-9: log RPM median vs the DDR 'Bit RPM' written in the same interval comment."""
    s = series07[("15/9-F-9", "rpm")][("log", "RPM", "1m")]
    rat = []
    for it in by_wb["15/9-F-9"]:
        bits = [X.num(m.group(1)) for x in it.get("rpm_mentions", [])
                if (m := re.search(r"bit\s+rpm\s*(\d+)", x, re.I))]
        med, _ = X.window_median(s, it["lo_md"], it["hi_md"])
        if bits and med is not None:
            rat.append(med / st.mean(bits))
    return (f"{', '.join(f'{x:.2f}' for x in rat)} (n = {len(rat)} intervals)" if rat else "no matched interval")


# PART 0 evidence (read from data_v3/base/ddr/activities.csv and bits.csv during step 1.4b)
PART0 = [
    ("15/9-F-1", "deep", "rotary / RSS (inferred), no motor",
     "bits.csv 17.5 in: 'TBR: 543170 / Surf Revs: 717421' (bit revs < surface revs: no motor); 'Drilled and "
     "oriented ...'; 'Performed downlink.'"),
    ("15/9-F-1 C", "deep", "rotary steerable (AutoTrak)",
     "'Sent down link to autotrak.'; 'L/O MWD and autotrak on deck.'; bits.csv 'TBR: 324868 / Surface revs: "
     "476638'"),
    ("15/9-F-4", "top-hole", "mud motor (steerable)",
     "'Slided and rotated according to instructions from DD.'; 'Increased RPM to 140 during rotary drilling "
     "(string RPM 55)'"),
    ("15/9-F-7", "top-hole", "mud motor (steerable)",
     "'Slided in following intervals: 480-495m, 530-538m, 560-570m, 595-610m, 632-650m.'"),
    ("15/9-F-9", "top-hole", "mud motor",
     "'PU and MU 17 1/2\" bit, motor, 17 1/4\" stab and GWD.'; 'String RPM 80/ Bit RPM 212'"),
    ("15/9-F-10", "deep", "rotary steerable (PowerDrive)",
     "'Downlinked powerdrive prior to drilling ahead.'; 'P/U new Power Drive, made up bit.'"),
    ("15/9-F-11 T2", "deep", "rotary / RSS (inferred), no motor",
     "bits.csv 17.5 in: 'TBR: 468007 / Surface Revolutions: 682258' (bit revs < surface revs); 'Drilled and "
     "orientated 17 1/2\" hole ...'"),
    ("15/9-F-12", "deep", "rotary steerable (PowerDrive)",
     "'Made up new 17 1/2\" rock bit to Powerdrive.'; 'Cycled pumprate 3800/4500 lpm to downlink Powerdrive.'"),
    ("15/9-F-14", "deep", "rotary steerable (PowerDrive X5)",
     "'Initiated steering by dowlinking powerdrive at approx 2105 m MD.'; 'laid down SonicVison, MWD, ARC and "
     "Powerdrive X5.'"),
    ("15/9-F-15 A", "deep", "rotary steerable (PowerDrive)",
     "'Downlinked powerdrive as per DD instructions.'; 'racked back ... ARC/powerpulse/powerdrive.'"),
]


if __name__ == "__main__":
    main()
