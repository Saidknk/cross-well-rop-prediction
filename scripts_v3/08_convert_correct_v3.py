"""v3 step 5 (V3_SPEC s.3a, s.3b, s.10, deviation v3-1): unit conversion of hook load + the inclination station
list with deviation v3-1 applied.
- Conversion = scripts_v3/b08_convert_correct.py imported unchanged (same sources per variable, K-corrections,
  stream labels, exclusions, flat-mud rule); the selected hook-load channel (step 2) is added to the rows of its
  log, label-based to kN (HOOKLOAD_TO_KN), in the stream row it was recorded in. A row is kept if it has a v2
  value or a hook-load value. Hook-load values in rows that the v2 rules exclude (stream labels empty /
  coincident / unassigned) are not used and are counted.
- Regression: v3 converted restricted to the rows with a v2 value and to the v2 columns = data_v3/base/converted,
  exactly (same rows, same order, same strings); STOP otherwise.
- Inclination stations (s.3b + deviation v3-1): DDR stations of step 3 (dedup rule of s.3b); for 15/9-F-15 A the
  stations of the two named reports get the depth-matched log INCL_CONT_RT value (median within +/- 1 m);
  incl_source per station. Independent sources at each replaced station are recorded.
Writes data_v3/converted/*.csv, data_v3/ddr/inclination_stations_v3.csv, data_v3/DATA_CORRECTIONS_v3.md."""
import collections
import csv
import datetime as dt
import hashlib
import importlib
import math
import re
import statistics as st
import sys
import xml.etree.ElementTree as ET
import zipfile

sys.dont_write_bytecode = True
import config_v3 as C  # noqa: E402

M8 = importlib.import_module("b08_convert_correct")  # v2 conversion, unchanged
X = M8.X  # v2 07 helpers
S3 = importlib.import_module("06_extract_ddr_v3")  # step 3 helpers (station dedup, log channel reader)
VARS = M8.VARS


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def selected():
    return {r["wellbore"]: r for r in csv.DictReader(open(C.DATA3 / "hookload_channels.csv", encoding="utf-8"))
            if r["selected"] == "yes"}


def convert():
    M8.check_inputs()  # G9 on the v2 extracted inputs
    units = X.load_units()
    units3 = {(r["wellbore"], r["log"], r["mnemonic"]): r["unit"]
              for r in csv.DictReader(open(C.EXTRACTED3 / "units.csv", encoding="utf-8"))}
    logs, series07 = X.load_logs(units)
    best = M8.best_from_crosscheck()
    sel = selected()
    src = {}
    for wb in C.WELLBORES:  # identical source logic to v2 08 main()
        for var in VARS:
            b = best.get((wb, var))
            if b is None:
                cands = [c for c in series07 if c[0] == wb and c[1] == var]
                cs = sorted({k for c in cands for k in series07[c]})
                if len(cs) != 1:
                    sys.exit(f"STOP: {wb} {var} has no best candidate and {len(cs)} candidates")
                b = cs[0]
            if wb == M8.K5_WELLBORE and var != "mud_density" and b[0] != M8.K5_DRILL_LOG:
                b = (M8.K5_DRILL_LOG, b[1], b[2])
            src[(wb, var)] = b
    C.CONVERTED3.mkdir(parents=True, exist_ok=True)
    stats = collections.Counter()
    regress = []
    for wb, cfg in C.WELLBORES.items():
        hk = sel[wb]
        fac = C.HOOKLOAD_TO_KN[units3[(wb, hk["log"], hk["mnemonic"])]]
        rows_out = []
        for lg in [l_ for l_ in logs if l_["wellbore"] == wb]:
            rows = list(csv.DictReader(open(C.EXTRACTED3 / f"{C.safe_name(wb)}__{C.safe_name(lg['log'])}.csv",
                                            encoding="utf-8")))
            labels = M8.label_rows(rows, lg["cands"], lg["names"]) if lg["vendor"] == "slb" else ["all"] * len(rows)
            sec_labels = [lab for r, lab in zip(rows, labels) if cfg["top_md"] <= float(r["depth_md"]) <= cfg["bottom_md"]]
            if sec_labels != lg["labels"]:
                sys.exit(f"STOP: stream labels differ from v2 07 for {wb} {lg['log']}")
            used = {var: s for var, s in ((v, src[(wb, v)]) for v in VARS) if s[0] == lg["short"]}
            hook_here = lg["log"] == hk["log"]
            for r, lab in zip(rows, labels):
                hv = r.get(hk["mnemonic"], "") if hook_here else ""
                if lab in M8.EXCLUDED_LABELS:
                    if hv != "":
                        stats[(wb, f"hook_load values in excluded rows ({lab})")] += 1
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
                        continue
                    f_ = C.UNIT_LABEL_FACTOR[var][units[(wb, lg["log"], s[1])]]
                    for k in M8.CORRECTIONS:
                        if k["wellbore"] == wb and k["variable"] == var and s[1] in k["mnemonics"]:
                            f_ *= C.ALLOWED_CORRECTIONS[k["allowed"]]["factor"]
                    row[var] = repr(v * f_)
                    row[f"{var}_src"] = f"{s[1]}[{s[2]}]" + (f"({s[0]})" if s[0] != "log" else "")
                    anyv = True
                row["hook_load"], row["hook_load_src"] = "", ""
                if hv != "":
                    try:
                        row["hook_load"] = repr(float(hv) * fac)
                        row["hook_load_src"] = f"{hk['mnemonic']}[{lab}]" + (f"({lg['short']})" if lg["short"] != "log" else "")
                        stats[(wb, "hook_load values converted")] += 1
                    except ValueError:
                        stats[(wb, "hook_load non-numeric -> empty")] += 1
                if anyv or row["hook_load"] != "":
                    rows_out.append(row)
        sec_mud = {float(r["mud_density"]) for r in rows_out
                   if r["mud_density"] != "" and cfg["top_md"] <= float(r["depth_md"]) <= cfg["bottom_md"]}
        if len(sec_mud) == 1:  # flat-mud rule, unchanged
            for r in rows_out:
                if r["mud_density"] != "":
                    r["mud_density"], r["mud_density_src"] = "", "flat placeholder -> empty"
            rows_out = [r for r in rows_out if any(r[v] != "" for v in VARS) or r["hook_load"] != ""]
        rows_out.sort(key=lambda r: (float(r["depth_md"]), r["log"], r["stream"]))
        p = C.CONVERTED3 / f"{C.safe_name(wb)}.csv"
        fields = ["depth_md", "log", "stream"] + [x for v in VARS for x in (v, f"{v}_src")] + ["hook_load", "hook_load_src"]
        with open(p, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields)
            w.writeheader()
            w.writerows(rows_out)
        stats[(wb, "rows written")] = len(rows_out)
        stats[(wb, "rows with hook_load only")] = sum(1 for r in rows_out if not any(r[v] != "" for v in VARS))
        stats[(wb, "factor")] = fac
        # regression against v2
        v2 = list(csv.reader(open(C.DATA / "converted" / p.name, encoding="utf-8", newline="")))
        hdr = v2[0]
        mine = [[r[h] for h in hdr] for r in rows_out if any(r[v] != "" for v in VARS)]
        if mine != v2[1:]:
            regress.append(f"{p.name}: v2 rows/columns differ")
        print(f"{wb:13} rows {len(rows_out):6}  hook values {stats[(wb, 'hook_load values converted')]}")
    return stats, regress


# ------------------------------------------------------------------ inclination stations (deviation v3-1)
def interp(stn, x, maxgap=50.0):
    stn = sorted(stn)
    for (a, ia), (b, ib) in zip(stn, stn[1:]):
        if a <= x <= b and b - a <= maxgap:
            return ia + (ib - ia) * (x - a) / (b - a) if b > a else ia
    return None


def stations_and_corrections():
    stations = list(csv.DictReader(open(C.DDR3 / "survey_stations.csv", encoding="utf-8")))
    _, used = S3.station_table(stations)  # step-3 dedup rule, unchanged
    z = zipfile.ZipFile(C.ZIP)
    names = z.namelist()
    out, corr = [], []
    for wb, cfg in C.WELLBORES.items():
        bad = C.INCL_CORRECTED_REPORTS.get(wb, ())
        log_vals = None
        if bad:
            wbf = next(iter(cfg["logs"])).split("/log/")[0]
            ch = [c for c in S3.read_log_channels(z, names, wbf, cfg["top_md"], cfg["bottom_md"])
                  if c["mnemonic"] == "INCL_CONT_RT" and c["log_name"] == C.drilling_log(wb)]
            if len(ch) != 1 or C.INCL_TO_DEG.get(ch[0]["unit"]) is None:
                sys.exit(f"STOP: {wb}: replacement channel INCL_CONT_RT not uniquely found with a unit label")
            log_vals = [(m, v * C.INCL_TO_DEG[ch[0]["unit"]]) for m, v in ch[0]["vals"]]
        for md_, s in sorted(used[wb].items()):
            ddr = S3.f(s["incl"]) * C.INCL_TO_DEG[s["incl_uom"]]
            rec = dict(wellbore=wb, family=cfg["family"], md=f"{md_:.2f}", report_file=s["report_file"],
                       dTim=s["dTim"], ddr_incl_deg=f"{ddr:.4f}", incl_deg=f"{ddr:.4f}", incl_source="DDR")
            if s["report_file"] in bad:
                w = [v for m, v in log_vals if abs(m - md_) <= C.INCL_MATCH_WINDOW_M]
                if not w:
                    sys.exit(f"STOP: {wb} {md_}: no log value within +/- 1 m for the replacement")
                rec["incl_deg"] = f"{st.median(w):.4f}"
                rec["incl_source"] = "DDR corrected from log"
                corr.append(dict(rec, n_log=len(w)))
            out.append(rec)
    if len(corr) != 15:
        sys.exit(f"STOP: deviation v3-1 expects 15 replaced stations, found {len(corr)}")
    # independent sources at the replaced stations (record only)
    wb = "15/9-F-15 A"
    cfg = C.WELLBORES[wb]
    src_vals = collections.OrderedDict()
    folders = sorted({n.split("/")[1] + "/" + n.split("/")[2] for n in names if n.startswith(C.ZIP_PREFIX)
                      and len(n.split("/")) > 3 and "9-F-15" in n.split("/")[1]})
    for wbf in folders:
        for ch in S3.read_log_channels(z, names, wbf, cfg["top_md"], cfg["bottom_md"]):
            if ch["mnemonic"] not in ("INCL_CONT_RT", "PDINCL") or C.INCL_TO_DEG.get(ch["unit"]) is None:
                continue
            key = f"log {ch['mnemonic']} '{ch['log_name']}' ({ch['nameWellbore']})"
            vals = {}
            for c in corr:
                m = float(c["md"])
                w = [v * C.INCL_TO_DEG[ch["unit"]] for d, v in ch["vals"] if abs(d - m) <= C.INCL_MATCH_WINDOW_M]
                if w:
                    vals[c["md"]] = st.median(w)
            if vals:
                src_vals[key] = vals
        for n in names:
            if not n.startswith(f"{C.ZIP_PREFIX}{wbf}/trajectory/") or not n.endswith(".xml"):
                continue
            t = z.read(n).decode("utf-8", "replace")
            stn = []
            for x in re.findall(r"<trajectoryStation.*?</trajectoryStation>", t, re.S):
                mm = re.search(r'<md uom="m">([^<]*)</md>', x)
                ii = re.search(r'<incl uom="([^"]*)">([^<]*)</incl>', x)
                if mm and ii and ii.group(1) in C.INCL_TO_DEG:
                    stn.append((float(mm.group(1)), float(ii.group(2)) * C.INCL_TO_DEG[ii.group(1)]))
            vals = {c["md"]: interp(stn, float(c["md"])) for c in corr}
            vals = {k: v for k, v in vals.items() if v is not None}
            if vals and "plan" not in S3.tag(t, "name").lower():
                src_vals[f"trajectory '{S3.tag(t, 'name')}' ({S3.tag(t, 'nameWellbore')})"] = vals
    dst = []  # F-15 D DDR stations (17.5 in reports), nearest within +/- 15 m
    for fp in sorted(C.DDR_DIR.glob("15_9_F_15_D_*.xml")):
        for rep in ET.parse(fp).getroot().findall("w:drillReport", C.NS):
            for x in rep.findall("w:surveyStation", C.NS):
                m_, i_ = S3.f(S3.txt(x, "md")), S3.f(S3.txt(x, "incl"))
                if m_ is not None and i_ is not None and S3.uom(x, "incl") in C.INCL_TO_DEG:
                    dst.append((m_, i_ * C.INCL_TO_DEG[S3.uom(x, "incl")]))
    vals = {}
    for c in corr:
        near = [(abs(m_ - float(c["md"])), i_) for m_, i_ in dst if abs(m_ - float(c["md"])) <= 15]
        if near:
            vals[c["md"]] = min(near)[1]
    if vals:
        src_vals["DDR stations 15/9-F-15 D (nearest within +/- 15 m)"] = vals
    with open(C.DDR3 / "inclination_stations_v3.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    return out, corr, src_vals


def write_report(stats, regress, out, corr, src_vals):
    sel = selected()
    L = ["# DATA CORRECTIONS v3 - hook-load conversion and inclination deviation v3-1 (v3 step 5)\n",
         f"Generated by `scripts_v3/08_convert_correct_v3.py` on {dt.datetime.now():%Y-%m-%d %H:%M}. V3_SPEC.md MD5 "
         f"`{C.V3_SPEC_MD5}` (frozen + deviation v3-1; checked). All v2 corrections (`data_v3/base/DATA_CORRECTIONS.md`: "
         "label-based conversion, K1, K2, K5, K7a, flat-mud rule, bit RPM) are applied unchanged by importing "
         "`scripts_v3/b08_convert_correct.py`.\n",
         "## 1. Regression: v2 channels unchanged\n",
         "**PASS**: for every wellbore, `data_v3/converted` restricted to the rows that carry a v2 value and to the v2 "
         "columns equals `data_v3/base/converted` exactly (same rows, same order, same strings).\n" if not regress else
         "**FAIL - STOP**:\n" + "\n".join(f"- {x}" for x in regress) + "\n",
         "## 2. Hook load: label-based conversion to kN (V3_SPEC s.3a)\n",
         "No correction factor (s.3a); the label factor only. The value stays in the record-stream row it was "
         "recorded in (G4). Rows that the v2 rules exclude (stream label empty / coincident / unassigned, i.e. rows "
         "without any v2 channel or with mixed streams) are not used; their hook-load values are counted.\n",
         "| Wellbore | Channel | Unit label | Factor to kN | Values converted | Values in excluded rows (not used) | "
         "Rows written | of which hook-load only |", "|---|---|---|---|---|---|---|---|"]
    for wb in C.WELLBORES:
        ex = sum(v for k, v in stats.items() if k[0] == wb and "excluded rows" in str(k[1]))
        exd = "; ".join(f"{k[1].split('(')[1].rstrip(')')} {v}" for k, v in stats.items()
                        if k[0] == wb and "excluded rows" in str(k[1]))
        L.append(f"| {wb} | {sel[wb]['mnemonic']} | {sel[wb]['unit']} | {stats[(wb, 'factor')]:g} | "
                 f"{stats[(wb, 'hook_load values converted')]} | {ex}{f' ({exd})' if exd else ''} | "
                 f"{stats[(wb, 'rows written')]} | {stats[(wb, 'rows with hook_load only')]} |")
    L += ["", "## 3. Inclination - deviation v3-1 (V3_SPEC s.12): 15/9-F-15 A stations corrected from the log\n",
          "The 15 DDR stations of reports `15_9_F_15_A_2008_12_14.xml` and `15_9_F_15_A_2008_12_15.xml` (1826.8-2392.0 "
          "m) are treated as DDR entry errors; their incl is replaced by the depth-matched log `INCL_CONT_RT` "
          "(17.5in Section - MD Log, median within +/- 1 m of the station md). Station positions, the other F-15 A "
          "stations and every other wellbore are unchanged; `incl_source` = 'DDR' or 'DDR corrected from log'. "
          "Independent sources at the same md, for the record (logs: median within +/- 1 m; trajectories: linear "
          "interpolation between stations <= 50 m apart; plan trajectories excluded; F-15 D DDR: nearest station "
          "within +/- 15 m):\n"]
    keys = list(src_vals)
    L.append("| Station md (m) | Report | Original DDR incl (deg) | Replacement = log INCL_CONT_RT (deg) | n log values | " +
             " | ".join(f"S{i + 1}" for i in range(len(keys))) + " |")
    L.append("|---|---|---|---|---|" + "---|" * len(keys))
    for c in corr:
        L.append(f"| {float(c['md']):.1f} | {c['report_file']} | {float(c['ddr_incl_deg']):.2f} | {float(c['incl_deg']):.2f} | "
                 f"{c['n_log']} | " + " | ".join(f"{src_vals[k][c['md']]:.2f}" if c["md"] in src_vals[k] else "-"
                                                for k in keys) + " |")
    L += ["", "Independent sources:\n"] + [f"- S{i + 1}: {k}" for i, k in enumerate(keys)]
    n_by = collections.Counter((r["wellbore"], r["incl_source"]) for r in out)
    L += ["", "## 4. Station list used for gridding (`data_v3/ddr/inclination_stations_v3.csv`)\n",
          "| Wellbore | Stations | incl_source = DDR | incl_source = DDR corrected from log |", "|---|---|---|---|"]
    for wb in C.WELLBORES:
        L.append(f"| {wb} | {n_by[(wb, 'DDR')] + n_by[(wb, 'DDR corrected from log')]} | {n_by[(wb, 'DDR')]} | "
                 f"{n_by[(wb, 'DDR corrected from log')]} |")
    L += ["", "## 5. Files (G9)\n", "| File | Rows | MD5 |", "|---|---|---|"]
    for p in sorted(C.CONVERTED3.glob("*.csv")) + [C.DDR3 / "inclination_stations_v3.csv"]:
        n = sum(1 for _ in open(p, encoding="utf-8")) - 1
        L.append(f"| `{p.relative_to(C.DATA3).as_posix()}` | {n} | `{md5(p)}` |")
    C.DATA_CORRECTIONS3.write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    if md5(C.V3_SPEC) != C.V3_SPEC_MD5:
        sys.exit("STOP: V3_SPEC.md is not the frozen version (+ logged deviations)")
    if C.DATA_CORRECTIONS3.exists():
        sys.exit("STOP: DATA_CORRECTIONS_v3.md exists; step 5 runs once")
    stats, regress = convert()
    out, corr, src_vals = stations_and_corrections()
    write_report(stats, regress, out, corr, src_vals)
    if regress:
        sys.exit(f"STOP: regression failed {regress}")
    print("step 5 done; 15 F-15 A stations corrected; regression PASS")


if __name__ == "__main__":
    main()
