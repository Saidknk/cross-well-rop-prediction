"""v3 step 2 (V3_SPEC s.3a, s.10): extract the chosen WITSML depth logs again, now with the hook-load candidates,
and apply the pre-declared hook-load channel rule.
- Extraction = scripts_v3/b05_extract_logs.py logic unchanged (same logs, chunks, window, null rules); candidates =
  v2 candidates + HOOKLOAD_CANDIDATES (appended, so the v2 column order is kept). Output: data_v3/extracted/.
- Regression (G10/G9): every v2 extracted CSV must be byte-identical, cell by cell, to the v3 CSV restricted to the
  v2 columns; STOP otherwise. units.csv rows of the v2 mnemonics must be identical.
- s.3a channel rule on the extracted data (before cleaning), per wellbore, in the log that supplies the other
  drilling channels: first candidate in priority order with a convertible unit label and >= 80 % non-null 1 m bins
  of the used section; else the labelled candidate with the highest coverage; no labelled candidate -> STOP.
Writes data_v3/extracted/*.csv, data_v3/hookload_channels.csv and data_v3/HOOKLOAD_CHANNELS_v3.md."""
import csv
import datetime as dt
import hashlib
import math
import re
import sys
import zipfile

sys.dont_write_bytecode = True
import config_v3 as C  # noqa: E402

ISO = re.compile(r"^\d{4}-\d\d-\d\dT")
CANDIDATES = C.CANDIDATES + [m for m in C.HOOKLOAD_CANDIDATES if m not in C.CANDIDATES]
EXPECTED = {"15/9-F-1": "HKLD_AVG", "15/9-F-1 C": "HKLD_AVG", "15/9-F-11 T2": "HKLD_AVG", "15/9-F-4": "HKLD",
            "15/9-F-7": "HKLD", "15/9-F-9": "HKLD", "15/9-F-10": "HKLD", "15/9-F-14": "HKLD", "15/9-F-15 A": "HKLD",
            "15/9-F-12": "THKD"}  # V3_SPEC s.3a expected result (to be confirmed here)


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def out_csv(wb, log_name):
    return C.EXTRACTED3 / f"{C.safe_name(wb)}__{C.safe_name(log_name)}.csv"


# ---------------- extraction: identical to scripts_v3/b05_extract_logs.py except candidates and output folder
def tag(h, name):
    m = re.search(rf"<{name}(?:\s[^>]*)?>(.*?)</{name}>", h, re.S)
    return m.group(1).strip() if m else ""


def read_chunk(z, path):
    d = z.read(path).decode("utf-8", "replace")
    head = d.split("<logData>")[0]
    info, order = {}, []
    for c in re.findall(r"<logCurveInfo.*?</logCurveInfo>", head, re.S):
        mn = tag(c, "mnemonic")
        info[mn] = dict(unit=tag(c, "unit"), null=tag(c, "nullValue"),
                        desc=re.sub(r"\s+", " ", tag(c, "curveDescription")))
        ci = tag(c, "columnIndex")
        order.append((int(ci) if ci.isdigit() else len(order) + 1, mn))
    ml = tag(d, "mnemonicList")
    cols = ml.split(",") if ml else [mn for _, mn in sorted(order)]
    ul = tag(d, "unitList")
    if ul:
        for mn, u in zip(cols, ul.split(",")):
            info.setdefault(mn, dict(unit=u, null="", desc=""))
            info[mn]["unit"] = info[mn]["unit"] or u
    rows = [r.split(",") for r in re.findall(r"<data>(.*?)</data>", d, re.S)]
    return dict(name=tag(head, "name"), index_type=tag(head, "indexType"), cols=cols, info=info, rows=rows)


def time_col(cols, rows):
    for m in C.TIME_MNEMONICS:
        if m in cols:
            return cols.index(m)
    if rows:
        return next((i for i, v in enumerate(rows[0][1:], 1) if ISO.match(v.strip())), None)
    return None


def extract(z, names, wellbore, folder, expected_name, top, bottom):
    chunks = C.log_chunks(names, folder)
    if not chunks:
        sys.exit(f"STOP: no chunks for {folder}")
    lo, hi = top - C.WINDOW_M, bottom + C.WINDOW_M
    parsed = []
    for p in chunks:
        ch = read_chunk(z, p)
        if ch["index_type"] != "measured depth" or ch["name"] != expected_name:
            sys.exit(f"STOP: {p}: indexType '{ch['index_type']}', name '{ch['name']}' (expected '{expected_name}')")
        parsed.append((p, ch))
    found = [m for m in CANDIDATES if any(m in ch["cols"] for _, ch in parsed)]
    has_time = any(time_col(ch["cols"], ch["rows"]) is not None for _, ch in parsed)
    out_rows, bad_depth, units = [], 0, {}
    for p, ch in parsed:
        cols, info = ch["cols"], ch["info"]
        idx = {m: cols.index(m) for m in found if m in cols}
        ti = time_col(cols, ch["rows"])
        chunk_id = p[len(C.ZIP_PREFIX + folder) + 1:]
        for m in [cols[0]] + ([cols[ti]] if ti is not None else []) + list(idx):
            i = info.get(m, dict(unit="", desc=""))
            units.setdefault(m, []).append((i["unit"], i["desc"]))
        for r in ch["rows"]:
            try:
                md = float(r[0])
            except (ValueError, IndexError):
                bad_depth += 1
                continue
            if not (lo <= md <= hi):
                continue
            row = {"depth_md": r[0].strip()}
            if has_time:
                row["time"] = r[ti].strip() if ti is not None and ti < len(r) else ""
            for m in found:
                v = r[idx[m]].strip() if m in idx and idx[m] < len(r) else ""
                if v == C.LOG_NULL or (info.get(m) and v == info[m]["null"]):
                    v = ""
                row[m] = v
            row["source_chunk"] = chunk_id
            out_rows.append(row)
    out = out_csv(wellbore, expected_name)
    fields = ["depth_md"] + (["time"] if has_time else []) + found + ["source_chunk"]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    print(f"{wellbore:13} {expected_name[:45]:45} chunks {len(chunks)}  rows {len(out_rows):7}  bad depth {bad_depth}")
    urows = []
    for m, us in units.items():
        role = "depth index" if m == parsed[0][1]["cols"][0] else (
            C.VARIABLE_OF.get(m) or ("hook_load" if m in C.HOOKLOAD_CANDIDATES else "time"))
        distinct = sorted({u for u, _ in us})
        urows.append(dict(wellbore=wellbore, log=expected_name, log_folder=folder, mnemonic=m, variable=role,
                          unit=us[0][0], curveDescription=us[0][1], chunks_with_curve=len(us),
                          unit_differs_between_chunks="|".join(distinct) if len(distinct) > 1 else ""))
    return urows


# ---------------- regression against v2
def regression():
    bad = []
    for p2 in sorted(C.EXTRACTED.glob("*.csv")):
        p3 = C.EXTRACTED3 / p2.name
        if not p3.exists():
            bad.append(f"{p2.name}: missing in v3")
            continue
        r2 = list(csv.reader(open(p2, encoding="utf-8", newline="")))
        r3 = list(csv.DictReader(open(p3, encoding="utf-8", newline="")))
        if p2.name == "units.csv":
            v3 = {tuple(r.values()) for r in r3}
            hdr = r2[0]
            missing = [row for row in r2[1:] if tuple(row) not in v3]
            if missing or list(r3[0].keys()) != hdr:
                bad.append(f"units.csv: {len(missing)} v2 rows not identical in v3")
            continue
        hdr = r2[0]
        if len(r2) - 1 != len(r3):
            bad.append(f"{p2.name}: rows v2 {len(r2) - 1} vs v3 {len(r3)}")
            continue
        diff = sum(1 for a, b in zip(r2[1:], r3) if a != [b[h] for h in hdr])
        if diff:
            bad.append(f"{p2.name}: {diff} rows differ in the v2 columns")
    return bad


def check_drilling_log():
    """K5 check: the log named in DRILLING_LOG really supplies rop in data_v3/base/converted."""
    for wb in C.DRILLING_LOG:
        rows = list(csv.DictReader(open(C.DATA / "converted" / f"{C.safe_name(wb)}.csv", encoding="utf-8")))
        logs = {r["log"] for r in rows if r["rop"] != ""}
        expect = next(k for k, v in {"12.25 log": "12.25 in. Section - MD Log"}.items() if v == C.DRILLING_LOG[wb])
        if logs != {expect}:
            sys.exit(f"STOP: {wb}: rop comes from {logs} in data_v3/base/converted, not '{expect}'")


# ---------------- s.3a channel rule
def channel_rule():
    units = {(r["wellbore"], r["log"], r["mnemonic"]): r
             for r in csv.DictReader(open(C.EXTRACTED3 / "units.csv", encoding="utf-8"))}
    out, stop = [], []
    for wb, cfg in C.WELLBORES.items():
        log = C.drilling_log(wb)
        rows = list(csv.DictReader(open(out_csv(wb, log), encoding="utf-8")))
        top, ub, bot = cfg["top_md"], C.used_bottom(wb), cfg["bottom_md"]
        n_used = math.floor(ub) - math.floor(top) + 1
        n_ddr = math.floor(bot) - math.floor(top) + 1
        prio = C.HOOKLOAD_PRIORITY[cfg["vendor"]]
        cands = []
        for rank, m in enumerate(prio, 1):
            u = units.get((wb, log, m))
            if u is None:
                cands.append(dict(wellbore=wb, log=log, rank=rank, mnemonic=m, present="no"))
                continue
            vals = [(float(r["depth_md"]), r[m]) for r in rows if r.get(m, "") != ""]
            bins_used = {math.floor(d) for d, _ in vals if top <= d <= ub}
            bins_ddr = {math.floor(d) for d, _ in vals if top <= d <= bot}
            ds = sorted({round(d, 3) for d, _ in vals if top <= d <= ub})
            steps = sorted(b - a for a, b in zip(ds, ds[1:]))
            unit = u["unit"]
            labelled = unit in C.HOOKLOAD_TO_KN and not u["unit_differs_between_chunks"]
            sec = [float(v) * C.HOOKLOAD_TO_KN[unit] for d, v in vals if top <= d <= ub] if labelled else []
            sec.sort()
            cands.append(dict(wellbore=wb, log=log, rank=rank, mnemonic=m, present="yes", unit=unit,
                              unit_differs=u["unit_differs_between_chunks"], description=u["curveDescription"],
                              labelled="yes" if labelled else "no",
                              step_m=f"{steps[len(steps) // 2]:.3f}" if steps else "",
                              bins_used=len(bins_used), bins_used_pct=f"{100 * len(bins_used) / n_used:.1f}",
                              bins_ddr_pct=f"{100 * len(bins_ddr) / n_ddr:.1f}",
                              median_kN=f"{sec[len(sec) // 2]:.1f}" if sec else ""))
        ok = [c for c in cands if c.get("labelled") == "yes"]
        first = next((c for c in ok if float(c["bins_used_pct"]) >= C.HOOKLOAD_MIN_COVERAGE), None)
        if first:
            chosen, reason = first, f"first in priority order with a unit label and >= {C.HOOKLOAD_MIN_COVERAGE:g} %"
        elif ok:
            chosen = max(ok, key=lambda c: float(c["bins_used_pct"]))
            reason = f"none >= {C.HOOKLOAD_MIN_COVERAGE:g} %: labelled candidate with the highest coverage"
        else:
            chosen, reason = None, "no labelled candidate"
            stop.append(wb)
        for c in cands:
            c["selected"] = "yes" if c is chosen else ""
            c["reason"] = reason if c is chosen else ""
            c["expected"] = EXPECTED[wb]
        out += cands
    return out, stop


def write_report(rows, stop, reg_bad, extracted_md5):
    by = {}
    for r in rows:
        by.setdefault(r["wellbore"], []).append(r)
    L = ["# HOOK-LOAD CHANNELS v3 - V3_SPEC s.3a channel rule (v3 step 2)\n",
         f"Generated by `scripts_v3/05_extract_logs_v3.py` on {dt.datetime.now():%Y-%m-%d %H:%M}. V3_SPEC.md MD5 "
         f"`{C.V3_SPEC_MD5}` (checked). Extraction = the v2 extraction logic (same chosen logs, chunks, window, null "
         "rules) with the hook-load candidates added; output `data_v3/extracted/`.\n",
         "## 1. Regression: v2 channels unchanged\n",
         ("**PASS**: every `data_v3/base/extracted` CSV equals the v3 CSV restricted to the v2 columns, cell by cell "
          "(same rows, same order); every v2 row of `units.csv` is present unchanged in the v3 `units.csv`.\n")
         if not reg_bad else "**FAIL - STOP**:\n" + "\n".join(f"- {b}" for b in reg_bad) + "\n",
         "## 2. Rule (V3_SPEC s.3a, fixed before this step)\n",
         "Per wellbore, in the log that supplies the other drilling channels (the chosen v2 log; F-10: the 12.25 in "
         "log, K5, checked against `data_v3/base/converted`), candidates in priority order BHI `HKLD_AVG` / SLB `HKLD` -> "
         "`GS_HKLD` -> `THKD`. Selected = the first with a convertible unit label (kkgf, t, tonne, N, kN; no "
         "unit change between chunks) and >= 80 % non-null 1 m bins of the used section (F-9: 226-633.536 m); "
         "else the labelled candidate with the highest coverage; no labelled candidate -> STOP. Coverage on the "
         "extracted data before cleaning. `HKLD_MIN` / `HKLD_MAX`, time-indexed logs and unlabelled channels are "
         "never used. Median = over the used section, converted label-based to kN (report only).\n",
         "## 3. Selected channel per wellbore\n",
         "| Wellbore | Family | Log | Selected | Unit label | Step (m) | Bins % used section | Bins % DDR section "
         "| Median (kN) | Expected (V3_SPEC) | Matches | Reason |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for wb in C.WELLBORES:
        s = next((r for r in by[wb] if r["selected"]), None)
        fam = C.WELLBORES[wb]["family"] + (" (locked test)" if C.WELLBORES[wb]["family"] == C.LOCKED_FAMILY else "")
        if s:
            L.append(f"| {wb} | {fam} | {s['log']} | **{s['mnemonic']}** | {s['unit']} | {s['step_m']} | "
                     f"{s['bins_used_pct']} | {s['bins_ddr_pct']} | {s['median_kN']} | {s['expected']} | "
                     f"{'yes' if s['mnemonic'] == s['expected'] else '**NO**'} | {s['reason']} |")
        else:
            L.append(f"| {wb} | {fam} | {by[wb][0]['log']} | **none - STOP** | | | | | | {by[wb][0]['expected']} | | "
                     "no labelled candidate |")
    L += ["", "## 4. Every candidate examined\n",
          "| Wellbore | Rank | Mnemonic | Present | Unit label | Unit differs between chunks | Description | Labelled "
          "| Step (m) | Bins used section | Bins % used section | Bins % DDR section | Median (kN) | Selected |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['wellbore']} | {r['rank']} | {r['mnemonic']} | {r['present']} | {r.get('unit', '')} | "
                 f"{r.get('unit_differs', '')} | {r.get('description', '')} | {r.get('labelled', '')} | "
                 f"{r.get('step_m', '')} | {r.get('bins_used', '')} | {r.get('bins_used_pct', '')} | "
                 f"{r.get('bins_ddr_pct', '')} | {r.get('median_kN', '')} | {r['selected']} |")
    L += ["", "## 5. Notes\n",
          "- Step = median depth step of the non-null values (0.152 m = high-resolution stream, 1.0 m = 1 m stream, "
          "0.3 m = BHI); the streams merge in the 1 m medians at cleaning (G4), as for the v2 channels.",
          "- Hook load is not converted, cleaned or DDR-checked here: conversion is step 5, the G5 range 0-5000 kN "
          "step 6, the DDR cross-check step 4 (V3_SPEC s.10).",
          "- STOP status: " + ("none." if not stop and not reg_bad else f"**STOP** ({', '.join(stop + reg_bad)})."),
          "", "## 6. Files (G9)\n", "| File | MD5 |", "|---|---|"]
    L += [f"| `data_v3/extracted/{n}` | `{h}` |" for n, h in extracted_md5]
    (C.DATA3 / "HOOKLOAD_CHANNELS_v3.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    if md5(C.V3_SPEC) != C.V3_SPEC_MD5:
        sys.exit("STOP: V3_SPEC.md is not the frozen version")
    if any(C.EXTRACTED3.glob("*.csv")):
        sys.exit("STOP: data_v3/extracted is not empty; step 2 runs once")
    C.EXTRACTED3.mkdir(parents=True, exist_ok=True)
    check_drilling_log()
    z = zipfile.ZipFile(C.ZIP)
    names = z.namelist()
    units = []
    for wb, cfg in C.WELLBORES.items():
        for folder, log_name in cfg["logs"].items():
            units += extract(z, names, wb, folder, log_name, cfg["top_md"], cfg["bottom_md"])
    with open(C.EXTRACTED3 / "units.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(units[0]))
        w.writeheader()
        w.writerows(units)
    reg_bad = regression()
    rows, stop = channel_rule()
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(C.DATA3 / "hookload_channels.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows)
    extracted_md5 = [(p.name, md5(p)) for p in sorted(C.EXTRACTED3.glob("*.csv"))]
    write_report(rows, stop, reg_bad, extracted_md5)
    if reg_bad or stop:
        sys.exit(f"STOP: regression {reg_bad}; no labelled hook-load channel for {stop}")
    print("step 2 done: regression PASS; channels selected for all", len(C.WELLBORES), "wellbores")


if __name__ == "__main__":
    main()
