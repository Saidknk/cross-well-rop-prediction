"""Step 1.3b: extract the DDR records of the eligible wellbores (17.5 in reports only)
and write the step 1.3 extraction report.
DDR: reports whose statusInfo/diaHole == DDR_HOLE_IN, file prefix and nameWellbore
matching the wellbore. Raw text values only (no interpretation; DDR nulls such as
-999.99 kept as written). Writes data_v3/base/ddr/activities.csv, fluids.csv, bits.csv.
Report: reads data_v3/base/extracted/*.csv (script 05) and data_v3/base/COVERAGE_CHECK.md
(read-only, for the sanity check). Writes data_v3/base/EXTRACTION_REPORT.md."""
import csv
import hashlib
import re
import sys
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from datetime import datetime

sys.dont_write_bytecode = True
import config_v3 as C  # noqa: E402

W = "{" + C.NS["w"] + "}"


def local(el):
    return el.tag.replace(W, "")


def txt(el, name):
    e = el.find("w:" + name, C.NS)
    return (e.text or "").strip() if e is not None else ""


def norm_wellbore(name):
    return re.sub(r"^NO\s+", "", name.strip())


def flatten(el, prefix=""):
    """bitRecord -> {field: raw text}; nested names joined by '.', repeats joined by '|', uom as field_uom."""
    out = defaultdict(list)
    for c in el:
        k = prefix + local(c)
        if len(c):
            for kk, vv in flatten(c, k + ".").items():
                out[kk].append(vv)
        else:
            out[k].append((c.text or "").strip())
            if "uom" in c.attrib:
                out[k + "_uom"].append(c.attrib["uom"])
    return {k: "|".join(v) for k, v in out.items()}


def hours(t0, t1):
    try:
        return f"{(datetime.fromisoformat(t1) - datetime.fromisoformat(t0)).total_seconds() / 3600:.4g}"
    except ValueError:
        return ""


def extract_ddr():
    acts, fluids, bits, reports = [], [], [], []
    for wb, cfg in C.WELLBORES.items():
        pat = re.compile(re.escape(cfg["ddr_prefix"]) + r"_\d{4}_\d\d_\d\d\.xml")
        for f in sorted(C.DDR_DIR.glob(cfg["ddr_prefix"] + "_*.xml")):
            if not pat.fullmatch(f.name):
                continue
            for rep in ET.parse(f).getroot().findall("w:drillReport", C.NS):
                if norm_wellbore(txt(rep, "nameWellbore")) != wb:
                    continue
                st = rep.find("w:statusInfo", C.NS)
                try:
                    dia = float(txt(st, "diaHole")) if st is not None else None
                except ValueError:
                    dia = None
                if dia != C.DDR_HOLE_IN:
                    continue
                base = dict(wellbore=wb, report_file=f.name, report_date=txt(rep, "dTimStart")[:10])
                reports.append(dict(base, md=txt(st, "md"), mdDiaHoleStart=txt(st, "mdDiaHoleStart")))
                for a in rep.findall("w:activity", C.NS):
                    t0, t1 = txt(a, "dTimStart"), txt(a, "dTimEnd")
                    acts.append(dict(base, diaHole=txt(st, "diaHole"), mdDiaHoleStart=txt(st, "mdDiaHoleStart"),
                                     start=t0, end=t1, hours=hours(t0, t1), md=txt(a, "md"),
                                     activity_code=txt(a, "proprietaryCode"), phase=txt(a, "phase"),
                                     state=txt(a, "state"), comment=txt(a, "comments")))
                for fl in rep.findall("w:fluid", C.NS):
                    d = fl.find("w:density", C.NS)
                    fluids.append(dict(base, dTim=txt(fl, "dTim"), md=txt(fl, "md"), density=txt(fl, "density"),
                                       density_uom=d.attrib.get("uom", "") if d is not None else "",
                                       mud_type=txt(fl, "type"), mud_class=txt(fl, "mudClass"),
                                       sample_location=txt(fl, "locationSample")))
                for b in rep.findall("w:bitRecord", C.NS):
                    bits.append(dict(base, **flatten(b)))
    C.DDR_OUT.mkdir(parents=True, exist_ok=True)
    bit_fields = list(dict.fromkeys(k for b in bits for k in b))
    for name, rows, fields in (("activities.csv", acts, None), ("fluids.csv", fluids, None),
                               ("bits.csv", bits, bit_fields)):
        fields = fields or list(rows[0])
        with open(C.DDR_OUT / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, restval="")
            w.writeheader()
            w.writerows(rows)
        print(f"{name}: {len(rows)} rows")
    return dict(activities=acts, fluids=fluids, bits=bits), reports


# ---------------------------------------------------------------- report
def digests(path):
    s, m = hashlib.sha256(), hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            s.update(b)
            m.update(b)
    return s.hexdigest(), m.hexdigest()


def log_stats(path, top, bottom):
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    mn = [c for c in (rows[0].keys() if rows else []) if c in C.VARIABLE_OF]
    md = [float(r["depth_md"]) for r in rows]
    sec = [(d, r) for d, r in zip(md, rows) if top <= d <= bottom]
    nbins = int((bottom - top) // C.BIN_M) + 1
    cov = {}
    for m in mn:
        nn = [d for d, r in sec if r[m] != ""]
        cov[m] = (100.0 * len(nn) / len(sec) if sec else 0.0,
                  100.0 * len({int((d - top) // C.BIN_M) for d in nn}) / nbins, len(nn))
    times = sorted(r["time"] for _, r in sec if r.get("time"))
    odd = sum(1 for _, r in sec for m in mn if r[m] in ("-999", "-9999", "NaN", "nan"))
    return dict(rows=len(rows), md_min=min(md) if md else None, md_max=max(md) if md else None,
                sec_rows=len(sec), cov=cov, chunks_used=len({r["source_chunk"] for r in rows}),
                dup_md=sum(c - 1 for c in Counter(r["depth_md"] for r in rows).values() if c > 1),
                t_min=times[0] if times else "", t_max=times[-1] if times else "", odd_nulls=odd)


def coverage_check_tables():
    """COVERAGE_CHECK.md Table 2 {log path: {mnemonic: (rows%, bins%)}}, Table 1 {log path: [7 x (rows%, bins%)]}."""
    t1, t2, part = {}, {}, None
    for line in open(C.COVERAGE_CHECK, encoding="utf-8"):
        if line.startswith("## Table"):
            part = line.split()[2]
            continue
        if not line.startswith("| 15/9-"):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if part == "1" and cells[6].startswith("`"):
            t1[cells[6].strip("`")] = [tuple(map(float, c.split("/"))) for c in cells[13:20]]
        elif part == "2":
            d = {}
            for c in cells[8:15]:
                m = re.fullmatch(r"(\S+) (\d+)/(\d+)", c)
                if m:
                    d[m.group(1)] = (float(m.group(2)), float(m.group(3)))
            t2[cells[3].strip("`")] = d
    return t1, t2


def write_report(ddr, reports):
    VARS = list(C.MNEMONICS)
    t1, t2 = coverage_check_tables()
    L = ["# EXTRACTION REPORT - step 1.3 (raw extraction)", "",
         f"Generated by `scripts_v3/b05_extract_logs.py` + `scripts_v3/b06_extract_ddr.py` on "
         f"{datetime.now():%Y-%m-%d %H:%M}. All settings, wellbores and log paths come from `scripts_v3/config_v3.py`.",
         "",
         f"- Logs: read in place from `{C.ZIP.name}` (all chunks, sorted by chunk set/chunk). Rows kept in "
         f"[section top - {C.WINDOW_M:g} m, section bottom + {C.WINDOW_M:g} m]. Values are RAW strings: no unit "
         f"conversion, no filtering, no deduplication. `{C.LOG_NULL}` and each curve's header `nullValue` -> empty.",
         "- Section = DDR 17.5 in section from `data_v3/base/sections_17p5.csv` (inclusive). rows% = % of log rows inside "
         "the section that are non-null; bins% = % of 1 m bins of the section with >= 1 non-null value "
         "(same definitions as `b03_raw_data_map.py` / COVERAGE_CHECK.md).",
         f"- DDR: reports with `statusInfo/diaHole` = {C.DDR_HOLE_IN:g} only, raw text values (DDR nulls such as "
         "-999.99 kept as written). `hours` = dTimEnd - dTimStart.",
         "- Unit labels are as written in the XML headers (`data_v3/base/extracted/units.csv`); known label errors "
         "(K1-K7) are NOT corrected here (step 1.4).", "",
         "## 1. Extracted log files (`data_v3/base/extracted/`)", "",
         "| Wellbore | Log | File | Chunks in zip / with rows in window | Rows | Depth range m | Section m | "
         "Rows in section | Repeated depth values | Time range in section |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    names = zipfile.ZipFile(C.ZIP).namelist()
    stats = {}
    for wb, cfg in C.WELLBORES.items():
        for folder, ln in cfg["logs"].items():
            p = C.extracted_csv(wb, ln)
            s = log_stats(p, cfg["top_md"], cfg["bottom_md"])
            s["n_chunks"] = len(C.log_chunks(names, folder))
            stats[(wb, folder)] = s
            L.append(f"| {wb} | {ln} | `{p.name}` | {s['n_chunks']} / {s['chunks_used']} | {s['rows']} | "
                     f"{s['md_min']:.2f}-{s['md_max']:.2f} | {cfg['top_md']:g}-{cfg['bottom_md']:g} | "
                     f"{s['sec_rows']} | {s['dup_md']} | "
                     f"{(s['t_min'][:16] + ' .. ' + s['t_max'][:16]) if s['t_min'] else 'no time column'} |")
    L += ["", "## 2. Non-null coverage inside the section, per mnemonic (rows% / bins%)", "",
          "| Wellbore | Log | " + " | ".join(VARS) + " |", "|---|---|" + "---|" * len(VARS)]
    for wb, cfg in C.WELLBORES.items():
        for folder, ln in cfg["logs"].items():
            cov = stats[(wb, folder)]["cov"]
            cells = []
            for v in VARS:
                ms = [m for m in cov if C.VARIABLE_OF[m] == v]
                cells.append("<br>".join(f"{m} {cov[m][0]:.0f}/{cov[m][1]:.0f}" for m in ms) or "-")
            L.append(f"| {wb} | {ln} | " + " | ".join(cells) + " |")
    odd = {k: s["odd_nulls"] for k, s in stats.items() if s["odd_nulls"]}
    L += ["", "Raw values '-999', '-9999' or 'NaN' inside the sections (kept as written; script 03 counted them "
          "as null): " + (", ".join(f"{k[0]} {v}" for k, v in odd.items()) if odd else "none") + "."]

    # ---- DDR
    n01 = {r["wellbore"]: r["n_reports"] for r in csv.DictReader(open(C.DATA / "sections_17p5.csv"))}
    L += ["", "## 3. DDR tables (`data_v3/base/ddr/`, 17.5 in reports only)", "",
          "| Wellbore | 17.5 in reports | n_reports in sections_17p5.csv | Report dates | mdDiaHoleStart values | "
          "activities.csv | fluids.csv | bits.csv |",
          "|---|---|---|---|---|---|---|---|"]
    for wb in C.WELLBORES:
        rs = [r for r in reports if r["wellbore"] == wb]
        n = {k: sum(1 for r in v if r["wellbore"] == wb) for k, v in ddr.items()}
        L.append(f"| {wb} | {len(rs)} | {n01.get(wb, '-')} | "
                 f"{min(r['report_date'] for r in rs)} .. {max(r['report_date'] for r in rs)} | "
                 f"{', '.join(dict.fromkeys(r['mdDiaHoleStart'] for r in rs))} | {n['activities']} | "
                 f"{n['fluids']} | {n['bits']} |")
    L.append(f"| **total** | {len(reports)} | | | | {len(ddr['activities'])} | {len(ddr['fluids'])} | "
             f"{len(ddr['bits'])} |")
    bit_fields = [k for k in dict.fromkeys(k for b in ddr["bits"] for k in b)
                  if k not in ("wellbore", "report_file", "report_date")]
    L += ["", f"bits.csv fields ({len(bit_fields)}): " + ", ".join(f"`{k}`" for k in bit_fields) + ". "
          "A plain `bitRun` column holds bit records whose `bitRun` element is empty.", "",
          "Notes: activities.csv and fluids.csv keep `mdDiaHoleStart` / report file so that runs can be told apart "
          "in step 1.4. F-9 has two 17.5 in runs (mdDiaHoleStart 226 in 2007-12 and 919 in 2008-08); only the first "
          "is the PLAN section (226-919 m), and both are extracted raw."]

    # ---- sanity check
    L += ["", "## 4. Sanity check against COVERAGE_CHECK.md", "",
          "Table 2 lists, per log, the mnemonic chosen for each variable; compared mnemonic by mnemonic. Logs that "
          "are not in Table 2 (F-1, F-1 C, F-11 T2) are compared with Table 1 per variable, using the same pick rule "
          "as script 03 (highest bins%, then rows%, then mnemonic name; GS_MDOA was not a script-03 candidate). "
          "Match = equal after rounding to whole %.", "",
          "| Wellbore | Log | Source | Compared | Matches | Differences (mine vs COVERAGE_CHECK, rows%/bins%) |",
          "|---|---|---|---|---|---|"]
    for wb, cfg in C.WELLBORES.items():
        for folder, ln in cfg["logs"].items():
            cov = stats[(wb, folder)]["cov"]
            r0 = lambda x: tuple(round(v) for v in x)  # noqa: E731
            diffs, n = [], 0
            if folder in t2:
                src = "Table 2"
                for m, ref in t2[folder].items():
                    n += 1
                    mine = r0(cov[m][:2]) if m in cov else None
                    if mine != r0(ref):
                        diffs.append(f"{m} {mine} vs {r0(ref)}")
            elif folder in t1:
                src = "Table 1"
                for v, ref in zip(VARS, t1[folder]):
                    ms = [m for m in cov if C.VARIABLE_OF[m] == v and m != "GS_MDOA"]
                    best = max(ms, key=lambda m: (cov[m][1], cov[m][0], m)) if ms else None
                    n += 1
                    mine = r0(cov[best][:2]) if best else None
                    if mine != r0(ref):
                        diffs.append(f"{v} ({best}) {mine} vs {r0(ref)}")
            else:
                src = "not in COVERAGE_CHECK"
            L.append(f"| {wb} | {ln} | {src} | {n} | {n - len(diffs)} | {'; '.join(diffs) or 'none'} |")

    # ---- hashes
    L += ["", "## 5. Output files: SHA-256 (and MD5, G9)", "", "| File | Rows | SHA-256 | MD5 |", "|---|---|---|---|"]
    outs = sorted(C.EXTRACTED.glob("*.csv")) + sorted(C.DDR_OUT.glob("*.csv"))
    for p in outs:
        with open(p, encoding="utf-8", newline="") as fh:
            nrows = sum(1 for _ in csv.reader(fh)) - 1
        sha, md5 = digests(p)
        L.append(f"| `{p.relative_to(C.DATA).as_posix()}` | {nrows} | `{sha}` | `{md5}` |")
    C.EXTRACTION_REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("report ->", C.EXTRACTION_REPORT)


def main():
    ddr, reports = extract_ddr()
    write_report(ddr, reports)


if __name__ == "__main__":
    main()
