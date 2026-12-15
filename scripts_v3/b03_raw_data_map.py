"""Step 2b (read-only): for every DDR wellbore with a 17.5 in section, scan all
depth-indexed WITSML logs of the same well family that overlap the section and
compute per-variable coverage inside the section.
Inputs: data_v3/base/sections_17p5.csv (01), data_v3/base/witsml_depth_chunks.csv (02).
Writes data_v3/base/raw_data_map.csv (one row per wellbore x log)."""
import csv
import re
import statistics
import zipfile
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path

ROOT = __import__("config_v3").RAW_ROOT  # raw zip
ZIP = ROOT / "Volve_WITSML Realtime drilling data (2).zip"
OUT = __import__("config_v3").DATA

# variable -> candidate mnemonics (SLB, Geoservices, Baker Hughes)
VARS = {
    "ROP": ["ROP", "ROP5", "GS_ROP", "ROP_AVG"],
    "WOB": ["SWOB", "GS_SWOB", "WOB_AVG"],
    "RPM": ["RPM", "GS_RPM", "SURF_RPM"],
    "TORQUE": ["TQA", "GS_TQA", "TORQUE_AVG"],
    "SPP": ["SPPA", "GS_SPPA", "PUMP_AVG"],
    "FLOW": ["TFLO", "GS_TFLO", "FLOWIN"],
    "MUD_DENSITY": ["MWTI", "GS_MWTI", "MWIN"],
}
SLB = {"ROP", "ROP5", "GS_ROP", "SWOB", "GS_SWOB", "RPM", "GS_RPM", "TQA", "GS_TQA",
       "SPPA", "GS_SPPA", "TFLO", "GS_TFLO", "MWTI", "GS_MWTI"}
BHI = {"ROP_AVG", "WOB_AVG", "SURF_RPM", "TORQUE_AVG", "PUMP_AVG", "FLOWIN", "MWIN"}
BIN_M = 1.0  # depth bin for coverage: % of 1 m bins in the section holding >= 1 value
AVAILABLE_BIN_PCT = 80.0  # a variable counts as available if its bin coverage >= this
USABLE_MIN_VARS = 6  # wellbore usable if best log has ROP plus >= this many of 7 available
NULLS = {"", "-999.25", "-999", "-9999", "NaN", "nan"}
ISO = re.compile(r"^\d{4}-\d\d-\d\dT")
DRILLING_LIKE = re.compile(r"ROP|WOB|RPM|TORQ|TQ|SPP|STP|FLOW|FLW|MW|DENS", re.I)
# SLB-era WITSML wellbore names ('... - Main Wellbore') are shifted against the DDR in
# the F-15 family; matched on hole-section depths (DDR statusInfo vs WITSML log ranges):
#   WITSML F-15S : 12.25in 1339-2431, 8.5in 0-4090  = DDR F-15   (12.25 1381-2539, 8.5 -4090)
#   WITSML F-15  : 17.5in 1178-2591,  8.5in -4065   = DDR F-15 A (17.5 1381-2591, 8.5 -4095)
#   WITSML F-15A : 12.25in 2472-2920, 8.5in -3233   = DDR F-15 C (12.25 2575-2920, 8.5 -3232)
SLB_ALIAS = {"15/9-F-15 S": "15/9-F-15", "15/9-F-15": "15/9-F-15 A", "15/9-F-15 A": "15/9-F-15 C"}
SECTION_IN_NAME = re.compile(r"(\d+(?:[.,]\d+)?(?:\s+\d/\d)?)\s*(?:in(?![a-z])|inch)", re.I)


def norm_wellbore(name):
    """'NO 15/9-F-1 C' -> '15/9-F-1 C'; '15/9-F-15A - Main Wellbore' -> '15/9-F-15 A'."""
    n = re.sub(r"^NO\s+", "", name.strip())
    n = re.sub(r"\s*-\s*Main Wellbore$", "", n)
    return re.sub(r"(F-\d+)\s*([A-Z]\w*)$", r"\1 \2", n)


def ddr_wellbore(raw):
    """WITSML nameWellbore -> DDR wellbore name (applies SLB_ALIAS to SLB-era names)."""
    wb = norm_wellbore(raw)
    return SLB_ALIAS.get(wb, wb) if raw.strip().endswith("Main Wellbore") else wb


def section_of(log_name):
    """Hole size named in the log name ('17 1/2in Section' -> 17.5), else None."""
    m = SECTION_IN_NAME.search(log_name)
    if not m:
        return None
    t = m.group(1).replace(",", ".")
    if "/" in t:
        whole, frac = t.split()
        a, b = frac.split("/")
        return float(whole) + float(a) / float(b)
    return float(t)


def family(wb):
    m = re.match(r"15/9-(F-\d+|\d+)", wb)
    return m.group(1) if m else wb


def tag(h, name):
    m = re.search(rf"<{name}(?:\s[^>]*)?>(.*?)</{name}>", h, re.S)
    return m.group(1).strip() if m else ""


def read_chunk(z, path):
    d = z.read(path).decode("utf-8", "replace")
    head = d.split("<logData>")[0]
    units, nullv, order = {}, {}, []
    for c in re.findall(r"<logCurveInfo.*?</logCurveInfo>", head, re.S):
        mn = tag(c, "mnemonic")
        units[mn] = tag(c, "unit")
        nullv[mn] = tag(c, "nullValue")
        ci = tag(c, "columnIndex")
        order.append((int(ci) if ci.isdigit() else len(order) + 1, mn))
    ml = tag(d, "mnemonicList")
    cols = ml.split(",") if ml else [mn for _, mn in sorted(order)]
    ul = tag(d, "unitList")
    if ul:
        for mn, u in zip(cols, ul.split(",")):
            units.setdefault(mn, u)
    rows = [r.split(",") for r in re.findall(r"<data>(.*?)</data>", d, re.S)]
    return cols, units, nullv, rows


def scan_log(z, paths, top, bottom):
    """Stats of one log (all chunks) restricted to [top, bottom] m MD."""
    depth, vals, times, units, allcols = [], defaultdict(list), [], {}, []
    bins = defaultdict(set)
    for p in paths:
        cols, u, nullv, rows = read_chunk(z, p)
        units.update(u)
        allcols += [c for c in cols if c not in allcols]
        tcol = next((i for i, v in enumerate(rows[0][1:], 1) if ISO.match(v)), None) if rows else None
        want = {m: cols.index(m) for ms in VARS.values() for m in ms if m in cols}
        for r in rows:
            try:
                md = float(r[0])
            except (ValueError, IndexError):
                continue
            if not (top <= md <= bottom):
                continue
            depth.append(md)
            if tcol is not None and tcol < len(r) and ISO.match(r[tcol]):
                times.append(r[tcol][:10])
            for m, i in want.items():
                v = r[i].strip() if i < len(r) else ""
                ok = not (v in NULLS or v == nullv.get(m))
                vals[m].append(ok)
                if ok:
                    bins[m].add(int((md - top) // BIN_M))
    nbins = int((bottom - top) // BIN_M) + 1
    res = {"n_rows": len(depth), "units": units, "allcols": allcols}
    if depth:
        ds = sorted(set(depth))
        steps = [b - a for a, b in zip(ds, ds[1:])]
        res.update(md_min=min(depth), md_max=max(depth),
                   step=round(statistics.median(steps), 4) if steps else None,
                   t_min=min(times) if times else "", t_max=max(times) if times else "",
                   pct={m: 100.0 * sum(f) / len(depth) for m, f in vals.items()},
                   binpct={m: 100.0 * len(b) / nbins for m, b in bins.items()},
                   rowbinpct=100.0 * len({int((d - top) // BIN_M) for d in depth}) / nbins)
    return res


def vendor_of(cols):
    s, b = len(cols & SLB), len(cols & BHI)
    return "mixed" if s and b else "SLB/Geoservices" if s else "Baker Hughes" if b else "unknown"


def overlaps(cs, top, bottom):
    """True if any chunk header range overlaps the section, or a header range is unusable."""
    for c in cs:
        try:
            a, b = float(c["startIndex"]), float(c["endIndex"])
        except ValueError:
            return True
        if a <= -999 or b <= -999 or (a <= bottom and b >= top):
            return True
    return False


def main():
    secs = list(csv.DictReader(open(OUT / "sections_17p5.csv")))
    logs = defaultdict(list)
    for c in csv.DictReader(open(OUT / "witsml_depth_chunks.csv", encoding="utf-8")):
        logs[(c["well_folder"], c["wellbore_idx"], c["index_folder"], c["log_idx"])].append(c)

    z = zipfile.ZipFile(ZIP)
    out = []
    for s in secs:
        top, bottom = float(s["top_md"]), float(s["bottom_md"])
        d0 = date.fromisoformat(s["first_report"]) - timedelta(days=3)
        d1 = date.fromisoformat(s["last_report"]) + timedelta(days=1)
        for k, cs in sorted(logs.items()):
            wb_w = ddr_wellbore(cs[0]["nameWellbore"])
            if wb_w != s["wellbore"] or not overlaps(cs, top, bottom):
                continue
            cs.sort(key=lambda c: (int(c["chunk_set"]), int(c["chunk"])))
            st = scan_log(z, [c["zip_path"] for c in cs], top, bottom)
            if not st["n_rows"]:
                continue
            present = set(st["allcols"])
            if st["t_min"]:
                inside = date.fromisoformat(st["t_min"]) <= d1 and date.fromisoformat(st["t_max"]) >= d0
                tmatch = "inside DDR window" if inside else "OUTSIDE DDR window"
            else:
                tmatch = "no timestamps"
            row = {
                "wellbore": s["wellbore"], "family": s["family"],
                "section_top_md": top, "section_bottom_md": bottom,
                "section_dates": f'{s["first_report"]}..{s["last_report"]}',
                "vendor": vendor_of(present),
                "log_name": cs[0]["log_name"].replace("&amp;", "&"),
                "witsml_wellbore": cs[0]["nameWellbore"],
                "name_match": "exact" if norm_wellbore(cs[0]["nameWellbore"]) == s["wellbore"] else "alias",
                "section_in_log_name": section_of(cs[0]["log_name"]) or "",
                "data_dates": f'{st["t_min"]}..{st["t_max"]}' if st["t_min"] else "",
                "time_match": tmatch,
                "folder": "/".join(cs[0]["zip_path"].split("/")[1:6]),
                "n_chunks": len(cs),
                "md_in_section_min": st["md_min"], "md_in_section_max": st["md_max"],
                "section_coverage_pct": round(st["rowbinpct"], 1),
                "n_rows_in_section": st["n_rows"], "sampling_step_m": st["step"],
            }
            n_av = 0
            for var, ms in VARS.items():
                cand = sorted(((st["binpct"].get(m, 0.0), st["pct"].get(m, 0.0), m)
                               for m in ms if m in present), reverse=True)
                b, p, m = cand[0] if cand else ("", "", "")
                row[f"{var}_mnemonic"] = m
                row[f"{var}_unit"] = st["units"].get(m, "") if m else ""
                row[f"{var}_pct_nonnull"] = round(p, 1) if m else ""
                row[f"{var}_bin_cov_pct"] = round(b, 1) if m else ""
                row[f"{var}_all"] = "; ".join(f"{mm}[{st['units'].get(mm, '')}] rows={pp:.1f}% bins={bb:.1f}%"
                                             for bb, pp, mm in cand)
                n_av += bool(m) and b >= AVAILABLE_BIN_PCT
            row["vars_available"] = n_av
            row["has_rop"] = bool(row["ROP_mnemonic"]) and row["ROP_bin_cov_pct"] >= AVAILABLE_BIN_PCT
            known = {m for ms in VARS.values() for m in ms}
            row["other_drilling_like_mnemonics"] = " ".join(
                sorted(m for m in present if m not in known and DRILLING_LIKE.search(m)))
            out.append(row)
            print(s["wellbore"], "|", row["log_name"][:45], "|", row["vendor"], row["md_in_section_min"],
                  row["md_in_section_max"], f"{n_av}/7", row["time_match"], flush=True)

    with open(OUT / "raw_data_map.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)


if __name__ == "__main__":
    main()
