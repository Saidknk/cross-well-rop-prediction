"""Step 1 (read-only): derive hole-section depth ranges per wellbore from the
Daily Drilling Report XML statusInfo (diaHole, mdDiaHoleStart, md).
Writes data_v3/base/ddr_status.csv (one row per report) and
data_v3/base/sections_17p5.csv (one row per wellbore with a 17.5 in section)."""
import csv
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

ROOT = __import__("config_v3").RAW_ROOT  # raw DDR folder
DDR_DIR = ROOT / "Volve_Well_technical_data (3)" / "Well_technical_data" / "Daily Drilling Report - XML Version"
OUT = __import__("config_v3").DATA
NS = {"w": "http://www.witsml.org/schemas/1series"}


def num(el):
    if el is None or el.text is None:
        return None
    try:
        v = float(el.text)
    except ValueError:
        return None
    return None if v <= -999 else v


def norm_wellbore(name):
    """'NO 15/9-F-1 C' -> '15/9-F-1 C'."""
    return re.sub(r"^NO\s+", "", name.strip())


def family(wb):
    """'15/9-F-1 C' -> 'F-1'; '15/9-F-15 A' -> 'F-15'; '15/9-19 BT2' -> '19'."""
    m = re.match(r"15/9-(F-\d+|\d+)", wb)
    return m.group(1) if m else wb


def main():
    rows = []
    for f in sorted(DDR_DIR.glob("*.xml")):
        r = ET.parse(f).getroot()
        for rep in r.findall("w:drillReport", NS):
            wb = norm_wellbore(rep.findtext("w:nameWellbore", "", NS))
            st = rep.find("w:statusInfo", NS)
            if st is None:
                continue
            rows.append({
                "file": f.name,
                "wellbore": wb,
                "family": family(wb),
                "date": rep.findtext("w:dTimStart", "", NS)[:10],
                "md": num(st.find("w:md", NS)),
                "diaHole": num(st.find("w:diaHole", NS)),
                "mdDiaHoleStart": num(st.find("w:mdDiaHoleStart", NS)),
                "mdCsgLast": num(st.find("w:mdCsgLast", NS)),
            })
    with open(OUT / "ddr_status.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    by_wb = defaultdict(list)
    for r in rows:
        by_wb[r["wellbore"]].append(r)

    secs = []
    for wb, rs in sorted(by_wb.items()):
        rs.sort(key=lambda r: r["date"])
        s = [r for r in rs if r["diaHole"] == 17.5]
        if not s:
            continue
        # A 17.5 in run is keyed by mdDiaHoleStart. The section is the first run;
        # later runs (e.g. a drill-out below the shoe still labelled 17.5) are flagged.
        runs = defaultdict(list)
        for r in s:
            runs[r["mdDiaHoleStart"]].append(r)
        keys = [k for k in dict.fromkeys(r["mdDiaHoleStart"] for r in s) if k is not None]
        top = keys[0] if keys else None
        mds = [r["md"] for r in runs[top] if r["md"] is not None]
        bottom = max(mds) if mds else None
        flags = []
        for k in keys[1:]:
            kmd = max((r["md"] for r in runs[k] if r["md"] is not None), default=None)
            if kmd is not None and bottom is not None and kmd > bottom + 1:
                flags.append(f"later 17.5 run from {k} to {kmd} m ignored")
        # cross-check: start depth of the next (smaller) hole section
        nxt = [r for r in rs if r["date"] > runs[top][-1]["date"] and r["diaHole"] and r["diaHole"] < 17.5
               and r["mdDiaHoleStart"] is not None]
        secs.append({
            "wellbore": wb,
            "family": family(wb),
            "top_md": top,
            "bottom_md": bottom,
            "next_section_start_md": nxt[0]["mdDiaHoleStart"] if nxt else None,
            "first_report": s[0]["date"],
            "last_report": s[-1]["date"],
            "n_reports": len(s),
            "flags": "; ".join(flags),
        })
    with open(OUT / "sections_17p5.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(secs[0]))
        w.writeheader()
        w.writerows(secs)
    for s in secs:
        print(s)
    hole_sizes = sorted({r["diaHole"] for r in rows if r["diaHole"]})
    print("hole sizes seen:", hole_sizes, file=sys.stderr)


if __name__ == "__main__":
    main()
