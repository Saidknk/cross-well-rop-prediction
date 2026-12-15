"""Step 2c (read-only): for 17.5 in sections without usable depth data, list
time-indexed WITSML logs of the same wellbore that span the DDR 17.5 in dates
and carry a ROP mnemonic (candidates for time->depth conversion later).
Writes data_v3/base/time_log_fallback.csv."""
import csv
import re
import sys
import zipfile
from datetime import date, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
rdm = __import__("b03_raw_data_map")

OUT = rdm.OUT
ROP = {"ROP", "ROP5", "GS_ROP", "ROP_AVG"}


def main():
    secs = {s["wellbore"]: s for s in csv.DictReader(open(OUT / "sections_17p5.csv"))}
    summ = {r["wellbore"]: r for r in csv.DictReader(open(OUT / "summary_17p5.csv", encoding="utf-8"))}
    todo = {wb: s for wb, s in secs.items() if summ.get(wb, {}).get("usable") != "yes"}
    z = zipfile.ZipFile(rdm.ZIP)
    found = {}
    for name in z.namelist():
        if "/log/" not in name or not name.endswith(".xml"):
            continue
        with z.open(name) as fh:
            h = fh.read(1 << 16).decode("utf-8", "replace").split("<logData>")[0]
        if rdm.tag(h, "indexType") != "date time":
            continue
        wb = rdm.ddr_wellbore(rdm.tag(h, "nameWellbore"))
        if wb not in todo:
            continue
        a, b = rdm.tag(h, "startDateTimeIndex")[:10], rdm.tag(h, "endDateTimeIndex")[:10]
        if not a or not b:
            continue
        s = todo[wb]
        d0 = str(date.fromisoformat(s["first_report"]) - timedelta(days=1))
        if not (a <= s["last_report"] and b >= d0):
            continue
        mn = set(re.findall(r"<mnemonic>(.*?)</mnemonic>", h))
        if not mn & ROP:
            continue
        key = (wb, rdm.tag(h, "name").replace("&amp;", "&"))
        r = found.setdefault(key, {"wellbore": wb, "log_name": key[1],
                                   "folder": "/".join(name.split("/")[1:6]),
                                   "t_start": a, "t_end": b, "n_chunks": 0,
                                   "rop_mnemonics": "|".join(sorted(mn & ROP))})
        r["t_start"], r["t_end"] = min(r["t_start"], a), max(r["t_end"], b)
        r["n_chunks"] += 1
    rows = sorted(found.values(), key=lambda r: (r["wellbore"], r["log_name"]))
    with open(OUT / "time_log_fallback.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["wellbore", "log_name", "folder", "t_start", "t_end",
                                           "n_chunks", "rop_mnemonics"])
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
