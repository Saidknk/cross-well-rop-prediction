"""Step 2a (read-only): inventory every depth-indexed WITSML log chunk inside the
realtime zip (read in place, nothing extracted). Parses only the XML header
(everything before <logData>) of each chunk.
Writes data_v3/base/witsml_depth_chunks.csv."""
import csv
import re
import zipfile
from pathlib import Path

ROOT = __import__("config_v3").RAW_ROOT  # raw zip
ZIP = ROOT / "Volve_WITSML Realtime drilling data (2).zip"
OUT = __import__("config_v3").DATA

TARGET = {
    # SLB / Geoservices
    "ROP", "ROP5", "GS_ROP", "SWOB", "GS_SWOB", "RPM", "GS_RPM", "TQA", "GS_TQA",
    "SPPA", "GS_SPPA", "TFLO", "GS_TFLO", "MWTI", "GS_MWTI",
    # Baker Hughes
    "ROP_AVG", "WOB_AVG", "SURF_RPM", "TORQUE_AVG", "PUMP_AVG", "FLOWIN", "MWIN",
}
# log/<k>/ is "Depth" or "DateTime" depending on the well (see log/MetaFileInfo.txt),
# so every chunk is scanned and filtered on <indexType>.
LOG_CHUNK = re.compile(r"^WITSML Realtime drilling data/([^/]+)/(\d+)/log/(\d+)/(\d+)/(\d+)/(\d+)\.xml$")


def tag(h, name):
    m = re.search(rf"<{name}(?:\s[^>]*)?>(.*?)</{name}>", h, re.S)
    return m.group(1).strip() if m else ""


def header(z, name):
    buf = b""
    with z.open(name) as fh:
        while b"<logData>" not in buf:
            b = fh.read(1 << 16)
            if not b:
                break
            buf += b
    return buf.split(b"<logData>")[0].decode("utf-8", "replace"), buf


def main():
    z = zipfile.ZipFile(ZIP)
    rows = []
    for name in z.namelist():
        m = LOG_CHUNK.match(name)
        if not m:
            continue
        h, buf = header(z, name)
        if tag(h, "indexType") != "measured depth":
            continue
        log = re.search(r"<log [^>]*>", h)
        curves = re.findall(r"<logCurveInfo.*?</logCurveInfo>", h, re.S)
        mnems = {}
        for c in curves:
            mn = tag(c, "mnemonic")
            mnems[mn] = tag(c, "unit")
        # mnemonicList / unitList inside logData give the actual column order
        rest = buf.split(b"<logData>", 1)[1][:200000].decode("utf-8", "replace") if b"<logData>" in buf else ""
        mlist = tag(rest, "mnemonicList")
        hits = sorted(k for k in mnems if k in TARGET)
        rows.append({
            "zip_path": name,
            "well_folder": m.group(1),
            "wellbore_idx": m.group(2),
            "index_folder": m.group(3),
            "log_idx": m.group(4),
            "chunk_set": m.group(5),
            "chunk": m.group(6),
            "nameWell": tag(h, "nameWell"),
            "nameWellbore": tag(h, "nameWellbore"),
            "log_name": tag(h, "name"),
            "log_uid": re.search(r'\buid="([^"]*)"', log.group(0)).group(1) if log else "",
            "startIndex": tag(h, "startIndex"),
            "endIndex": tag(h, "endIndex"),
            "n_curves": len(mnems),
            "has_mnemonicList": bool(mlist),
            "target_mnemonics": "|".join(f"{k}[{mnems[k]}]" for k in hits),
        })
    with open(OUT / "witsml_depth_chunks.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(len(rows), "depth chunks")


if __name__ == "__main__":
    main()
