"""Step 1.3a: extract the chosen WITSML depth logs of the eligible wellbores.
Reads every chunk of each log in place from the zip (sorted by chunk set, chunk),
keeps rows in [section top - WINDOW_M, section bottom + WINDOW_M] and writes RAW
values (no unit conversion, no filtering; LOG_NULL and the header nullValue -> empty).
Everything (paths, wellbores, logs, mnemonics) comes from config_v3.py.
Writes data_v3/base/extracted/<wellbore>__<logname>.csv and data_v3/base/extracted/units.csv."""
import csv
import re
import sys
import zipfile

sys.dont_write_bytecode = True
import config_v3 as C  # noqa: E402

ISO = re.compile(r"^\d{4}-\d\d-\d\dT")


def tag(h, name):
    m = re.search(rf"<{name}(?:\s[^>]*)?>(.*?)</{name}>", h, re.S)
    return m.group(1).strip() if m else ""


def read_chunk(z, path):
    """-> header info and data rows (lists of raw strings) of one chunk."""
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
    found = [m for m in C.CANDIDATES if any(m in ch["cols"] for _, ch in parsed)]
    has_time = any(time_col(ch["cols"], ch["rows"]) is not None for _, ch in parsed)
    out_rows, bad_depth, units = [], 0, {}
    for p, ch in parsed:
        cols, info = ch["cols"], ch["info"]
        idx = {m: cols.index(m) for m in found if m in cols}
        ti = time_col(cols, ch["rows"])
        chunk_id = p[len(C.ZIP_PREFIX + folder) + 1:]
        # units.csv: index curve, time curve and candidate mnemonics, per chunk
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
    out = C.extracted_csv(wellbore, expected_name)
    fields = ["depth_md"] + (["time"] if has_time else []) + found + ["source_chunk"]
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(out_rows)
    print(f"{wellbore:13} {expected_name[:45]:45} chunks {len(chunks)}  rows {len(out_rows):7}  "
          f"bad depth {bad_depth}  -> {out.name}")
    urows = []
    for m, us in units.items():
        role = "depth index" if m == parsed[0][1]["cols"][0] else (C.VARIABLE_OF.get(m) or "time")
        distinct = sorted({u for u, _ in us})
        urows.append(dict(wellbore=wellbore, log=expected_name, log_folder=folder, mnemonic=m, variable=role,
                          unit=us[0][0], curveDescription=us[0][1], chunks_with_curve=len(us),
                          unit_differs_between_chunks="|".join(distinct) if len(distinct) > 1 else ""))
    return urows


def main():
    C.EXTRACTED.mkdir(parents=True, exist_ok=True)
    z = zipfile.ZipFile(C.ZIP)
    names = z.namelist()
    units = []
    for wb, cfg in C.WELLBORES.items():
        for folder, log_name in cfg["logs"].items():
            units += extract(z, names, wb, folder, log_name, cfg["top_md"], cfg["bottom_md"])
    with open(C.EXTRACTED / "units.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(units[0]))
        w.writeheader()
        w.writerows(units)
    print(len(units), "unit rows -> units.csv")


if __name__ == "__main__":
    main()

