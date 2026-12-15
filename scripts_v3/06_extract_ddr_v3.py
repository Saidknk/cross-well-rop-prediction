"""v3 step 3 (V3_SPEC s.3a, s.3b, s.10): DDR survey stations + string/hook weights, and the log-vs-DDR inclination
comparison for every wellbore, with the s.3b STOP rule.
- DDR reports: same rule as scripts_v3/b06_extract_ddr.py (file prefix, nameWellbore, statusInfo/diaHole = 17.5).
  Regression: the activities read here must equal data_v3/base/ddr/activities.csv (same rows, same order); STOP otherwise.
- data_v3/ddr/survey_stations.csv: every surveyStation of those reports (md, incl, azi, tvd, units, dTim) with the
  report's nameWell / nameWellbore / uidWell / uidWellbore.
- data_v3/ddr/hook_weights.csv: every explicit weight statement in the activity comments, classified
  (free_rotating, string, hookload, up, down); used_for_verdict = free_rotating / string (s.3a). Ranges are skipped.
- Inclination comparison (report only, never a feature source): per wellbore, every depth-indexed continuous
  inclination channel (INCL_LOG_CHANNELS) of the depth logs in the wellbore's WITSML folder (the folder of its
  chosen log). Log value at a station = median of the channel within +/- 1 m of the station md. Primary channel =
  INCL_CONT_RT of the drilling log if >= 3 stations match, else the channel with the most matched stations
  (ties: INCL_LOG_CHANNELS order). Empty unit label -> values taken as deg, flagged. STOP rule (s.3b): primary
  median |DDR - log| > 5 deg -> after writing all outputs, write data_v3/INCLINATION_STOP_v3.md with the source
  evidence and stop.
Writes data_v3/ddr/*.csv and data_v3/DDR_SURVEYS_v3.md."""
import csv
import datetime as dt
import hashlib
import math
import re
import statistics as st
import sys
import xml.etree.ElementTree as ET
import zipfile

sys.dont_write_bytecode = True
import config_v3 as C  # noqa: E402

W = "{" + C.NS["w"] + "}"
DATE = re.compile(r"_(\d{4})_(\d\d)_(\d\d)\.xml$")


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def txt(el, name):
    e = el.find("w:" + name, C.NS)
    return (e.text or "").strip() if e is not None else ""


def uom(el, name):
    e = el.find("w:" + name, C.NS)
    return e.attrib.get("uom", "") if e is not None else ""


def norm_wellbore(name):
    return re.sub(r"^NO\s+", "", name.strip())


def f(x):
    try:
        return float(str(x).replace(",", "."))
    except ValueError:
        return None


# ------------------------------------------------------------------ DDR
def read_ddr():
    stations, acts, reports = [], [], []
    for wb, cfg in C.WELLBORES.items():
        pat = re.compile(re.escape(cfg["ddr_prefix"]) + r"_\d{4}_\d\d_\d\d\.xml")
        for fp in sorted(C.DDR_DIR.glob(cfg["ddr_prefix"] + "_*.xml")):
            if not pat.fullmatch(fp.name):
                continue
            for rep in ET.parse(fp).getroot().findall("w:drillReport", C.NS):
                if norm_wellbore(txt(rep, "nameWellbore")) != wb:
                    continue
                stt = rep.find("w:statusInfo", C.NS)
                try:
                    dia = float(txt(stt, "diaHole")) if stt is not None else None
                except ValueError:
                    dia = None
                if dia != C.DDR_HOLE_IN:
                    continue
                ident = dict(wellbore=wb, report_file=fp.name, report_date=txt(rep, "dTimStart")[:10],
                             nameWell=txt(rep, "nameWell"), nameWellbore=txt(rep, "nameWellbore"),
                             uidWell=rep.attrib.get("uidWell", ""), uidWellbore=rep.attrib.get("uidWellbore", ""))
                reports.append(ident)
                for a in rep.findall("w:activity", C.NS):
                    acts.append(dict(wellbore=wb, report_file=fp.name, start=txt(a, "dTimStart"),
                                     end=txt(a, "dTimEnd"), md=txt(a, "md"), comment=txt(a, "comments"),
                                     report_date=ident["report_date"]))
                for s in rep.findall("w:surveyStation", C.NS):
                    stations.append(dict(ident, dTim=txt(s, "dTim"), md=txt(s, "md"), md_uom=uom(s, "md"),
                                         tvd=txt(s, "tvd"), incl=txt(s, "incl"), incl_uom=uom(s, "incl"),
                                         azi=txt(s, "azi"), azi_uom=uom(s, "azi")))
    return stations, acts, reports


def regression_activities(acts):
    v2 = list(csv.DictReader(open(C.DDR_OUT / "activities.csv", encoding="utf-8")))
    key2 = [(r["wellbore"], r["report_file"], r["start"], r["end"], r["md"], r["comment"]) for r in v2]
    key3 = [(r["wellbore"], r["report_file"], r["start"], r["end"], r["md"], r["comment"]) for r in acts]
    return key2 == key3, len(v2), len(acts)


# ------------------------------------------------------------------ hook / string weights from comments
NUM = r"(\d+(?:[.,]\d+)?)"
UNIT = r"(mt|tonnes?|tons?|t|kn|klbs?)\b"
PATTERNS = [  # (type, regex, groups) in claim order; a span claimed once is not matched again
    ("updown", re.compile(r"up\s*(?:/|and|-)?\s*down\s*weights?\s*(?:of|were|was|is|:|=|,)?\s*" + NUM +
                          r"\s*(?:mt|tonnes?|tons?|t)?\s*/\s*" + NUM + r"\s*" + UNIT, re.I)),
    ("free_rotating", re.compile(r"(?:free\s*)?rot(?:ating|\.)?\s*(?:string\s*)?weight\s*(?:of|was|is|:|=)?\s*" + NUM +
                                 r"\s*" + UNIT, re.I)),
    ("free_rotating", re.compile(NUM + r"\s*" + UNIT + r"\s*(?:free\s*)?rotating\s*(?:string\s*)?weight", re.I)),
    ("string", re.compile(r"string\s*weight\s*(?:of|was|is|:|=)?\s*" + NUM + r"\s*" + UNIT, re.I)),
    ("hookload", re.compile(r"hook\s*-?\s*load\s*(?:of|was|is|:|=)?\s*" + NUM + r"\s*" + UNIT, re.I)),
    ("up", re.compile(r"(?:\bup\s*weight|\bpuw\b|\bp/u\s*w(?:eigh)?t)\s*(?:of|was|is|:|=)?\s*" + NUM + r"\s*" + UNIT, re.I)),
    ("down", re.compile(r"(?:\bdown\s*weight|\bsow\b|\bs/o\s*w(?:eigh)?t)\s*(?:of|was|is|:|=)?\s*" + NUM + r"\s*" + UNIT,
                        re.I)),
    ("up", re.compile(NUM + r"\s*" + UNIT + r"\s*up\s*weight", re.I)),
    ("down", re.compile(NUM + r"\s*" + UNIT + r"\s*down\s*weight", re.I)),
]
TO_KN = dict({k: v * 9.80665 for k, v in C.DDR_UNIT_FACTOR.items() if k in ("mt", "t", "ton", "kn")},
             tonne=9.80665, tonnes=9.80665, tons=9.80665, klb=4.4482216, klbs=4.4482216)
VERDICT_TYPES = ("free_rotating", "string")


def is_range(text, start, end):
    return bool(re.search(r"\d\s*-\s*$", text[:start])) or bool(re.match(r"\s*-\s*\d", text[end:]))


def hook_weights(acts):
    out = []
    for a in acts:
        t = a["comment"]
        claimed = []
        for typ, rx in PATTERNS:
            for m in rx.finditer(t):
                if any(m.start() < e and s < m.end() for s, e in claimed):
                    continue
                claimed.append((m.start(), m.end()))
                g = m.groups()
                if typ == "updown":
                    vals = [("up", g[0], m.start(1), m.end(1)), ("down", g[1], m.start(2), m.end(2))]
                    unit = g[2].lower()
                else:
                    vals = [(typ, g[0], m.start(1), m.end(1))]
                    unit = g[1].lower()
                for ty, v, s, e in vals:
                    if is_range(t, s, e):
                        continue
                    x = f(v)
                    k = TO_KN.get(unit)
                    md_ = f(a["md"])
                    cfg = C.WELLBORES[a["wellbore"]]
                    out.append(dict(wellbore=a["wellbore"], report_file=a["report_file"], report_date=a["report_date"],
                                    start=a["start"], end=a["end"], activity_md=a["md"],
                                    in_section="yes" if md_ is not None and cfg["top_md"] <= md_ <= cfg["bottom_md"] else "no",
                                    type=ty, value=v, unit=unit, value_kN=f"{x * k:.1f}" if x is not None and k else "",
                                    used_for_verdict="yes" if ty in VERDICT_TYPES else "",
                                    text=t[max(0, m.start() - 40):m.end() + 20].replace("\n", " ")))
    return out


# ------------------------------------------------------------------ stations per wellbore
def station_table(stations):
    v2 = list(csv.DictReader(open(C.BASE_DATASET, encoding="utf-8")))
    first_bin = {}
    for r in v2:
        first_bin[r["wellbore"]] = min(first_bin.get(r["wellbore"], 1e9), int(r["depth_m"]))
    rows, used = [], {}
    for wb, cfg in C.WELLBORES.items():
        top, bot, ub = cfg["top_md"], cfg["bottom_md"], C.used_bottom(wb)
        s = [x for x in stations if x["wellbore"] == wb]
        bad_unit = [x for x in s if x["md_uom"] != "m" or x["incl_uom"] not in C.INCL_TO_DEG]
        ins = [x for x in s if x not in bad_unit and top <= f(x["md"]) <= bot]
        by_md = {}
        for x in sorted(ins, key=lambda x: (x["report_date"], x["dTim"])):  # later report overwrites (s.3b)
            by_md.setdefault(f(x["md"]), []).append(x)
        dup_same = sum(1 for v in by_md.values() if len(v) > 1 and len({f(y["incl"]) for y in v}) == 1)
        dup_diff = sum(1 for v in by_md.values() if len({f(y["incl"]) for y in v}) > 1)
        final = {m: v[-1] for m, v in by_md.items()}
        used[wb] = final
        mds = sorted(final)
        incl = [f(final[m]["incl"]) * C.INCL_TO_DEG[final[m]["incl_uom"]] for m in mds]
        sp = [b - a for a, b in zip(mds, mds[1:])]
        gaps = [mds[0] - top] + sp + [bot - mds[-1]] if mds else [bot - top]
        mds_u = [m for m in mds if m <= ub]
        gaps_u = ([mds_u[0] - top] + [b - a for a, b in zip(mds_u, mds_u[1:])] + [ub - mds_u[-1]]) if mds_u else [ub - top]
        fb = first_bin[wb]
        above = max(0.0, mds[0] - fb) if mds else None
        dates = sorted(final[m]["dTim"][:10] for m in mds)
        rows.append(dict(wellbore=wb, family=cfg["family"], n_reports_with_stations=len({x["report_file"] for x in ins}),
                         n_stations_all=len(s), n_bad_unit=len(bad_unit), n_in_section=len(ins), n_unique_md=len(mds),
                         dup_same_incl=dup_same, dup_diff_incl=dup_diff,
                         md_range=f"{mds[0]:.1f}-{mds[-1]:.1f}" if mds else "", dates=f"{dates[0]}..{dates[-1]}" if dates else "",
                         max_spacing=f"{max(sp):.1f}" if sp else "", max_gap_ddr=f"{max(gaps):.1f}",
                         max_gap_used=f"{max(gaps_u):.1f}", first_kept_bin=fb,
                         m_above_first_station=f"{above:.1f}" if above is not None else "",
                         incl_min_med_max=f"{min(incl):.2f} / {st.median(incl):.2f} / {max(incl):.2f}" if incl else "",
                         outside_0_90=sum(1 for i in incl if not (0 <= i <= 90))))
    return rows, used


# ------------------------------------------------------------------ WITSML log channels
def tag(h, name):
    m = re.search(rf"<{name}(?:\s[^>]*)?>(.*?)</{name}>", h, re.S)
    return m.group(1).strip() if m else ""


def header_of(z, name):
    buf = b""
    with z.open(name) as fh:
        while b"<logData>" not in buf:
            b = fh.read(1 << 16)
            if not b:
                break
            buf += b
    return buf.split(b"<logData>")[0].decode("utf-8", "replace")


def log_folders(names, wbf):
    pre = C.ZIP_PREFIX + wbf + "/log/"
    out = {}
    for n in names:
        if n.startswith(pre) and n.endswith(".xml"):
            parts = n[len(pre):-4].split("/")
            if len(parts) == 4 and all(p.isdigit() for p in parts):
                out.setdefault("/".join(parts[:2]), []).append(n)
    return out


def read_log_channels(z, names, wbf, top, bot):
    """-> list of dict(log_folder, log_name, log_uid, nameWell, nameWellbore, uidWellbore, mnemonic, unit, md, val)."""
    res = []
    for lf, chunks in sorted(log_folders(names, wbf).items()):
        h = header_of(z, sorted(chunks)[0])
        if tag(h, "indexType") != "measured depth":
            continue
        curves = {tag(c, "mnemonic"): tag(c, "unit") for c in re.findall(r"<logCurveInfo.*?</logCurveInfo>", h, re.S)}
        want = [m for m in C.INCL_LOG_CHANNELS if m in curves]
        if not want:
            continue
        logtag = re.search(r"<log [^>]*>", h)
        attrs = dict(re.findall(r'(\w+)="([^"]*)"', logtag.group(0))) if logtag else {}
        vals = {m: [] for m in want}
        units = {m: set() for m in want}
        for ch in sorted(chunks):
            d = z.read(ch).decode("utf-8", "replace")
            head = d.split("<logData>")[0]
            info = {tag(c, "mnemonic"): (tag(c, "unit"), tag(c, "nullValue"))
                    for c in re.findall(r"<logCurveInfo.*?</logCurveInfo>", head, re.S)}
            ml = tag(d, "mnemonicList")
            cols = ml.split(",") if ml else list(info)
            idx = {m: cols.index(m) for m in want if m in cols}
            for m in idx:
                units[m].add(info.get(m, ("", ""))[0])
            for r in re.findall(r"<data>(.*?)</data>", d, re.S):
                r = r.split(",")
                try:
                    md_ = float(r[0])
                except ValueError:
                    continue
                if not (top - 2 <= md_ <= bot + 2):
                    continue
                for m, i in idx.items():
                    v = r[i].strip() if i < len(r) else ""
                    if v == "" or v == C.LOG_NULL or v == info.get(m, ("", ""))[1]:
                        continue
                    x = f(v)
                    if x is not None:
                        vals[m].append((md_, x))
        for m in want:
            if vals[m]:
                res.append(dict(log_folder=f"{wbf}/log/{lf}", log_name=tag(h, "name"), log_uid=attrs.get("uid", ""),
                                nameWell=tag(h, "nameWell"), nameWellbore=tag(h, "nameWellbore"),
                                uidWellbore=attrs.get("uidWellbore", ""), mnemonic=m, unit="|".join(sorted(units[m])),
                                vals=sorted(vals[m])))
    return res


def compare(z, names, used):
    comp, pairs, chans_all = [], {}, {}
    for wb, cfg in C.WELLBORES.items():
        wbf = next(iter(cfg["logs"])).split("/log/")[0]
        chans = read_log_channels(z, names, wbf, cfg["top_md"], cfg["bottom_md"])
        chans_all[wb] = chans
        st_ = used[wb]
        for ch in chans:
            u = ch["unit"]
            fac = C.INCL_TO_DEG.get(u, 1.0 if u == "" else None)
            if fac is None:
                ch["n"] = 0
                continue
            mds = [m for m, _ in ch["vals"]]
            pr = []
            for smd, s in sorted(st_.items()):
                lo = next((i for i, m in enumerate(mds) if m >= smd - C.INCL_MATCH_WINDOW_M), len(mds))
                w = [v * fac for m, v in ch["vals"][lo:] if m <= smd + C.INCL_MATCH_WINDOW_M]
                if w:
                    ddr = f(s["incl"]) * C.INCL_TO_DEG[s["incl_uom"]]
                    pr.append(dict(md=smd, dTim=s["dTim"], report_file=s["report_file"], ddr=ddr, log=st.median(w),
                                   n_log=len(w)))
            ch["pairs"] = pr
            ch["n"] = len(pr)
            ch["assumed_deg"] = u == ""
        dl = C.drilling_log(wb)
        prim = next((c for c in chans if c["mnemonic"] == "INCL_CONT_RT" and c["log_name"] == dl and c["n"] >= 3), None)
        if prim is None:
            ok = [c for c in chans if c["n"] >= 3]
            prim = max(ok, key=lambda c: (c["n"], -C.INCL_LOG_CHANNELS.index(c["mnemonic"])), default=None)
        for c in chans:
            if not c.get("pairs"):
                continue
            ad = [abs(p["log"] - p["ddr"]) for p in c["pairs"]]
            sd = [p["log"] - p["ddr"] for p in c["pairs"]]
            comp.append(dict(wellbore=wb, family=cfg["family"], primary="yes" if c is prim else "",
                             log_name=c["log_name"], log_folder=c["log_folder"], mnemonic=c["mnemonic"],
                             unit=c["unit"] or "(empty: assumed deg)", n_stations=len(st_), n_matched=c["n"],
                             median_abs_diff=f"{st.median(ad):.2f}", median_signed_diff=f"{st.median(sd):.2f}",
                             max_abs_diff=f"{max(ad):.2f}",
                             stop="**STOP**" if c is prim and st.median(ad) > C.INCL_STOP_DEG else ""))
            if c is prim:
                pairs[wb] = c
        if prim is None:
            comp.append(dict(wellbore=wb, family=cfg["family"], primary="none", log_name="", log_folder=wbf,
                             mnemonic="", unit="", n_stations=len(st_), n_matched=0, median_abs_diff="",
                             median_signed_diff="", max_abs_diff="", stop="not comparable (< 3 matched stations)"))
    return comp, pairs, chans_all


# ------------------------------------------------------------------ STOP evidence
def stop_evidence(z, names, wb, prim, stations, used, reports):
    cfg = C.WELLBORES[wb]
    base = re.sub(r"_[A-Z]+\d*$", "", cfg["ddr_prefix"])
    sib_rx = re.compile(re.escape(base) + r"(?:_[A-Z]+\d*)?_\d{4}_\d\d_\d\d\.xml$")
    top, bot = cfg["top_md"], cfg["bottom_md"]
    L = [f"## {wb} (family {cfg['family']})\n"]
    s = used[wb]
    mds = sorted(s)
    reps = sorted({s[m]["report_file"] for m in mds})
    ids = {(s[m]["nameWell"], s[m]["nameWellbore"], s[m]["uidWell"], s[m]["uidWellbore"]) for m in mds}
    L += [f"**DDR stations used:** {len(mds)} stations, md {mds[0]:.1f}-{mds[-1]:.1f} m, dTim "
          f"{min(s[m]['dTim'] for m in mds)} .. {max(s[m]['dTim'] for m in mds)}.",
          f"- Report files ({len(reps)}): " + ", ".join(f"`{r}`" for r in reps),
          "- Identity inside the DDR XML (nameWell / nameWellbore / uidWell / uidWellbore): " +
          "; ".join(" / ".join(i) for i in sorted(ids)),
          f"\n**Log channel compared:** `{prim['mnemonic']}` [{prim['unit'] or 'empty unit label'}] in log "
          f"'{prim['log_name']}' (uid `{prim['log_uid']}`), WITSML nameWell / nameWellbore / uidWellbore: "
          f"{prim['nameWell']} / {prim['nameWellbore']} / {prim['uidWellbore']}; folder `{prim['log_folder']}`.\n",
          "**Depth-matched values (log = median within +/- 1 m of the station md):**\n",
          "| Station md (m) | dTim | DDR report | DDR incl (deg) | Log incl (deg) | n log values | Log - DDR (deg) |",
          "|---|---|---|---|---|---|---|"]
    for p in prim["pairs"]:
        L.append(f"| {p['md']:.1f} | {p['dTim']} | {p['report_file']} | {p['ddr']:.2f} | {p['log']:.2f} | {p['n_log']} | "
                 f"{p['log'] - p['ddr']:+.2f} |")
    # sibling wellbores in the DDR
    L += ["", f"**Evidence A - DDR files of all wellbores named '{base.replace('_', '/', 2).replace('_', '-')}*' "
          "(prefix family, every diaHole):**\n",
          "| DDR file prefix | nameWellbore values in the XML | uidWellbore values | Report dates | diaHole values (in) | "
          "surveyStations with md in this section (n) | their incl at the F-15 A station depths (median, deg) |",
          "|---|---|---|---|---|---|---|"]
    sib = {}
    for fp in sorted(C.DDR_DIR.glob(base + "*.xml")):
        if not sib_rx.search(fp.name):
            continue
        pre = DATE.split(fp.name)[0]
        for rep in ET.parse(fp).getroot().findall("w:drillReport", C.NS):
            stt = rep.find("w:statusInfo", C.NS)
            d = sib.setdefault(pre, dict(names=set(), uids=set(), dates=[], dia=set(), st=[]))
            d["names"].add(txt(rep, "nameWellbore"))
            d["uids"].add(rep.attrib.get("uidWellbore", ""))
            d["dates"].append(txt(rep, "dTimStart")[:10])
            d["dia"].add(txt(stt, "diaHole") if stt is not None else "")
            for x in rep.findall("w:surveyStation", C.NS):
                m_ = f(txt(x, "md"))
                i_ = f(txt(x, "incl"))
                if m_ is not None and i_ is not None and top <= m_ <= bot and uom(x, "incl") in C.INCL_TO_DEG:
                    d["st"].append((m_, i_ * C.INCL_TO_DEG[uom(x, "incl")]))
    for pre, d in sorted(sib.items()):
        near = []
        for m in mds:
            w = [i for m_, i in d["st"] if abs(m_ - m) <= 15]
            if w:
                near.append(st.median(w))
        L.append(f"| {pre} | {', '.join(sorted(d['names']))} | {', '.join(sorted(d['uids']))} | "
                 f"{min(d['dates'])}..{max(d['dates'])} | {', '.join(sorted(d['dia']))} | {len(d['st'])} | "
                 f"{st.median(near):.2f} (n {len(near)}, within +/- 15 m)" + " |" if near else
                 f"| {pre} | {', '.join(sorted(d['names']))} | {', '.join(sorted(d['uids']))} | "
                 f"{min(d['dates'])}..{max(d['dates'])} | {', '.join(sorted(d['dia']))} | {len(d['st'])} | - |")
    # sibling wellbores in WITSML
    well_key = cfg["ddr_prefix"].split("_")[3]  # e.g. '15' for F-15
    rx_wb = re.compile(r"^(?:NO\s+)?15/9-F-" + well_key + r"(?:\s?[A-Z]+\d*)?(?:\s*-\s*Main Wellbore)?$")
    L += ["", "**Evidence B - WITSML wellbore folders of the same well (depth logs with an inclination channel "
          "that has values in this section, and trajectory objects):**\n",
          "| Folder | nameWellbore | uidWellbore | Object | Name | md / date range | Median incl at the F-15 A "
          "station depths (deg) |", "|---|---|---|---|---|---|---|"]
    folders = sorted({n.split("/")[1] + "/" + n.split("/")[2] for n in names if n.startswith(C.ZIP_PREFIX)
                      and len(n.split("/")) > 3 and f"9-F-{well_key}" in n.split("/")[1]})
    for wbf in folders:
        for ch in read_log_channels(z, names, wbf, top, bot):
            if ch["nameWellbore"] and not rx_wb.match(ch["nameWellbore"].strip()):
                continue
            fac = C.INCL_TO_DEG.get(ch["unit"], 1.0 if ch["unit"] == "" else None)
            if fac is None:
                continue
            near = []
            for m in mds:
                w = [v * fac for md_, v in ch["vals"] if abs(md_ - m) <= C.INCL_MATCH_WINDOW_M]
                if w:
                    near.append(st.median(w))
            L.append(f"| `{wbf}` | {ch['nameWellbore']} | {ch['uidWellbore']} | log `{ch['mnemonic']}` "
                     f"[{ch['unit'] or 'empty'}] | {ch['log_name']} | {ch['vals'][0][0]:.0f}-{ch['vals'][-1][0]:.0f} m | "
                     f"{f'{st.median(near):.2f} (n {len(near)})' if near else '-'} |")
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
            near = []
            for m in mds:
                w = [i for m_, i in stn if abs(m_ - m) <= 15]
                if w:
                    near.append(st.median(w))
            L.append(f"| `{wbf}` | {tag(t, 'nameWellbore')} | {re.search(r'uidWellbore=\"([^\"]*)\"', t).group(1) if re.search(r'uidWellbore=\"([^\"]*)\"', t) else ''} "
                     f"| trajectory | {tag(t, 'name')} | {tag(t, 'dTimTrajStart')[:10]}..{tag(t, 'dTimTrajEnd')[:10]} | "
                     f"{f'{st.median(near):.2f} (n {len(near)}, +/- 15 m)' if near else '-'} |")
    sec = {r["wellbore"]: r for r in csv.DictReader(open(C.DATA / "sections_17p5.csv", encoding="utf-8"))}
    L += ["", "**Evidence C - DDR 17.5 in sections of the same well (`data_v3/base/sections_17p5.csv`):**\n",
          "| Wellbore | top-bottom (m) | first-last report |", "|---|---|---|"]
    for w_, r in sec.items():
        if re.match(r"^15/9-F-" + well_key + r"(\s|$)", w_):
            L.append(f"| {w_} | {r['top_md']}-{r['bottom_md']} | {r['first_report']}..{r['last_report']} |")
    L.append("")
    return L


# ------------------------------------------------------------------ main
def write_csv(path, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r if k not in ("vals", "pairs")))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, restval="", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main():
    if md5(C.V3_SPEC) != C.V3_SPEC_MD5:
        sys.exit("STOP: V3_SPEC.md is not the frozen version")
    if (C.DDR3 / "survey_stations.csv").exists():
        sys.exit("STOP: data_v3/ddr/survey_stations.csv exists; step 3 runs once")
    if not (C.DATA3 / "hookload_channels.csv").exists():
        sys.exit("STOP: step 2 output missing")
    C.DDR3.mkdir(parents=True, exist_ok=True)
    stations, acts, reports = read_ddr()
    same, n2, n3 = regression_activities(acts)
    if not same:
        sys.exit(f"STOP: activities differ from data_v3/base/ddr/activities.csv ({n2} vs {n3})")
    write_csv(C.DDR3 / "survey_stations.csv", stations)
    hw = hook_weights(acts)
    write_csv(C.DDR3 / "hook_weights.csv", hw)
    srows, used = station_table(stations)
    z = zipfile.ZipFile(C.ZIP)
    names = z.namelist()
    comp, prim, chans_all = compare(z, names, used)
    write_csv(C.DDR3 / "inclination_comparison.csv", comp)
    stops = [r["wellbore"] for r in comp if r["stop"] == "**STOP**"]
    # ---- report
    L = ["# DDR SURVEYS, HOOK WEIGHTS AND LOG-vs-DDR INCLINATION - v3 step 3\n",
         f"Generated by `scripts_v3/06_extract_ddr_v3.py` on {dt.datetime.now():%Y-%m-%d %H:%M}. V3_SPEC.md MD5 "
         f"`{C.V3_SPEC_MD5}` (checked). DDR reports: same rule as `scripts_v3/b06_extract_ddr.py` (file prefix, "
         f"nameWellbore, diaHole = 17.5 in): {len(reports)} reports. Regression: the {n3} activities equal "
         f"`data_v3/base/ddr/activities.csv` ({n2} rows, same order): **PASS**.\n",
         "## 1. Survey stations per wellbore (V3_SPEC s.3b source)\n",
         "Stations in the DDR 17.5 in section with md in m and incl in a convertible unit. Duplicate md: same incl "
         "-> kept once; different incl -> the latest report wins (counted). Max gap = largest interval without a "
         "station incl. the section ends (DDR section; used section = to the log end for F-9). 'm above first "
         "station' = first station md - first kept bin of the v2 dataset (bins that will take the first station's "
         "value, flag `incl_before_first_station`).\n",
         "| Wellbore | Family | Reports with stations | Stations (all / bad unit / in section / unique md) | Duplicates "
         "same / different incl | md range (m) | Station dates | Max spacing (m) | Max gap DDR section (m) | Max gap "
         "used section (m) | First kept bin (m) | m above first station | Incl min / median / max (deg) | Outside 0-90 |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in srows:
        L.append(f"| {r['wellbore']} | {r['family']} | {r['n_reports_with_stations']} | {r['n_stations_all']} / "
                 f"{r['n_bad_unit']} / {r['n_in_section']} / {r['n_unique_md']} | {r['dup_same_incl']} / "
                 f"{r['dup_diff_incl']} | {r['md_range']} | {r['dates']} | {r['max_spacing']} | {r['max_gap_ddr']} | "
                 f"{r['max_gap_used']} | {r['first_kept_bin']} | {r['m_above_first_station']} | "
                 f"{r['incl_min_med_max']} | {r['outside_0_90']} |")
    L += ["", "## 2. Log-vs-DDR inclination at the station depths (report only; V3_SPEC s.3b STOP rule)\n",
          "Every depth-indexed continuous inclination channel (`" + "`, `".join(C.INCL_LOG_CHANNELS) + "`) with values "
          "in the section, in the depth logs of the wellbore's WITSML folder (the folder of its chosen log). Log value "
          "= median of the channel within +/- 1 m of the station md. Primary = `INCL_CONT_RT` of the drilling log if "
          ">= 3 stations match, else the channel with the most matched stations. STOP if the primary median "
          "|log - DDR| > 5 deg. An empty unit label is read as deg for this comparison only (flagged).\n",
          "| Wellbore | Family | Primary | Log | Mnemonic | Unit | Stations | Matched | Median abs diff (deg) | Median "
          "log - DDR (deg) | Max abs diff (deg) | STOP |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in comp:
        L.append(f"| {r['wellbore']} | {r['family']} | {r['primary']} | {r['log_name']} | {r['mnemonic']} | {r['unit']} "
                 f"| {r['n_stations']} | {r['n_matched']} | {r['median_abs_diff']} | {r['median_signed_diff']} | "
                 f"{r['max_abs_diff']} | {r['stop']} |")
    cnt = {}
    for h in hw:
        cnt.setdefault(h["wellbore"], {}).setdefault(h["type"], [0, 0])
        cnt[h["wellbore"]][h["type"]][0] += 1
        cnt[h["wellbore"]][h["type"]][1] += h["in_section"] == "yes"
    types = ["free_rotating", "string", "hookload", "up", "down"]
    L += ["", "## 3. String / hook weights in the DDR comments (input for step 4)\n",
          "Explicit numeric weight statements in the activity comments of the 17.5 in reports (ranges skipped). "
          "Counts all / with activity md inside the section. Only `free_rotating` and `string` are used for the "
          "step 4 verdict (V3_SPEC s.3a); `up` (pick-up) and `down` (slack-off) are listed, not used; `hookload` "
          "statements are listed, not used (not in s.3a).\n",
          "| Wellbore | " + " | ".join(types) + " | Used for verdict (in section) |", "|---|" + "---|" * (len(types) + 1)]
    for wb in C.WELLBORES:
        c = cnt.get(wb, {})
        L.append(f"| {wb} | " + " | ".join(f"{c.get(t, [0, 0])[0]} / {c.get(t, [0, 0])[1]}" for t in types) +
                 f" | {sum(c.get(t, [0, 0])[1] for t in ('free_rotating', 'string'))} |")
    L += ["", "## 4. STOP status\n",
          (f"**STOP (V3_SPEC s.3b): {', '.join(stops)}.** The primary median |log - DDR| exceeds 5 deg. The evidence "
           "is in `data_v3/INCLINATION_STOP_v3.md`. The user decides the inclination source for "
           f"{'these wellbores' if len(stops) > 1 else 'this wellbore'} before any v3 model exists (logged in "
           "V3_SPEC s.12). Step 4 is not run.") if stops else "No STOP: every primary median |log - DDR| <= 5 deg.",
          "", "## 5. Files (G9)\n", "| File | Rows | MD5 |", "|---|---|---|"]
    for p in sorted(C.DDR3.glob("*.csv")):
        n = sum(1 for _ in open(p, encoding="utf-8")) - 1
        L.append(f"| `data_v3/ddr/{p.name}` | {n} | `{md5(p)}` |")
    L.append(f"| input `data_v3/base/ddr/activities.csv` (regression) | {n2} | `{md5(C.DDR_OUT / 'activities.csv')}` |")
    L.append(f"| input `data_v3/base/volve_17_5_rop_base.csv` (first kept bins) | | `{md5(C.BASE_DATASET)}` |")
    (C.DATA3 / "DDR_SURVEYS_v3.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    if stops:
        E = ["# INCLINATION STOP v3 - evidence for the user's decision (V3_SPEC s.3b STOP rule)\n",
             f"Generated by `scripts_v3/06_extract_ddr_v3.py` on {dt.datetime.now():%Y-%m-%d %H:%M}. The build stops "
             "after step 3. For each wellbore below: the DDR stations used, the log channel compared, the "
             "depth-matched values side by side, and evidence of which wellbore each source belongs to. No v3 model "
             "exists; nothing here is a model result.\n"]
        for wb in stops:
            p = next(c for c in chans_all[wb] if c is prim[wb])
            E += stop_evidence(z, names, wb, p, stations, used, reports)
        (C.DATA3 / "INCLINATION_STOP_v3.md").write_text("\n".join(E) + "\n", encoding="utf-8")
        print("STOP (V3_SPEC s.3b):", ", ".join(stops), "-> data_v3/INCLINATION_STOP_v3.md")
        sys.exit(2)
    print("step 3 done, no STOP")


if __name__ == "__main__":
    main()
