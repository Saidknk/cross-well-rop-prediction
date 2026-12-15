"""Step 1.4a: evidence only (no corrections, no cleaned dataset).
1) record-stream detection per SLB log inside the DDR section (G4);
2) DDR reference values parsed from 17.5 in activity comments ("Drilled ... from X m to Y m")
   and flowline/active-pit mud samples taken while drilling the section;
3) DDR cross-check (G2) of every wellbore x variable x candidate mnemonic x stream, with
   label-based unit conversion only (config_v3.UNIT_LABEL_FACTOR);
4) SUSPECT channels tested with config_v3.ALLOWED_CORRECTIONS only; K1-K7 confirmed/rejected.
Inputs: data_v3/base/extracted/*.csv, units.csv, data_v3/base/ddr/activities.csv, fluids.csv.
Writes data_v3/base/DDR_CROSSCHECK_base.md only."""
import bisect
import collections
import csv
import datetime as dt
import hashlib
import math
import re
import statistics as st
import sys

sys.dont_write_bytecode = True
import config_v3 as C  # noqa: E402

OUT = C.DATA / "DDR_CROSSCHECK_base.md"
VARS = list(C.MNEMONICS)
MIN_ROWS = 3  # log values needed inside a DDR interval for a log median
MUD_HALF_WINDOW_M = 10.0  # log rows within +/- this of a mud sample depth
MAJOR_STREAM_SHARE = 0.02  # a non-null mnemonic signature with >= this share of rows is a stream
OK_LO, OK_HI = 0.75, 1.33
ROP_OK_HI = 3.0  # DDR ROP is gross: log/DDR ratio 1-3 expected
MUD_LOCATIONS = ("flowline", "active pit")

# ---------------------------------------------------------------- DDR comment parsing
N = r"\d+(?:[.,]\d+)?"
R = rf"~?\s*({N})(?:\s*[-–]\s*~?\s*({N}))?"
INTERVAL = re.compile(rf"\bdrill\w*\b(?P<pre>[^.\n]{{0,80}}?)\bfrom\s+(?P<a>{N})\s*m?\s*(?:MD)?\s*"
                      rf"(?:to|-|–)\s*(?P<b>{N})\s*m\b", re.I)
NOT_FORMATION = re.compile(r"cement|shoe|float|plug|rat\s*hole", re.I)
CUT = re.compile(r"\b(?:Meanwhile|Simultaneously|Meantime)\b", re.I)
PARAMS = {  # variable -> [(regex, unit group index or fixed unit)], tried in order; all matches of the first that hits
    "flow": [(re.compile(rf"{R}\s*(lpm|l/min|liters?/min|litres?/min|ltr/min)", re.I), 3)],
    "spp": [(re.compile(rf"{R}\s*(bar|psi)\b", re.I), 3)],
    "rpm": [(re.compile(rf"{R}\s*rpm\b", re.I), "rpm"),
            (re.compile(rf"\brpm\s*[:=]?\s*{R}(?!\s*(?:lpm|l/min|bar|knm|mt))", re.I), "rpm")],
    "torque": [(re.compile(rf"{R}\s*(kNm|kN\.m|kN-m)\b", re.I), 3)],
    "wob": [(re.compile(rf"\bWOB\s*[:=]?\s*{R}\s*(MT|tons?|tonnes?|t|kN)?\b", re.I), 3),
            (re.compile(rf"{R}\s*(MT|tons?|tonnes?|t)?\s*WOB\b", re.I), 3)],
    "rop": [(re.compile(rf"\bROP\b[^\d\n/]{{0,30}}?{R}\s*(?:m|meters?|metres?)\s*/\s*h(?:r|rs|our)?s?\b", re.I),
             "m/hr")],
}


BIT_BEFORE = re.compile(r"\bbit\s*$", re.I)
RPM_MENTION = re.compile(rf"(?:[A-Za-z]+\s+){{0,2}}(?:{R}\s*rpm\b|rpm\s*(?:to\s*)?[:=]?\s*{R})", re.I)


def num(s):
    s = s.strip()
    if re.fullmatch(r"\d{1,3},\d{3}", s):  # thousands separator, e.g. 4,500 lpm
        return float(s.replace(",", ""))
    return float(s.replace(",", "."))


def unit_key(u):
    u = (u or "").lower().replace(" ", "")
    if u in ("lpm", "l/min") or "/min" in u:
        return "lpm"
    if u.startswith("ton") or u == "tonne" or u == "tonnes":
        return "ton"
    if u in ("knm", "kn.m", "kn-m"):
        return "knm"
    return u


def parse_params(text):
    """-> {variable: dict(lo, hi, mid, unit, raw)} in target units; raw = matched text as written."""
    out = {}
    for var, pats in PARAMS.items():
        for rx, ug in pats:
            ms = list(rx.finditer(text))
            if not ms:
                continue
            if var == "rpm":  # surface (string) RPM only: "Bit RPM" (motor) is not what the surface log records
                ms = [m for m in ms if not BIT_BEFORE.search(text[max(0, m.start() - 6):m.start()])]
                if not ms:
                    continue
            los, his, units, raws = [], [], [], []
            for m in ms:
                a = num(m.group(1))
                b = num(m.group(2)) if m.group(2) else a
                u = unit_key(m.group(ug) if isinstance(ug, int) else ug)
                f = C.DDR_UNIT_FACTOR.get(u if u else "t")  # WOB without a written unit: read as t (flagged)
                if f is None:
                    sys.exit(f"STOP: DDR unit '{u}' for {var} not in config_v3.DDR_UNIT_FACTOR: {m.group(0)}")
                los.append(min(a, b) * f)
                his.append(max(a, b) * f)
                units.append(u or "(none, read as t)")
                raws.append(re.sub(r"\s+", " ", m.group(0).strip()))
            lo, hi = min(los), max(his)
            out[var] = dict(lo=lo, hi=hi, mid=(lo + hi) / 2, unit="|".join(sorted(set(units))),
                            raw=" ; ".join(raws))
            break
    return out


def ddr_items():
    """Drilling intervals from activity comments, clipped to the section. F-9: first run only."""
    acts = list(csv.DictReader(open(C.DDR_OUT / "activities.csv", encoding="utf-8")))
    first_run = {}
    for wb in C.WELLBORES:
        starts = sorted({float(a["mdDiaHoleStart"]) for a in acts if a["wellbore"] == wb and a["mdDiaHoleStart"]})
        first_run[wb] = starts[0] if starts else None
    items, rejected = [], collections.Counter()
    for a in acts:
        wb, cfg = a["wellbore"], C.WELLBORES[a["wellbore"]]
        if a["mdDiaHoleStart"] and float(a["mdDiaHoleStart"]) != first_run[wb]:
            rejected["later 17.5 in run (mdDiaHoleStart)"] += 1
            continue
        m = INTERVAL.search(a["comment"])
        if not m:
            continue
        if NOT_FORMATION.search(m.group("pre")):
            rejected["cement/shoe/float/plug/rathole drill-out"] += 1
            continue
        x, y = num(m.group("a")), num(m.group("b"))
        lo, hi = max(x, cfg["top_md"]), min(y, cfg["bottom_md"])
        if not (y > x and hi - lo >= 1.0):
            rejected["interval empty or outside section"] += 1
            continue
        text = a["comment"][m.start():]
        c = CUT.search(text)
        text = text[:c.start()] if c else text
        params = parse_params(text)
        if not params:
            rejected["interval without parameters"] += 1
            continue
        items.append(dict(wellbore=wb, report_file=a["report_file"], start=a["start"], end=a["end"],
                          activity_code=a["activity_code"], from_md=x, to_md=y, lo_md=lo, hi_md=hi,
                          interval_raw=re.sub(r"\s+", " ", m.group(0)), params=params,
                          rpm_mentions=[re.sub(r"\s+", " ", x.group(0).strip()) for x in RPM_MENTION.finditer(text)]))
    return items, rejected, first_run


def parse_time(s):
    return dt.datetime.fromisoformat(s) if s else None


def mud_items(items, first_run):
    acts = list(csv.DictReader(open(C.DDR_OUT / "activities.csv", encoding="utf-8")))
    run_of_report = {a["report_file"]: float(a["mdDiaHoleStart"]) for a in acts if a["mdDiaHoleStart"]}
    window = {}
    for it in items:
        s, e = parse_time(it["start"]), parse_time(it["end"])
        w = window.get(it["wellbore"], (s, e))
        window[it["wellbore"]] = (min(w[0], s), max(w[1], e))
    fl = list(csv.DictReader(open(C.DDR_OUT / "fluids.csv", encoding="utf-8")))
    keep, rejected = [], collections.Counter()
    for f in fl:
        wb, cfg = f["wellbore"], C.WELLBORES[f["wellbore"]]
        if f["sample_location"].strip().lower() not in MUD_LOCATIONS:
            rejected[f"sample location '{f['sample_location']}'"] += 1
            continue
        if run_of_report.get(f["report_file"], first_run[wb]) != first_run[wb]:
            rejected["later 17.5 in run"] += 1
            continue
        try:
            md, rho, t = float(f["md"]), float(f["density"]), parse_time(f["dTim"])
        except ValueError:
            rejected["no md/density/time"] += 1
            continue
        if f["density_uom"] != "g/cm3":
            sys.exit(f"STOP: fluids.csv density unit {f['density_uom']}")
        w = window.get(wb)
        if not (cfg["top_md"] <= md <= cfg["bottom_md"]) or w is None or not (w[0] <= t <= w[1]):
            rejected["not taken while drilling the section (md or time)"] += 1
            continue
        keep.append(dict(wellbore=wb, report_file=f["report_file"], dTim=f["dTim"], md=md, value=rho,
                         location=f["sample_location"]))
    by_report = collections.defaultdict(list)
    for k in keep:
        by_report[(k["wellbore"], k["report_file"])].append(k["value"])
    out = []
    for k in keep:
        vs = by_report[(k["wellbore"], k["report_file"])]
        out.append(dict(wellbore=k["wellbore"], report_file=k["report_file"], start=k["dTim"], end="",
                        activity_code=f"mud sample ({k['location']})", from_md=k["md"], to_md=k["md"],
                        lo_md=k["md"] - MUD_HALF_WINDOW_M, hi_md=k["md"] + MUD_HALF_WINDOW_M,
                        interval_raw=f"md {k['md']:g}",
                        params={"mud_density": dict(lo=min(vs), hi=max(vs), mid=k["value"], unit="g/cm3",
                                                    raw=f"{k['value']:g} g/cm3 ({k['location']})")}))
    return out, rejected


# ---------------------------------------------------------------- logs and streams
def load_units():
    u = {}
    for r in csv.DictReader(open(C.EXTRACTED / "units.csv", encoding="utf-8")):
        if r["unit_differs_between_chunks"]:
            sys.exit(f"STOP: unit differs between chunks: {r}")
        u[(r["wellbore"], r["log"], r["mnemonic"])] = r["unit"]
    return u


def short_log(name):
    return {"12.25 in. Section - MD Log": "12.25 log", "17.5 in. Section - MD Log": "17.5 log"}.get(name, "log")


def median_step(ds):
    d = sorted(set(ds))
    steps = [b - a for a, b in zip(d, d[1:])]
    return st.median(steps) if steps else float("nan")


def detect_streams(rows, cands):
    """Rows inside the section -> stream label per row. A stream is a non-null mnemonic signature
    with >= MAJOR_STREAM_SHARE of the non-empty rows; other rows join the one stream whose signature
    contains theirs, rows containing 2+ stream signatures are 'coincident' (excluded)."""
    sig = [frozenset(m for m in cands if r[m] != "") for r in rows]
    nonempty = [s for s in sig if s]
    cnt = collections.Counter(nonempty)
    majors = [s for s, n in cnt.most_common() if n >= MAJOR_STREAM_SHARE * len(nonempty)]
    steps = {s: median_step([float(r["depth_md"]) for r, g in zip(rows, sig) if g == s]) for s in majors}
    names, used = {}, collections.Counter()
    for s in sorted(majors, key=lambda s: steps[s]):
        base = "HR" if steps[s] < 0.5 else f"{steps[s]:.0f}m"
        used[base] += 1
        names[s] = base if used[base] == 1 else f"{base}{used[base]}"
    labels = []
    for s in sig:
        if not s:
            labels.append("empty")
        elif s in names:
            labels.append(names[s])
        else:
            sup = [m for m in majors if s <= m]
            sub = [m for m in majors if m <= s]
            if len(sup) == 1:
                labels.append(names[sup[0]])
            elif len(sub) >= 2:
                labels.append("coincident")
            else:
                labels.append("unassigned")
    return labels, names


def load_logs(units):
    """-> logs: list of dict(wellbore, log, key, rows, labels, streams); series[(wb, var)] -> candidates."""
    logs, series = [], collections.defaultdict(dict)
    for wb, cfg in C.WELLBORES.items():
        for folder, log_name in cfg["logs"].items():
            path = C.extracted_csv(wb, log_name)
            rows = list(csv.DictReader(open(path, encoding="utf-8")))
            cands = [m for m in rows[0] if m in C.VARIABLE_OF]
            sec = [r for r in rows if cfg["top_md"] <= float(r["depth_md"]) <= cfg["bottom_md"]]
            if cfg["vendor"] == "slb":
                labels, names = detect_streams(sec, cands)
            else:
                labels, names = ["all"] * len(sec), {}
            logs.append(dict(wellbore=wb, log=log_name, short=short_log(log_name), cands=cands, sec=sec,
                             labels=labels, names=names, vendor=cfg["vendor"]))
            for m in cands:
                var = C.VARIABLE_OF[m]
                label = units[(wb, log_name, m)]
                f = C.UNIT_LABEL_FACTOR[var].get(label)
                if f is None:
                    sys.exit(f"STOP: no label-based factor for {wb} {m} unit '{label}'")
                per = collections.defaultdict(list)
                for r, lab in zip(sec, labels):
                    if r[m] == "" or lab in ("empty", "coincident", "unassigned"):
                        continue
                    try:
                        per[lab].append((float(r["depth_md"]), float(r[m]) * f))
                    except ValueError:
                        continue
                for lab, pts in per.items():
                    pts.sort()
                    series[(wb, var)][(short_log(log_name), m, lab)] = dict(
                        d=[p[0] for p in pts], v=[p[1] for p in pts], label=label, factor=f)
    return logs, series


# ---------------------------------------------------------------- cross-check
def window_median(s, lo, hi):
    i, j = bisect.bisect_left(s["d"], lo), bisect.bisect_right(s["d"], hi)
    vals = s["v"][i:j]
    return (st.median(vals), len(vals)) if len(vals) >= MIN_ROWS else (None, len(vals))


def compare(s, items, var, factor=1.0, keep_pairs=False):
    pairs = []
    for it in items:
        p = it["params"].get(var)
        if not p:
            continue
        med, _ = window_median(s, it["lo_md"], it["hi_md"])
        if med is None:
            continue
        pairs.append((med * factor, p, it))
    if not pairs:
        return None
    ratios = [lm / p["mid"] for lm, p, _ in pairs if p["mid"] > 0]
    res = dict(n=len(pairs),
               ratio=st.median(ratios) if ratios else float("nan"),
               w25=100 * sum(abs(lm - p["mid"]) <= 0.25 * p["mid"] for lm, p, _ in pairs) / len(pairs),
               inr=100 * sum(p["lo"] <= lm <= p["hi"] for lm, p, _ in pairs) / len(pairs))
    if keep_pairs:
        res["pairs"] = pairs
    return res


def verdict(var, r):
    if r is None or math.isnan(r["ratio"]):
        return "NO DATA"
    if var == "rop":
        return "OK" if r["inr"] >= 50 or OK_LO <= r["ratio"] <= ROP_OK_HI else "SUSPECT"
    return "OK" if OK_LO <= r["ratio"] <= OK_HI else "SUSPECT"


def pick_best(var, results):
    """results: {cand: res}. Candidates with n >= half the best n; ROP by % inside DDR range,
    others by % within 25 %, ties by |log ratio|."""
    ok = {c: r for c, r in results.items() if r}
    if not ok:
        return None
    nmax = max(r["n"] for r in ok.values())
    pool = {c: r for c, r in ok.items() if r["n"] >= max(MIN_ROWS, 0.5 * nmax)} or ok

    def score(cr):
        c, r = cr
        lr = abs(math.log(r["ratio"])) if r["ratio"] > 0 else 99
        if var == "rop":
            return (r["inr"], r["w25"], -lr)
        return (r["w25"], -lr, r["inr"])
    return max(pool.items(), key=score)[0]


def fmt(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def cand_name(c):
    log, m, lab = c
    return f"{m} [{lab}]" + (f" ({log})" if log != "log" else "")


def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


# ---------------------------------------------------------------- report
def main():
    units = load_units()
    items, rej_items, first_run = ddr_items()
    muds, rej_mud = mud_items(items, first_run)
    all_items = items + muds
    logs, series = load_logs(units)
    by_wb = collections.defaultdict(list)
    for it in all_items:
        by_wb[it["wellbore"]].append(it)

    results = {}
    for (wb, var), cands in series.items():
        results[(wb, var)] = {c: compare(s, by_wb[wb], var) for c, s in cands.items()}

    L = []
    w = L.append
    w("# DDR CROSS-CHECK (base variables) - step 1.4a (evidence only)\n")
    w(f"Generated by `scripts_v3/b07_ddr_crosscheck.py` on {dt.datetime.now():%Y-%m-%d %H:%M}. "
      "No correction is applied and no converted/cleaned dataset is written (that is step 1.4b).\n")
    w("Method:")
    w("- Log values are converted **only from their unit label** (`units.csv`) with "
      "`config_v3.UNIT_LABEL_FACTOR` to the target units: " +
      ", ".join(f"{v} {u}" for v, u in C.TARGET_UNITS.items()) + ". BHI: m/s x3600, N /9806.65, c/s x60, "
      "N.m /1000, Pa /1000, m3/s x60000, kg/m3 /1000; SLB labels kkgf and t = t.")
    w("- DDR reference: every 17.5 in activity comment with a `Drill... from X m to Y m` interval "
      "(cement/shoe/float/plug/rathole drill-outs excluded), clipped to the DDR section; parameters parsed "
      "from the comment text after the interval (cut at 'Meanwhile'/'Simultaneously'). Per parameter: "
      "min, max, midpoint over all values written (ranges `a-b` give min a, max b). DDR units -> target: "
      "bar x100 = kPa, psi x6.894757 = kPa, MT/Ton/t = t (WOB written without a unit is read as t and "
      "flagged), lpm = L/min, kNm = kN.m, m/hr = m/h. F-9: first run only "
      f"(mdDiaHoleStart {first_run['15/9-F-9']:g}).")
    w(f"- Mud: `fluids.csv` samples at Flowline or Active pit, md inside the section and time inside the "
      f"wellbore's drilling window (first start .. last end of its parsed drilling intervals). Log median "
      f"over md +/- {MUD_HALF_WINDOW_M:g} m; DDR [min,max] = all kept samples of the same report.")
    w(f"- Log median per DDR interval needs >= {MIN_ROWS} non-null values of that mnemonic in that stream. "
      "Metrics per candidate: n = matched intervals, ratio = median of (log median / DDR midpoint), "
      "w25 = % of intervals with log median within +/-25 % of the midpoint, in-range = % inside DDR [min,max]. "
      "Where the DDR writes one value (e.g. '4500 lpm') min = max, so in-range is near 0 % by construction "
      "and w25 is the useful metric.")
    w(f"- Verdict: OK if ratio in {OK_LO}-{OK_HI}, else SUSPECT. ROP (DDR ROP is gross, ratio 1-3 "
      f"expected): OK if in-range >= 50 % or ratio in {OK_LO}-{ROP_OK_HI:g}. Best candidate: among "
      "candidates with n >= half the largest n, highest w25 (ROP: highest in-range), ties by |ln ratio|.\n")

    # ---- 1. streams
    w("## 1. Record streams inside the section (G4)\n")
    w("Per SLB log, rows inside the DDR section grouped by which candidate mnemonics are non-null together. "
      f"A signature with >= {MAJOR_STREAM_SHARE:.0%} of the non-empty rows is a stream; rows whose signature "
      "is a subset of exactly one stream join it; rows that carry 2+ stream signatures at once are "
      "`coincident` (excluded from the cross-check). Stream name: `HR` = high-resolution "
      "(median depth step < 0.5 m), `1m` = 1 m step. `empty` = no candidate non-null (other channels).\n")
    w("| Wellbore | Log | Stream | Rows | Median depth step m | Whole-metre depths % | Chunks | "
      "Mnemonics carried (% non-null in stream) | Unit labels |")
    w("|---|---|---|---|---|---|---|---|---|")
    for lg in logs:
        groups = collections.defaultdict(list)
        for r, lab in zip(lg["sec"], lg["labels"]):
            groups[lab].append(r)
        order = sorted(groups, key=lambda k: (k in ("empty", "coincident", "unassigned"), -len(groups[k])))
        for lab in order:
            rs = groups[lab]
            ds = [float(r["depth_md"]) for r in rs]
            whole = 100 * sum(abs(x - round(x)) < 1e-6 for x in ds) / len(ds)
            chunks = sorted({r["source_chunk"] for r in rs})
            carried = [(m, 100 * sum(r[m] != "" for r in rs) / len(rs)) for m in lg["cands"]]
            carried = [(m, p) for m, p in carried if p >= 1]
            cstr = ", ".join(f"{m} {p:.0f}" for m, p in carried) or "-"
            ustr = ", ".join(sorted({f"{m} {units[(lg['wellbore'], lg['log'], m)]}" for m, _ in carried})) or "-"
            w(f"| {lg['wellbore']} | {lg['log']} | {lab} | {len(rs)} | {fmt(median_step(ds), 3)} | {whole:.0f} | "
              f"{len(chunks)} | {cstr} | {ustr} |")
    w("")
    for lg in logs:
        n_un = sum(lab == "unassigned" for lab in lg["labels"])
        if n_un:
            w(f"`unassigned` in {lg['wellbore']}: {n_un} rows that carry candidates of more than one stream "
              "signature but not all of any two; excluded from the cross-check.\n")
    w("BHI logs (F-1, F-1 C, F-11 T2) have one stream (`all`): every candidate is non-null on every row "
      "(EXTRACTION_REPORT section 2).\n")

    # ---- 2. DDR reference values
    w("## 2. DDR reference values\n")
    w("| Wellbore | Drilling intervals | with flow | spp | rpm | torque | wob | rop | Mud samples kept | "
      "Interval span m |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for wb in C.WELLBORES:
        its = [i for i in items if i["wellbore"] == wb]
        ms = [i for i in muds if i["wellbore"] == wb]
        cnt = {v: sum(v in i["params"] for i in its) for v in ("flow", "spp", "rpm", "torque", "wob", "rop")}
        span = f"{min(i['lo_md'] for i in its):g}-{max(i['hi_md'] for i in its):g}" if its else "-"
        w(f"| {wb} | {len(its)} | " + " | ".join(str(cnt[v]) for v in cnt) + f" | {len(ms)} | {span} |")
    w("")
    w("Activities not used: " + ", ".join(f"{k}: {v}" for k, v in sorted(rej_items.items())) + ". "
      "Mud samples not used: " + ", ".join(f"{k}: {v}" for k, v in sorted(rej_mud.items())) + ".\n")
    w("Per-interval values (target units; min-max (mid); raw text as written) are in Appendix A.\n")

    # ---- 3. summary
    w("## 3. Summary: best candidate per wellbore x variable\n")
    w("| Wellbore | Variable | Best candidate (mnemonic [stream]) | Unit label | n | Ratio log/DDR | w25 % | "
      "In-range % | Verdict |")
    w("|---|---|---|---|---|---|---|---|---|")
    suspects, best_of = [], {}
    for wb in C.WELLBORES:
        for var in VARS:
            res = results.get((wb, var), {})
            b = pick_best(var, res)
            if b is None:
                w(f"| {wb} | {var} | - | - | 0 | - | - | - | NO DATA |")
                continue
            r = res[b]
            v = verdict(var, r)
            best_of[(wb, var)] = (b, r, v)
            if v == "SUSPECT":
                suspects.append((wb, var, b, r))
            w(f"| {wb} | {var} | {cand_name(b)} | {series[(wb, var)][b]['label']} | {r['n']} | {fmt(r['ratio'])} | "
              f"{r['w25']:.0f} | {r['inr']:.0f} | **{v}** |" if v == "SUSPECT" else
              f"| {wb} | {var} | {cand_name(b)} | {series[(wb, var)][b]['label']} | {r['n']} | {fmt(r['ratio'])} | "
              f"{r['w25']:.0f} | {r['inr']:.0f} | {v} |")
    w("")

    # ---- 4. suspects
    w("## 4. SUSPECT channels: allowed correction factors only\n")
    w("Every SUSPECT candidate of the full table (section 6), not only best candidates, is tested with the "
      "factors in `config_v3.ALLOWED_CORRECTIONS` whose variable matches (true unit -> target unit, applied on "
      "top of the label-based conversion). No other factor is tried. RPM and ROP have no allowed factor. "
      "A 'yes' counts as evidence for 1.4b only with n >= 5 and w25 >= 50 % after the factor.\n")
    w("| Wellbore | Variable | Candidate | Ratio before | Factor tested | Ratio after | w25 % after | "
      "In-range % after | Brings ratio to 0.75-1.33? |")
    w("|---|---|---|---|---|---|---|---|---|")
    any_s = False
    for wb in C.WELLBORES:
        for var in VARS:
            for c, r in sorted(results.get((wb, var), {}).items()):
                if verdict(var, r) != "SUSPECT":
                    continue
                any_s = True
                facs = {k: f for k, f in C.ALLOWED_CORRECTIONS.items() if f["variable"] == var}
                if not facs:
                    w(f"| {wb} | {var} | {cand_name(c)} | {fmt(r['ratio'])} | none allowed | - | - | - | no |")
                for k, f in facs.items():
                    a = compare(series[(wb, var)][c], by_wb[wb], var, f["factor"])
                    yes = "no"
                    if OK_LO <= a["ratio"] <= OK_HI:
                        yes = "**yes**" if a["n"] >= 5 and a["w25"] >= 50 else "yes, weak (n < 5 or w25 < 50 %)"
                    w(f"| {wb} | {var} | {cand_name(c)} | {fmt(r['ratio'])} | {k} (x{f['factor']:.6g}) | "
                      f"{fmt(a['ratio'])} | {a['w25']:.0f} | {a['inr']:.0f} | {yes} |")
    if not any_s:
        w("| - | - | none | | | | | | |")
    w("")

    # ---- 5. K1-K7
    w("## 5. Known source issues K1-K7\n")
    k_lines = known_issues(results, series, by_wb, logs, units, first_run)
    L.extend(k_lines)

    # ---- 6. full table
    w("## 6. Full table: every wellbore x variable x candidate x stream\n")
    w("| Wellbore | Variable | Candidate | Unit label -> factor | Values in section | n | Ratio | w25 % | "
      "In-range % | Verdict |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for wb in C.WELLBORES:
        for var in VARS:
            for c, s in sorted(series.get((wb, var), {}).items()):
                r = results[(wb, var)][c]
                mark = " (best)" if best_of.get((wb, var), (None,))[0] == c else ""
                w(f"| {wb} | {var} | {cand_name(c)}{mark} | {s['label']} x{s['factor']:.6g} | {len(s['v'])} | "
                  f"{r['n'] if r else 0} | {fmt(r['ratio']) if r else '-'} | {fmt(r['w25'], 0) if r else '-'} | "
                  f"{fmt(r['inr'], 0) if r else '-'} | {verdict(var, r)} |")
    w("")

    # ---- appendix
    w("## Appendix A. Parsed DDR drilling intervals\n")
    w("Values in target units: min-max (mid). Raw = text as written in the DDR comment.\n")
    w("| Wellbore | Report | Start | Interval (raw) | Used m | flow L/min | spp kPa | rpm | torque kN.m | "
      "wob t | rop m/h | Raw parameter text |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for it in items:
        p = it["params"]
        cell = lambda v: (f"{p[v]['lo']:g}-{p[v]['hi']:g} ({p[v]['mid']:g})" if v in p else "")  # noqa: E731
        raw = " / ".join(f"{v}: {p[v]['raw']}" + (" [WOB unit not written, read as t]"
                                                   if "none" in p[v]["unit"] else "") for v in p)
        w(f"| {it['wellbore']} | {it['report_file']} | {it['start'][:16]} | {it['interval_raw']} | "
          f"{it['lo_md']:g}-{it['hi_md']:g} | {cell('flow')} | {cell('spp')} | {cell('rpm')} | {cell('torque')} | "
          f"{cell('wob')} | {cell('rop')} | {raw.replace('|', '/')} |")
    w("")
    w("## Appendix B. Mud samples used\n")
    w("| Wellbore | Report | Time | md | Density g/cm3 | Same-report range |")
    w("|---|---|---|---|---|---|")
    for it in muds:
        p = it["params"]["mud_density"]
        w(f"| {it['wellbore']} | {it['report_file']} | {it['start'][:16]} | {it['from_md']:g} | {p['raw']} | "
          f"{p['lo']:g}-{p['hi']:g} |")
    w("")
    w("## Appendix C. Inputs (SHA-256, to compare with EXTRACTION_REPORT.md section 5)\n")
    w("| File | SHA-256 |")
    w("|---|---|")
    files = sorted(C.EXTRACTED.glob("*.csv")) + [C.DDR_OUT / "activities.csv", C.DDR_OUT / "fluids.csv"]
    for p in files:
        w(f"| `{p.relative_to(C.DATA).as_posix()}` | `{sha256(p)}` |")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT, "items", len(items), "mud", len(muds), "suspects(best)", len(suspects))


def known_issues(results, series, by_wb, logs, units, first_run):
    L = []
    w = L.append

    def res(wb, var, c):
        return results.get((wb, var), {}).get(c)

    def row(wb, var, c, extra=""):
        r = res(wb, var, c)
        if not r:
            return f"| {cand_name(c)} | - | - | - | - | {extra} |"
        return f"| {cand_name(c)} | {r['n']} | {fmt(r['ratio'])} | {r['w25']:.0f} | {r['inr']:.0f} | {extra} |"

    def cands(wb, var, mn=None):
        return sorted(c for c in series.get((wb, var), {}) if mn is None or c[1] in mn)

    head = "| Candidate | n | Ratio | w25 % | In-range % | Note |\n|---|---|---|---|---|---|"
    V = []  # verdict rows: (issue, verdict, numbers)

    def ok(r):
        return r is not None and OK_LO <= r["ratio"] <= OK_HI

    # K1
    w("### K1 F-15 A GS_MWTI / GS_MDOA ppg labelled g/cm3\n")
    w(head)
    k1 = []
    for c in cands("15/9-F-15 A", "mud_density"):
        a = compare(series[("15/9-F-15 A", "mud_density")][c], by_wb["15/9-F-15 A"], "mud_density",
                    C.ALLOWED_CORRECTIONS["ppg->g/cm3"]["factor"])
        r = res("15/9-F-15 A", "mud_density", c)
        k1.append((c[1], r, a))
        w(row("15/9-F-15 A", "mud_density", c, f"after ppg->g/cm3: ratio {fmt(a['ratio']) if a else '-'}, "
                                                f"w25 {fmt(a['w25'], 0) if a else '-'} %"))
    w("")
    conf = all(r and not ok(r) and ok(a) and a["w25"] >= 50 for _, r, a in k1)
    V.append(("K1", "CONFIRMED" if conf else "NOT CONFIRMED",
              "; ".join(f"{m} ratio {fmt(r['ratio'])} -> {fmt(a['ratio'])} after /8.345 (w25 {a['w25']:.0f} %)"
                        for m, r, a in k1)))
    # K2
    w("### K2 F-15 A WOB: GS_SWOB instead of SWOB\n")
    w(head)
    for c in cands("15/9-F-15 A", "wob"):
        w(row("15/9-F-15 A", "wob", c, f"label {series[('15/9-F-15 A', 'wob')][c]['label']}"))
    w("")
    g = res("15/9-F-15 A", "wob", ("log", "GS_SWOB", "1m"))
    s_ = res("15/9-F-15 A", "wob", ("log", "SWOB", "HR"))
    V.append(("K2", "CONFIRMED" if ok(g) and not ok(s_) else "NOT CONFIRMED",
              f"GS_SWOB ratio {fmt(g['ratio'])}, w25 {g['w25']:.0f} %; SWOB ratio {fmt(s_['ratio'])}, "
              f"w25 {s_['w25']:.0f} %; no allowed factor fixes SWOB (kN->t gives 0.05)"))
    # K3
    w("### K3 F-7 ROP5 at 210-328 m\n")
    wb = "15/9-F-7"
    w("| Candidate | Depth part | n | Ratio | w25 % | In-range % | Log p50 / p90 m/h in part |")
    w("|---|---|---|---|---|---|---|")
    for c in cands(wb, "rop"):
        s = series[(wb, "rop")][c]
        for name, (lo, hi) in (("210-328 m", (210, 328)), ("328-915 m", (328, 915))):
            its = [i for i in by_wb[wb] if i["hi_md"] > lo and i["lo_md"] < hi and "rop" in i["params"]]
            r = compare(s, its, "rop")
            vals = sorted(v for d, v in zip(s["d"], s["v"]) if lo <= d <= hi)
            pq = (f"{vals[len(vals) // 2]:.1f} / {vals[int(0.9 * (len(vals) - 1))]:.1f}" if vals else "-")
            w(f"| {cand_name(c)} | {name} | {r['n'] if r else 0} | {fmt(r['ratio']) if r else '-'} | "
              f"{fmt(r['w25'], 0) if r else '-'} | {fmt(r['inr'], 0) if r else '-'} | {pq} |")
    its = [i for i in by_wb[wb] if i["lo_md"] < 328 and "rop" in i["params"]]
    w("\nDDR ROP in intervals overlapping 210-328 m: " +
      ("; ".join(f"{i['interval_raw']}: {i['params']['rop']['raw']}" for i in its) or "none written") + "\n")
    w("Without a written ROP, the DDR gross ROP of each drilling activity (interval length / activity hours, "
      "an upper bound on time-averaged ROP only if all hours were drilling) is compared with the log medians:\n")
    w("| DDR interval | Hours | DDR gross ROP m/h | ROP [1m] median | ROP5 [HR] median |")
    w("|---|---|---|---|---|")
    for i in sorted((i for i in by_wb[wb] if i["lo_md"] < 360 and i["end"]), key=lambda i: i["lo_md"]):
        h = (parse_time(i["end"]) - parse_time(i["start"])).total_seconds() / 3600
        meds = []
        for mn in ("ROP", "ROP5"):
            c = [c for c in cands(wb, "rop") if c[1] == mn]
            med = window_median(series[(wb, "rop")][c[0]], i["lo_md"], i["hi_md"])[0] if c else None
            meds.append(fmt(med, 1))
        w(f"| {i['lo_md']:g}-{i['hi_md']:g} m | {h:.2f} | {(i['to_md'] - i['from_md']) / h:.1f} | "
          f"{meds[0]} | {meds[1]} |")
    w("")
    w("Log ROP medians in 5 m bins (m/h), 210-360 m:\n")
    w("| Bin m | ROP5 [HR] n | ROP5 [HR] median | ROP [1m] n | ROP [1m] median |")
    w("|---|---|---|---|---|")
    sr5 = series[(wb, "rop")][("log", "ROP5", "HR")]
    sr1 = series[(wb, "rop")][("log", "ROP", "1m")]
    bad = []
    for a in range(210, 360, 5):
        v5 = [v for d, v in zip(sr5["d"], sr5["v"]) if a <= d < a + 5]
        v1 = [v for d, v in zip(sr1["d"], sr1["v"]) if a <= d < a + 5]
        m5 = st.median(v5) if v5 else None
        if m5 is not None and m5 > 100:
            bad.append(a)
        w(f"| {a}-{a + 5} | {len(v5)} | {fmt(m5, 1)} | {len(v1)} | {fmt(st.median(v1) if v1 else None, 1)} |")
    w("")
    if bad:
        end = max(bad) + 5
        after = [st.median(v) for a in range(end, end + 30, 5)
                 if (v := [x for d, x in zip(sr5["d"], sr5["v"]) if a <= d < a + 5])]
        gross = [(i["to_md"] - i["from_md"]) / ((parse_time(i["end"]) - parse_time(i["start"])).total_seconds() / 3600)
                 for i in by_wb[wb] if i["hi_md"] <= end and i["end"]]
        r1 = [(i["interval_raw"], window_median(sr1, i["lo_md"], i["hi_md"])[0]) for i in by_wb[wb]
              if i["hi_md"] <= end]
        V.append(("K3", "CONFIRMED (corrupt span from the data below)",
                  f"ROP5 5 m-bin median > 100 m/h in {len(bad)} of {(end - min(bad)) // 5} bins between "
                  f"{min(bad)} and {end} m; next 30 m: {', '.join(f'{x:.0f}' for x in after)} m/h. DDR gross ROP "
                  f"there {min(gross):.1f}-{max(gross):.1f} m/h. ROP [1m] per DDR interval up to {end} m: " +
                  ", ".join(f"{fmt(m, 0)}" for _, m in r1) + " m/h (no clean fallback where it is > 100)"))
    else:
        V.append(("K3", "NOT CONFIRMED", "no ROP5 5 m bin above 100 m/h in 210-360 m"))
    # K4
    w("### K4 F-4 MWTI flat 1.280 placeholder\n")
    wb = "15/9-F-4"
    w(head)
    for c in cands(wb, "mud_density"):
        s = series[(wb, "mud_density")][c]
        cnt = collections.Counter(round(v, 3) for v in s["v"])
        top = ", ".join(f"{k:g}: {100 * n / len(s['v']):.0f} %" for k, n in cnt.most_common(3))
        w(row(wb, "mud_density", c, f"{len(s['v'])} values; most common {top}; distinct {len(cnt)}"))
    ms = [i["params"]["mud_density"]["mid"] for i in by_wb[wb] if "mud_density" in i["params"]]
    w(f"\nDDR flowline/active-pit densities while drilling: {', '.join(f'{x:g}' for x in sorted(set(ms))) or 'none'}"
      f" g/cm3 ({len(ms)} samples), so K4 cannot be tested with a DDR ratio. Same check on the other "
      "SLB tophole logs (also without flowline/active-pit samples):\n")
    w("| Wellbore | Mnemonic | Values in section | Distinct values | Most common (share) |")
    w("|---|---|---|---|---|")
    for wb2 in ("15/9-F-4", "15/9-F-7", "15/9-F-9"):
        for c in cands(wb2, "mud_density"):
            v = series[(wb2, "mud_density")][c]["v"]
            cnt = collections.Counter(round(x, 3) for x in v)
            w(f"| {wb2} | {cand_name(c)} | {len(v)} | {len(cnt)} | " +
              ", ".join(f"{k:g} ({100 * n / len(v):.0f} %)" for k, n in cnt.most_common(3)) + " |")
    v4 = series[(wb, "mud_density")][("log", "MWTI", "1m")]["v"]
    c4 = collections.Counter(round(x, 3) for x in v4)
    V.append(("K4", "CONFIRMED (no DDR ratio possible)" if len(c4) == 1 else "NOT CONFIRMED",
              f"MWTI {len(v4)} values, {len(c4)} distinct ({c4.most_common(1)[0][0]:g}); no flowline/active-pit "
              "sample while drilling, so no DDR ratio. Other flat tophole channels: " +
              ", ".join(f"{w_} MWTI {len(c_)} distinct ({c_.most_common(1)[0][0]:g})" for w_, c_ in
                        ((w2, collections.Counter(round(x, 3) for x in series[(w2, "mud_density")][("log", "MWTI", "1m")]["v"]))
                         for w2 in ("15/9-F-7", "15/9-F-9")))))
    fl = [f for f in csv.DictReader(open(C.DDR_OUT / "fluids.csv", encoding="utf-8")) if f["wellbore"] == wb]
    w("\nF-4 DDR mud samples are all 'Reserve pit' (not used): " +
      ", ".join(sorted({f"{f['density']} g/cm3 {f['mud_type']}" for f in fl})) +
      ". The section was drilled with seawater/spud mud (comments: 'hi-vis' sweeps; displaced to 1.40 OBM only "
      "after TD); none of these is a flowline/active-pit value taken while drilling.\n")
    # K5
    w("### K5 F-10: 12.25 in log vs 17.5 in log\n")
    wb = "15/9-F-10"
    lg = {l_["short"]: l_ for l_ in logs if l_["wellbore"] == wb}
    w("| Mnemonic | Depths in both logs (section) | Identical raw value % | 12.25 log: non-null in section | "
      "17.5 log: non-null in section |")
    w("|---|---|---|---|---|")
    a, b = lg["12.25 log"], lg["17.5 log"]
    k5 = []
    for m in a["cands"]:
        da = {r["depth_md"]: r[m] for r in a["sec"] if r.get(m, "") != ""}
        db = {r["depth_md"]: r[m] for r in b["sec"] if r.get(m, "") != ""}
        both = set(da) & set(db)
        same = sum(float(da[d]) == float(db[d]) for d in both)
        k5.append((m, len(both), same, len(da)))
        w(f"| {m} | {len(both)} | {fmt(100 * same / len(both), 1) if both else '-'} | {len(da)} | {len(db)} |")
    w("")
    w(head)
    for var in ("rop", "wob", "spp", "mud_density"):
        for c in cands(wb, var):
            w(row(wb, var, c, var))
    w("")
    drill = [x for x in k5 if not x[0].startswith("GS_")]
    gs = [x for x in k5 if x[0].startswith("GS_")]
    V.append(("K5", "CONFIRMED" if all(x[2] == x[1] > 0 for x in drill) and all(x[3] == 0 for x in gs)
              else "NOT CONFIRMED",
              f"drilling channels identical at all {min(x[1] for x in drill)}-{max(x[1] for x in drill)} common "
              f"depths; the 12.25 log has more section rows ({max(x[3] for x in drill)} vs "
              f"{max(x[1] for x in drill)}); GS_* incl. GS_MWTI are empty in the 12.25 log, GS_MWTI ratio "
              f"{fmt(res(wb, 'mud_density', ('17.5 log', 'GS_MWTI', '1m'))['ratio'])} in the 17.5 log"))
    # K6
    w("### K6 F-9 A never used for F-9\n")
    f9 = [l_ for l_ in logs if l_["wellbore"] == "15/9-F-9"][0]
    ds = [float(r["depth_md"]) for r in f9["sec"]]
    w(f"- `config_v3.WELLBORES['15/9-F-9']` lists one log only: '{f9['log']}' (wellbore folder `.../1/`, "
      f"the F-9 main bore); no F-9 A log was extracted in 1.3. Rows in section {len(ds)}, md "
      f"{min(ds):g}-{max(ds):g}.")
    f9i = by_wb["15/9-F-9"]
    if f9i:
        w(f"- DDR intervals used for F-9: {len(f9i)} (first run, mdDiaHoleStart {first_run['15/9-F-9']:g}), "
          f"reports {min(i['report_file'] for i in f9i)} .. {max(i['report_file'] for i in f9i)}. "
          "The 2008-08 run (mdDiaHoleStart 919) is excluded.\n")
    V.append(("K6", "CONFIRMED (by construction)", f"only the F-9 main-bore log is configured/extracted; "
              f"section rows md {min(ds):g}-{max(ds):g}; DDR first run only"))
    # K7
    w("### K7 re-verification (F-12 SPPA, F-12 TQA, F-11 T2 RPM)\n")
    w(head)
    k7 = {}
    for var, key in (("spp", "psi->kPa"), ("torque", "kft.lbf->kN.m")):
        f = C.ALLOWED_CORRECTIONS[key]["factor"]
        for c in cands("15/9-F-12", var):
            a = compare(series[("15/9-F-12", var)][c], by_wb["15/9-F-12"], var, f)
            k7[(var, c)] = (res("15/9-F-12", var, c), a)
            w(row("15/9-F-12", var, c, f"F-12 {var}; after {key}: ratio {fmt(a['ratio']) if a else '-'}, "
                                       f"w25 {fmt(a['w25'], 0) if a else '-'} %"))
    wb = "15/9-F-11 T2"
    for c in cands(wb, "rpm"):
        s = series[(wb, "rpm")][c]
        v = sorted(s["v"])
        q = lambda p: v[int(p * (len(v) - 1))]  # noqa: E731
        ddr_max = max((i["params"]["rpm"]["hi"] for i in by_wb[wb] if "rpm" in i["params"]), default=float("nan"))
        hi = sum(x > 1.5 * ddr_max for x in v)
        w(row(wb, "rpm", c, f"F-11 T2 rpm (rev/min): p1 {q(0.01):.0f}, p50 {q(0.5):.0f}, p99 {q(0.99):.0f}, "
                            f"max {v[-1]:.0f}; DDR max {ddr_max:g}; values > 1.5 x DDR max: {hi} "
                            f"({100 * hi / len(v):.2f} %); < 0: {sum(x < 0 for x in v)}"))
        k7["rpm"] = (hi, sum(x < 0 for x in v), v[-1], ddr_max, res(wb, "rpm", c))
    w("")
    for var, key, label in (("spp", "psi->kPa", "K7a F-12 SPPA psi labelled kPa"),
                            ("torque", "kft.lbf->kN.m", "K7b F-12 TQA kft.lbf labelled kN.m")):
        for kk, val in k7.items():
            if kk == "rpm" or kk[0] != var:
                continue
            c, (r, a) = kk[1], val
            yes = r and not ok(r) and ok(a) and a["w25"] >= 50
            V.append((label, "CONFIRMED" if yes else "REJECTED",
                      f"{cand_name(c)}: ratio {fmt(r['ratio'])} (w25 {r['w25']:.0f} %) -> {fmt(a['ratio'])} "
                      f"(w25 {a['w25']:.0f} %) after {key}" +
                      ("; SPPA is non-null only in the HR stream, so 'one stream' = the whole channel" if var == "spp"
                       else "")))
    hi, neg, mx, ddr_max, r = k7["rpm"]
    V.append(("K7c F-11 T2 RPM outliers", "CONFIRMED (range issue, not units)",
              f"SURF_RPM ratio {fmt(r['ratio'])} (w25 {r['w25']:.0f} %) after c/s x60; {hi} values > 1.5 x DDR max "
              f"{ddr_max:g} rev/min, max {mx:.0f}, {neg} negative"))
    # RPM string vs bit
    w("### Other finding: surface (string) RPM vs bit RPM in the SLB tophole wells\n")
    w("The DDR comparison above uses surface/string RPM only (values written after 'Bit' are skipped). "
      "Every RPM mention of the interval comment is listed here next to the log RPM median:\n")
    w("| Wellbore | DDR interval | RPM mentions as written | RPM [1m] log median rev/min |")
    w("|---|---|---|---|")
    for wb in ("15/9-F-4", "15/9-F-7", "15/9-F-9"):
        c = cands(wb, "rpm")
        for i in sorted(by_wb[wb], key=lambda i: i["lo_md"]):
            if "rpm_mentions" not in i:
                continue
            med = window_median(series[(wb, "rpm")][c[0]], i["lo_md"], i["hi_md"])[0] if c else None
            w(f"| {wb} | {i['lo_md']:g}-{i['hi_md']:g} m | {' ; '.join(i['rpm_mentions']) or '-'} | {fmt(med, 0)} |")
    w("")
    rr = {wb: res(wb, "rpm", ("log", "RPM", "1m")) for wb in ("15/9-F-4", "15/9-F-7", "15/9-F-9")}
    V.append(("New (not in K1-K7): SLB tophole RPM = bit RPM?", "OPEN - needs a decision in 1.4b",
              "log RPM / DDR string RPM: " + ", ".join(f"{wb} {fmt(r['ratio'])}" for wb, r in rr.items()) +
              "; F-9 log RPM matches the DDR 'Bit RPM' values (table above). No allowed factor applies"))
    out = ["### Verdicts\n", "| Issue | Verdict | Numbers |", "|---|---|---|"]
    out += [f"| {k} | {v} | {t} |" for k, v, t in V]
    return out + [""] + L


if __name__ == "__main__":
    main()
