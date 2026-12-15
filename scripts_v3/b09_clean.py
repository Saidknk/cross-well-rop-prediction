"""Step 1.5: cleaning of data_v3/base/converted/*.csv (step 1.4b), per wellbore, in this order:
a) section clip to the DDR 17.5 in section (F-9 also <= end of its log);
b) row-level on-bottom pre-filter: drop a row if any PRESENT rop/wob/rpm is <= 0;
c) G5 range filter per variable, value level (config_v3.G5_RANGES);
d) 1 m bins (depth_m = floor(depth_md)), median per bin and variable (streams merge here);
e) bin-level on-bottom filter: keep a bin only if the rop, wob and rpm medians are present and > 0.
This is the PLAN 1.5 order; b+e implement its on-bottom filter for interleaved streams (G4). The swapped
order (ranges before on-bottom) is also run, for the report's evidence only.
Writes data_v3/base/clean/volve_17_5_clean_base.csv and data_v3/base/CLEANING_REPORT.md."""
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

CONVERTED = C.DATA / "converted"
CORRECTIONS = C.DATA / "DATA_CORRECTIONS.md"
CLEAN = C.DATA / "clean"
OUT_CSV = CLEAN / "volve_17_5_clean_base.csv"
OUT_MD = C.DATA / "CLEANING_REPORT.md"
VARS = list(C.TARGET_UNITS)
ROP_FLAG_PCT = 2.0  # flag a wellbore that loses more than this % of its rop values to the 200 m/h cap
SPAN_GAP_M = 5.0  # depths closer than this are reported as one span


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def check_inputs():
    """G9: converted files must have the MD5 recorded in DATA_CORRECTIONS.md section 5."""
    rec = dict(re.findall(r"\| `(converted/[^`]+)` \| \d+ \| [^|]+ \| `[0-9a-f]{64}` \| `([0-9a-f]{32})` \|",
                          CORRECTIONS.read_text(encoding="utf-8")))
    out = []
    for wb in C.WELLBORES:
        p = CONVERTED / f"{C.safe_name(wb)}.csv"
        key = f"converted/{p.name}"
        if rec.get(key) != md5(p):
            sys.exit(f"STOP (G9): {key} MD5 {md5(p)} differs from DATA_CORRECTIONS.md ({rec.get(key)})")
        out.append((key, rec[key]))
    return out


def fnum(s):
    return float(s) if s != "" else None


def in_range(var, v):
    lo, hi = C.G5_RANGES[var]
    return lo <= v <= hi


def off_bottom(r):
    return any(r[v] is not None and r[v] <= 0 for v in C.ON_BOTTOM_VARS)


def range_filter(rows, stats=None):
    for r in rows:
        for var in VARS:
            v = r[var]
            if v is not None and not in_range(var, v):
                if stats is not None:
                    side = "low" if v < C.G5_RANGES[var][0] else "high"
                    stats[(var, side)] += 1
                r[var] = None
    return [r for r in rows if any(r[v] is not None for v in VARS)]


def bin_rows(rows):
    bins = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in rows:
        b = math.floor(r["depth_md"])
        for var in VARS:
            if r[var] is not None:
                bins[b][var].append(r[var])
    return {b: {var: (st.median(vs[var]) if vs.get(var) else None) for var in VARS} for b, vs in bins.items()}


def bin_on_bottom(bins):
    return {b: m for b, m in bins.items() if all(m[v] is not None and m[v] > 0 for v in C.ON_BOTTOM_VARS)}


def spans(depths):
    if not depths:
        return "-"
    d = sorted(depths)
    out, a, prev = [], d[0], d[0]
    for x in d[1:]:
        if x - prev > SPAN_GAP_M:
            out.append((a, prev))
            a = x
        prev = x
    out.append((a, prev))
    txt = ", ".join(f"{x:.0f}-{y:.0f}" if y - x >= 1 else f"{x:.0f}" for x, y in out[:8])
    return txt + (f" (+{len(out) - 8} more)" if len(out) > 8 else "")


def clean_wellbore(wb, cfg):
    p = CONVERTED / f"{C.safe_name(wb)}.csv"
    raw = [dict(depth_md=float(r["depth_md"]), **{v: fnum(r[v]) for v in VARS})
           for r in csv.DictReader(open(p, encoding="utf-8"))]
    top, bot = cfg["top_md"], min(cfg["bottom_md"], C.LOG_END_MD.get(wb, math.inf))
    S = collections.Counter()
    S["rows in"] = len(raw)
    # a) section clip
    rows = [dict(r) for r in raw if top <= r["depth_md"] <= bot]
    S["rows removed: section clip"] = len(raw) - len(rows)
    clipped = [dict(r) for r in rows]
    # b) row-level on-bottom pre-filter
    n0 = len(rows)
    rows = [r for r in rows if not off_bottom(r)]
    S["rows removed: row-level on-bottom"] = n0 - len(rows)
    for var in VARS:
        S[(var, "values before range")] = sum(r[var] is not None for r in rows)
    rop = [(r["depth_md"], r["rop"]) for r in rows if r["rop"] is not None]
    ropx = dict(n=len(rop), gt150=[d for d, v in rop if v > 150], gt200=[d for d, v in rop if v > 200])
    # c) G5 ranges (value level)
    n0 = len(rows)
    rows = range_filter(rows, S)
    S["rows removed: all values out of range"] = n0 - len(rows)
    # d) 1 m medians, e) bin-level on-bottom
    bins = bin_rows(rows)
    kept = bin_on_bottom(bins)
    S["bins before bin-level on-bottom"] = len(bins)
    S["bins removed: bin-level on-bottom"] = len(bins) - len(kept)
    S["bins kept"] = len(kept)
    # evidence only: the swapped order (ranges before on-bottom), not used for the output
    alt = bin_on_bottom(bin_rows([r for r in range_filter([dict(r) for r in clipped]) if not off_bottom(r)]))
    neg = {v: sum(r[v] is not None and r[v] < 0 for r in clipped) for v in C.ON_BOTTOM_VARS}
    return kept, S, ropx, dict(bins=alt, neg=neg), (top, bot)


def fmt(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def main():
    inputs = check_inputs()
    CLEAN.mkdir(parents=True, exist_ok=True)
    res, order_cmp = {}, {}
    for wb, cfg in C.WELLBORES.items():
        kept, S, ropx, alt, sec = clean_wellbore(wb, cfg)
        res[wb] = (kept, S, ropx, sec)
        order_cmp[wb] = compare_orders(kept, alt)
        print(f"{wb:13} bins kept {S['bins kept']:5}")
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["wellbore", "family", "depth_m"] + VARS + ["locked_test"])
        for wb in sorted(res):
            fam = C.WELLBORES[wb]["family"]
            for b in sorted(res[wb][0]):
                m = res[wb][0][b]
                w.writerow([wb, fam, b] + ["" if m[v] is None else repr(m[v]) for v in VARS] +
                           [fam == C.LOCKED_FAMILY])
    report(res, inputs, order_cmp)


def compare_orders(kept, alt):
    """PLAN order (output) vs swapped order (ranges before on-bottom): bins that differ, effect size."""
    a = alt["bins"]
    common = [b for b in set(kept) & set(a) if kept[b] != a[b]]
    eff = {}
    for v in VARS:
        rel = [abs(a[b][v] - kept[b][v]) / abs(kept[b][v]) for b in common
               if a[b][v] is not None and kept[b][v] not in (None, 0)]
        rel = [x for x in rel if x > 0]
        if rel:
            eff[v] = (len(rel), 100 * st.median(rel), 100 * max(rel))
    return dict(neg=alt["neg"], n_plan=len(kept), n_alt=len(a), differ=len(common),
                only_alt=sorted(set(a) - set(kept)), only_plan=sorted(set(kept) - set(a)), eff=eff)


def report(res, inputs, order_cmp):
    L = []
    w = L.append
    w("# CLEANING REPORT - step 1.5\n")
    w(f"Generated by `scripts_v3/b09_clean.py` on {dt.datetime.now():%Y-%m-%d %H:%M}. Input: "
      "`data_v3/base/converted/*.csv` (step 1.4b; MD5 checked against DATA_CORRECTIONS.md section 5). Output: "
      "`data_v3/base/clean/volve_17_5_clean_base.csv`, one row per wellbore x 1 m bin, mud density not imputed.\n")
    w("Order per wellbore (PLAN 1.5: section clip, on-bottom filter, physical ranges, 1 m medians):")
    w("- a) section clip to the DDR 17.5 in section [top, bottom] (F-9: also <= 633.536 m, end of its log);")
    w("- b) row-level on-bottom pre-filter: a row is dropped if any of rop, wob, rpm that is present in it is <= 0;")
    w("- c) G5 range filter per variable, value level (outside -> empty): " +
      ", ".join(f"{v} {lo:g}-{hi:g} {C.TARGET_UNITS[v]}" for v, (lo, hi) in C.G5_RANGES.items()) +
      " (inclusive; a row left with no value is dropped);")
    w("- d) 1 m bins, depth_m = floor(depth_md); median per bin and variable of the remaining values "
      "(the streams merge here);")
    w("- e) bin-level on-bottom filter: a bin is kept only if its rop, wob and rpm medians are all present and > 0.\n")
    w("**Implementation note (G4).** PLAN 1.5 defines on-bottom as WOB > 0, RPM > 0, ROP > 0. Because the SLB "
      "logs interleave record streams, one row may carry only some of rop/wob/rpm (e.g. F-4 rop from the HR "
      "stream, wob/rpm from the 1 m stream; F-15 A GS_ROP/GS_SWOB from the 1 m stream, rpm from HR). Steps b + e "
      "implement the PLAN on-bottom filter for such data: b removes every row recorded while one of its "
      "present on-bottom channels is <= 0, e applies the full rule to the merged 1 m bin. This is a documented "
      "implementation detail, not a change of the rule.\n")
    w("**Order evidence: why on-bottom comes before the ranges (PLAN order).** The step 1.5 request first "
      "listed the range filter before the on-bottom filter. The script also runs that swapped order (clip, "
      "ranges, row on-bottom, medians, bin on-bottom) for comparison only; it is not used for the output. With "
      "the swapped order a negative WOB is first emptied by the range filter, so its row survives the on-bottom "
      "check and its rop/rpm/torque/spp/flow (recorded off bottom) enter the 1 m medians. With the PLAN order "
      "WOB <= 0 marks the row as off bottom and the whole row is dropped. The user confirmed the PLAN order "
      "(the swapped order was an error in the instruction, not a rule change).\n")
    w("| Wellbore | Negative rop / wob / rpm values in section | Bins kept PLAN / swapped | Bins with different "
      "medians | Bins only in swapped | Effect per variable (bins changed, median / max relative change) |")
    w("|---|---|---|---|---|---|")
    for wb, oc in order_cmp.items():
        neg = " / ".join(str(oc["neg"][v]) for v in C.ON_BOTTOM_VARS)
        eff = "; ".join(f"{v} {n} bins, {md:.1f} % / {mx:.1f} %" for v, (n, md, mx) in oc["eff"].items()) or "none"
        extra = ", ".join(map(str, oc["only_alt"])) or "-"
        if oc["only_plan"]:
            extra += " (only in PLAN: " + ", ".join(map(str, oc["only_plan"])) + ")"
        w(f"| {wb} | {neg} | {oc['n_plan']} / {oc['n_alt']} | {oc['differ']} | {extra} | {eff} |")
    w("")

    # 1. per rule
    w("## 1. Removed per wellbore and rule\n")
    w("Rows = converted rows (one per source row and stream). Values = individual variable values.\n")
    w("| Wellbore | Rows in | Removed: section clip (rows) | Removed: row-level on-bottom (rows) | Removed: G5, "
      "rows left empty | 1 m bins | Removed: bin-level on-bottom (bins) | **Bins kept** |")
    w("|---|---|---|---|---|---|---|---|")
    for wb, (kept, S, _, sec) in res.items():
        w(f"| {wb} | {S['rows in']} | {S['rows removed: section clip']} | {S['rows removed: row-level on-bottom']} | "
          f"{S['rows removed: all values out of range']} | {S['bins before bin-level on-bottom']} | "
          f"{S['bins removed: bin-level on-bottom']} | **{S['bins kept']}** |")
    w("")
    w("G5 range filter, values removed per variable (below / above the range; % of the variable's values "
      "entering the range filter, i.e. after clip and row-level on-bottom):\n")
    w("| Wellbore | " + " | ".join(f"{v} ({C.G5_RANGES[v][0]:g}-{C.G5_RANGES[v][1]:g})" for v in VARS) + " |")
    w("|---|" + "---|" * len(VARS))
    for wb, (_, S, _, _) in res.items():
        cells = []
        for v in VARS:
            lo, hi, n = S[(v, "low")], S[(v, "high")], S[(v, "values before range")]
            cells.append(f"{lo} / {hi}" + (f" ({100 * (lo + hi) / n:.1f} %)" if n and lo + hi else ""))
        w(f"| {wb} | " + " | ".join(cells) + " |")
    w("")
    w("Section used per wellbore (m MD): " + ", ".join(f"{wb.replace('15/9-', '')} {a:g}-{b:g}"
                                                   for wb, (_, _, _, (a, b)) in res.items()) + ".\n")

    # 2. rop high values
    w("## 2. High ROP values (just before the range filter: after section clip and row-level on-bottom)\n")
    w(f"Depth spans merge values less than {SPAN_GAP_M:g} m apart. Flag: more than {ROP_FLAG_PCT:g} % of the "
      "wellbore's rop values removed by the 200 m/h cap.\n")
    w("| Wellbore | rop values | > 150 m/h | Depth spans > 150 | > 200 m/h (removed) | % removed | Depth spans > 200 | Flag |")
    w("|---|---|---|---|---|---|---|---|")
    flagged = []
    for wb, (_, _, rx, _) in res.items():
        pct = 100 * len(rx["gt200"]) / rx["n"] if rx["n"] else 0
        flag = pct > ROP_FLAG_PCT
        if flag:
            flagged.append((wb, pct))
        w(f"| {wb} | {rx['n']} | {len(rx['gt150'])} | {spans(rx['gt150'])} | {len(rx['gt200'])} | {pct:.2f} | "
          f"{spans(rx['gt200'])} | {'**> ' + format(ROP_FLAG_PCT, 'g') + ' %**' if flag else ''} |")
    w("")
    w("Flagged: " + (", ".join(f"**{wb} ({p:.1f} %)**" for wb, p in flagged) if flagged else "none") +
      ". F-4 (locked test, G8) is reported but no decision is taken on it.\n")

    # 3. eligibility
    w("## 3. PLAN 1.2 eligibility\n")
    w(f"Eligible if >= {C.ELIGIBLE_MIN_BINS} kept 1 m bins have non-null " + ", ".join(C.ELIGIBLE_VARS) +
      " (mud density may be missing).\n")
    w("| Wellbore | Family | Bins kept | Bins with all 6 non-null | Eligible |")
    w("|---|---|---|---|---|")
    elig = []
    for wb, (kept, S, _, _) in res.items():
        n6 = sum(all(m[v] is not None for v in C.ELIGIBLE_VARS) for m in kept.values())
        ok = n6 >= C.ELIGIBLE_MIN_BINS
        if ok:
            elig.append(wb)
        w(f"| {wb} | {C.WELLBORES[wb]['family']} | {S['bins kept']} | {n6} | {'yes' if ok else '**NO**'} |")
    w("")
    fams = sorted({C.WELLBORES[wb]["family"] for wb in elig}, key=lambda f: int(f.split("-")[1]))
    sel = [f for f in fams if f != C.LOCKED_FAMILY]
    w(f"**Eligible wellbores ({len(elig)}):** {', '.join(elig)}.  ")
    w(f"**Families ({len(fams)}):** {', '.join(fams)}: {len(sel)} for selection ({', '.join(sel)}) + "
      f"{C.LOCKED_FAMILY} locked (G8).")
    failed = [wb for wb in C.WELLBORES if wb not in elig]
    w(("**Not eligible: " + ", ".join(failed) + "** - reported, no rule changed.") if failed else
      "All 10 wellbores pass; this matches the expected list in PLAN 1.2.")
    w("")

    # 4. stats
    w("## 4. Per wellbore: min / median / max of each variable (kept bins)\n")
    w("| Wellbore | " + " | ".join(f"{v} {C.TARGET_UNITS[v]}" for v in VARS) + " | mud_density missing % |")
    w("|---|" + "---|" * (len(VARS) + 1))
    for wb, (kept, _, _, _) in res.items():
        cells = []
        for v in VARS:
            vs = sorted(m[v] for m in kept.values() if m[v] is not None)
            nd = 0 if v in ("spp", "flow") else 3 if v == "mud_density" else 1
            cells.append(f"{fmt(vs[0], nd)} / {fmt(st.median(vs), nd)} / {fmt(vs[-1], nd)}" if vs else "-")
        miss = 100 * sum(m["mud_density"] is None for m in kept.values()) / len(kept) if kept else 0
        w(f"| {wb} | " + " | ".join(cells) + f" | {miss:.1f} |")
    w("")

    # 5. files
    w("## 5. Files (G9)\n")
    w("| File | Rows | SHA-256 | MD5 |")
    w("|---|---|---|---|")
    n = sum(len(k) for k, *_ in res.values())
    w(f"| `clean/{OUT_CSV.name}` | {n} | `{hashlib.sha256(OUT_CSV.read_bytes()).hexdigest()}` | `{md5(OUT_CSV)}` |")
    w("")
    w("Inputs (MD5 = DATA_CORRECTIONS.md section 5): " + "; ".join(f"`{k}` `{m}`" for k, m in inputs) + ".")
    OUT_MD.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT_CSV, n, "rows;", OUT_MD)


if __name__ == "__main__":
    main()
