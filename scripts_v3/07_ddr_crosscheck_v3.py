"""v3 step 4 (V3_SPEC s.3a, s.10): hook-load DDR cross-check, or the pre-declared plausibility fallback.
- DDR: verdict-eligible statements = data_v3/ddr/hook_weights.csv rows with type free_rotating / string and the
  activity md inside the section. A wellbore with >= 3 of them gets the DDR comparison (log on-bottom
  hook_load + wob x 9.80665 vs the DDR weight); with fewer, the s.3a plausibility fallback on the 1 m bins:
  (i) < 1 % of the values outside the G5 range 0-5000 kN; (ii) Spearman(hook_load, depth_m) > 0;
  (iii) every 100 m interval median within x0.67-x1.5 of the neighbouring interval's median.
- Data: the selected channel (data_v3/hookload_channels.csv) from data_v3/extracted, used section, converted
  label-based to kN (HOOKLOAD_TO_KN, the step 5 factors), 1 m medians, before cleaning.
- No correction factor is ever applied; a failed check -> SUSPECT, kept as recorded, limitation. STOP only if a
  DDR ratio points to a unit-label error (x1000, x9.80665, x4.448).
Writes data_v3/hookload_check.csv and data_v3/DDR_CROSSCHECK_v3.md (hook load; inclination summary of step 3)."""
import csv
import datetime as dt
import hashlib
import math
import statistics as st
import sys

from scipy import stats

sys.dont_write_bytecode = True
import config_v3 as C  # noqa: E402

UNIT_ERROR_FACTORS = (1000.0, 9.80665, 4.448)
OUT = C.DATA3 / "DDR_CROSSCHECK_v3.md"


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def selected():
    return {r["wellbore"]: r for r in csv.DictReader(open(C.DATA3 / "hookload_channels.csv", encoding="utf-8"))
            if r["selected"] == "yes"}


def extracted_path(wb, log):
    return C.EXTRACTED3 / f"{C.safe_name(wb)}__{C.safe_name(log)}.csv"


def bins_kN(wb, sel):
    top, ub = C.WELLBORES[wb]["top_md"], C.used_bottom(wb)
    fac = C.HOOKLOAD_TO_KN[sel["unit"]]
    raw, by = [], {}
    for r in csv.DictReader(open(extracted_path(wb, sel["log"]), encoding="utf-8")):
        d = float(r["depth_md"])
        v = r.get(sel["mnemonic"], "")
        if v == "" or not (top <= d <= ub):
            continue
        x = float(v) * fac
        raw.append(x)
        by.setdefault(math.floor(d), []).append(x)
    return raw, {b: st.median(v) for b, v in sorted(by.items())}


def plausibility(raw, bins):
    lo, hi = C.G5_RANGES_V3["hook_load"]
    out_pct = 100 * sum(1 for x in raw if not (lo <= x <= hi)) / len(raw)
    ds = list(bins)
    rho = stats.spearmanr(ds, [bins[b] for b in ds]).statistic
    iv = {}
    for b, v in bins.items():
        iv.setdefault(b // 100 * 100, []).append(v)
    med = {k: st.median(v) for k, v in sorted(iv.items())}
    ks = list(med)
    ratios = [(ks[i], ks[i + 1], med[ks[i + 1]] / med[ks[i]]) for i in range(len(ks) - 1)]
    worst = max(ratios, key=lambda t: max(t[2], 1 / t[2])) if ratios else None
    ok3 = all(0.67 <= r <= 1.5 for _, _, r in ratios)
    return dict(out_pct=out_pct, ok1=out_pct < 1.0, rho=rho, ok2=rho > 0, med=med, ratios=ratios, worst=worst, ok3=ok3)


def main():
    if md5(C.V3_SPEC) != C.V3_SPEC_MD5:
        sys.exit("STOP: V3_SPEC.md is not the frozen version (+ logged deviations)")
    if OUT.exists():
        sys.exit("STOP: DDR_CROSSCHECK_v3.md exists; step 4 runs once")
    sel = selected()
    hw = list(csv.DictReader(open(C.DDR3 / "hook_weights.csv", encoding="utf-8")))
    v2clean = {}
    for r in csv.DictReader(open(C.DATA / "clean" / "volve_17_5_clean_base.csv", encoding="utf-8")):
        if r["wob"]:
            v2clean[(r["wellbore"], int(r["depth_m"]))] = float(r["wob"])
    rows, stop, info = [], [], []
    for wb in C.WELLBORES:
        s = sel[wb]
        raw, bins = bins_kN(wb, s)
        elig = [h for h in hw if h["wellbore"] == wb and h["used_for_verdict"] == "yes" and h["in_section"] == "yes"]
        for h in elig:  # information for every eligible statement (DDR method needs >= 3)
            md_ = float(h["activity_md"])
            near = [bins[b] + 9.80665 * v2clean[(wb, b)] for b in bins if abs(b - md_) <= 25 and (wb, b) in v2clean]
            ratio = (st.median(near) / float(h["value_kN"])) if near and h["value_kN"] else None
            info.append(dict(wellbore=wb, report=h["report_file"], md=md_, type=h["type"], ddr_kN=h["value_kN"],
                             log=f"{st.median(near):.1f}" if near else "", n=len(near),
                             ratio=f"{ratio:.2f}" if ratio else "", text=h["text"]))
            if ratio and any(abs(ratio * f_ - 1) < 0.1 or abs(ratio / f_ - 1) < 0.1 for f_ in UNIT_ERROR_FACTORS[:1]):
                stop.append(wb)
        p = plausibility(raw, bins)
        method = "DDR (07 method)" if len(elig) >= 3 else "plausibility fallback (< 3 DDR intervals)"
        if len(elig) >= 3:
            sys.exit(f"STOP: {wb} has >= 3 DDR intervals; DDR method not implemented in this run (not expected)")
        verdict = "PLAUSIBLE" if (p["ok1"] and p["ok2"] and p["ok3"]) else "SUSPECT - kept as recorded (limitation)"
        w = p["worst"]
        rows.append(dict(wellbore=wb, family=C.WELLBORES[wb]["family"], channel=s["mnemonic"], unit=s["unit"],
                         n_values=len(raw), n_bins=len(bins), ddr_intervals=len(elig), method=method,
                         pct_outside_g5=f"{p['out_pct']:.2f}", check_i="PASS" if p["ok1"] else "FAIL",
                         spearman_depth=f"{p['rho']:+.3f}", check_ii="PASS" if p["ok2"] else "FAIL",
                         n_intervals=len(p["med"]),
                         worst_ratio=f"{w[2]:.3f} ({w[0]}->{w[1]} m)" if w else "",
                         check_iii="PASS" if p["ok3"] else "FAIL",
                         median_kN=f"{st.median(bins.values()):.1f}", verdict=verdict,
                         interval_medians="; ".join(f"{k}: {v:.0f}" for k, v in p["med"].items())))
    with open(C.DATA3 / "hookload_check.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    L = ["# DDR CROSS-CHECK v3 - hook load (v3 step 4) and inclination (from step 3)\n",
         f"Generated by `scripts_v3/07_ddr_crosscheck_v3.py` on {dt.datetime.now():%Y-%m-%d %H:%M}. V3_SPEC.md MD5 "
         f"`{C.V3_SPEC_MD5}` (frozen + deviation v3-1; checked).\n",
         "## 1. Hook load: method and verdict per wellbore (V3_SPEC s.3a)\n",
         "Verdict-eligible DDR statements = free-rotating / string weights with the activity md inside the section "
         "(`data_v3/ddr/hook_weights.csv`). With fewer than 3 per wellbore, the pre-declared plausibility fallback "
         "runs on the 1 m medians of the selected channel (used section, label-based kN, before cleaning): (i) < 1 % "
         "of the values outside 0-5000 kN; (ii) Spearman(hook_load, depth_m) > 0; (iii) every 100 m interval median "
         "(floor(depth / 100) x 100) within x0.67-x1.5 of the neighbouring interval's median. No factor is applied; a "
         "failed check -> SUSPECT, kept as recorded and listed as a limitation.\n",
         "| Wellbore | Family | Channel | Unit | Values / 1 m bins | DDR intervals | Method | (i) % outside "
         "0-5000 kN | (ii) Spearman vs depth | (iii) worst neighbour ratio (intervals) | (i) / (ii) / (iii) | Median "
         "(kN) | Verdict |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['wellbore']} | {r['family']} | {r['channel']} | {r['unit']} | {r['n_values']} / {r['n_bins']} | "
                 f"{r['ddr_intervals']} | {r['method']} | {r['pct_outside_g5']} | {r['spearman_depth']} | "
                 f"{r['worst_ratio']} ({r['n_intervals']}) | {r['check_i']} / {r['check_ii']} / {r['check_iii']} | "
                 f"{r['median_kN']} | **{r['verdict']}** |")
    L += ["", "100 m interval medians (kN), per wellbore:\n"]
    L += [f"- {r['wellbore']}: {r['interval_medians']}" for r in rows]
    L += ["", "## 2. DDR weight statements eligible for the verdict (information)\n",
          "Log value = median of (1 m hook-load median + 9.80665 x v2 clean WOB) within +/- 25 m of the activity md "
          "(on bottom the hook carries the string weight minus WOB). Fewer than 3 per wellbore, so no DDR verdict.\n",
          "| Wellbore | Report | Activity md (m) | Type | DDR (kN) | Log hook + WOB (kN) | n bins | Log / DDR | Text |",
          "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {i['wellbore']} | {i['report']} | {i['md']:.0f} | {i['type']} | {i['ddr_kN']} | {i['log']} | {i['n']} | "
          f"{i['ratio']} | {i['text']} |" for i in info] or ["| none | | | | | | | | |"]
    cmp_ = list(csv.DictReader(open(C.DDR3 / "inclination_comparison.csv", encoding="utf-8")))
    L += ["", "## 3. Inclination (summary of step 3, `data_v3/DDR_SURVEYS_v3.md`)\n",
          "Source for all wellbores: DDR survey stations (V3_SPEC s.3b). Primary log-vs-DDR median |difference| per "
          "wellbore; the log channel is not used as a source.\n",
          "| Wellbore | Primary channel | Matched stations | Median abs diff (deg) | Status |", "|---|---|---|---|---|"]
    for c in cmp_:
        if c["primary"] == "yes":
            stt = ("STOP -> deviation v3-1: 15 stations of the 2008-12-14/15 reports corrected from the log "
                   "(DATA_CORRECTIONS_v3.md)" if c["stop"] else "ok")
            L.append(f"| {c['wellbore']} | {c['mnemonic']} ({c['log_name']}) | {c['n_matched']} / {c['n_stations']} | "
                     f"{c['median_abs_diff']} | {stt} |")
    L += ["", "## 4. STOP status\n", f"**STOP** (unit-label error indicated by DDR): {stop}" if stop else
          "No STOP: no DDR ratio indicates a unit-label error; no correction factor applied.",
          "", "## 5. Files (G9)\n", "| File | MD5 |", "|---|---|",
          f"| `data_v3/hookload_check.csv` | `{md5(C.DATA3 / 'hookload_check.csv')}` |",
          f"| input `data_v3/hookload_channels.csv` | `{md5(C.DATA3 / 'hookload_channels.csv')}` |",
          f"| input `data_v3/ddr/hook_weights.csv` | `{md5(C.DDR3 / 'hook_weights.csv')}` |"]
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    if stop:
        sys.exit(f"STOP: unit-label error indicated for {stop}")
    print("step 4 done")
    for r in rows:
        print(f"{r['wellbore']:13} {r['channel']:9} {r['check_i']}/{r['check_ii']}/{r['check_iii']} {r['verdict']}")


if __name__ == "__main__":
    main()
