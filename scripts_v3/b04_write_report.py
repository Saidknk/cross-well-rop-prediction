"""Step 3/4: build data_v3/base/RAW_DATA_MAP.md and data_v3/base/summary_17p5.csv from
data_v3/base/sections_17p5.csv (01) and data_v3/base/raw_data_map.csv (03)."""
import csv
from collections import defaultdict
from pathlib import Path

OUT = __import__("config_v3").DATA
VARS = ["ROP", "WOB", "RPM", "TORQUE", "SPP", "FLOW", "MUD_DENSITY"]
AVAILABLE_BIN_PCT = 80.0
USABLE_MIN_VARS = 6


def f(x):
    return float(x) if x not in ("", None) else 0.0


def score(r):
    """Best log: most variables available, then mean depth coverage, timestamps, finer step."""
    mean_cov = sum(f(r[f"{v}_bin_cov_pct"]) for v in VARS) / len(VARS)
    return (int(r["vars_available"]), r["has_rop"] == "True", round(mean_cov),
            bool(r["data_dates"]), -f(r["sampling_step_m"]))


def var_cell(r, v):
    m = r[f"{v}_mnemonic"]
    if not m:
        return "–"
    return f'{m} [{r[f"{v}_unit"]}] {f(r[f"{v}_pct_nonnull"]):.0f}% / {f(r[f"{v}_bin_cov_pct"]):.0f}%'


def main():
    secs = list(csv.DictReader(open(OUT / "sections_17p5.csv")))
    rows = list(csv.DictReader(open(OUT / "raw_data_map.csv", encoding="utf-8")))
    by_wb = defaultdict(list)
    for r in rows:
        by_wb[r["wellbore"]].append(r)

    md = ["# RAW DATA MAP — 17.5 in sections, Volve (step 1, read-only)", "",
          "Sources (read in place, nothing extracted or modified):",
          "- Sections: `Volve_Well_technical_data (3)/Well_technical_data/Daily Drilling Report - XML Version/` "
          "(statusInfo `diaHole`, `mdDiaHoleStart`, `md`).",
          "- Logs: `Volve_WITSML Realtime drilling data (2).zip` → `WITSML Realtime drilling data/` "
          "(the unzipped folder `Volve_WITSML Realtime drilling data (2)/` is empty).", "",
          "Method:",
          "- Section top = `mdDiaHoleStart` of the first report with `diaHole` = 17.5; bottom = max `md` in that run. "
          "A later 17.5 run with a different `mdDiaHoleStart` is flagged, not merged.",
          "- Logs: every WITSML log with `indexType` = measured depth, assigned to a DDR wellbore by `nameWellbore` "
          "(SLB-era F-15 names aliased by depth, see `scripts_v3/b03_raw_data_map.py`), and overlapping the section.",
          "- Per variable: `MNEMONIC [unit as written] rows% / bins%`. rows% = % of log rows inside the section that are "
          "non-null (what was asked); bins% = % of 1 m depth bins in the section holding ≥1 value. SLB logs interleave "
          "several sampling streams in one log, so rows% is low even when every metre is covered: use bins%.",
          f"- A variable is *available* if bins% ≥ {AVAILABLE_BIN_PCT:.0f}. Usable wellbore: best log has ROP plus "
          f"≥ {USABLE_MIN_VARS}/7 available.",
          "- Mnemonics searched: SLB/Geoservices ROP, ROP5, GS_ROP, SWOB, GS_SWOB, RPM, GS_RPM, TQA, GS_TQA, SPPA, GS_SPPA, "
          "TFLO, GS_TFLO, MWTI, GS_MWTI; Baker Hughes ROP_AVG, WOB_AVG, SURF_RPM, TORQUE_AVG, PUMP_AVG, FLOWIN, MWIN. "
          "When several candidates exist the one with the highest bins% is shown (all in the CSV `*_all` columns).",
          "- Units are as written in the WITSML; BHI realtime logs are SI (m/s, N, c/s, N.m, Pa, m3/s, kg/m3), BHI "
          "`Memory_*_FE` and SLB logs are field units (m/h, kkgf/tonne, rpm, kN.m, kPa/bar, L/min, g/cm3).", ""]

    summary = []
    for s in secs:
        wb = s["wellbore"]
        logs = by_wb.get(wb, [])
        drill = [r for r in logs if r["vendor"] != "unknown"]
        other = sorted({r["log_name"] for r in logs if r["vendor"] == "unknown"})
        md += [f"## {wb}  (family {s['family']})", "",
               f"17.5 in section: **{float(s['top_md']):.0f}–{float(s['bottom_md']):.0f} m MD**, DDR reports "
               f"{s['first_report']} … {s['last_report']} ({s['n_reports']}); next section starts at "
               f"{s['next_section_start_md']} m." + (f" Flag: {s['flags']}." if s["flags"] else ""), ""]
        if not drill:
            md += ["No depth-indexed WITSML log with drilling mnemonics overlaps this section.", ""]
        else:
            md += ["| Vendor | Log | Folder (in zip) | MD in section | Step m | " + " | ".join(VARS) + " | x/7 |",
                   "|---|---|---|---|---|" + "---|" * len(VARS) + "---|"]
            for r in sorted(drill, key=score, reverse=True):
                note = []
                if r["section_in_log_name"] and f(r["section_in_log_name"]) != 17.5:
                    note.append(f'named {r["section_in_log_name"]} in')
                if r["name_match"] == "alias":
                    note.append(f'WITSML wellbore "{r["witsml_wellbore"]}"')
                if r["data_dates"]:
                    note.append(f'data {r["data_dates"]}')
                name = r["log_name"] + (f' ({"; ".join(note)})' if note else "")
                md.append(f'| {r["vendor"]} | {name} | `{r["folder"]}` | '
                          f'{f(r["md_in_section_min"]):.1f}–{f(r["md_in_section_max"]):.1f} | {r["sampling_step_m"]} | '
                          + " | ".join(var_cell(r, v) for v in VARS) + f' | {r["vars_available"]} |')
            md.append("")
        if other:
            md += [f"Other overlapping depth logs without drilling mnemonics ({len(other)}): " + ", ".join(other) + ".", ""]

        best = max(drill, key=score) if drill else None
        if best is None:
            usable, reason = "no", "no WITSML depth log in the realtime dataset"
        else:
            n = int(best["vars_available"])
            missing = [v for v in VARS if f(best[f"{v}_bin_cov_pct"]) < AVAILABLE_BIN_PCT]
            if best["has_rop"] != "True" or n < USABLE_MIN_VARS:
                usable = "no"
                reason = "depth logs exist but drilling channels are <1% non-null in the section" \
                    if f(best["ROP_bin_cov_pct"]) < 1 else (f"best log covers only {f(best['ROP_bin_cov_pct']):.0f}% of section with ROP "
                          f"(MD {f(best['md_in_section_min']):.0f}–{f(best['md_in_section_max']):.0f})")
            else:
                usable = "yes"
                reason = "all 7 ≥80% of section" if not missing else \
                    "missing/partial: " + ", ".join(f"{v} {f(best[f'{v}_bin_cov_pct']):.0f}%" for v in missing)
        summary.append({
            "wellbore": wb, "family": s["family"],
            "section_top_md": s["top_md"], "section_bottom_md": s["bottom_md"],
            "best_log": best["log_name"] if best else "",
            "best_log_folder": best["folder"] if best else "",
            "vendor": best["vendor"] if best else "",
            "vars_available": f'{best["vars_available"]}/7' if best else "0/7",
            "usable": usable, "reason": reason,
        })

    fb_path = OUT / "time_log_fallback.csv"
    fallback = list(csv.DictReader(open(fb_path, encoding="utf-8"))) if fb_path.exists() else []
    if fallback:
        md += ["## Time-indexed fallback for unusable sections", "",
               "Time-indexed WITSML logs with a ROP mnemonic spanning the DDR 17.5 in dates "
               "(from `scripts_v3/b03b_time_log_fallback.py`); usable only after a time→depth conversion.", "",
               "| Wellbore | Log | Folder (in zip) | Time span | ROP mnemonics |", "|---|---|---|---|---|"]
        md += [f'| {r["wellbore"]} | {r["log_name"]} | `{r["folder"]}` | {r["t_start"]} … {r["t_end"]} | '
               f'{r["rop_mnemonics"]} |' for r in fallback]
        md.append("")
        for r in summary:
            logs = [x["log_name"] for x in fallback if x["wellbore"] == r["wellbore"]]
            if r["usable"] == "no" and logs:
                r["reason"] += "; time-indexed log(s) with ROP exist: " + ", ".join(logs)

    md += ["## Summary", "",
           "| Wellbore | Family | 17.5 in section (m MD) | Best log | Vendor | Vars | Usable | Reason |",
           "|---|---|---|---|---|---|---|---|"]
    for r in summary:
        md.append(f'| {r["wellbore"]} | {r["family"]} | {float(r["section_top_md"]):.0f}–'
                  f'{float(r["section_bottom_md"]):.0f} | {r["best_log"] or "–"} | {r["vendor"] or "–"} | '
                  f'{r["vars_available"]} | {r["usable"]} | {r["reason"]} |')
    (OUT / "RAW_DATA_MAP.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(OUT / "summary_17p5.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    for r in summary:
        print(r)


if __name__ == "__main__":
    main()
