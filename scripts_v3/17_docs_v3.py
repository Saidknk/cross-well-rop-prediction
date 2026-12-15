"""v3 step 15 (V3_SPEC s.8, s.10; CLEANUP_PLAN.md s.6): documentation fixes, TEXT ONLY.
Removes the old v2 wording and paths from the v3 reports (they now name the base data in data_v3/base/, which is
byte-identical to the former v2 files, data_v3/REFERENCE_MD5_v3.json) and from PLAN.md; fixes the matching report
strings in the generators so a re-run writes the same wording. Every substitution is listed below with its expected
count; every edited report gets one marked line; the multiset of numbers in each report must be unchanged (STOP
otherwise). Originals are backed up to archive/reports_before_step15/ (MD5 list) first. Pre-registrations
(MODELLING_SPEC.md, V3_SPEC.md) and the F-4 report are not touched. Runs once."""
import collections
import datetime as dt
import hashlib
import re
import shutil
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import config_v3 as C  # noqa: E402

R = C.ROOT
BACKUP = R / "archive" / "reports_before_step15"
TODAY = dt.date.today().isoformat()
MARK = f"*Text-only correction on {TODAY}, no number changed (v3 step 15: wording and paths of the one v3 pipeline).*"
NUM = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])")
D3, B = "data_v3/", "data_v3/base/"

REPORTS = {
    "data_v3/HOOKLOAD_CHANNELS_v3.md": [
        ("Extraction = the v2 extraction logic (same chosen logs",
         "Extraction = the base extraction logic of `scripts_v3/b05_extract_logs.py` (same chosen logs", 1),
        ("## 1. Regression: v2 channels unchanged", "## 1. Regression: base channels unchanged", 1),
        ("every `data_v2/extracted` CSV equals the v3 CSV restricted to the v2 columns",
         f"every base CSV (`{B}extracted`) equals the v3 CSV restricted to the base columns", 1),
        ("every v2 row of `units.csv`", "every base row of `units.csv`", 1),
        ("(the chosen v2 log; F-10: the 12.25 in log, K5, checked against `data_v2/converted`)",
         f"(the chosen base log; F-10: the 12.25 in log, K5, checked against `{B}converted`)", 1),
        ("as for the v2 channels.", "as for the base channels.", 1)],
    "data_v3/DDR_SURVEYS_v3.md": [
        ("same rule as `scripts_v2/06_extract_ddr.py`", "same rule as the base DDR extraction `scripts_v3/b06_extract_ddr.py`", 1),
        ("equal `data_v2/ddr/activities.csv`", f"equal `{B}ddr/activities.csv`", 1),
        ("first kept bin of the v2 dataset", "first kept bin of the base dataset", 1),
        ("| input `data_v2/ddr/activities.csv` (regression)", f"| input `{B}ddr/activities.csv` (regression)", 1),
        ("| input `data_v2/volve_17_5_rop_v2.csv` (first kept bins)", f"| input `{B}volve_17_5_rop_base.csv` (first kept bins)", 1)],
    "data_v3/INCLINATION_STOP_v3.md": [
        ("(`data_v2/sections_17p5.csv`)", f"(`{B}sections_17p5.csv`)", 1)],
    "data_v3/DDR_CROSSCHECK_v3.md": [
        ("9.80665 x v2 clean WOB", f"9.80665 x base clean WOB (`{B}clean`)", 1)],
    "data_v3/DATA_CORRECTIONS_v3.md": [
        ("All v2 corrections (`data_v2/DATA_CORRECTIONS.md`:", f"All base corrections (`{B}DATA_CORRECTIONS.md`:", 1),
        ("are applied unchanged by importing `scripts_v2/08_convert_correct.py`.",
         "are applied unchanged by the base conversion code `scripts_v3/b08_convert_correct.py`.", 1),
        ("## 1. Regression: v2 channels unchanged", "## 1. Regression: base channels unchanged", 1),
        ("restricted to the rows that carry a v2 value and to the v2 columns equals `data_v2/converted`",
         f"restricted to the rows that carry a base value and to the base columns equals `{B}converted`", 1),
        ("Rows that the v2 rules exclude", "Rows that the base rules exclude", 1),
        ("rows without any v2 channel", "rows without any base channel", 1),
        ("(`scratch/check_f12_thkd_hkld.py`)", "(`scripts_v3/checks/check_f12_thkd_hkld_v3.py`)", 1),
        ("v2 stream labels and exclusions, label-based kN, then the v2 cleaning functions",
         "base stream labels and exclusions, label-based kN, then the base cleaning functions", 1)],
    "data_v3/CLEANING_REPORT_v3.md": [
        ("(hook load added; v2 cleaning unchanged)", "(hook load added; base cleaning unchanged)", 1),
        ("Cleaning = `scripts_v2/09_clean.py` functions imported unchanged",
         "Cleaning = the base cleaning functions of `scripts_v3/b09_clean.py`, unchanged", 1),
        ("## 1. Regression: v2 bins and columns unchanged", "## 1. Regression: base bins and columns unchanged", 1),
        ("every v2 column of `data_v3/clean/volve_17_5_clean_v3.csv` equals `data_v2/clean/volve_17_5_clean_v2.csv`",
         f"every base column of `data_v3/clean/volve_17_5_clean_v3.csv` equals `{B}clean/volve_17_5_clean_base.csv`", 1)],
    "data_v3/DATASET_CARD_v3.md": [
        ("The v2 dataset stays frozen (`data_v2/volve_17_5_rop_v2.csv`, MD5",
         f"The base dataset (base variables, `{B}volve_17_5_rop_base.csv`, MD5", 1),
        ("`1bfb27ec4550804532eef8e333d7aa99`); v3 = the same 9,936 bins and v2 columns",
         "`1bfb27ec4550804532eef8e333d7aa99`) is unchanged; v3 = the same 9,936 bins and base columns", 1),
        ("| as v2 | unchanged v2 columns (`data_v2/DATASET_CARD.md` s.1)",
         f"| as base | unchanged base columns (`{B}DATASET_CARD.md` s.1)", 1),
        ("Same bins as the frozen v2 dataset (same order) | **PASS** | v3 9936 / v2 9936 rows",
         "Same bins as the frozen base dataset (same order) | **PASS** | v3 9936 / base 9936 rows", 1),
        ("Every v2 column equal to the frozen v2 dataset", "Every base column equal to the frozen base dataset", 1),
        ("(all v2 limitations of `data_v2/DATASET_CARD.md` s.6 still apply)",
         f"(all limitations of the base data, `{B}DATASET_CARD.md` s.6, still apply)", 1),
        ("excluded by the v2 rules", "excluded by the base rules", 1)],
    "results_v3/modelling/NESTED_LOWO_REPORT_v3.md": [
        ("(runs `scripts_v2/12_nested_lowo.py` unchanged; only dataset, features and output folder redirected,",
         "(runs the modelling core `scripts_v3/m12_nested_lowo.py` unchanged; only dataset, features and output folder "
         "set for v3,", 1),
        ("recomputed from scratch without the cache", "recomputed anew without the cache", 1)],
    "results_v3/modelling/MODEL_FREEZE_v3.md": [
        ("(runs `scripts_v2/13_final_model.py` unchanged; only dataset, features and folder redirected,",
         "(runs the modelling core `scripts_v3/m13_final_model.py` unchanged; only dataset, features and folder set "
         "for v3,", 1),
        ("v3 step 12 (v2 vs v3 ablation) is skipped", "v3 step 12 (ablation against the base-variable model) is skipped", 1)],
    "data_v3/base/COVERAGE_CHECK.md": [
        ("`data_v2/sections_17p5.csv`, `data_v2/raw_data_map.csv`, `data_v2/summary_17p5.csv`, "
         "`data_v2/witsml_depth_chunks.csv`",
         f"`{B}sections_17p5.csv`, `{B}raw_data_map.csv`, `{B}summary_17p5.csv`, `{B}witsml_depth_chunks.csv`", 1),
        ("Generated by a scratch script; no data file changed.",
         "Generated by a one-off read-only script (not kept); no data file changed.", 1)],
    "data_v3/base/DATASET_CARD.md": [
        ("# DATASET CARD - volve_17_5_rop_v2", "# DATASET CARD - base data, volve_17_5_rop_base (base variables)", 1)],
    "data_v3/base/DATA_CORRECTIONS.md": [("DDR_CROSSCHECK_v2", "DDR_CROSSCHECK_base", 11)],
    "data_v3/base/DDR_CROSSCHECK_base.md": [
        ("# DDR CROSS-CHECK v2 - step 1.4a (evidence only)", "# DDR CROSS-CHECK (base variables) - step 1.4a (evidence only)", 1)],
    "PLAN.md": [
        ("data_v2\\DATA_CORRECTIONS.md", "data_v3\\base\\DATA_CORRECTIONS.md", 2),
        ("evidence: data_v2\\RED_FLAGS.md", "evidence: docs\\evidence\\RED_FLAGS.md", 1),
        ("data_v2\\ddr\\fluids.csv", "data_v3\\base\\ddr\\fluids.csv", 1),
        ("data_v2\\RAW_DATA_MAP.md", "data_v3\\base\\RAW_DATA_MAP.md", 1),
        ("data_v2\\DDR_CROSSCHECK_v2.md", "data_v3\\base\\DDR_CROSSCHECK_base.md", 1),
        ("data_v2\\volve_17_5_rop_v2.csv", "data_v3\\base\\volve_17_5_rop_base.csv (the base dataset)", 1)],
}

CODE = {  # report strings in the generators (no logic change), so a re-run writes the corrected wording
    "b07_ddr_crosscheck.py": [("# DDR CROSS-CHECK v2 - step 1.4a (evidence only)",
                               "# DDR CROSS-CHECK (base variables) - step 1.4a (evidence only)", 1)],
    "b08_convert_correct.py": [("DDR_CROSSCHECK_v2", "DDR_CROSSCHECK_base", 6)],
    "b11_verify_freeze.py": [('w("# DATASET CARD - volve_17_5_rop_v2\\n")',
                              'w("# DATASET CARD - base data, volve_17_5_rop_base (base variables)\\n")', 1)],
    "b10_eda.py": [
        ('FIG = C.ROOT / "results_v3" / "eda" / "base_150dpi"',
         'FIG = C.DATA3 / "eda_parts" / "drafts_150dpi"  # draft figures (intermediate); final E1-E9: b10b', 1),
        ('rel = "../../results_v3/eda/base_150dpi/" + it["path"].name',
         'rel = "../../results_v3/eda/" + it["path"].name  # the final 300 dpi figures of b10b (same names)', 1),
        ("`results_v3/eda/base_150dpi/{it['path'].name}`", "`results_v3/eda/{it['path'].name}`", 1)],
    "b10b_eda_figures.py": [
        ('LIST = FIG / "FIGURE_LIST_E1_E9.md"',
         'LIST = C.DATA3 / "eda_parts" / "FIGURE_LIST_E1_E9.md"  # part list; 10c writes results_v3/eda/FIGURE_LIST.md', 1),
        ('"# FIGURE LIST - EDA figures v2 (presentation only)\\n"',
         '"# FIGURE LIST - EDA figures E1-E9, base variables (part list; see results_v3/eda/FIGURE_LIST.md)\\n"', 1),
        ('"`results_v3/eda/` and `EDA_REPORT.md` are unchanged. PNG 300 dpi',
         '"The image links of `data_v3/base/EDA_REPORT.md` and `data_v3/EDA_REPORT_v3.md` point to these files. PNG 300 dpi', 1),
        ("v2 figure style", "base figure style", 0)],
    "10_eda_v3.py": [
        ("Writes data_v3/EDA_REPORT_v3.md, results_v3/eda/E10-E14 (PNG 300 dpi + PDF) and results_v3/eda/FIGURE_LIST.md.",
         "Writes data_v3/eda_parts/EDA_PART_B_v3.md (Part B source of data_v3/EDA_REPORT_v3.md, built by 10c), "
         "results_v3/eda/E10-E14 (PNG 300 dpi + PDF) and data_v3/eda_parts/FIGURE_LIST_E10_E14.md.", 1),
        ('F = importlib.import_module("b10b_eda_figures")  # v2 figure style and helpers, unchanged',
         'F = importlib.import_module("b10b_eda_figures")  # base figure style and helpers, unchanged', 1),
        ('OUT = C.DATA3 / "EDA_REPORT_v3.md"', 'OUT = C.DATA3 / "eda_parts" / "EDA_PART_B_v3.md"  # Part B source (10c)', 1),
        ('(FIG / "FIGURE_LIST.md").write_text(', '(C.DATA3 / "eda_parts" / "FIGURE_LIST_E10_E14.md").write_text(', 1),
        ("](../results_v3/eda/", "](../../results_v3/eda/", 5),
        ("The v2 EDA (`data_v3/base/EDA_REPORT.md`) stays valid for the v2 columns, which are identical in v3 ",
         "Part A (base variables, `data_v3/base/EDA_REPORT.md`) covers the base columns, which are identical in v3 ", 1),
        ("Mud density keeps rule M (v2), inclination", "Mud density keeps rule M (Part A Q1), inclination", 1),
        ("The hook-load streams differ like the v2 channels", "The hook-load streams differ like the base channels (Part A Q2)", 1),
        ("in the v2 cleaning ", "in the base cleaning ", 1),
        ("(Simpson's paradox, v2 EDA observation 9)", "(Simpson's paradox, Part A observation 9)", 1),
        ("Same definitions as the v2 ", "Same definitions as Part A s.3, i.e. the base ", 1),
        ("(v2 cleaning order)", "(base cleaning order)", 1)],
}


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def apply(txt, subs, name):
    for old, new, n in subs:
        k = txt.count(old)
        if k != n:
            sys.exit(f"STOP: {name}: expected {n} x {old[:70]!r}, found {k}")
        txt = txt.replace(old, new)
    return txt


def main():
    if BACKUP.exists():
        sys.exit(f"STOP: {BACKUP} exists; step 15 text fixes run once")
    files = [R / f for f in REPORTS] + [R / "scripts_v3" / f for f in CODE]
    lines = []
    for p in files:
        dst = BACKUP / p.relative_to(R)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
        assert md5(dst) == md5(p)
        lines.append(f"{md5(p)}  {p.relative_to(R).as_posix()}")
    (BACKUP / "MD5_LIST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    for rel, subs in REPORTS.items():
        p = R / rel
        old = p.read_text(encoding="utf-8")
        new = apply(old, subs, rel)
        if collections.Counter(NUM.findall(old)) != collections.Counter(NUM.findall(new)):
            sys.exit(f"STOP: {rel}: the numbers changed")
        head, rest = new.split("\n", 1)
        new = head + "\n\n" + MARK + "\n" + rest
        p.write_text(new, encoding="utf-8")
        left = [m for m in ("data_v2", "results_v2", "scripts_v2", "config_v2", "scratch") if m in new]
        print(f"{rel}: {len(subs)} substitutions, numbers unchanged" + (f"; LEFT {left}" if left else ""))
    for name, subs in CODE.items():
        p = R / "scripts_v3" / name
        txt = apply(p.read_text(encoding="utf-8"), subs, name)
        compile(txt, str(p), "exec")
        p.write_text(txt, encoding="utf-8")
        print(f"scripts_v3/{name}: {len(subs)} text substitutions")
    print(f"backup of {len(files)} files: {BACKUP}")


if __name__ == "__main__":
    main()
