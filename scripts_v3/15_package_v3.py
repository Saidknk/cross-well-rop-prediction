"""v3 step 14 (V3_SPEC s.10): RESULTS_SUMMARY_v3.md + results_v3/package/ for the final v3 model only.
Every number is read from an existing v3 output file (named next to it); no model is fitted or re-run. No result of the earlier
base-variable model and no ablation is reported (V3_SPEC s.12: step 12 skipped, F-4 note (a)). Section 6 is a POST-HOC EXPLORATORY
analysis (after all results; changes nothing): it applies the frozen adaptation formula arithmetically to saved
predictions where row-level values are needed. Only functions/constants of the modelling core m12 are used
(adaptation formula, EVAL_FROM, TYPES); nothing of it is run."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402

sys.dont_write_bytecode = True
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr, wilcoxon  # noqa: E402

import config_v3 as C  # noqa: E402

N = importlib.import_module("m12_nested_lowo")  # modelling core: adaptation formula + constants only

MOD = C.RESULTS3 / "modelling"
PKG = C.RESULTS3 / "package"
OUT = C.RESULTS3 / "RESULTS_SUMMARY_v3.md"
CARD = C.DATA3 / "DATASET_CARD_v3.md"
EDA = C.DATA3 / "EDA_REPORT_v3.md"
F4MD = MOD / "F4_LOCKED_TEST_v3.md"
NREP = MOD / "NESTED_LOWO_REPORT_v3.md"
PKG_FILES = ("final_model.joblib", "adaptation_config.json", "training_ranges_v3.json")
APP_JSON = "app_features_v3.json"
MODELLING_SPEC_MD5 = "497d97bb242bcaf3e8850869c2d18dda"
RAW_UNITS = {"depth_m": ("m MD", "measured depth (1 m bin)"), "wob": ("t", "weight on bit (1 t = 9.80665 kN)"),
             "rpm": ("rev/min", "bit RPM (surface RPM; surface + motor RPM in motor wells)"),
             "torque": ("kN.m", "surface torque"), "spp": ("kPa", "standpipe pressure"),
             "flow": ("L/min", "flow rate in"), "mud_density": ("g/cm3", "mud density in"),
             "hook_load": ("kN", "hook load"), "inclination": ("deg", "well inclination")}
ENGINEERED = {"wob_x_rpm": ("t x rev/min", "wob * rpm"),
              "rotary_power_kW": ("kW", "2 * pi * rpm * torque / 60"),
              "hydraulic_power_kW": ("kW", "spp * flow / 60000")}


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def rd(name):
    df = pd.read_csv(MOD / name)
    if "dataset_md5" in df and set(df["dataset_md5"]) != {C.V3_DATASET_MD5}:
        sys.exit(f"STOP (G9): {name} built from another dataset")
    return df


def checks():
    if md5(C.V3_SPEC) != C.V3_SPEC_MD5:
        sys.exit(f"STOP: V3_SPEC.md MD5 {md5(C.V3_SPEC)} != {C.V3_SPEC_MD5}")
    if md5(C.FROZEN3) != C.V3_DATASET_MD5:
        sys.exit("STOP (G9): v3 dataset MD5 mismatch")
    frozen = dict(re.findall(r"\| `results_v3/modelling/([^`]+)`(?: \(identical copy\))? \| `([0-9a-f]{32})` \|",
                             (MOD / "MODEL_FREEZE_v3.md").read_text(encoding="utf-8")))
    for f in PKG_FILES:
        if md5(MOD / f) != frozen[f]:
            sys.exit(f"STOP: {f} differs from MODEL_FREEZE_v3.md")
    if not (MOD / "f4_locked_test_v3.lock").exists():
        sys.exit("STOP: F-4 test (v3 step 13) not run")
    return frozen


def short(wb):
    return wb.replace("15/9-", "")


def main():
    frozen = checks()
    cfg = json.loads((MOD / "adaptation_config.json").read_text(encoding="utf-8"))
    tr = json.loads((MOD / "training_ranges_v3.json").read_text(encoding="utf-8"))
    ranges = tr["features"]
    f4 = json.loads((MOD / "f4_locked_test_v3.json").read_text(encoding="utf-8"))
    nrun = json.loads((MOD / "nested_run.json").read_text(encoding="utf-8"))
    pt, full, lr = rd("nested_per_type.csv"), rd("nested_full.csv"), rd("final_lowo_scores.csv")
    pi, comp, outer, f4p = (rd("permutation_importance.csv"), rd("adaptation_comparison.csv"),
                            rd("outer_predictions.csv"), rd("f4_predictions_v3.csv"))
    data = pd.read_csv(C.FROZEN3)
    card, f4md = CARD.read_text(encoding="utf-8"), F4MD.read_text(encoding="utf-8")
    assert cfg["features"] == C.FEATURES_V3 and cfg["dataset_md5"] == C.V3_DATASET_MD5
    assert f4["dataset_md5"] == C.V3_DATASET_MD5 and f4["model_md5"] == frozen["final_model.joblib"]
    assert f4["config_md5"] == frozen["adaptation_config.json"] and nrun["reproducibility"]["identical"]
    label = f4["label"]
    assert label == C.F4_LABEL and f4md.count(f"*{label}*") >= 1  # exactly the label of F4_LOCKED_TEST_v3.md
    m_star, K_star = cfg["adaptation"]["method"], int(cfg["adaptation"]["K_m"])
    T_star, h_star = cfg["model_type"], cfg["config_id"].split(" | ")[1]
    L = []
    w = L.append

    w("# RESULTS SUMMARY v3 - Cross-well ROP prediction with early-well adaptation (Volve, 17.5 in), final model\n")
    w(f"*Text-only correction on {dt.date.today().isoformat()}, no number changed (v3 step 15: F-4 label once at the "
      "top of section 5, final F4_1 figure, one-pipeline wording).*")
    w("*Post-audit text edits on 2026-10-22 (FINAL_AUDIT.md MAJOR-1, MINOR-1, MINOR-4; corrected F-4 "
      "inclination count), no result changed.*\n")
    w(f"Generated by `scripts_v3/15_package_v3.py` on {dt.datetime.now():%Y-%m-%d %H:%M} (v3 step 14, V3_SPEC.md "
      f"s.10, MD5 `{C.V3_SPEC_MD5}`). **Every number is read from the file named next to it; no model was fitted or "
      "re-run for this summary.** Final v3 model only (V3_SPEC s.12 note (a); the planned ablation, step 12, was "
      "skipped on the supervisor's advice). All metrics are on the evaluation rows `depth_m >= d0 + 150` of each "
      "wellbore (identical rows for zero-shot, adapted and early-mean, G7); macro = unweighted mean over the 8 "
      "selection families. MAE / RMSE in m/h, WMAPE in %. All files are in `results_v3/modelling/` unless a path "
      "is given.\n")

    # ---- shared numbers
    tm = pt.groupby("type")[["zero_shot_MAE", "zero_shot_RMSE", "zero_shot_R2", "zero_shot_WMAPE"]].mean()
    tm = tm.loc[N.TYPES]
    full = full.sort_values("outer").reset_index(drop=True)
    fz, fa, fe = full["zero_shot_MAE"].mean(), full["adapted_MAE"].mean(), full["early_mean_MAE"].mean()
    d = full["adapted_MAE"].to_numpy() - full["zero_shot_MAE"].to_numpy()
    p_full = wilcoxon(full["adapted_MAE"], full["zero_shot_MAE"], alternative="two-sided").pvalue
    nrep = NREP.read_text(encoding="utf-8")
    assert f"Wilcoxon p = {p_full:.3f} (exploratory)" in nrep  # equal to the nested report
    lowo_star = lr[lr.selected]
    ctx = f4["context_full_nested"]
    assert abs(ctx["zero_shot"] - fz) < 1e-9 and abs(ctx["adapted"] - fa) < 1e-9
    n_fam = full["outer"].nunique()

    # ---- 1. objectives
    w("## 1. Objectives map (IR sections as cited in PLAN.md / V3_SPEC s.13)\n")
    w("| IR objective | Answered by | v3 result (source) |")
    w("|---|---|---|")
    w(f"| 1.4.1 Global ROP model from drilling parameters | Frozen v3 dataset, 12 features (sections 2, 3) | "
      f"Final model {T_star} ({h_star}), trained on {cfg['trained_rows']} rows of {len(cfg['trained_on_families'])} "
      "families (`adaptation_config.json`). Against the IR baseline, Ridge: per-type nested macro MAE "
      f"{T_star} {tm.loc[T_star, 'zero_shot_MAE']:.2f} vs Ridge {tm.loc['Ridge', 'zero_shot_MAE']:.2f} m/h, a small "
      f"margin of {tm.loc['Ridge', 'zero_shot_MAE'] - tm.loc[T_star, 'zero_shot_MAE']:.2f} m/h (`nested_per_type.csv`) |")
    w(f"| 1.4.2 Cross-well generalisation, estimated without leakage | Nested LOWO over {n_fam} families "
      f"(sections 3, 4) | Full nested zero-shot macro MAE **{fz:.2f}** m/h vs Ridge (IR baseline) "
      f"{tm.loc['Ridge', 'zero_shot_MAE']:.2f} m/h and the mean predictor (Dummy, extra reference) "
      f"{tm.loc['Dummy', 'zero_shot_MAE']:.2f} m/h (`nested_full.csv`, `nested_per_type.csv`) |")
    w(f"| 1.4.3 Early-well adaptation from the first K m | Bias / linear recalibration, K in 30-150 m, chosen in "
      f"the inner loop (section 4) | Full nested adapted macro MAE **{fa:.2f}** vs zero-shot {fz:.2f} m/h; "
      f"{int((d < 0).sum())} of {n_fam} families improved, Wilcoxon p = {p_full:.3f} (exploratory) "
      "(`nested_full.csv`) |")
    w(f"| 1.4.4 Evaluation of the adapted model, incl. an unseen well | Pre-registered nested comparison (section 4) "
      f"and the F-4 held-out well (section 5) | F-4: zero-shot {f4['zero_shot']['MAE']:.2f}, adapted "
      f"{f4['adapted']['MAE']:.2f}, early-mean {f4['early_mean']['MAE']:.2f} m/h (`f4_locked_test_v3.json`) |")
    w("")

    # ---- 2. data
    w("## 2. Data\n")
    mc = re.search(r"`data_v3/volve_17_5_rop_v3.csv` \| (\d+) \| `([0-9a-f]{32})`", card)
    assert mc.group(2) == C.V3_DATASET_MD5 and int(mc.group(1)) == len(data)
    sel = data[~data["locked_test"].astype(bool)]
    f4d = data[data["locked_test"].astype(bool)]
    w(f"Frozen v3 dataset `data_v3/volve_17_5_rop_v3.csv`: MD5 `{mc.group(2)}`, {mc.group(1)} rows (1 m bins), "
      f"{data['wellbore'].nunique()} wellbores, {data['family'].nunique()} families: "
      f"{sel['family'].nunique()} selection families ({len(sel)} rows) + F-4 held out ({len(f4d)} rows) "
      "(`data_v3/DATASET_CARD_v3.md`; counts from the dataset). Every v3 script checks this MD5 first (G9).\n")
    w("Features, in this order (`adaptation_config.json`, = `DATASET_CARD_v3.md` s.1): " +
      ", ".join(f"{i}. `{f}`" for i, f in enumerate(cfg["features"], 1)) + f". Target `{cfg['target']}` "
      f"({cfg['target_unit']}).\n")
    n_mud = int(data["mud_imputed"].sum())
    n_above = int(data["incl_before_first_station"].sum())
    n_corr = int((data["incl_source"] == "DDR corrected from log").sum())
    w("| Data correction / rule | Effect | Record |")
    w("|---|---|---|")
    for item, eff, ev in (
            ("Label-based unit conversion; K1, K2, K5, K7a; flat-mud rule; bit RPM (applied unchanged)",
             "all channels in target units; known unit / channel errors corrected", "DATA_CORRECTIONS_v3.md (intro, s.1)"),
            (f"Rule M (mud density fill)", f"{n_mud} of {len(data)} mud_density values filled (`mud_imputed`, dataset)",
             "DATASET_CARD_v3.md s.2"),
            ("Hook-load channel rule (s.3a) + label-based conversion to kN", "one channel per wellbore "
             "(HKLD_AVG / HKLD / THKD), no correction factor", "DATA_CORRECTIONS_v3.md s.2"),
            ("Hook-load check", "no DDR verdict possible; pre-declared plausibility fallback passed for all 10 "
             "wellbores", "DATASET_CARD_v3.md s.4"),
            ("Inclination from DDR survey stations, forward fill in depth",
             f"{n_above} bins above the first station take its value (dataset)", "DATASET_CARD_v3.md s.1, s.4"),
            ("Deviation v3-1: 15 F-15 A DDR stations replaced by the log INCL_CONT_RT",
             f"{n_corr} F-15 A bins 'DDR corrected from log' (dataset)", "DATA_CORRECTIONS_v3.md s.3"),
            ("Gate check F-12 hook load (THKD vs HKLD)", "median difference 2.80 % <= 3 % -> PASS, THKD kept",
             "DATA_CORRECTIONS_v3.md s.6"),
            ("Engineered features", "wob_x_rpm, rotary_power_kW, hydraulic_power_kW (no ROP input)",
             "DATASET_CARD_v3.md s.1")):
        w(f"| {item} | {eff} | `{ev}` |")
    w("\nFull details: `data_v3/DATASET_CARD_v3.md` and `data_v3/DATA_CORRECTIONS_v3.md`.\n")

    # ---- 3. model comparison
    w(f"## 3. Model comparison - per-type nested LOWO, zero-shot, {n_fam} families (`nested_per_type.csv`)\n")
    w("| Model type | Macro MAE | Macro RMSE | Macro R2 | Macro WMAPE % |")
    w("|---|---|---|---|---|")
    for t, r in tm.iterrows():
        w(f"| {t}{' **(selected)**' if t == T_star else ''} | {r['zero_shot_MAE']:.2f} | {r['zero_shot_RMSE']:.2f} | "
          f"{r['zero_shot_R2']:.2f} | {r['zero_shot_WMAPE']:.2f} |")
    srt = tm["zero_shot_MAE"].sort_values()
    assert srt.index[0] == T_star
    w(f"\nSelection rule (MODELLING_SPEC.md s.7, V3_SPEC s.2/s.5; applied by `13_final_model_v3.py` from this file): "
      f"the type with the lowest per-type nested zero-shot macro MAE -> **{T_star}**; its hyperparameters re-tuned "
      f"by plain LOWO over the {n_fam} families -> **{h_star}** (LOWO macro MAE {lowo_star['MAE'].mean():.2f}, "
      f"`final_lowo_scores.csv`); refit on all {n_fam} families; adaptation (m\\*, K\\*) = ({m_star}, {K_star} m) "
      "from the LOWO predictions of h\\* (`final_adaptation_grid.csv`, `MODEL_FREEZE_v3.md`). "
      f"{T_star} leads {srt.index[1]} by {srt.iloc[1] - srt.iloc[0]:.2f} m/h.")
    learners = tm.drop(index="Dummy")["zero_shot_MAE"]
    assert learners.idxmax() == "Random Forest"
    w(f"\nRandom Forest scored worst of the three learners with the 12 features (macro MAE "
      f"{learners['Random Forest']:.2f} vs {T_star} {learners[T_star]:.2f} and Ridge {learners['Ridge']:.2f}).\n")
    w("R2 < 0 means a prediction is worse than predicting that well's own mean ROP. With narrow ROP ranges per "
      "family, a constant offset is enough to make R2 negative, so MAE (m/h) is the primary metric.\n")

    # ---- 4. headline
    w("## 4. Headline - full nested result (`nested_full.csv`)\n")
    w(f"**Zero-shot macro MAE {fz:.2f} m/h vs adapted (fold-chosen method and K) {fa:.2f} m/h ({fa - fz:+.2f}) vs "
      f"early-mean reference {fe:.2f} m/h.** The inner loop chose the model type, hyperparameters and adaptation "
      "in every outer fold without seeing the outer family.\n")
    w("| Outer family | Type T(o) | Adaptation | n eval | Zero-shot MAE | Adapted MAE | Early-mean MAE | "
      "Adapted - zero-shot |")
    w("|---|---|---|---|---|---|---|---|")
    for _, r in full.iterrows():
        w(f"| {r['outer']} | {r['type']} | {r['A_method']} K={r['A_K']} | {r['n_eval']} | {r['zero_shot_MAE']:.2f} | "
          f"{r['adapted_MAE']:.2f} | {r['early_mean_MAE']:.2f} | {r['adapted_MAE'] - r['zero_shot_MAE']:+.2f} |")
    tc = full["type"].value_counts()
    w(f"\nImproved / worse families: **{int((d < 0).sum())} / {int((d > 0).sum())}**. Wilcoxon signed-rank on the "
      f"{n_fam} paired MAEs, two-sided: p = {p_full:.3f} (**exploratory**, n = {n_fam}; recomputed from "
      "`nested_full.csv`, equal to `NESTED_LOWO_REPORT_v3.md` s.4). Types chosen by the inner loop: " +
      ", ".join(f"{t} {n}" for t, n in tc.items()) + ".\n")

    # ---- 5. F-4
    w("## 5. F-4 held-out well (`f4_locked_test_v3.json`, `F4_LOCKED_TEST_v3.md`)\n")
    w(f"*{label}* This applies to every table and figure of this section.\n")
    w(f"Wellbore {f4['wellbore']}: {f4['n_rows']} rows, d0 = {f4['d0']:g} m; early segment {f4['n_early']} rows "
      f"(depth_m < {f4['d0'] + f4['K_m']:g} m), {f4['n_eval']} evaluation rows (depth_m >= "
      f"{f4['d0'] + N.EVAL_FROM:g} m). Frozen model and configuration ({T_star}, {m_star}, K = {f4['K_m']} m), "
      f"model MD5 `{f4['model_md5']}`.\n")
    w("| Prediction | MAE | RMSE | R2 | WMAPE % |")
    w("|---|---|---|---|---|")
    for name, k in (("Zero-shot", "zero_shot"), (f"Adapted ({m_star}, K = {K_star} m)", "adapted"),
                    ("Early-mean baseline", "early_mean")):
        m = f4[k]
        w(f"| {name} | {m['MAE']:.2f} | {m['RMSE']:.2f} | {m['R2']:.2f} | {m['WMAPE']:.1f} |")
    lp = f4["linear_params"]
    clipped = lp["b_after_clip"] != lp["b_before_clip"]
    w(f"\nFitted recalibration (`f4_locked_test_v3.json`): a = {lp['a']:.3f}, b = {lp['b_after_clip']:.3f}"
      + (f" - **clipped at the upper bound {N.B_CLIP[1]}** (before clipping {lp['b_before_clip']:.3f})."
         if clipped else ".") + f" Early-mean value {f4['early_mean_value']:.2f} m/h.\n")
    w("| Interval (m) | n | Zero-shot MAE | Adapted MAE |")
    w("|---|---|---|---|")
    for iv in f4["intervals"]:
        w(f"| {iv['interval']} | {iv['n']} | {iv['zero_shot_MAE']:.2f} | {iv['adapted_MAE']:.2f} |")
    ca = f4["coverage_any"]
    top = sorted(f4["coverage"], key=lambda c: -c["out_p1p99_eval"])[:3]
    w("")
    w("| Evaluation rows | n | Zero-shot MAE | Adapted MAE |")
    w("|---|---|---|---|")
    w(f"| all features inside training [p1, p99] | {ca['n_eval_inside']} | {ca['mae_zs_inside']:.2f} | "
      f"{ca['mae_ad_inside']:.2f} |")
    w(f"| at least one feature outside | {ca['n_eval_outside']} | {ca['mae_zs_outside']:.2f} | "
      f"{ca['mae_ad_outside']:.2f} |")
    w(f"\nTraining-range coverage (`training_ranges_v3.json`, all rows of the 8 selection families; counts and MAEs "
      f"from `f4_locked_test_v3.json`): {ca['n_all_outside']} of {ca['n_all']} F-4 rows "
      f"({100 * ca['n_all_outside'] / ca['n_all']:.1f} %) and {ca['n_eval_outside']} of {f4['n_eval']} evaluation "
      f"rows ({100 * ca['n_eval_outside'] / f4['n_eval']:.1f} %) have at least one feature outside the training "
      f"[p1, p99]. Zero-shot MAE inside **{ca['mae_zs_inside']:.2f}** vs outside **{ca['mae_zs_outside']:.2f}** m/h "
      f"({ca['mae_zs_outside'] / ca['mae_zs_inside']:.1f}x). Largest evaluation-row shares: " +
      ", ".join(f"{c['feature']} {100 * c['out_p1p99_eval'] / c['n_eval']:.1f} %" for c in top) +
      ". Figure: `results_v3/modelling/F4_1_depth_vs_rop_v3_final.png` (presentation copy of F4_1, drawn from the "
      "saved `f4_predictions_v3.csv` by `14b_f4_figure_v3.py`; the locked original is `F4_1_depth_vs_rop_v3.png`).\n")
    w("**Meaning for the app's reliability indication (IR 3.5.1).** On F-4 the error outside the training [p1, p99] "
      f"is {ca['mae_zs_outside'] / ca['mae_zs_inside']:.1f} times the error inside, so a per-row flag 'input outside "
      "the training range' (from `training_ranges_v3.json`, shipped in the package) separates the rows where the "
      "prediction is least trustworthy. The flag warns; it does not correct the prediction. With "
      f"{100 * ca['n_eval_outside'] / f4['n_eval']:.0f} % of F-4's evaluation rows flagged, the app would mark most "
      "of this well as low reliability. The evidence is one well (n = 1), so the app should state the flag as an "
      "indication, not a calibrated error bound.\n")

    # ---- 6. post-hoc
    L.extend(posthoc(comp, outer, f4, f4p, data, ranges, m_star, K_star, label))

    # ---- 7. permutation importance
    w("## 7. Permutation feature importance (report only; `permutation_importance.csv`)\n")
    piv = pi.groupby("feature")["importance_mean"].agg(["mean", "min", "max"]).sort_values("mean", ascending=False)
    assert set(piv.index) == set(C.FEATURES_V3) and pi["family"].nunique() == n_fam
    w(f"Increase in MAE (m/h) when one feature is permuted, h\\* LOWO model on each held-out family's evaluation "
      f"rows; macro over the {n_fam} families. Never used to change features or the model; negative = permuting "
      "the feature lowered the error.\n")
    w("| Rank | Feature | Macro importance | Min over families | Max over families |")
    w("|---|---|---|---|---|")
    for i, (f_, r) in enumerate(piv.iterrows(), 1):
        w(f"| {i} | {f_} | {r['mean']:.2f} | {r['min']:.2f} | {r['max']:.2f} |")
    w("")

    # ---- 8. methodology notes
    w("## 8. Methodology notes\n")
    w(f"- **Pre-registered:** `MODELLING_SPEC.md` (MD5 `{MODELLING_SPEC_MD5}`, checked by every modelling run, "
      f"`nested_run.json`) and `V3_SPEC.md` (frozen MD5 `{C.V3_SPEC_MD5_FROZEN}`; current `{C.V3_SPEC_MD5}` after "
      "the append-only s.12 entries). Model types, grids, K values, methods and the selection rule were fixed before "
      "any v3 result; the final choice was read from the result files by code (G6).")
    w(f"- **Reproducible single-threaded runs:** OMP / OPENBLAS / MKL threads = 1, Random Forest n_jobs = 1, seed "
      f"{cfg['seed']}. The nested run repeated fold {nrun['reproducibility']['fold']} and compared "
      f"{nrun['reproducibility']['n_arrays']} prediction arrays: identical = "
      f"{nrun['reproducibility']['identical']} (`nested_run.json`). Libraries: " +
      ", ".join(f"{k} {v}" for k, v in nrun["versions"].items()) + ".")
    w(f"- **F-4 never used** for training, hyperparameter tuning, model selection or adaptation settings: it is "
      f"excluded with assertions (G8), the final model is trained on {cfg['trained_rows']} rows of "
      f"{', '.join(cfg['trained_on_families'])} (`adaptation_config.json`), and F-4 was evaluated once "
      f"(`f4_locked_test_v3.lock`, run {f4['run_at']}). Nothing changed after the F-4 result.")
    w("- **Data decisions taken before any model:** rule M (mud density fill), deviation v3-1 (15 F-15 A "
      "inclination stations from the log INCL_CONT_RT; `V3_SPEC.md` s.12, taken at the s.3b STOP with no v3 result "
      "in existence) and the step 9 gate check of the F-12 hook load (THKD vs HKLD 2.80 %, PASS; "
      "`DATA_CORRECTIONS_v3.md` s.6). The dataset was frozen before modelling and every modelling output carries "
      "its MD5 (G9).")
    ab = data[data["incl_before_first_station"] == 1]  # FINAL_AUDIT MAJOR-1: counts computed from the dataset
    f4d = data[data["wellbore"] == f4["wellbore"]]
    n_f4e = int(((f4d["incl_before_first_station"] == 1) & (f4d["depth_m"] < f4["d0"] + f4["K_m"])).sum())
    assert int(f4d["mud_imputed"].sum()) == len(f4d)
    w(f"- **Chronological safety (IR 1.4.3):** adaptation uses only early-segment ROP. Two inputs can carry "
      f"information recorded deeper in the same well: inclination is forward-filled from DDR survey stations, and "
      f"{len(ab)} bins ({n_f4e} of them in F-4's early segment) take a value from a station up to "
      f"{(ab['incl_station_md'] - ab['depth_m']).max():.1f} m deeper; mud density is filled by rule M "
      f"({int(data['mud_imputed'].sum())} bins; all of F-4 is the constant DDR value). The chronological-safety "
      "claim therefore holds for the ROP target, not fully for these two inputs.")
    w("- **Hand edits:** `MODEL_FREEZE_v3.md` has a text-only correction (two references; no number changed), "
      "marked in the file.")
    w("- **Post-hoc analysis (section 6)** was not pre-registered and changes nothing; for the bias relation it uses "
      "the saved nested LightGBM outer predictions because the row-level LOWO predictions of h\\* were not saved.\n")

    # ---- 9. limitations + future
    w("## 9. Limitations and future work\n")
    w("From `data_v3/DATASET_CARD_v3.md` s.4 and s.6:")
    lim = re.split(r"\n## ", card.split("## 4. Limitations specific to v3", 1)[1], maxsplit=1)[0]
    for line in lim.splitlines():
        if line.startswith("- "):
            w(line)
    w("- " + [x for x in card.split("## 6. Gate check note", 1)[1].splitlines() if x.startswith("- Limitation")][0]
      [2:].replace("Limitation, ", ""))
    w("- The limitations of the base data (`data_v3/base/DATASET_CARD.md` s.6) still apply, e.g. F-9 covers 226-633 m only, bit RPM is not comparable with surface RPM across "
      "motor and rotary-steerable wells, and WOB / torque DDR ratios flagged SUSPECT were kept as recorded.")
    w("\nFrom `data_v3/EDA_REPORT_v3.md` (Limitations):")
    for line in EDA.read_text(encoding="utf-8").split("## Limitations", 1)[1].split("\n## ", 1)[0].splitlines():
        if line.startswith("- Statistics"):
            w(line)
    w("\nFrom `results_v3/modelling/F4_LOCKED_TEST_v3.md` s.7 (F-4):")
    for line in f4md.split("## 7. Known limitations", 1)[1].split("\n## ", 1)[0].splitlines():
        if line.startswith("- "):
            old = "26 bins above the first station take its value (V3_SPEC s.3b)."
            if old in line:  # post-audit correction of the locked report's count (FINAL_AUDIT, 2026-10-22)
                f4ab = f4d[f4d["incl_before_first_station"] == 1]
                line = line.replace(old, f"{len(f4ab)} bins above the first station (up to "
                                         f"{f4ab['incl_station_md'].iloc[0] - f4['d0']:.1f} m above it) take its value "
                                         "(V3_SPEC s.3b; corrected 2026-10-22, see the post-audit note of "
                                         "F4_LOCKED_TEST_v3.md).")
            w(line)
    w("\nFrom the modelling results:")
    w(f"- **Few families:** {n_fam} selection families; every macro value and Wilcoxon test rests on n = {n_fam}.")
    w(f"- **Early-well adaptation did not generalise on the selection families:** full nested adapted {fa:.2f} vs "
      f"zero-shot {fz:.2f} m/h, worse in {int((d > 0).sum())} of {n_fam} (`nested_full.csv`). On F-4 it helped "
      f"({f4['zero_shot']['MAE']:.2f} -> {f4['adapted']['MAE']:.2f}) with the slope clipped, but did not beat the "
      f"early-mean baseline ({f4['early_mean']['MAE']:.2f}).")
    w("- **No 'no adaptation' option** in the pre-registered selection, so a configuration was frozen although it "
      "did not help on average.")
    w(f"- **Extrapolation:** tree models do not predict beyond the training ROP range; on F-4, "
      f"{100 * ca['n_eval_outside'] / f4['n_eval']:.0f} % of the evaluation rows are outside the training [p1, p99] "
      "of at least one feature and the errors are concentrated there (section 5).")
    w("\nFuture work:")
    w("- Gate the adaptation by a reliability signal (training-range coverage, early-segment bias) and pre-register "
      "the gate before testing it on new wells (section 6 gives hypotheses only).")
    w("- More wells and fields, to raise the power of family-level comparisons.")
    w("- Models that can extrapolate (physics-informed ROP models, monotone constraints) and a consistent RPM "
      "definition (surface vs bit RPM) and bit-level hydraulics.")
    w("- Rolling / continuous adaptation (excluded by IR 1.5.3) as a separate pre-registered study.\n")

    # ---- 10. package
    w("## 10. Package for the Streamlit app (Sprint 4; `results_v3/package/`)\n")
    PKG.mkdir(parents=True, exist_ok=True)
    w("| File | MD5 | Equal to MODEL_FREEZE_v3.md |")
    w("|---|---|---|")
    for f_ in PKG_FILES:
        shutil.copy2(MOD / f_, PKG / f_)
        m5 = md5(PKG / f_)
        assert m5 == frozen[f_], f_
        w(f"| `{f_}` | `{m5}` | yes |")
    app = {
        "note": "Feature list and units for the app (v3 step 14). Order = model input order; read from "
                "adaptation_config.json and DATASET_CARD_v3.md s.1. Engineered features are computed by the app "
                "from the raw inputs; missing values are filled by the model pipeline's median imputer.",
        "model_file": "final_model.joblib", "model_md5": frozen["final_model.joblib"],
        "adaptation_config": "adaptation_config.json", "adaptation_config_md5": frozen["adaptation_config.json"],
        "training_ranges": "training_ranges_v3.json", "training_ranges_md5": frozen["training_ranges_v3.json"],
        "dataset_md5": C.V3_DATASET_MD5, "target": {"name": cfg["target"], "unit": cfg["target_unit"]},
        "features": [],
        "reliability_flag": "row flagged when any feature is outside training_ranges_v3.json [p1, p99]",
    }
    for f_ in cfg["features"]:
        if f_ in RAW_UNITS:
            u, desc = RAW_UNITS[f_]
            e = {"name": f_, "unit": u, "description": desc, "input": True}
            if f_ in C.G5_RANGES_V3:
                e["valid_range"] = list(C.G5_RANGES_V3[f_])
        else:
            u, formula = ENGINEERED[f_]
            e = {"name": f_, "unit": u, "description": "engineered", "formula": formula, "input": False}
        app["features"].append(e)
    assert [e["name"] for e in app["features"]] == C.FEATURES_V3
    (PKG / APP_JSON).write_text(json.dumps(app, indent=2) + "\n", encoding="utf-8")
    w(f"| `{APP_JSON}` (feature list, units, valid ranges for the app; new) | `{md5(PKG / APP_JSON)}` | - |")
    w("")
    w("Source files of this summary: `results_v3/modelling/` (nested_per_type, nested_full, final_lowo_scores, "
      "adaptation_comparison, permutation_importance, outer_predictions, f4_predictions_v3 CSVs; "
      "adaptation_config, training_ranges_v3, f4_locked_test_v3, nested_run JSONs; MODEL_FREEZE_v3.md, "
      "NESTED_LOWO_REPORT_v3.md, F4_LOCKED_TEST_v3.md), `data_v3/DATASET_CARD_v3.md`, `data_v3/EDA_REPORT_v3.md`, "
      f"`data_v3/volve_17_5_rop_v3.csv` (MD5 `{C.V3_DATASET_MD5}`).")
    OUT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT, "and", PKG)


def out_share(dat, ranges):
    dd = dat["depth_m"].to_numpy(float)
    ev = dd >= dd.min() + N.EVAL_FROM
    out = np.zeros(len(dat), bool)
    for f_, r in ranges.items():
        x = dat[f_].to_numpy(float)
        out |= ~np.isnan(x) & ((x < r["p1"]) | (x > r["p99"]))
    return float(100 * out[ev].mean())


def posthoc(comp, outer, f4, f4p, data, ranges, m_star, K_star, label):
    """Section 6: post-hoc exploratory relations over the 9 selection wellbores + F-4 (n = 10)."""
    L = []
    w = L.append
    w("## 6. POST-HOC EXPLORATORY analysis (after all results; not pre-registered; changes nothing; no model run)\n")
    w("**This section was not pre-registered.** It looks for signals of when adaptation helps; it is descriptive, "
      "uses no new model and changes no setting. Spearman correlations with n = 10 are weak evidence and are not "
      "corrected for the 3 tests.\n")
    w(f"Adaptation gain = zero-shot MAE - adapted MAE (m/h; positive = adaptation helped), final configuration "
      f"({m_star}, K = {K_star} m), on each wellbore's evaluation rows.")
    w("- Selection wellbores, (a) and (c): LOWO predictions of h\\* (`adaptation_comparison.csv`, variant "
      "'final (m*, K*)', level = wellbore). (c) = % of evaluation rows with any feature outside "
      "`training_ranges_v3.json` [p1, p99], computed from the frozen dataset.")
    w("- Selection wellbores, (b): the row-level LOWO predictions of h\\* were not saved, and no model is re-run. (b) "
      "uses the saved nested outer predictions of the LightGBM type (`outer_predictions.csv`, type = LightGBM, each "
      "fold's h_LightGBM) with the frozen adaptation formula applied arithmetically; its gain is on the same basis.")
    w("- F-4: `f4_predictions_v3.csv` / `f4_locked_test_v3.json` (frozen model), evaluation rows.\n")
    g = comp[(comp.variant == "final (m*, K*)") & (comp.level == "wellbore")]
    assert set(g.method) == {m_star} and set(g.K) == {K_star} and len(g) == 9
    rows = []
    for _, r in g.iterrows():
        wb = r["unit"]
        o = outer[(outer.type == "LightGBM") & (outer.wellbore == wb)].sort_values("depth_m")
        y, p, dd = o["rop"].to_numpy(), o["pred_zero_shot"].to_numpy(), o["depth_m"].to_numpy(float)
        d0 = dd.min()
        ev, early = dd >= d0 + N.EVAL_FROM, dd < d0 + K_star
        pa, _ = N.adapt_wellbore(y, p, early, m_star)
        rows.append(dict(wellbore=wb, zs=r["zero_shot_MAE"], gain=r["zero_shot_MAE"] - r["adapted_MAE"],
                         bias=float(np.mean(y[ev] - p[ev])),
                         gain_b=float(np.abs(y[ev] - p[ev]).mean() - np.abs(y[ev] - pa[ev]).mean()),
                         out_pct=out_share(data[data.wellbore == wb], ranges), f4=False))
    fp = f4p.sort_values("depth_m")
    ev = fp["is_eval"].astype(str) == "True"
    assert int(ev.sum()) == f4["n_eval"]
    y4, p4 = fp["actual_rop"].to_numpy(), fp["zero_shot"].to_numpy()
    dat4 = data[data.wellbore == f4["wellbore"]]
    g4 = f4["zero_shot"]["MAE"] - f4["adapted"]["MAE"]
    o4 = out_share(dat4, ranges)
    ca = f4["coverage_any"]
    assert abs(o4 - 100 * ca["n_eval_outside"] / f4["n_eval"]) < 1e-9  # equal to the F-4 test's own count
    rows.append(dict(wellbore=f4["wellbore"], zs=f4["zero_shot"]["MAE"], gain=g4,
                     bias=float(np.mean(y4[ev] - p4[ev])), gain_b=g4, out_pct=o4, f4=True))
    ph = pd.DataFrame(rows)
    w("| Wellbore | Zero-shot MAE (a) | Gain (a, c) | Mean bias actual - predicted (b) | Gain on basis (b) | "
      "% eval rows outside [p1, p99] (c) |")
    w("|---|---|---|---|---|---|")
    for _, r in ph.iterrows():
        w(f"| {short(r['wellbore'])}{' (held out)' if r['f4'] else ''} | {r['zs']:.2f} | {r['gain']:+.2f} | "
          f"{r['bias']:+.2f} | {r['gain_b']:+.2f} | {r['out_pct']:.1f} |")
    w(f"\nF-4 row: *{label}*\n")
    rel = [("a", "zs", "gain", "zero-shot MAE"), ("b", "bias", "gain_b", "mean zero-shot bias"),
           ("c", "out_pct", "gain", "% eval rows outside training [p1, p99]")]
    w("| Relation | Spearman r | p (two-sided, uncorrected) | n |")
    w("|---|---|---|---|")
    rs = {}
    for key, x, yk, xl in rel:
        r_, p_ = spearmanr(ph[x], ph[yk])
        rs[key] = (r_, p_)
        w(f"| ({key}) gain vs {xl} | {r_:+.2f} | {p_:.3f} | {len(ph)} |")
    strongest = max(rs, key=lambda k: abs(rs[k][0]))
    sig = [k for k in rs if rs[k][1] < 0.05]
    pos = ph[ph.bias > 0]
    top4 = [f"({k})" for k, x, _, _ in rel if ph.loc[ph[x].idxmax(), "f4"]]
    w(f"\nCautious reading: n = {len(ph)}, 3 uncorrected tests; "
      + (f"p < 0.05 (uncorrected) only for ({', '.join(sig)})" if sig else "none of the correlations reaches p < 0.05")
      + f". The largest in size is ({strongest}) (r = {rs[strongest][0]:+.2f}, p = {rs[strongest][1]:.3f}). Of the "
      f"{len(pos)} wellbores with a positive mean bias (model under-predicts), adaptation helped in "
      f"{int((pos.gain_b > 0).sum())} and hurt in {int((pos.gain_b < 0).sum())}. For (c), the training ranges include "
      "the selection wellbores themselves, so their 'outside' shares are in-sample and only F-4 is a true "
      "out-of-sample case. " + (f"F-4 has the largest x value in {', '.join(top4)}. " if top4 else "") +
      "Any gating rule "
      "suggested here is a hypothesis for future, pre-registered work, not a finding of this study.\n")
    return L


if __name__ == "__main__":
    main()
