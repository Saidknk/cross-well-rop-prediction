# V3 SPEC - final dataset and model version (pre-registration)

Status: **REVIEWED and FROZEN 2026-10-21** (approved by the user with one addition, the inclination STOP rule in section 3b / section 9 row 4, written before any v3 data step). Written before anything for v3 was extracted, built, trained, evaluated or scored. Its MD5 is in PROJECT_STATUS.md, a backup is in `archive/spec/`, and any later change is a deviation (section 12, append-only).

Sources: the IR (`docs/IR.pdf`, quotes as transcribed in `data_v2/EDA_REVIEW.md`), `PLAN.md` (guardrails G1-G10, rule M), `MODELLING_SPEC.md` (frozen v2 spec, current MD5 `497d97bb242bcaf3e8850869c2d18dda`, incl. deviation 1 and the section 8 additions), `data_v2/DATASET_CARD.md`, `data_v2/EXTRA_FEATURES_COVERAGE.md` (coverage evidence only), `data_v2/EDA_REVIEW.md`.

---

## 1. Reason and status (IR 3.6.2 Table 6, IR 3.2.3 Sprint 1)

- **Reason: IR conformance, not results.**
  - IR Table 6 lists Hook Load and Inclination as predictors. The second is "where sufficiently available across well families".
  - IR 3.2.3 Sprint 1 promises an "Engineered Feature Set" and "Feature Construction".
  - v2 dropped hook load and inclination as "not sufficiently available" without evidence (EDA_REVIEW C2) and has no engineered features (EDA_REVIEW M6).
  - `EXTRA_FEATURES_COVERAGE.md` shows that both variables are available in all 9 families.
- **v2 stays frozen and archived as is.** That covers:
  - the dataset `data_v2/volve_17_5_rop_v2.csv` (MD5 `1bfb27ec4550804532eef8e333d7aa99`);
  - `MODELLING_SPEC.md`, the model and every report in `data_v2/` and `results_v2/`.
  - No v2 file is edited or re-run; v2 corrections found later go into a separate errata file (section 8).
- **v3 is the FINAL model of the project** (rule in section 2).
- **F-4 reporting.** Both runs are reported; neither is hidden.
  - **"F-4 run 1 (v2): blind locked test"**: zero-shot MAE 42.01, adapted 33.64, early-mean 32.64 m/h (`results_v2/modelling/f4_locked_test.json`).
  - **"F-4 run 2 (v3): pre-registered locked test of the final model, run once."**
  - Disclosure, printed verbatim next to every F-4 v3 number: *"The v3 design was fixed for IR conformance before this run; the v2 F-4 result was known at design time and is reported alongside as the first blind run."*

## 2. Pre-declared final-model rule (IR 1.4.1, 1.4.2, 3.6.2)

- The v3 configuration (selected by the unchanged algorithm of MODELLING_SPEC s.7 on the v3 features) **is the final model because it fulfils IR Table 6 and IR 3.2.3, WHATEVER its score.**
- v2 is reported as an **ablation**: v3 vs v2 on identical rows (section 6.3). No choice between v2 and v3 is made from any result; a v3 score that is worse than v2 is reported as such and changes nothing.
- The Streamlit app (Sprint 4) uses the v3 package.

## 3. New data steps (IR 3.6.2, 3.6.3, 3.2.3 Sprint 1; PLAN G1-G10)

Everything not listed here is **identical to v2**. That includes:
- **Raw data:** the same chosen logs and streams, the same label-based unit conversion and corrections K1-K7.
- **Cleaning:** the same order (section clip -> row-level on-bottom -> G5 ranges -> 1 m medians -> bin-level on-bottom), the same 1 m bins, and rule M for mud density.
- **Family:** F-4 is the locked family.

**Row identity (needed for the ablation, asserted):** the v3 dataset must contain exactly the 9,936 (wellbore, depth_m) bins of the frozen v2 dataset. Every v2 column must be equal: floats within 1e-12 relative (the CSV round-trip), others exact. Otherwise the build STOPS and reports. The new channels may not add, drop or alter any v2 bin or value. The bin-level on-bottom rule still uses rop, wob and rpm only.

### 3a. Hook load (IR Table 6 "Hook Load", kN / klbf)

- **Channel choice (pre-declared, coverage-only, no ROP and no model involved).**
  - Candidates are the channels in the log(s) that already supply the wellbore's other drilling channels. That is the chosen v2 log; for F-10, the 12.25 in log (K5).
  - They are tried in this order: (1) the vendor's average hook load: BHI `HKLD_AVG`, SLB `HKLD`; (2) SLB `GS_HKLD`; (3) SLB `THKD` ('Total Hookload').
  - The first channel that has a unit label in the conversion list below and >= 80 % non-null 1 m bins over the wellbore's used section is taken (F-9: 226-633.5 m). Coverage is measured on the extracted data before cleaning.
  - If none reaches 80 %, the labelled candidate with the highest coverage is taken.
  - `HKLD_MIN` / `HKLD_MAX`, time-indexed logs and channels without a unit label are never used.
  - Expected result (from EXTRA_FEATURES_COVERAGE.md, to be confirmed by step 2): `HKLD_AVG` for F-1, F-1 C and F-11 T2; `HKLD` for F-4, F-7, F-9, F-10, F-14 and F-15 A; `THKD` for F-12 (its `HKLD` covers 54.1 %).
- **Units, label-based only (G1, G2):** kkgf, t, tonne x 9.80665 -> kN; N x 0.001 -> kN; kN x 1. Column `hook_load` in kN; the source mnemonic goes in `hook_load_src` (not a feature).
- **DDR cross-check (G2)** on the 17.5 in DDR reports, with the same 07 method (comment intervals, median log/DDR ratio, % within +/-25 %, same verdict thresholds as `DDR_CROSSCHECK_v2.md`):
  - DDR values are taken from activity comments that state a free-rotating / string weight with a mass or force unit (t, ton, mt, kN, klbs).
  - Each is compared with the log's on-bottom `hook_load + wob x 9.80665` over the same interval (on bottom, the hook carries the string weight minus the WOB).
  - Pick-up and slack-off weights are listed but not used for the verdict.
- **Fallback when there are fewer than 3 matched DDR intervals for a wellbore:** a documented plausibility check on the 1 m bins, with the result written per wellbore:
  - (i) < 1 % of the values outside the G5 range;
  - (ii) hook load rises with depth over the section (Spearman hook_load vs depth_m > 0);
  - (iii) no unit-scale jump: the median of every 100 m interval within x0.67-x1.5 of the neighbouring interval's median.
- **No correction factor is allowed for hook load.** A SUSPECT or failed channel is kept as recorded and listed as a limitation. Only if the DDR ratio points to a unit-label error (x1000, x9.80665 or x4.448) does the build STOP for the user's decision, before any v3 model result exists.
- **G5 range 0-5000 kN** (inclusive, value level, as for the other variables). Justification, fixed now:
  - Hook load cannot be negative.
  - 5000 kN (~510 t) is about 3.6 x the highest channel median seen in the coverage evidence (961-1395 kN). A 17.5 in string at <= 2616 m MD cannot weigh that much.
  - So the bound removes only clearly corrupt values, e.g. an N value read as kN (x1000) or a kN value labelled t (x9.80665), which would land far above it.
  - A t value read as kN would instead come out about 10 x too low and stay inside the range. That case is caught by the DDR cross-check or the plausibility check (iii), not by G5.
- **Missing hook load after cleaning:** filled only by the pipeline's median imputer, fitted on training rows (as torque/spp in v2). No other fill.

### 3b. Inclination (IR Table 6 "Inclination", degrees)

- **Source for ALL wellbores:** the DDR `witsml:surveyStation` (md in m, incl in dega/deg; rad x 57.29578) of the wellbore's 17.5 in DDR reports. This is one uniform, measured, unit-clear source, found in all 10 wellbores with a max gap <= 90.6 m (EXTRA_FEATURES_COVERAGE.md 6.7).
  - Only stations with md inside the DDR 17.5 in section are used.
  - A duplicate md with different incl takes the value of the latest report date; duplicates are counted and reported.
  - Log channels (`INCL_CONT_RT`, `PDINCL`, ...) and WITSML trajectories are **not used**.
- **To the 1 m grid, last-measured-value forward fill in depth:** for bin `depth_m = b`, inclination = incl of the station with the largest md <= b. A bin above the first station takes the first station's value (flag `incl_before_first_station` = 1). Column `inclination` in deg; `incl_station_md` records the station used (neither is a feature).
  - Known exception, disclosed as a limitation, not a hidden look-ahead: bins above the first station use a value measured up to ~33 m deeper (largest case F-9: first station 259 m, first kept bin 226 m). This can touch the early segment (K = 30 m) of some wellbores.
- **G5 range 0-90 deg** (inclusive). No removal is expected (all stations <= 45.5 deg).
- **Limitation recorded, not resolved:** for F-15 A, the DDR stations (median 37.65 deg) disagree with the log channel and the trajectory (about 26 deg). The log channel is not used. Step 3 reports, for every wellbore and for reporting only, the median |DDR station - log `INCL_CONT_RT`| at the station depths.
- **STOP rule** (added 2026-10-21 at the user's approval, before any v3 data step; not a deviation): if for any wellbore the median |DDR station incl - log INCL_CONT_RT (or the wellbore's other continuous inclination channel)| at the station depths is > 5 deg, the build STOPS after step 3 and reports, for that wellbore:
  - the station md range and dates;
  - the report file names and the wellbore name/uid inside the DDR XML;
  - the log name/uid and wellbore name inside the WITSML file;
  - the depth-matched values side by side;
  - any evidence of which wellbore each source belongs to (e.g. F-15 naming: A, B, C, D, S).
  
  The user decides the inclination source for that wellbore before any v3 model exists; the decision is logged in section 12.

### 3c. Engineered features (IR 3.2.3 Sprint 1 "Feature Construction", "Engineered Feature Set")

Computed after cleaning on the 1 m bins, from the bin medians; NaN if any input is missing (then the pipeline median imputer, as above). **No feature contains ROP** (target leakage); mechanical specific energy (MSE) is excluded for exactly that reason.

| Feature | Formula | Unit |
|---|---|---|
| `wob_x_rpm` | `wob * rpm` | t x rev/min |
| `rotary_power_kW` | `2 * pi * rpm * torque / 60` | kW (rev/min -> rad/s; kN.m x rad/s = kW) |
| `hydraulic_power_kW` | `spp * flow / 60000` | kW (kPa x L/min / 60000) |

Limitations, stated now: `rpm` is bit RPM (surface + motor in the motor wells F-4, F-7, F-9), while torque is surface torque, so `rotary_power_kW` mixes the two definitions in the motor wells. `hydraulic_power_kW` uses standpipe pressure, i.e. the total system pressure, not the pressure drop at the bit. Neither is corrected.

### 3d. EDA extension (IR 3.6.3 Q1-Q4; EDA_REVIEW)

For `hook_load`, `inclination` and the three engineered features, in the same figure style and checks as `scripts_v2/10b_eda_figures_v2.py` (family order, Okabe-Ito colours, F-4 locked and descriptive only, PNG 300 dpi + PDF, numbers asserted against the report):
- **Q1:** missing % raw / clean per family.
- **Q2:** sampling (hook-load stream step; survey station spacing).
- **Q3:** n / mean / std / median / IQR / min / max per family.
- **Q4:** G5 counts and handling.
- **Also:** pooled and per-family correlations with ROP; shift (SMD, KS D) per family; E9-style missing-vs-filled view for inclination (`incl_before_first_station`).

The EDA is descriptive only. Nothing in it can change a feature, rule or setting (section 9, row 15).

### 3e. Eligibility (PLAN 1.2 rule, extended)

A wellbore is eligible if >= 300 kept 1 m bins have non-null rop, wob, rpm, torque, spp, flow, **hook_load and inclination**. If any of the 10 wellbores fails: STOP and report. The user decides before any v3 model exists, and any change of the family list is a logged deviation.

## 4. Features v3 (IR 3.6.2 Table 6, 3.2.3)

Exact order (pipeline column order):

`depth_m, wob, rpm, torque, spp, flow, mud_density, hook_load, inclination, wob_x_rpm, rotary_power_kW, hydraulic_power_kW` (12 features).

- **Not features:** `wellbore`, `family`, `locked_test`, `mud_imputed`, `hook_load_src`, `incl_station_md`, `incl_before_first_station`.
- **Hole size** stays out (constant 17.5 in, IR Table 6 "fixed at 17.5 inches").
- **Target:** `rop` (m/h), untransformed.

## 5. Modelling (IR 1.4.1-1.4.4, 1.5.3, 3.2.3 Sprints 2-3)

**Identical to `MODELLING_SPEC.md` (MD5 `497d97bb242bcaf3e8850869c2d18dda`)**; only the feature list (section 4) and the file locations (section 7) change. In particular, unchanged:
- **Families:** the 8 selection families and F-4 excluded until step 13 (MODELLING_SPEC s.2).
- **Models and settings:** the four types, grids and pipeline (median imputer -> scaler -> model; 26 configurations, n_estimators 500, seed 42; s.3).
- **Single-threading** as in deviation 1: RF `n_jobs=1`; OMP / OPENBLAS / MKL threads = 1.
- **Nested LOWO:** inner-loop choices of hyperparameters, adaptation (bias offset / linear recalibration, K in {30, 60, 100, 150}) and model type (s.4.3).
- **Rows and ties:** evaluation rows `depth_m >= d0 + 150` and early segments (s.4.1); ties (s.4.4).
- **Metrics:** MAE primary, RMSE / R2 / WMAPE report only; macro over families, F-1 pooled (s.5).
- **Adaptation:** formulas, clipping and too-few-rows rules (s.6).
- **Selection:** the algorithm with no literals (s.7).
- **Reporting:** the s.7a comparison with an exploratory Wilcoxon, and permutation importance (now 12 features); the F-4 procedure incl. additions (a)-(f) (s.8).
- **Reproducibility and runtime:** bit-identical re-run of outer fold 1, checkpoint/resume, the runtime estimate, `training_ranges.json` (now 12 features) (s.9).

**Plus, report only (section 6.3): the v2 vs v3 ablation on identical rows.** It feeds no selection.

## 6. F-4 run 2 and the ablation (IR 1.4.4, 1.5.2, 3.2.3 Sprint 3; PLAN G8)

### 6.1 F-4 run 2 (v3)

- **When:** once, after the v3 freeze (`MODEL_FREEZE_v3.md` with the model and config MD5s). This is the only v3 script that loads F-4 rows. It refuses to run if its output or lock file exists.
- **Report:** the same as v2 step 14 (MODELLING_SPEC s.8 incl. (a)-(f)). Every table and figure is labelled **"F-4 run 2 (v3): pre-registered locked test of the final model, run once"**, carries the section 1 disclosure verbatim, and shows the **v2 run-1 numbers side by side** (zero-shot 42.01, adapted 33.64, early-mean 32.64 m/h, read from `results_v2/modelling/f4_locked_test.json` with its MD5).

### 6.2 What may not change after F-4 run 2

Nothing that depends on modelling choices. An error found later is a deviation, and the first v3 F-4 result stays the primary v3 result.

### 6.3 v2 vs v3 ablation (report only)

On identical rows (asserted by row index), per family and macro, for the selection families. Every number is read from the v2 and v3 output files, with both dataset MD5s checked; nothing is refitted:
- full nested zero-shot and adapted MAE;
- final-configuration LOWO zero-shot and adapted MAE;
- per-type nested MAE;
- the chosen T*, h*, (m*, K*) of each version;
- F-4 run 1 vs run 2.

It is stated in the report that this comparison chooses nothing.

## 7. Outputs (PLAN G9, G10)

New folders only; **no v2 file is ever overwritten.**
- **G10 backup:** first, `results_v2/` and `data_v2/` are copied to `archive/v2_final/` (MD5 list), with nothing deleted.
- **`scripts_v3/`:** `config_v3.py` (v2 config + hook-load candidates, inclination source, G5 ranges for the new columns, feature list) and v3 copies of scripts 05-15. `scripts_v2/` is not edited.
- **`data_v3/`:**
  - `extracted/`, `converted/`, `ddr/` (`survey_stations.csv`, `hook_weights.csv`), `clean/volve_17_5_clean_v3.csv`, `volve_17_5_rop_v3.csv` (frozen);
  - `HOOKLOAD_CHANNELS_v3.md`, `DDR_CROSSCHECK_v3.md` (hook load and inclination), `DATA_CORRECTIONS_v3.md`, `CLEANING_REPORT_v3.md`, `DATASET_CARD_v3.md`, `EDA_REPORT_v3.md`.
- **`results_v3/`:**
  - `eda/` (figures + `FIGURE_LIST.md`);
  - `modelling/`: the same file names as v2 plus `_v3` where needed: `nested_*.csv`, `NESTED_LOWO_REPORT_v3.md`, `final_model_v3.joblib`, `adaptation_config_v3.json`, `MODEL_FREEZE_v3.md`, `f4_locked_test_v3.json` + lock, `F4_LOCKED_TEST_v3.md`, `training_ranges_v3.json`;
  - `ABLATION_v2_v3.md`, `package/`, `RESULTS_SUMMARY_v3.md`.
- **MD5 chain (G9):**
  - zip + DDR XML (read in place) -> `extracted` -> `converted` -> `clean` -> frozen `volve_17_5_rop_v3.csv`;
  - every step records its inputs' MD5s and stops on a mismatch;
  - the frozen v3 MD5 goes into DATASET_CARD_v3.md, PROJECT_STATUS.md and every modelling output (`dataset_md5` column / field);
  - the ablation and F-4 run 2 also check the v2 dataset MD5 `1bfb27ec4550804532eef8e333d7aa99` and the MD5s of the v2 files they read.

## 8. EDA_REVIEW findings

- **Resolved by v3 itself:**
  - **C2:** hook load and inclination are added, with coverage evidence, channel rule and DDR check.
  - **M6:** engineered features and feature construction, as a Sprint 1 data step.
- **Documentation fixes done at the end (step 15), on the v3 reports**; v2 files stay frozen, and v2 corrections go into a new `data_v2/ERRATA_v2.md` that links to them:
  - **C1:** in DATASET_CARD_v3 / EDA_REPORT_v3, the "Deviations from the IR" paragraph: 10 eligible wellbores = 9 families (the IR 3.6.1 sidetrack rule) = 8 for nested LOWO + F-4, vs the IR's "ten families".
  - **M1-M3:** EDA_REPORT_v3 is generated with the v2-style captions taken from FIGURE_LIST, all figures cited (E1-E9 + the new ones), the file table pointing to existing paths, and no stale references (also PROJECT_STATUS line 123 and the 10b sentence, in v3 copies).
  - **M4:** the F-4 > 200 m/h spans written as "325-327 m (12 values) and 943-1078 m (277 values)" in the v3 reports and ERRATA_v2.
  - **M5:** the Q1 decision stated (mud density kept, rule M; hook load median imputer; inclination forward fill).
  - **M7:** the v3 EDA report and figures produced by script only (no hand edits), library versions incl. matplotlib in every report, and one documented command per stage (section 11).
  - **Minors m1-m15:** table family order = figure order; a question per analysis; the IR 3.6.3 citation for the shift; the Simpson caveat in the correlation caption; a limitations section; the effect-size rationale; section vs data depth ranges; Depth / ROP-definition notes; the residual-smoothing note; a pointer to the DDR cross-check; a dark edge on yellow markers; the rule-M section reference; no unreferenced zip; all figure numbers printed in the report.

## 9. Where a result could influence a v3 decision, and how it is prevented (PLAN G6, G8; MODELLING_SPEC s.10)

Context disclosed: the v3 design is written **after** all v2 results, incl. F-4 run 1, were known. The prevention rests on (i) restricting v3 to IR-listed items, (ii) fixing every rule now and (iii) the score-independent final-model rule.

| # | Decision point | Prevention |
|---|---|---|
| 1 | Building v3 at all | Reason = IR Table 6 / 3.2.3 conformance with coverage evidence; v3 is final whatever its score (s.2); v2 kept and reported. |
| 2 | Which new features | Only IR Table 6 variables + three engineered formulas fixed here; no feature selection, no addition or removal after any v3 result; no ROP in any feature. |
| 3 | Hook-load channel per wellbore | Priority rule on coverage only (s.3a), decided before any model; expected list stated now. |
| 4 | Inclination source and gridding | One source (DDR stations), forward fill, fixed now (s.3b); log channels and trajectories excluded whatever they show. STOP rule (s.3b): if the median \|DDR station incl - log INCL_CONT_RT (or the wellbore's other continuous inclination channel)\| at the station depths is > 5 deg for any wellbore, the build stops after step 3 with the full source evidence (station md range and dates, DDR report files and wellbore name/uid, WITSML log name/uid and wellbore name, depth-matched values side by side, wellbore-naming evidence); the user decides that wellbore's inclination source before any v3 model exists, logged in s.12. |
| 5 | G5 ranges for new columns | Fixed now with justification (0-5000 kN; 0-90 deg). |
| 6 | DDR cross-check outcome | Cannot change the channel or apply a factor; only a unit-label error triggers STOP for the user, before any v3 model exists. |
| 7 | Eligibility failure | STOP before modelling; any family change is a logged deviation. |
| 8 | Rows | v3 rows = v2 rows, asserted; no row is added or removed by v3. |
| 9 | Models, grids, adaptation methods, K, ties, seed, threading | Copied unchanged from MODELLING_SPEC; no grid widening or narrowing despite v2 knowledge. |
| 10 | "No adaptation" option | Still not selectable, although v2 showed adaptation worse on average; disclosed, unchanged. |
| 11 | v2 vs v3 as final | No choice: v3 is final by rule; the ablation is report only. |
| 12 | F-4 | Run once after the v3 freeze, with lock; run-1 numbers side by side; disclosure verbatim; nothing changes after it. |
| 13 | Knowledge from v2 F-4 (extrapolation, rows outside training ranges) | Not used to design v3: features come from IR Table 6 / 3.2.3, not from F-4 errors; disclosed. |
| 14 | Missing-value handling | Median imputer only (hook load, engineered features, torque, spp); fixed now. |
| 15 | EDA v3 findings | Descriptive only; any wish to change a rule after the EDA = deviation + STOP before modelling. |
| 16 | Selective reporting | All folds, types, (m, K), early-mean, v2 and v3, both F-4 runs reported. |
| 17 | Re-run / seed shopping | One run per step + the reproducibility check; re-runs only for logged code fixes. |
| 18 | Spec changes | After freeze: append-only deviation log (s.12) with date, reason, results seen or not, effect. |

## 10. Step list, review points and runtime

| v3 step | What | Script | You review |
|---|---|---|---|
| 1 | G10 backup of v2 to `archive/v2_final/` (MD5 list); create `scripts_v3/config_v3.py` | `scripts_v3/00_setup_v3.py` | MD5 list = v2 files; config diff vs v2 |
| 2 | Extract the chosen logs incl. hook-load candidates; apply the s.3a channel rule | `05_extract_logs_v3.py` | `HOOKLOAD_CHANNELS_v3.md`: channel per wellbore vs the expected list; v2 channels byte-identical to `data_v2/extracted` |
| 3 | DDR: survey stations (17.5 in reports) + string/hook weights from comments | `06_extract_ddr_v3.py` | station counts / gaps per wellbore; duplicates; log-vs-DDR inclination report (F-15 A) |
| 4 | DDR cross-check hook load (or plausibility fallback) | `07_ddr_crosscheck_v3.py` | `DDR_CROSSCHECK_v3.md` verdicts; any STOP |
| 5 | Unit conversion (hook load to kN) | `08_convert_correct_v3.py` | `DATA_CORRECTIONS_v3.md`; v2 channels identical to `data_v2/converted` |
| 6 | Cleaning incl. G5 for hook load; eligibility | `09_clean_v3.py` | `CLEANING_REPORT_v3.md`; bins = 9,936; eligibility table |
| 7 | Inclination to the 1 m grid, engineered features, rule M, verification (v2 columns identical), freeze | `11_verify_freeze_v3.py` | `DATASET_CARD_v3.md`; frozen v3 MD5 |
| 8 | EDA extension + figures (asserted numbers) | `10_eda_v3.py` | `EDA_REPORT_v3.md`, `results_v3/eda/` |
| 9 | Your review of data steps 2-8 (gate: no modelling before this) | - | go / no-go for modelling |
| 10 | Nested LOWO (12 features) | `12_nested_lowo_v3.py` | `NESTED_LOWO_REPORT_v3.md`; reproducibility IDENTICAL |
| 11 | Final selection + freeze; adaptation comparison; permutation importance | `13_final_model_v3.py` | `MODEL_FREEZE_v3.md` (selection trace, MD5s) |
| 12 | v2 vs v3 ablation (report only) | `16_ablation_v2_v3.py` | `ABLATION_v2_v3.md` |
| 13 | F-4 run 2 (once) | `14_f4_locked_test_v3.py` | `F4_LOCKED_TEST_v3.md` incl. disclosure and run 1 |
| 14 | Package + `RESULTS_SUMMARY_v3.md` | `15_package_v3.py` | summary, package MD5s for the app |
| 15 | Documentation fixes (s.8), ERRATA_v2, PROJECT_STATUS | `17_docs_v3.py` + manual review | final reports |

**Estimated runtime (compute only, single-threaded):**
- **Steps 1-8:** about 15-25 min in total (extraction re-reads the chosen logs; v2 needed minutes per step).
- **Step 10:** v2 needed 55.4 min of fold computation plus a 16.9 min reproducibility check, with Random Forest at 15.4 s per fit on 7 features. RF fit time grows roughly with the number of features (12 / 7 = 1.7x), so about 95 min + about 29 min, i.e. **about 2-2.5 h**.
- **Step 11:** at most about 30 min if T* is Random Forest; minutes otherwise.
- **Steps 12-15:** a few minutes each.
- **Total compute: about 3-3.5 h**, plus your review time at steps 2-9 and after each later step.

## 11. Commands (one per stage, M7)

- Data: `python scripts_v3/00_setup_v3.py` then 05-11 (v3) in step order. Each refuses to overwrite a frozen output.
- EDA: `python scripts_v3/10_eda_v3.py` (report + figures in one script, no hand edits).
- Modelling: `python scripts_v3/12_nested_lowo_v3.py`, `13_final_model_v3.py`, `16_ablation_v2_v3.py`, `14_f4_locked_test_v3.py` (once), `15_package_v3.py`.
- The exact command list with expected outputs is written into DATASET_CARD_v3.md and RESULTS_SUMMARY_v3.md.

## 12. Deviation log (append-only after the freeze)

Empty.

## 13. Mapping to the IR

| Spec section | IR section |
|---|---|
| 1 Reason, F-4 reporting | 3.6.2 Table 6; 3.2.3 Sprint 1; 1.5.2 (F-4 locked); 3.2.3 Sprint 3 (stress test) |
| 2 Final-model rule | 1.4.1, 1.4.2, 3.6.2 |
| 3a Hook load | 3.6.2 Table 6 (Hook Load); 3.6.3 (units, plausibility, out-of-range); 1.5.2 (only recorded parameters) |
| 3b Inclination | 3.6.2 Table 6 (Inclination, "where sufficiently available across well families") |
| 3c Engineered features | 3.2.3 Sprint 1 (Feature Construction, Engineered Feature Set, Planned Increment) |
| 3d EDA extension | 3.6.3 Q1-Q4; 3.2.3 Sprint 1 (EDA) |
| 3e Eligibility | 1.5.1, 1.5.2, 3.2.3 Sprint 1 (Well Family Screening) |
| 4 Features | 3.6.2 Table 6; 3.5.1 (inputs incl. Depth) |
| 5 Modelling | 1.4.1-1.4.4, 1.5.3, 3.2.3 Sprints 2-3 |
| 6 F-4 run 2, ablation | 1.4.4, 1.5.2, 3.2.3 Sprint 3 |
| 7 Outputs | 3.2.3 (deliverables), 3.5.2 (maintainability: offline pipeline separate) |
| 8 EDA_REVIEW | 3.6, 3.6.3 |
| 9 Bias prevention | 1.4.2, 1.4.4 |
| 10-11 Steps, runtime, commands | 3.2.3 |

**Deviation v3-1 - 2026-10-21 - section 3b (inclination source, 15/9-F-15 A) - no v3 result seen** (no v3 model, metric or EDA existed; taken at the s.3b STOP after step 3).
- Trigger: s.3b STOP rule. For 15/9-F-15 A the primary median |DDR station incl - log INCL_CONT_RT| was 6.05 deg (> 5); evidence in `data_v3/INCLINATION_STOP_v3.md`.
- User's decision: the 15 DDR stations from reports `15_9_F_15_A_2008_12_14.xml` and `15_9_F_15_A_2008_12_15.xml` (md 1826.8-2392.0 m) are treated as DDR entry errors. They disagree by > 5 deg with the log `INCL_CONT_RT` AND with every independent source (F-15 A / F-15 B / F-15 S / F-15 D trajectories, F-15 S logs), and no source reads about 40 deg.
- Their incl values are replaced by the depth-matched log `INCL_CONT_RT` value at each station md (median of the channel within +/- 1 m, the s.3b comparison method).
- Unchanged: the station positions (md), the other 15 F-15 A stations, every other wellbore and the gridding (last-measured-value forward fill).
- Recorded per replaced station in `data_v3/DATA_CORRECTIONS_v3.md`: md, report file, original DDR incl, replacement value and the independent-source values at that depth. Column `incl_source` = "DDR" or "DDR corrected from log" per station / bin.
- Effect on results: none known (no v3 result exists).

**Note (not a deviation) - 2026-10-21 - step 9 review gate PASSED.** The user accepted data steps 2-8. One read-only check before modelling: on 15/9-F-12's 543 common bins, median |THKD - HKLD| / HKLD = 2.80 % (<= 3 % -> PASS; THKD stays; `data_v3/DATA_CORRECTIONS_v3.md` s.6). Then a presentation-only fix of EDA figure labels (no number changed). Modelling (step 10) starts on the frozen v3 dataset, MD5 `fb223b181139cfb1b533302e229ee9e3`. No v3 model result had been seen.

**Note (user decisions, not deviations) - 2026-10-21 - made BEFORE the F-4 run (v3 step 13 not yet run; no F-4 v3 result seen).**
- (a) The F-4 run-2 report covers the final model only. It does NOT include the v2 run-1 numbers, the side-by-side table or the disclosure sentence of s.1 / s.6.1. Every F-4 table and figure is labelled: "F-4: held-out well unseen by the final model - never used for training, hyperparameter tuning, model selection or adaptation settings; evaluated once." Everything else of s.6.1 (once, after the freeze, MD5 checks, MODELLING_SPEC s.8 content (a)-(f), lock file) is unchanged.
- (b) At the very end of the project, v3 will be made self-contained and all v2 files removed. Nothing is deleted or moved now, because v3 scripts still depend on v2 files.
- Recorded for completeness: v3 step 12 (v2 vs v3 ablation, s.6.3) was skipped on the supervisor's advice (user instruction 2026-10-21); no ablation file exists or is expected.

**Note (cleanup, not a deviation) - 2026-10-22 - made AFTER all v3 results (V3_SPEC s.12 note (b), CLEANUP_PLAN.md decisions D1-D9).** v3 is made self-contained and the v2 files are removed; no number, rule, model or result changes.
- The former v2 code is copied into `scripts_v3/` (paths only changed): data steps `b01`-`b11` write the 7-variable base data to `data_v3/base/` (byte-identical to the former v2 files); `m12`/`m13` are the modelling core used by `12`/`13_final_model_v3.py`; `config_v3.py` holds the former v2 configuration. The v3 regression checks compare against `data_v3/base/`; `data_v3/REFERENCE_MD5_v3.json` records the MD5s.
- Light reproducibility proof before any deletion (`docs/evidence/PROOF_REPORT.md`): from the raw zip and DDR folder the frozen dataset MD5 `fb223b181139cfb1b533302e229ee9e3` and all data files were reproduced bit-identically; nested outer fold F-1 (186 prediction arrays) and the final model (`final_model.joblib` `a9c052fd...`, `adaptation_config.json` `38cdb06a...`) and the F-4 predictions (`6ccfe380...`, recomputation only; lock and report untouched) are identical. Folds 2-8 were not re-run.
- Evidence moved, unchanged, to `docs/evidence/`: `EDA_REVIEW.md`, `EXTRA_FEATURES_COVERAGE.md`, `RED_FLAGS.md`, the hand-edited v2 `EDA_REPORT.md` (the files this spec cites under `data_v2/`) and `PROOF_REPORT.md`. The v2 `DATASET_CARD.md` content is reproduced in `data_v3/base/DATASET_CARD.md`. `archive/nested_run1_nondeterministic/` (evidence of MODELLING_SPEC deviation 1) is renamed `archive/evidence_deviation1/`.
- References in this spec and in MODELLING_SPEC.md to `data_v2/`, `results_v2/` and `scripts_v2/` are historical; the MD5s of this spec are listed in `config_v3.V3_SPEC_MD5_HISTORY`.
