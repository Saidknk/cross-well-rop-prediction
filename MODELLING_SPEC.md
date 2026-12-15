# MODELLING SPEC - Sprint 2 and Sprint 3 (pre-registration)

Status: **REVIEWED and FROZEN 2026-10-20** (user review with additions A-C and permutation importance
incorporated before any result). Written before any model was trained, evaluated or scored on the data; no
metric had been computed on `data_v2/volve_17_5_rop_v2.csv`. Every rule below is fixed; a change after any
result is a deviation (section 11). The MD5 of this frozen file is recorded in PROJECT_STATUS.md.

Sources: `PLAN.md` (Sprint 2 steps 2.1-2.4, Sprint 3 steps 3.1-3.4, guardrails G1-G10), `PROJECT_STATUS.md`,
`data_v2/DATASET_CARD.md`. IR section numbers are those cited by PLAN.md (Sprint 2 = IR 1.4.1, 1.4.2,
3.2.3; Sprint 3 = IR 1.4.3, 1.4.4, 1.5.3, 3.2.3).

Mistakes of the earlier v1 attempt that this spec must prevent (from the user's instruction):
(V1) a hard-coded model name in the freeze step; (V2) zero-shot vs adapted compared on different rows;
(V3) F-4 evaluated more than once; (V4) decisions taken after seeing results. Section 10 shows where each
is prevented.

---

## 1. Input, target and features (PLAN 2.1, G9; IR 1.4.1)

- **Only input:** `data_v2/volve_17_5_rop_v2.csv` (frozen Sprint 1 dataset, 9,936 rows). Every script
  computes its MD5 first and **stops unless it is `1bfb27ec4550804532eef8e333d7aa99`** (G9). Backup:
  `archive/dataset_v2_frozen/`.
- **Target:** `rop` (m/h), untransformed (no log or other transform).
- **Features, in this order:** `depth_m, wob, rpm, torque, spp, flow, mud_density` (PLAN 2.1). Hole size is
  constant (17.5 in); hookload and inclination are not in the dataset (insufficiently available).
- **Not features:** `mud_imputed`, `wellbore`, `family`, `locked_test`. `wellbore` and `family` are used only
  to form folds and to report; `mud_imputed` only for reporting.
- **Missing values:** after rule M only `torque` (65 rows) and `spp` (19 rows) can be missing
  (DATASET_CARD s.7 check 4). They are filled by the **median imputer inside the pipeline**, fitted on the
  training rows of each fit only. No other imputation, no row is dropped for missing torque/spp.
- `rpm` is bit RPM (DATASET_CARD s.1); no feature engineering, no feature selection.

## 2. Families (PLAN 2.3, G8; IR 1.4.2)

- **8 selection families:** F-1 (wellbores 15/9-F-1 and 15/9-F-1 C), F-7, F-9, F-10, F-11 (15/9-F-11 T2),
  F-12, F-14, F-15 (15/9-F-15 A).
- **F-4 (15/9-F-4, `locked_test` = True) is excluded from everything in Sprint 2 and Sprint 3.1-3.2:**
  the scripts of those steps drop all `locked_test` rows immediately after the MD5 check and assert that no
  F-4 row reaches any fit, prediction, metric or report. F-4 is used only in step 3.3 (section 8).
- A family is always held out as a whole (both F-1 wellbores together).

## 3. Models, grids and pipeline (PLAN 2.2; IR 1.4.1, 1.4.2 "tune")

Pipeline for every model: `SimpleImputer(strategy="median")` -> `StandardScaler()` -> model, fitted
together on the training rows of each fit only.

| Model type (fixed order) | Estimator | Pre-declared grid (tuned only inside a LOWO loop) | Fixed settings |
|---|---|---|---|
| 1 Dummy | `DummyRegressor` | none (1 configuration) | `strategy="mean"` |
| 2 Ridge | `Ridge` | `alpha` in [0.1, 1, 10, 100] | defaults otherwise |
| 3 Random Forest | `RandomForestRegressor` | `max_depth` in [None, 10, 20] x `min_samples_leaf` in [1, 5, 20] | `n_estimators=500`, `random_state=42`, `n_jobs=-1` |
| 4 LightGBM | `LGBMRegressor` | `num_leaves` in [15, 31, 63] x `learning_rate` in [0.03, 0.1] x `min_child_samples` in [20, 50] | `n_estimators=500`, `random_state=42`, `n_jobs=1`, `deterministic=True`, `force_row_wise=True`, `verbose=-1` |

- 26 configurations in total (1 + 4 + 9 + 12). Grid order inside a type = the order of the lists above
  (first list varies slowest); it is used for tie-breaking (section 4.4).
- `n_estimators=500` for both ensembles is not given in PLAN and is **fixed here**, before any result, so
  that the 0.03 learning rate has enough boosting rounds; it is never tuned.
- Seed 42 everywhere (`random_state`, NumPy). `n_jobs=-1` for Random Forest is deterministic with a fixed
  seed; LightGBM runs single-threaded and deterministic. Reproducibility check: section 9.
- **Library versions recorded now** (and re-recorded by every script in its outputs; a mismatch is logged):
  Python 3.13.7, numpy 2.4.4, pandas 3.0.3, scikit-learn 1.9.0, scipy 1.18.0, joblib 1.5.3, lightgbm 4.6.0.

## 4. LOWO and nested LOWO (PLAN 2.3, 3.1, 3.2; IR 1.4.2, 1.4.3)

### 4.1 Evaluation rows and early segments (used everywhere, G7)

Per **wellbore** (not per family), with `d0` = the wellbore's smallest `depth_m`:
- early segment for K: rows with `depth_m < d0 + K`, K in {30, 60, 100, 150} m (PLAN 3.1);
- **evaluation rows: rows with `depth_m >= d0 + 150`**, for zero-shot AND every adapted variant AND the
  early-mean baseline, whatever K is (PLAN 3.2, G7). Rows between `d0 + K` and `d0 + 150` (K < 150) are
  neither fitted nor scored.
- "Zero-shot MAE" in every selection step below means MAE on these evaluation rows.

### 4.2 Plain LOWO (used in section 7)

For a candidate configuration c and a set of families F: for each family f in F, fit c on all rows of
F \ {f}, predict all rows of f; score f on its evaluation rows. LOWO score = macro MAE over F (section 5).

### 4.3 Nested LOWO

Outer loop: each of the 8 selection families o is held out once (8 outer folds).
Inner loop: plain LOWO over the remaining 7 families I = S \ {o} (7 inner folds).

For each outer fold o:
1. **Inner zero-shot scores.** For each of the 26 configurations c: plain LOWO over I (section 4.2) ->
   inner macro zero-shot MAE(c). The predictions are kept.
2. **Hyperparameters per model type.** For each type T: h_T(o) = the configuration of T with the lowest
   inner macro zero-shot MAE.
3. **Adaptation per model type** (adaptation is chosen **in the inner loop**, PLAN 2.3, among the fixed
   methods of PLAN 3.1): with the inner predictions of h_T(o), for each method m in {bias offset, linear
   recalibration} and K in {30, 60, 100, 150}, adapt every inner family's wellbores (section 6) and compute
   the inner macro adapted MAE on the evaluation rows. A_T(o) = the (m, K) with the lowest value.
   The early-mean baseline is computed for reference but is **not a selectable method**.
4. **Model type for the full nested estimate.** T(o) = the type whose h_T(o) has the lowest inner macro
   zero-shot MAE.
5. **Outer scoring.** For every type T: refit h_T(o) on all rows of the 7 inner families, predict o once;
   on o's evaluation rows score zero-shot, adapted with A_T(o), and the early-mean baseline with A_T(o)'s K.
   This gives two read-outs from the same fits:
   - **per-type nested result** (T fixed, inner loop tunes hyperparameters + adaptation): used for the
     PLAN 2.4 type selection (section 7);
   - **full nested result** (inner loop also chooses the type, T(o)): the honest generalisation estimate of
     the whole procedure (PLAN 2.3), reported as the headline Sprint 2/3 number.
6. **Isolation:** no row of o enters steps 1-4 (assert on family labels of every training and inner
   scoring set); o's rows are used once, in step 5, with choices already made.

### 4.4 Ties (fixed)

Two scores are tied if they differ by less than 1e-9 m/h. Ties are broken by (i) model type order
Dummy < Ridge < Random Forest < LightGBM (simpler first), (ii) grid order of section 3, (iii) for
adaptation: smaller K first, then bias offset before linear recalibration (less early data, simpler).

## 5. Metrics (PLAN 2.3; IR 1.4.2)

On a set of rows with actual y and prediction p:
- **MAE** (primary) = mean |y - p|; **RMSE** = sqrt(mean (y - p)^2); **R2** = 1 - sum (y - p)^2 / sum (y - mean y)^2;
  **WMAPE** = 100 x sum |y - p| / sum |y| (%).
- **Per family:** computed on the pooled evaluation rows of all its wellbores. **F-1:** the evaluation rows
  of 15/9-F-1 and 15/9-F-1 C are pooled (each wellbore has its own `d0` and its own early segment); F-1
  counts as one family. Per-wellbore metrics (9 selection wellbores) are reported as secondary detail.
- **Macro** = unweighted mean of the per-family metric over the families in the set (8 outer families;
  7 inner families), each family weight 1 regardless of its row count.
- Only MAE is used for any selection. RMSE, R2 and WMAPE are reported, never used to choose.
- Secondary (report only): zero-shot metrics on all rows of each family.

## 6. Early-well adaptation (PLAN 3.1, 3.2; IR 1.4.3, 1.4.4, 1.5.3)

Per wellbore, with zero-shot predictions p, actual y, early segment E(K) (section 4.1), n = |E|:
- **a) bias offset:** `delta = mean_E(y - p)`; adapted = `p + delta`.
- **b) linear recalibration:** least-squares fit on E: `b = cov_E(p, y) / var_E(p)` (population
  moments), **b clipped to [0.5, 1.5]**, then `a = mean_E(y) - b_clipped x mean_E(p)`; adapted =
  `a + b_clipped x p`. If n < 10 or var_E(p) = 0: b = 1 (reduces to a bias offset), flagged.
- **c) early-mean baseline (reference only):** prediction = `mean_E(y)` on every evaluation row.
- Parameters use the early segment only; they are applied to the evaluation rows only (no look-ahead).
  No rolling or continuous adaptation (IR 1.5.3).
- **Too few rows:** if n < 5 for a wellbore and K, no adaptation is fitted for that (wellbore, K): the
  adapted prediction equals zero-shot and the case is flagged in the outputs (it still counts in the
  metric, so zero-shot and adapted stay on identical rows). If a wellbore has fewer than 50 evaluation
  rows, the script stops and reports (no rule changes itself). Counts of early and evaluation rows per
  wellbore and K are written to every output.
- **G7:** zero-shot, a), b) and c) are always scored on the same evaluation rows (`depth_m >= d0 + 150`);
  the script asserts identical row indices before any comparison.

## 7. Final selection rules (PLAN 2.4, 3.1; G6; IR 1.4.2, 1.4.4)

Written as an algorithm; no model type, hyperparameter value, method or K appears as a literal in the
selection or freeze code (G6). Each step reads its input from the previous step's output file.

```
INPUT  nested_per_type.csv (section 4.3 step 5, per-type read-out)
1. for each model type T: score(T) = macro over the 8 outer families of the zero-shot MAE
2. T* = argmin score(T)                       (ties: section 4.4)
3. for each configuration c of T* (its grid): L(c) = plain LOWO over all 8 selection families,
   macro zero-shot MAE                        (section 4.2)
4. h* = argmin L(c)                           (ties: section 4.4)
5. final_model = pipeline(h*) fitted on all rows of the 8 selection families
6. with the LOWO predictions of h* from step 3: for each (m, K) in {bias, linear} x {30,60,100,150}:
   G(m, K) = macro adapted MAE over the 8 families on their evaluation rows
7. (m*, K*) = argmin G(m, K)                  (ties: section 4.4)
8. write final_model.joblib and adaptation_config.json; both store T*, h*, (m*, K*) as DATA read from
   steps 2, 4, 7, plus the dataset MD5 and library versions
```

- The adaptation applied in deployment and in the F-4 test is (m*, K*) with the section 6 formulas.
- Whether adaptation helps is reported (zero-shot vs adapted on identical rows); "no adaptation" is not a
  selectable option, and the outcome of the comparison does not change the configuration.
- Step 2 uses outer results (as PLAN 2.4 prescribes); the outer score of T* is therefore not an unbiased
  estimate. The unbiased estimate reported is the **full nested** result (section 4.3 step 5).

## 7a. Pre-registered adaptation comparison (report only, never used to choose; PLAN 3.2; IR 1.4.3, 1.4.4)

Nothing in this section feeds any selection, configuration or threshold. All values are on the identical
evaluation rows of section 4.1 (G7).

- **Final configuration (written by step 13):** with the LOWO predictions of the final model h* over the 8
  selection families (section 7 step 3), for (m*, K*) and, separately, for every K in {30, 60, 100, 150}
  with each method (bias offset, linear recalibration):
  - per family and per wellbore: zero-shot MAE, adapted MAE, difference (adapted - zero-shot, m/h) and
    % change (100 x difference / zero-shot MAE);
  - number of families improved (difference < 0) and worse (difference > 0);
  - Wilcoxon signed-rank test on the 8 paired per-family MAEs (adapted vs zero-shot), two-sided,
    alpha = 0.05, `scipy.stats.wilcoxon`; stated as **exploratory** because n = 8 (low power, no
    correction for the number of (m, K) tested).
- **Full nested result (written by step 12):** the same table built from the outer predictions of the
  fold-chosen type and hyperparameters (T(o), h_T(o)(o)): once with each fold's chosen adaptation
  A_T(o)(o), and for every K with each method (applied to the outer family with the section 6 formulas).
- Permutation feature importance (step 13, after the freeze, report only): for the final configuration h*,
  on each LOWO held-out family's evaluation rows, with the LOWO model of that fold: `sklearn.inspection.
  permutation_importance`, scoring = negative MAE, n_repeats = 10, random_state = 42; reported per family
  and as the macro mean over the 8 families. It is never used to change features, the model or any setting.

## 8. F-4 locked stress test (PLAN 3.3, G8)

- **When:** once, in step 3.3, after `final_model.joblib` and `adaptation_config.json` are written and
  their MD5s recorded in `MODEL_FREEZE.md`. No earlier script loads F-4 rows.
- **How:** load the frozen model and config (MD5 checked), load F-4 rows (`locked_test` = True), sort by
  depth, predict, adapt with (m*, K*) on F-4's early segment, score on F-4 evaluation rows
  (`depth_m >= 260 + 150 = 410` if F-4's first bin is 260, computed by the same rule).
- **Reported exactly:** n early rows, n evaluation rows; MAE, RMSE, R2, WMAPE of zero-shot, adapted
  (m*, K*) and early-mean baseline on the identical evaluation rows; the fitted delta or a, b; the macro
  zero-shot and adapted MAE of the selection families (full nested) next to it for context; the known
  limitations (F-4 200 m/h cap; motor well; bit RPM; mud density from rule M(b)).
- **Once only:** the script refuses to run if its output `f4_locked_test.json` already exists; it writes
  the output and a lock file in one go.
- **No change after it:** no model, hyperparameter, adaptation setting, feature, data rule or report
  statement that depends on modelling choices may be changed after the F-4 result. If an error is found
  later, it is logged as a deviation (section 11); the first F-4 result stays the primary reported result.

**Addition 2026-10-21 - added before the F-4 run, report only, no decision can depend on them** (user
instruction after the MODEL_FREEZE.md review; the frozen model and configuration are not touched). Step 14
also reports, all on F-4 only:
- (a) `f4_predictions.csv`: one row per F-4 row: depth_m, actual rop, zero-shot, adapted (m*, K*),
  early-mean prediction, flags is_early (depth_m < d0 + K*) and is_eval (depth_m >= d0 + 150), dataset_md5.
- (b) Figure `F4_1_depth_vs_rop.png`: depth (m MD, increasing downward) vs ROP (m/h): actual, zero-shot and
  adapted; the early segment shaded; a note that F-4 ROP values > 200 m/h were removed by the G5 cap
  (CLEANING_REPORT.md: 289 values, 4.0 %).
- (c) MAE of zero-shot and adapted per 100 m depth interval (floor(depth_m / 100) x 100) of the evaluation
  rows, with row counts.
- (d) Per feature: number and % of F-4 rows (all rows and evaluation rows) outside the `training_ranges.json`
  [min, max] and outside [p1, p99]; zero-shot and adapted MAE on the evaluation rows inside vs outside
  [p1, p99], per feature and for "any feature outside [p1, p99]".
- (e) The fitted linear recalibration parameters a, b (after clipping) and b before clipping (same formula,
  spec section 6, computed for reporting only).
- (f) Side by side, for context only: the full nested selection-family result read from `nested_full.csv`
  (macro zero-shot and adapted MAE).
Code test without F-4: before the real run, the step 14 code may be executed in a dry-run mode on one
selection wellbore with outputs to a scratch folder; F-4 rows are not used in the dry run and its numbers
are not reported.

## 9. Outputs per step (G9)

Folder `results_v2/modelling/`. Every CSV has a last column `dataset_md5`; every JSON/MD has the dataset
MD5 and the MD5 of every upstream file it read; every script stops if an upstream file was built from a
different dataset MD5. Library versions in every JSON/MD.

| Step | Script (to be written after spec review) | Outputs |
|---|---|---|
| 2.3 + 3.1/3.2 (nested) | `scripts_v2/12_nested_lowo.py` | `nested_inner_scores.csv` (outer x configuration x inner family: zero-shot MAE), `nested_inner_adaptation.csv` (outer x type x method x K x inner family), `nested_per_type.csv` (outer x type: h_T, A_T, zero-shot / adapted / early-mean metrics, row counts), `nested_full.csv` (outer: T(o), h, A, metrics), `nested_outer_adaptation_grid.csv` (outer x type x method x K x family/wellbore: zero-shot and adapted MAE; for section 7a), `outer_predictions.csv` (row-level outer predictions), `NESTED_LOWO_REPORT.md` |
| 2.4 + 3.1 final selection | `scripts_v2/13_final_model.py` | `final_lowo_scores.csv` (T* grid, per family), `final_adaptation_grid.csv` (m x K x family incl. zero-shot and early-mean on identical rows), `final_model.joblib`, `adaptation_config.json`, `MODEL_FREEZE.md` (selection trace + MD5 of model and config); after the freeze, report only: `adaptation_comparison.csv` (section 7a), `permutation_importance.csv` (section 7a) |
| 3.3 F-4 | `scripts_v2/14_f4_locked_test.py` | `f4_locked_test.json`, `f4_locked_test.lock`, `F4_LOCKED_TEST.md` |
| 3.4 package | `scripts_v2/15_package.py` | `RESULTS_SUMMARY.md` (every number traced to a file above), copies of `final_model.joblib` + `adaptation_config.json` (PLAN 3.4), `training_ranges.json` (per feature: min, max, p1, p99 over all rows of the 8 selection families; for the app's reliability indication, IR 3.5.1 FR; report-only, used by no selection) |

Reproducibility: `12_nested_lowo.py` re-runs outer fold 1 at the end and asserts that its predictions are
bit-identical (MD5 of the prediction array) to the first run; otherwise it stops.

Runtime and resume (`12_nested_lowo.py`): before the full run it times one inner fit per model type
(first configuration of each type, on the first inner training set) and prints an estimated total runtime.
It saves its results after each completed outer fold (one checkpoint file per fold, plus the shared
inner-fit predictions) and, when restarted, resumes after the last completed fold without recomputing.
Inner fits whose training set is identical (the inner fit of family j in outer fold o and of family o in
outer fold j both train on S \ {o, j}) are computed once and reused; this changes no number, because the
fits are deterministic on identical rows in identical order.

## 10. Where a decision could be influenced by results, and how this spec prevents it (G6, G8; V1-V4)

| # | Decision point | Prevention |
|---|---|---|
| 1 | Feature set / feature engineering | Fixed in section 1 (PLAN 2.1); no selection or new features. |
| 2 | Target transform | Fixed: none. |
| 3 | Model types and grids | Fixed in section 3 (PLAN 2.2); grids are never extended or narrowed after results. |
| 4 | Non-tuned settings (n_estimators, seed, n_jobs) | Fixed in section 3 now; never tuned. |
| 5 | Model type choice (V1) | Algorithm in section 7 step 2, read from `nested_per_type.csv`; no model name literal in 13/14/15; the freeze writes the chosen type as data. |
| 6 | Hyperparameters | Chosen only inside LOWO loops (sections 4.3, 7 step 4); never by the outer or F-4 result. |
| 7 | Adaptation method and K | Inner loop (nested) and section 7 step 7; no literal method or K in code; "no adaptation" not selectable, so a disappointing comparison cannot switch it. |
| 8 | Evaluation rows (V2) | One rule: `depth_m >= d0 + 150` per wellbore for every method and K (section 4.1); assert identical row indices. |
| 9 | Primary metric | MAE fixed for every selection; other metrics report only. |
| 10 | Macro weighting / F-1 handling | Fixed in section 5 (family weight 1; F-1 pooled). |
| 11 | Ties | Fixed order in section 4.4. |
| 12 | Too-few-rows handling | Fixed thresholds in section 6 (n < 5, n < 10, < 50 evaluation rows -> stop and report). |
| 13 | F-4 used for a decision or scored twice (V3) | F-4 rows dropped in 12/13 with assertions; only 14 loads them, once, after the freeze; lock file; nothing changes after it (section 8). |
| 14 | Optimistic reporting of the selected type | Headline = full nested estimate; the per-type outer score of T* is labelled as used for selection. |
| 15 | Selective reporting | All 8 folds, all types, all (m, K) and the early-mean reference are written and reported, including folds where adaptation is worse. |
| 16 | Data changes after results (V4) | Dataset frozen (MD5 check, G9); no re-cleaning, rule change or outlier removal after any result; a data error found later needs a new dataset version, a full re-run and a deviation entry. |
| 17 | Seed or re-run shopping | Single seed 42; deterministic settings; one run per step (plus the reproducibility check); re-runs only for logged code fixes. |
| 18 | Spec changes after results (V4) | Any change after the first result is a deviation with date, reason and both old and new results (section 11); the spec text above is not edited, only appended to. |

## 11. Deviation log

Empty. Entries (date, section, change, reason, whether any result had been seen, effect on results) are
appended here; the sections above are not edited after review.

**Deviation 1 - 2026-10-20 - section 3 (Random Forest `n_jobs`) - no results seen.**
- Trigger: the first run of `12_nested_lowo.py` failed the section 9 reproducibility check (outer fold 1
  not bit-identical).
- Read-only diagnostic (no metric or selection value looked at): only Random Forest differs (9 of 9
  configurations); imputer, scaler and transformed X identical; max |difference| 2.8e-14 m/h; two fits in
  one process also differ (2.1e-14 m/h): cause = multi-threaded RF (`n_jobs=-1`, order of summing tree
  outputs). Every inner choice (h_T, A_T, T(o)) of fold 1 identical.
- Rule pre-declared by the user before the diagnostic: max |diff| < 1e-6 m/h and multi-threading ->
  make the run fully single-threaded. Change: Random Forest `n_jobs=1`; `OMP_NUM_THREADS`,
  `OPENBLAS_NUM_THREADS`, `MKL_NUM_THREADS` = 1 set at the top of `12_nested_lowo.py` before importing
  numpy / scikit-learn. The reproducibility check stays unchanged (bit-identical).
- The first run's checkpoints were moved (not deleted) to `archive/nested_run1_nondeterministic/`; the
  nested LOWO is re-run from scratch. Effect on results: none expected beyond ~1e-14 m/h; the first run's
  results were not reported or looked at.

## 12. Mapping to PLAN and IR

| Spec section | PLAN step / guardrail | IR section (as cited in PLAN) |
|---|---|---|
| 1 Input, target, features | 2.1, G9 | 1.4.1, 3.2.3 Sprint 2 |
| 2 Families | 2.3, G8 | 1.4.2 |
| 3 Models, grids, pipeline | 2.2, G6 | 1.4.1, 1.4.2 ("tune") |
| 4 LOWO / nested LOWO | 2.3, 3.1, 3.2, G7 | 1.4.2, 1.4.3 |
| 5 Metrics | 2.3 | 1.4.2 |
| 6 Adaptation | 3.1, 3.2, G7 | 1.4.3, 1.4.4, 1.5.3 |
| 7 Selection rules | 2.4, 3.1, G6 | 1.4.2, 1.4.4 |
| 7a Adaptation comparison, permutation importance (report only) | 3.2, G7 | 1.4.3, 1.4.4 |
| 8 F-4 locked test | 3.3, G8 | 1.4.4, 3.2.3 Sprint 3 |
| 9 Outputs (incl. training_ranges.json) | 3.4, G9 | 3.2.3 Sprint 2-3, 3.5.1 FR (reliability indication) |
| 10 Bias prevention | G6, G7, G8, G9 | 1.4.2, 1.4.4 |
| 11 Deviation log | G10 | - |
