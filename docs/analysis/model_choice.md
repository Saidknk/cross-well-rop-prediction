# How the final model type (LightGBM) was chosen

Read-only check of `C:\fypw_final_submission` on 2026-12-04. Nothing was changed or re-run. All numbers below are
read from the files named next to them. MAE is in m/h; lower is better.

## 1. The rule (quoted word for word)

`MODELLING_SPEC.md`, status line (line 3): "Status: **REVIEWED and FROZEN 2026-10-20** (user review with additions
A-C and permutation importance incorporated before any result)."

`MODELLING_SPEC.md` section 7 "Final selection rules (PLAN 2.4, 3.1; G6; IR 1.4.2, 1.4.4)", steps 1-2 (the type):

```
INPUT  nested_per_type.csv (section 4.3 step 5, per-type read-out)
1. for each model type T: score(T) = macro over the 8 outer families of the zero-shot MAE
2. T* = argmin score(T)                       (ties: section 4.4)
```

The same section, last bullet: "Step 2 uses outer results (as PLAN 2.4 prescribes); the outer score of T* is
therefore not an unbiased estimate. The unbiased estimate reported is the **full nested** result (section 4.3 step
5)."

Section 4.3 step 5 defines the input: "**per-type nested result** (T fixed, inner loop tunes hyperparameters +
adaptation): used for the PLAN 2.4 type selection (section 7)".

Section 4.4 "Ties (fixed)": "Two scores are tied if they differ by less than 1e-9 m/h. Ties are broken by (i) model
type order Dummy < Ridge < Random Forest < LightGBM (simpler first) ..."

`V3_SPEC.md` (status line 3: "**REVIEWED and FROZEN 2026-10-21**"), line 28: "The v3 configuration (selected by the
unchanged algorithm of MODELLING_SPEC s.7 on the v3 features) **is the final model because it fulfils IR Table 6
and IR 3.2.3, WHATEVER its score.**" Line 125: "**Identical to `MODELLING_SPEC.md` (MD5
`497d97bb242bcaf3e8850869c2d18dda`)**; only the feature list (section 4) and the file locations (section 7) change."

**In plain English:** the final type is not picked by a separate full-data inner LOWO. It is the type with the
lowest average outer-fold zero-shot error when that type is used in every fold (the "per-type" read-out of the
nested run). Only the hyperparameters (step 4) and the adaptation (step 7) are then picked by a plain LOWO over the
8 families.

## 2. The numbers the rule used

Source: `results_v3/modelling/nested_per_type.csv`, column `zero_shot_MAE`, mean over the 8 `outer` rows of each
`type`. The same values are printed in `results_v3/modelling/MODEL_FREEZE_v3.md` section 1, row "1-2 model type T*",
and in `NESTED_LOWO_REPORT_v3.md` section 2 ("Per-type macro summary").

| Type | score(T), macro outer zero-shot MAE |
|---|---|
| Dummy (training mean) | 15.1754 |
| Ridge | 9.7601 |
| Random Forest | 12.5298 |
| **LightGBM** | **9.5916** (lowest -> T*) |

**Margin LightGBM vs Ridge: 9.7601 - 9.5916 = 0.1685 m/h** (Ridge about 1.8 % higher). That is far above the 1e-9 tie
limit, so the tie rule did not come into play.

The next steps (same freeze file): h* = `num_leaves=15, learning_rate=0.03, min_child_samples=50`, plain LOWO macro
9.8354, the lowest of the 12 LightGBM configurations (next 10.1586; `final_lowo_scores.csv`). Adaptation = linear,
K = 150, macro adapted 11.2749 (next: bias K = 150, 11.6041; `final_adaptation_grid.csv`).

## 3. Per outer fold: the inner scores behind each fold's choice

Source: `nested_per_type.csv`, column `inner_macro_zero_shot_MAE` (the inner macro zero-shot MAE of each type's best
hyperparameters, on the 7 inner families), and `is_full_nested_choice` = the chosen type T(o). Rule: MODELLING_SPEC
s.4.3 step 4 ("T(o) = the type whose h_T(o) has the lowest inner macro zero-shot MAE"). The same table is in
`NESTED_LOWO_REPORT_v3.md` section 1.

| Outer fold | Ridge | Random Forest | LightGBM | Chosen T(o) | Margin to 2nd best |
|---|---|---|---|---|---|
| F-1 | **10.9956** | 13.5593 | 12.1592 | Ridge | 1.1636 (LightGBM 2nd) |
| F-10 | 11.0443 | 12.0683 | **10.7325** | LightGBM | 0.3119 (Ridge 2nd) |
| F-11 | **10.3863** | 12.0398 | 10.7458 | Ridge | 0.3595 (LightGBM 2nd) |
| F-12 | **9.0692** | 11.0565 | 10.5322 | Ridge | 1.4630 (LightGBM 2nd) |
| F-14 | 10.1086 | 10.6738 | **9.4649** | LightGBM | 0.6438 (Ridge 2nd) |
| F-15 | 11.3326 | 12.0849 | **11.2547** | LightGBM | 0.0779 (Ridge 2nd) |
| F-7 | **9.8153** | 14.1000 | 13.0052 | Ridge | 3.1899 (LightGBM 2nd) |
| F-9 | **9.8899** | 12.1392 | 10.8259 | Ridge | 0.9360 (LightGBM 2nd) |

Ridge was chosen in 5 folds and LightGBM in 3; Random Forest was never best, and Dummy was worse everywhere
(13.09-16.58). The closest fold is F-15, where LightGBM beat Ridge by 0.0779 m/h. These fold choices produce the
headline full nested result (9.48 -> 12.70 m/h, `nested_full.csv`); they do not decide the deployed type.

Why the two views differ: inside the folds Ridge usually had the lower inner score, but on the held-out outer
families LightGBM had the lower average error (9.59 vs 9.76). Rule s.7 uses the outer per-type average, so it picks
LightGBM.

## 4. Did the choice follow the pre-registered rule exactly?

**Yes, as far as the files show.** The choice of LightGBM is exactly what MODELLING_SPEC s.7 steps 1-2 give from
`nested_per_type.csv`. No step was changed or added after results were seen. But the rule itself uses the
outer-fold results, by design and disclosed in the spec (s.7, last bullet; s.10 row 14). So the deployed type did
"see" outer-fold scores, and that is why the honest headline is the full nested 9.48 m/h and not LightGBM's 9.59.

Evidence:
- **Spec frozen before results.** MODELLING_SPEC status "FROZEN 2026-10-20 ... before any result"; V3_SPEC "FROZEN
  2026-10-21 ... before anything for v3 was ... trained, evaluated or scored". The MD5 of `MODELLING_SPEC.md` today
  is `497d97bb242bcaf3e8850869c2d18dda`. That is the same as `spec_md5` in `results_v3/modelling/nested_run.json` and
  the spec MD5 cited in `MODEL_FREEZE_v3.md`, so the s.7 text is the one the run used.
- **No deviation about type selection.** MODELLING_SPEC s.11 has one deviation (Random Forest `n_jobs`, "no results
  seen"). V3_SPEC s.12 has deviation v3-1 (inclination source, "no v3 result seen") and three notes (review gate;
  user decisions "made BEFORE the F-4 run"; a cleanup on 2026-10-22 "no number, rule, model or result changes").
  None concerns the model type, grids or selection.
- **Order of events, from the times written inside the files** (the file system dates in this copy are copy dates,
  e.g. 2026-12-01, and say nothing about the original runs):
  1. Nested LOWO finished: `nested_run.json` "written": "2026-10-21T20:11:07".
  2. Freeze: `MODEL_FREEZE_v3.md` "started 2026-10-21 21:18:58, freeze written 21:20:22". Its input
     `nested_per_type.csv` MD5 `8ea6e233...` is the same as the file today. `adaptation_config.json` has
     "frozen_on": "2026-10-21" and "selection": {"rule": "MODELLING_SPEC.md section 7", "T_star_from":
     "nested_per_type.csv"}.
  3. F-4 locked test run once, after the freeze: `f4_locked_test_v3.json` "run_at": "2026-10-21T21:38:55".
- **No type written into the code.** `scripts_v3/m13_final_model.py` line 77: `T_star = N.argmin_first([(t,
  float(score[t])) for t in N.TYPES])`. The type is computed, not typed (spec s.7 and s.10 row 5).

Limits of this check:
- `V3_SPEC.md` today has MD5 `44587f2a0b341e297d4ccc38d790173b`, but `F4_LOCKED_TEST_v3.md` cites
  `701ab941ad17df9d5c74df976306971f`. So V3_SPEC was changed after the F-4 run. The only later entry in its
  append-only log is the 2026-10-22 cleanup note, which says no rule changed. The earlier version (said to be backed
  up in `archive/spec/`) is not in this copy, so the two versions could not be compared.
- The timestamps are the ones the scripts wrote into their own outputs. No independent log or version history is in
  this copy.

## 5. V3_SPEC.md change after F-4

Checked read-only on 2026-12-04. It resolves the open point at the end of section 4: the earlier version was found
in `C:\fypw\archive\spec\`.

**Every copy found** (MD5, file time, path):

| MD5 | File time | Path |
|---|---|---|
| `7be6bb165c58e7225b3b06a01a477cb7` | 2026-10-21 17:54 | `C:\fypw\archive\spec\V3_SPEC_frozen_2026-10-21.md` |
| `e6db2f65f91ffc12046942b8166e9532` | 2026-10-21 18:05 | `C:\fypw\archive\spec\V3_SPEC_with_dev_v3-1_2026-10-21.md` |
| `785a79955039baaa37331af9768c5b37` | 2026-10-21 18:23 | `C:\fypw\archive\spec\V3_SPEC_with_gate_note_2026-10-21.md` |
| **`701ab941ad17df9d5c74df976306971f`** | **2026-10-21 21:37** | **`C:\fypw\archive\spec\V3_SPEC_with_F4_notes_2026-10-21.md`** |
| `44587f2a0b341e297d4ccc38d790173b` | 2026-10-22 00:36 | `C:\fypw\archive\spec\V3_SPEC_with_cleanup_note_2026-10-22.md` |
| `44587f2a0b341e297d4ccc38d790173b` | 2026-10-22 00:36 | `C:\fypw\V3_SPEC.md` |
| `44587f2a0b341e297d4ccc38d790173b` | 2026-10-22 00:36 | `C:\fypw_submission_old_no_rolling\V3_SPEC.md` |
| `44587f2a0b341e297d4ccc38d790173b` | 2026-12-01 18:31 (copy) | `C:\Telegram\fypw_submission (1)\fypw_submission\V3_SPEC.md` |
| `44587f2a0b341e297d4ccc38d790173b` | 2026-12-01 18:31 (copy) | `C:\fypw_final_submission\V3_SPEC.md` |

The file with MD5 `701ab941...` (the one the F-4 report cites) is `V3_SPEC_with_F4_notes_2026-10-21.md`. Its file time,
21:37, is just before the F-4 run (`run_at` 2026-10-21T21:38:55). The version the freeze cites, `785a7995...` in
`MODEL_FREEZE_v3.md`, is also in the archive.

**Diff of `701ab941...` against `C:\fypw_final_submission\V3_SPEC.md`** (complete; nothing else differs):

```
--- V3_SPEC_with_F4_notes_2026-10-21.md
+++ V3_SPEC.md
@@ -288 +288,7 @@
 
+**Note (cleanup, not a deviation) - 2026-10-22 - made AFTER all v3 results (V3_SPEC s.12 note (b), CLEANUP_PLAN.md
+  decisions D1-D9).** v3 is made self-contained and the v2 files are removed; no number, rule, model or result changes.
+- The former v2 code is copied into `scripts_v3/` (paths only changed) ... `config_v3.py` holds the former v2
+  configuration ...
+- Light reproducibility proof before any deletion (`docs/evidence/PROOF_REPORT.md`) ... Folds 2-8 were not re-run.
+- Evidence moved, unchanged, to `docs/evidence/` ... `archive/nested_run1_nondeterministic/` ... is renamed
+  `archive/evidence_deviation1/`.
+- References ... to `data_v2/`, `results_v2/` and `scripts_v2/` are historical; the MD5s of this spec are listed in
+  `config_v3.V3_SPEC_MD5_HISTORY`.
+
```

(The lines are shortened here with "..."; the full text was printed in the session and is in
`C:\fypw_submission_work\final\homecard\scripts\spec_diff.out.txt`.)

**Result: no rule changed.** The only change after the F-4 run is one note of 6 lines added at the end of the
append-only log (section 12, from line 288). Lines 1-287 are identical, and the whole rules part (everything before
"## 12. Deviation log", lines 1-250) is byte-for-byte the same. So no rule, grid, threshold, feature, model or
evaluation step changed. The note is about moving files and renaming folders, plus a reproducibility proof.

For completeness, the original frozen version (`7be6bb16...`) was also compared with the F-4 version (`701ab941...`).
Again 0 lines changed before "## 12. Deviation log". The 15 added lines are deviation v3-1 (inclination source,
"no v3 result seen"), the step 9 gate note and the user-decision note "made BEFORE the F-4 run". So since the
freeze, every change to V3_SPEC.md has been an addition to the log.

**C:\fypw against C:\fypw_final_submission:** both `V3_SPEC.md` files have MD5
`44587f2a0b341e297d4ccc38d790173b`, so they are identical.

How this was checked: the archived files were copied (read only) to
`C:\fypw_submission_work\final\homecard\spec_versions\`, their MD5s confirmed equal to the originals, and compared
with `scripts\spec_diff.py`. The script counts changed lines before and after the "## 12. Deviation log" heading
and prints the full unified diff. Nothing in C:\fypw was changed.
