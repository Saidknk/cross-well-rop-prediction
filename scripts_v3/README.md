# scripts_v3 – the pipeline

All scripts read their paths and settings from `config_v3.py`. Run each one from the project folder (the folder that holds `scripts_v3`) with `python -B scripts_v3/<script>.py`. Every step checks the MD5 of `V3_SPEC.md` (and of the dataset or `MODELLING_SPEC.md` where relevant) and **refuses to overwrite its frozen output**, so the frozen results cannot be changed by accident.

**What the names mean.** The names are kept because scripts import each other by these exact names, and every report cites them.

| Name | Meaning | Run order |
|---|---|---|
| `b01_` … `b11_` | **base** steps: build the 7-variable base data (sections, raw map, extraction, DDR cross-check, unit corrections, cleaning, EDA, freeze) into `data_v3\base\` | 1st |
| `05_` … `11_` `*_v3.py` | **v3 data** steps: add hook load and inclination, convert, clean, freeze `data_v3\volve_17_5_rop_v3.csv` (numbers = step numbers in V3_SPEC s.10) | 2nd |
| `10_eda_v3.py`, `10c_eda_report_v3.py` | EDA figures E10-E14 and the full EDA report | 3rd |
| `12_nested_lowo_v3.py` | nested LOWO validation (about 106 minutes) | 4th |
| `13_final_model_v3.py` | final model selection and freeze | 5th |
| `14_f4_locked_test_v3.py`, `14b_f4_figure_v3.py` | the one-time F-4 held-out test (locked) and its figure | 6th |
| `15_package_v3.py` | results summary and the app package `results_v3\package\` | 7th |
| `16_rolling_recalibration_v3.py`, `16b_rolling_figures_v3.py` | rolling recalibration (post-freeze addition for the next metre while drilling, 2026-11-30; rolling vs trailing-mean test added 2026-12-01) and its figures, into `results_v3\modelling\rolling\` | 8th |
| `m12_nested_lowo.py`, `m13_final_model.py` | **modelling** core modules, imported by the v3 steps and by the app (never run alone) | – |
| `config_v3.py` | all paths, wells, unit factors, feature list | – |
| `checks\` | a one-off check of the F-12 hook-load channel | – |

**Exact run order.** Base: b01, b02, b03, b04 (pass 1), b03b, b04 (pass 2, adds the fallback table), b05, b06, b07, b08, b09, b10, b11, b10b. Then v3: 05, 06, 07, 08, 09, 11, 10, 10c, 12, 13, 14, 14b, 15, 16, 16b. Inputs and outputs of each stage: `docs\SUPERVISOR_WALKTHROUGH.md` (STEP 2).

**Two scripts without a module docstring** (note added 2026-12-04; the scripts are unchanged, they produced the MD5-checked results):
- `16_rolling_recalibration_v3.py`: nested leave-one-well-out test of rolling recalibration (windows 30, 60, 100, 150 m; gaps 0, 10, 30 m) against the trailing mean of the measured ROP (Wilcoxon), the F-4 rolling predictions, `results_v3\modelling\rolling\` (csv files and `rolling_summary.json`) and `results_v3\package\rolling_config.json`.
- `16b_rolling_figures_v3.py`: the two rolling figures `R1_r2_per_family_rolling.png` and `R2_depth_tracks_rolling.png`, drawn from `rolling_nested.csv` and `rolling_predictions.csv`.

**Do not run `17_docs_v3.py`.** It was a one-time text fix of the reports (2026-10-22) and has already run. Its backup folder no longer exists, so running it again would recreate that folder and then stop.

**Reproduce from raw data:** set `FYPW_OUT_ROOT` to an empty folder that holds copies of `V3_SPEC.md`, `MODELLING_SPEC.md` and `data_v3\base\COVERAGE_CHECK.md`, then run the steps in order. Outputs go there; the raw data is read from `data_raw\` (see `docs\evidence\PROOF_REPORT.md`).
