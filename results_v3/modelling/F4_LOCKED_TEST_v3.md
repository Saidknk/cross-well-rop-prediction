# F-4 LOCKED TEST v3 - final model (v3 step 13)

*F-4: held-out well unseen by the final model - never used for training, hyperparameter tuning, model selection or adaptation settings; evaluated once.*

Run once by `scripts_v3/14_f4_locked_test_v3.py` at 2026-10-21T21:38:55, after the v3 freeze (MODELLING_SPEC s.8, MD5 `497d97bb242bcaf3e8850869c2d18dda`; V3_SPEC.md MD5 `701ab941ad17df9d5c74df976306971f`, s.6.1 and s.12 note (a)). Model `final_model.joblib` MD5 `a9c052fd8b07fe4d95c3cf3eb8eafc39` and `adaptation_config.json` MD5 `38cdb06ae654cc8fcb7424c94526254b`, both equal to MODEL_FREEZE_v3.md; dataset `data_v3/volve_17_5_rop_v3.csv` MD5 `fb223b181139cfb1b533302e229ee9e3`. Frozen configuration: LightGBM (num_leaves=15, learning_rate=0.03, min_child_samples=50), 12 features (depth_m, wob, rpm, torque, spp, flow, mud_density, hook_load, inclination, wob_x_rpm, rotary_power_kW, hydraulic_power_kW), adaptation linear with K = 150 m, all read from `adaptation_config.json`. Nothing was or may be changed after this result.

Wellbore 15/9-F-4: 957 rows (1 m bins), d0 = 260 m; early segment depth_m < 410 m (133 rows); evaluation rows depth_m >= 410 m (824 rows), identical for every method (G7).

## 1. Result (evaluation rows)

*F-4: held-out well unseen by the final model - never used for training, hyperparameter tuning, model selection or adaptation settings; evaluated once.*

| Prediction | MAE (m/h) | RMSE (m/h) | R2 | WMAPE (%) |
|---|---|---|---|---|
| Zero-shot | 41.67 | 65.99 | -1.09 | 58.5 |
| Adapted (linear, K = 150 m) | 37.76 | 58.52 | -0.65 | 53.1 |
| Early-mean baseline (reference) | 32.64 | 46.83 | -0.05 | 45.9 |

Adapted - zero-shot MAE: -3.90 m/h (-9.4 %).

## 2. Fitted adaptation parameters

*F-4: held-out well unseen by the final model - never used for training, hyperparameter tuning, model selection or adaptation settings; evaluated once.*

Linear recalibration on the 133 early rows: a = 11.501, b = 1.500 after clipping to [0.5, 1.5] (b before clipping = 1.551). Flag: none. Early-mean value = 60.49 m/h.

## 3. Context: selection families, v3 full nested

*F-4: held-out well unseen by the final model - never used for training, hyperparameter tuning, model selection or adaptation settings; evaluated once.*

| | Zero-shot MAE | Adapted MAE | Early-mean MAE |
|---|---|---|---|
| F-4 (824 evaluation rows) | 41.67 | 37.76 | 32.64 |
| Selection families, v3 full nested macro (8 families, `results_v3/modelling/nested_full.csv`) | 9.48 | 12.70 | 11.94 |

The nested numbers use the fold-chosen type and adaptation; F-4 uses the single frozen configuration.

## 4. MAE per 100 m depth interval of the evaluation rows

*F-4: held-out well unseen by the final model - never used for training, hyperparameter tuning, model selection or adaptation settings; evaluated once.*

| Interval (m MD) | n | Zero-shot MAE | Adapted MAE |
|---|---|---|---|
| 400-500 | 82 | 41.08 | 18.09 |
| 500-600 | 89 | 15.57 | 24.34 |
| 600-700 | 89 | 12.23 | 26.38 |
| 700-800 | 90 | 18.64 | 13.78 |
| 800-900 | 91 | 23.16 | 18.03 |
| 900-1000 | 79 | 130.86 | 116.03 |
| 1000-1100 | 69 | 104.93 | 91.94 |
| 1100-1200 | 90 | 11.43 | 18.81 |
| 1200-1300 | 91 | 55.68 | 42.76 |
| 1300-1400 | 54 | 19.13 | 21.21 |

## 5. Training-range coverage

*F-4: held-out well unseen by the final model - never used for training, hyperparameter tuning, model selection or adaptation settings; evaluated once.*

Ranges from `training_ranges_v3.json` (all rows of the 8 selection families, 12 features). Counts on all F-4 rows and on the evaluation rows; MAE on the evaluation rows inside vs outside [p1, p99].

| Feature | Outside [min,max] all / eval | Outside [p1,p99] all / eval | ZS MAE inside / outside [p1,p99] | AD MAE inside / outside [p1,p99] |
|---|---|---|---|---|
| depth_m | 0 (0.0 %) / 0 (0.0 %) | 35 (3.7 %) / 0 (0.0 %) | 41.67 / - | 37.76 / - |
| wob | 0 (0.0 %) / 0 (0.0 %) | 50 (5.2 %) / 50 (6.1 %) | 35.77 / 133.02 | 32.53 / 118.75 |
| rpm | 0 (0.0 %) / 0 (0.0 %) | 9 (0.9 %) / 1 (0.1 %) | 41.63 / 70.46 | 37.74 / 55.99 |
| torque | 24 (2.5 %) / 0 (0.0 %) | 253 (26.8 %) / 189 (23.3 %) | 42.16 / 40.02 | 37.61 / 38.29 |
| spp | 0 (0.0 %) / 0 (0.0 %) | 515 (53.8 %) / 382 (46.4 %) | 16.22 / 71.11 | 18.57 / 59.97 |
| flow | 0 (0.0 %) / 0 (0.0 %) | 290 (30.3 %) / 254 (30.8 %) | 22.70 / 84.23 | 21.09 / 75.19 |
| mud_density | 0 (0.0 %) / 0 (0.0 %) | 0 (0.0 %) / 0 (0.0 %) | 41.67 / - | 37.76 / - |
| hook_load | 0 (0.0 %) / 0 (0.0 %) | 187 (19.5 %) / 77 (9.3 %) | 41.69 / 41.44 | 39.64 / 19.61 |
| inclination | 0 (0.0 %) / 0 (0.0 %) | 0 (0.0 %) / 0 (0.0 %) | 41.67 / - | 37.76 / - |
| wob_x_rpm | 0 (0.0 %) / 0 (0.0 %) | 52 (5.4 %) / 52 (6.3 %) | 35.45 / 133.95 | 32.25 / 119.67 |
| rotary_power_kW | 24 (2.5 %) / 0 (0.0 %) | 250 (26.5 %) / 184 (22.7 %) | 41.88 / 40.92 | 37.59 / 38.37 |
| hydraulic_power_kW | 0 (0.0 %) / 0 (0.0 %) | 514 (53.7 %) / 381 (46.2 %) | 16.21 / 71.26 | 18.63 / 60.01 |
| **any feature outside [p1,p99]** | | 598 of 957 (62.5 %) / 465 of 824 | 17.18 / 60.58 | 18.10 / 52.95 |

## 6. Figure F4_1

![Figure F4_1](F4_1_depth_vs_rop_v3.png)

*Figure F4_1. F-4 ROP vs depth (increasing downward): actual (black points), zero-shot (blue) and adapted (vermillion) predictions of the final v3 model; the shaded band is the early segment used to fit the adaptation. F-4 ROP values > 200 m/h removed by the G5 cap: 289 of 7191 (4.02 %, CLEANING_REPORT.md). F-4: held-out well unseen by the final model - never used for training, hyperparameter tuning, model selection or adaptation settings; evaluated once.*

## 7. Known limitations

- **200 m/h cap:** F-4 ROP values > 200 m/h removed by the G5 cap: 289 of 7191 (4.02 %, CLEANING_REPORT.md); the test excludes F-4's fastest intervals.
- **Motor well:** F-4 was drilled with a steerable mud motor; rpm is bit RPM (surface + motor), like F-7 and F-9 in the training data; `rotary_power_kW` therefore mixes bit RPM with surface torque (V3_SPEC s.3c).
- **Mud density:** F-4 mud density is the DDR value 1.03 g/cm3 (rule M(b)), constant over the section.
- **Shallow well:** F-4 (260-1360 m) is shallower than six of the eight selection families.
- **Inclination:** from the DDR survey stations (28 in the section), forward-filled; 26 bins above the first station take its value (V3_SPEC s.3b). **Hook load:** `HKLD`, plausibility-checked only (no DDR verdict).
- **One well:** F-4 is a single held-out well (n = 1); its result is not an estimate of general cross-well performance (IR 1.5.2).

## 8. Files

| File | MD5 |
|---|---|
| `f4_locked_test_v3.json` | `c0a4c27d4b173654efc759366bebe91f` |
| `f4_predictions_v3.csv` | `6ccfe380e3c2aad04c7e2299fab5796e` |
| `F4_1_depth_vs_rop_v3.png` | `ee7f72d888748bcc06bbf07673f04d02` |
| `F4_1_depth_vs_rop_v3.pdf` | `7d0ca1027c2a6f12a928bb620fcd9704` |

Lock file `f4_locked_test_v3.lock` written; the script refuses to run again (G8).

## Post-audit note (2026-10-22)

The original text above is kept unchanged (locked run). Two documentation corrections; no result is affected:
- (a) The cap note's "CLEANING_REPORT.md" is `data_v3/base/CLEANING_REPORT.md`, s.2 (High ROP values).
- (b) Section 7 says "26 bins above the first station take its value". It should read **23 bins** (`data_v3/DATASET_CARD_v3.md` s.2, 15/9-F-4). 26.4 m is the distance from the first kept bin (260 m) to the first survey station (286.4 m, `data_v3/DDR_SURVEYS_v3.md`).
