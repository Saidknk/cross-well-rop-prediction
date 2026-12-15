# Cross-well ROP prediction with early-well adaptation

This project predicts the rate of penetration (ROP, m/h) of a new well from its drilling parameters, using a model trained on other wells of the Equinor Volve field (17.5-in hole section). It also tests whether recalibrating the model on the first 150 m of the new well (early-well adaptation) makes the prediction better. The pre-registered nested leave-one-well-family-out procedure gives a macro MAE of 9.48 m/h for the model prediction (nested procedure, 8 unseen families). Adaptation did not help on average. The frozen LightGBM model was evaluated once on the locked test well 15/9-F-4. A Streamlit app runs the frozen model.

## Quick start

Windows, Python 3.13 (<https://www.python.org/downloads/>, tick "Add python.exe to PATH"):

| Step | File | What it does |
|---|---|---|
| 1 | `setup.bat` | Creates a `.venv` folder here and installs `requirements.txt` (needs the internet; about 5-30 minutes depending on the connection and computer; running it again is safe). |
| 2 | `run_app.bat` | Runs `setup.bat` the first time, then opens the app at <http://localhost:8501>. Close the window to stop it. |
| 3 | `run_tests.bat` | Runs the 93 unit tests; the last line says PASSED or FAILED. |

Other systems (Python 3.13.7), from this folder:

```
pip install -r requirements.txt
python -m streamlit run app/app.py
```

At start-up the app checks every model file against the MD5s in `app/package_manifest.json` and the installed library versions against the frozen ones. It refuses to run if any check fails. The app does not need the raw data.

## What the app does

- **Home:** what the app does, the five key findings, and shortcuts to the other pages.
- **Predict well:** upload one well's 1 m drilling log (CSV) or pick the demo well F-4, and get the model prediction, calibrated prediction and baseline at every depth, with reliability flags, a depth chart, input effects and downloads.
- **Single point:** the model prediction for one depth from values you type in. There is no calibration, because a single depth has no first 150 m.
- **Replay:** plays a recorded well depth by depth, as if it were being drilled. Calibration starts once the first 150 m are drilled.
- **History:** earlier runs, stored on this computer in `app/data/history.db`, with CSV download and delete.
- **Model & limitations:** the model card, validation results, inputs, limitations and technical details.

Predict well and Replay can also show the rolling recalibration together with the trailing mean of the measured ROP. This is a post-freeze extension, see below.

## Input file

Predict well reads one CSV with one row per metre of on-bottom drilling (1 m bins, as in training). `app/sample_data/rop_input_template.csv` is an empty template, and `app/sample_data/f4_demo.csv` is the demo well.

| Column | Meaning | Unit | Required |
|---|---|---|---|
| `depth_m` | Measured depth | m MD | yes |
| `wob` | Weight on bit | t | yes |
| `rpm` | Bit RPM | rev/min | yes |
| `torque` | Surface torque | kN.m | yes (column) |
| `flow` | Flow rate in | L/min | yes |
| `spp` | Standpipe pressure | kPa | no |
| `mud_density` | Mud density in | g/cm3 | no |
| `hook_load` | Hook load | kN | no |
| `inclination` | Inclination | deg | no |
| `rop` | Actual ROP | m/h | for scoring and calibration |

- Other column names can be mapped to these on the page, and other units can be converted.
- Rows recorded with the bit off bottom must be removed first; the app does not filter them.
- Empty optional inputs are filled with their typical training value and flagged.
- Rows outside the physically valid range are rejected and listed in a download.

## Method

1. **Data:** WITSML drilling logs and Daily Drilling Reports of 10 wellbores (17.5-in section). Units are converted from the file labels, documented errors are corrected, and only on-bottom drilling is kept, in 1 m depth bins (9,936 rows).
2. **Features:** 12 inputs: the nine columns above minus ROP, plus WOB × RPM, rotary power and hydraulic power. The target is ROP in m/h.
3. **Validation:** nested leave-one-well-family-out (LOWO) over 8 families. The outer loop leaves one family out. The inner loop chooses the model type (training mean, Ridge, Random Forest or LightGBM), its hyperparameters and the calibration settings without seeing that family.
4. **Calibration:** the model prediction is recalibrated (bias or linear, `a + b × model`) on the measured ROP of the first K m of the new well, with K from 30 to 150 m. The deployed model uses linear recalibration on the first 150 m, with b limited to 0.5-1.5.
5. **Final model:** LightGBM, retuned with LOWO and refitted on all 8 families (8,979 rows).
6. **Locked test:** well 15/9-F-4 (957 rows) was never used for training, tuning, model selection or calibration settings, and was evaluated once.

## Key results

MAE in m/h, lower is better. Macro values are averaged over the 8 well families. All methods are scored on the same depths, everything below the first 150 m of each well. Each row names its scope (A-E). Every number, with its source file, is in [docs/analysis/results_registry.md](docs/analysis/results_registry.md).

| Scope | Model prediction | Calibrated (first 150 m) | Baseline (mean of first 150 m) | Notes |
|---|---|---|---|---|
| A. Nested procedure (pre-registered headline, 8 families) | 9.48 | 12.70 | 11.94 | Wilcoxon p = 0.109; calibration helped in 2 of 8 families; mean per-well R² −1.02, pooled R² +0.33 |
| B. Deployed LightGBM (same 8 folds) | 9.59 | 11.11 | 11.94 | Wilcoxon p = 0.31; helped in 3 of 8 (F-1, F-12, F-15); mean per-well R² −1.04, pooled R² +0.33 |
| C. Model comparison (each type fixed in every fold) | LightGBM 9.59, Ridge 9.76, Random Forest 12.53, training mean 15.18 | | | LightGBM had the lowest MAE ([docs/analysis/model_choice.md](docs/analysis/model_choice.md)) |
| D. Locked test well F-4 (frozen model, evaluated once) | 41.67 | 37.76 | 32.64 | 824 scored depths; MAE 60.58 where an input is outside the typical range, 17.18 inside |
| E. Post-freeze extension (uses the measured ROP) | rolling recalibration 5.18 | | trailing mean 5.13 | mean per-well R² +0.40 for both; Wilcoxon p = 0.64; rolling better in 3 of 8 families |

What these numbers say:

- **Adaptation did not help.** Recalibrating on the first 150 m raised the average error for both the nested procedure and the deployed LightGBM, and the difference is not significant. The Wilcoxon tests are exploratory (two-sided, n = 8). On F-4 calibration helped, but the simple mean of the first 150 m was better still (locked test well F-4).
- **Per-well R² is negative.** The model ranks the wells correctly by ROP level (pooled R² +0.33, deployed LightGBM), but each new well keeps a level offset towards the training mean. See [docs/analysis/model_validity_investigation.pdf](docs/analysis/model_validity_investigation.pdf).
- **Rolling recalibration is a post-freeze extension.** At every depth it shifts the model prediction by its average error over the last 30 m drilled. It is not part of the pre-registered evaluation, and the interim report lists continuous adaptation as out of scope. Its gain comes from the measured ROP, not from the model: the trailing mean of the measured ROP over the same 30 m, with no model, does as well (5.13 against 5.18 m/h, p = 0.64). On F-4 the post-freeze values are 22.21 m/h for the rolling recalibration and 23.36 m/h for the trailing mean (same 824 depths, computed after the locked test). The app always shows the rolling recalibration next to the trailing mean, with this caveat.

## How to reproduce

The full pipeline is in `scripts_v3/`. Its run order is in `scripts_v3/README.md`:

1. `b01_` ... `b11_`: base data (DDR sections, WITSML inventory, extraction, DDR cross-check, unit corrections, cleaning, EDA, freeze) into `data_v3/base/`.
2. `05_` ... `11_*_v3.py`: the v3 dataset (adds hook load and inclination), frozen as `data_v3/volve_17_5_rop_v3.csv` (9,936 one-metre rows, 10 wellbores).
3. `10_eda_v3.py`, `10c_eda_report_v3.py`: EDA figures and report (`results_v3/eda/`).
4. `12_nested_lowo_v3.py`: nested LOWO validation over 8 families (about 106 minutes).
5. `13_final_model_v3.py`: final model selection and freeze.
6. `14_f4_locked_test_v3.py`, `14b_f4_figure_v3.py`: the one-time locked test on F-4.
7. `15_package_v3.py`: `results_v3/RESULTS_SUMMARY_v3.md` and the app package `results_v3/package/`.
8. `16_rolling_recalibration_v3.py`, `16b_rolling_figures_v3.py`: the post-freeze rolling recalibration (`results_v3/modelling/rolling/`).

- **Inputs:** the raw Volve WITSML logs and Daily Drilling Reports (about 2.5 GB, not included). Put them in a `data_raw` folder next to `scripts_v3/`, with the names in `scripts_v3/config_v3.py`.
- **Outputs:** each step refuses to overwrite its frozen output. Set the `FYPW_OUT_ROOT` environment variable to an empty folder for a rerun, and copy `V3_SPEC.md`, `MODELLING_SPEC.md` and `data_v3/base/COVERAGE_CHECK.md` into it.
- **Frozen specs:** `V3_SPEC.md` and `MODELLING_SPEC.md` fixed the model types, grids, calibration options and selection rule before any result was seen. Every pipeline step checks the MD5 of `V3_SPEC.md`, and the modelling steps also check `MODELLING_SPEC.md`.
- **Integrity:** `app/package_manifest.json` holds 19 MD5s: the model files, the rolling configuration, the demo and template files, the validation snapshot and the fonts. The app and `app/tests/test_integrity.py` check them. Every modelling output records the MD5 of the frozen dataset. Runs are single-threaded with seed 42, and `requirements.txt` pins the exact library versions.
- **Thesis figures:** `thesis_figures/03_source/make_figures.py` redraws the 16 main-text figures from the frozen files (see `thesis_figures/03_source/README.md`).

## Project structure

| Folder / file | Purpose |
|---|---|
| `app/` | The Streamlit app: `app.py`, pages (`app_pages/`), logic (`core/`), shared page layer (`ui/`), images and fonts (`static/`), sample CSVs (`sample_data/`), settings (`.streamlit/`), an empty history database (`data/`), `package_manifest.json` |
| `app/tests/`, `app/e2e/fixtures/` | The 93 unit tests and the input files they use |
| `scripts_v3/` | The full data and modelling pipeline. The app imports `m12_nested_lowo.py`, `b09_clean.py` and `config_v3.py` |
| `data_v3/` | The frozen dataset, the cleaned reference and the base-data coverage check |
| `results_v3/` | Frozen results: `package/` (model files the app loads), `modelling/` (nested LOWO, final model, F-4 test, rolling), `eda/`, `RESULTS_SUMMARY_v3.md` |
| `thesis_figures/` | 16 main-text figures, 11 appendix figures, their source scripts and `FIGURE_LIST.md` |
| `docs/` | Interim report, analysis documents, results registry, changelog |
| `V3_SPEC.md`, `MODELLING_SPEC.md` | The pre-registration (frozen, MD5-checked) |
| `setup.bat`, `run_app.bat`, `run_tests.bat` | One-click setup, app and tests on Windows |
| `requirements.txt` | Exact library versions |
| `NOTICE` | Data terms, copyright and third-party licences |

## Testing

`app/tests/` holds 93 unit tests in nine files by area, with shared set-up in `app/tests/helpers.py`; a full run takes about 3 minutes. They cover the model package and MD5 checks, input validation, the prediction and calibration path, the charts, all six pages and the history. They use a temporary history database and fail if `app/data/history.db` changes. Run `run_tests.bat`, or from this folder:

```
python -B -m unittest discover -s app/tests -p "test_*.py"
```

## Limitations

- **Few families:** there are only 8 well families, so every cross-well estimate rests on n = 8. F-4 is a single held-out well.
- **Calibration did not generalise:** early-well calibration raised the average error (nested procedure 9.48 → 12.70 m/h; deployed LightGBM 9.59 → 11.11 m/h). The pre-registered selection had no "no adaptation" option.
- **No extrapolation:** tree models do not predict beyond the training range. Most F-4 scored depths have at least one input outside the typical range, and the error is concentrated there (locked test well F-4: 60.58 against 17.18 m/h).
- **Data cap and coverage:** F-4 ROP above 200 m/h was removed by the pre-declared cap, and F-9 covers its section only to the end of its log.
- **Data definitions:** RPM is bit RPM (motor wells), mud density is partly filled by rule, hook load is plausibility-checked only, and inclination and mud density can carry deeper information.
- **Per-well level offset:** the per-well R² is negative (deployed LightGBM −1.04; nested procedure −1.02). Each new well keeps a level offset, so inside one well the model does worse than the well's own average ROP.
- **Rolling needs measured ROP:** the rolling recalibration (5.18 m/h, last 30 m) is a post-freeze extension, outside the pre-registered evaluation. The trailing mean of the measured ROP does about as well (5.13 m/h, p = 0.64).

## Documents

| Document | Content |
|---|---|
| [docs/analysis/model_validity_investigation.pdf](docs/analysis/model_validity_investigation.pdf) | Overfitting, prediction bias, the negative per-well R², and the rolling recalibration (Section 8) |
| [docs/analysis/model_choice.md](docs/analysis/model_choice.md) | How LightGBM was chosen, using the frozen selection rule of `MODELLING_SPEC.md` |
| [docs/analysis/results_registry.md](docs/analysis/results_registry.md) | Every result number, with its source and scope (same data in [results_registry.json](docs/analysis/results_registry.json)) |
| [thesis_figures/FIGURE_LIST.md](thesis_figures/FIGURE_LIST.md) | What each thesis figure shows, with its key numbers and scope |
| [docs/CHANGELOG.md](docs/CHANGELOG.md) | How this copy differs from the original project |

## Licence and data source

The data come from the Equinor Volve Data Village (<https://www.equinor.com/energy/volve-data-sharing>), released for research by Equinor and the former Volve licence partners. They are provided "as is" and must not be resold. The raw files are not included; `data_v3/` is derived from them. The fonts in `app/static/fonts` are under the SIL Open Font License, and the Python libraries in `requirements.txt` are under their own licences. See [NOTICE](NOTICE) for the full terms and copyright.

Final-year project, Bachelor of Computer Science (Hons) (Artificial Intelligence), Asia Pacific University of Technology and Innovation (2026). Author: Saeid Abdulbasit Saeid Jummah (TP080107). Supervisor: Assoc. Prof. Dr. Imran Medi.
