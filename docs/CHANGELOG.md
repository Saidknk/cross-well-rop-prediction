# Changelog

How this submission copy differs from the original project. No frozen data, model or pre-registered result file was changed. All 19 MD5s in `app/package_manifest.json` still match: the 18 original entries, plus `results_v3/package/rolling_config.json` added with the rolling recalibration. Every result number is listed with its scope in `docs/analysis/results_registry.md`.

## Paths and references kept on purpose

- `scripts_v3/config_v3.py`: `ROOT` and `RAW_ROOT` were the absolute paths of the original project. They are now computed from the location of the file, and a comment there names the old paths. `scripts_v3/` is frozen, so that comment stays.
- `docs/analysis/model_choice.md`: a read-only audit. Its absolute paths record where each specification version was read, and none of them is used by this copy.
- `V3_SPEC.md`, `MODELLING_SPEC.md` and the reports in `results_v3/` and `thesis_figures/03_source/inputs/` name files of the original project (raw data, EDA notes, earlier spec versions) that are not shipped. These files are frozen or MD5-cited, so they stay as written.
- `app/package_manifest.json` and `app/static/validation_snapshot.json` name the generator scripts and licence file of the original project (`app/tools/...`, `LICENSE.txt`). Both files are MD5-checked, so they stay as written; the licence terms are in `NOTICE`.

## Data and model

- Rolling recalibration while drilling: a post-freeze extension, outside the pre-registered evaluation. Added `scripts_v3/16_rolling_recalibration_v3.py`, `scripts_v3/16b_rolling_figures_v3.py`, `results_v3/modelling/rolling/` and `results_v3/package/rolling_config.json`.
- The rolling step also tests rolling against the trailing mean of the measured ROP (Wilcoxon, at gaps of 0, 10 and 30 m). It writes every output with LF line endings.
- The frozen dataset, model files, specs and results of the first 15 pipeline steps are unchanged.

## Evaluation

- Every result is labelled with one of five scopes: nested procedure, deployed LightGBM, model comparison, locked test well F-4, post-freeze extension.
- The headline is the pre-registered nested result, and the deployed LightGBM pair is labelled as such.
- The rolling recalibration is always named with the trailing mean of the measured ROP and the post-freeze caveat, in the app, the docs and the figures.
- The F-4 rolling and trailing-mean values are shown only as post-freeze values, never on the locked-test card.

## App features

- Predict well shows the rolling recalibration and the trailing mean (tiles, error bars, chart toggle, CSV export), and its summary names the most accurate shown prediction.
- Replay can draw both lines above the bit, and History saves them with every run.
- Home: key findings (shared with the Overview tab of Model & limitations), "How the model was tested", "How it works" and page shortcuts.
- Model & limitations: tabs for Overview, Validation, Inputs, Limitations and Technical. It adds the headline next to the deployed result, an explanation of the per-well R², and range bars for the derived inputs.
- History: all five predictions for each run, the same best-prediction rule as Predict well, and a "reproducible" card.

## Interface

- One illustration per page (original SVG drawings in `app/static/images/`), and one colour rule: each input and each prediction has the same colour on every page.
- Validation chart: families in thesis order with group separators (motor, shallow | RSS, deep | locked test F-4), and every bar solid.
- Sidebar icons, a cool grey background, plural-aware counts, a line-art status icon and skeleton loaders in place of spinners.

## Speed

- The Predict well toggles (inputs, rolling, SHAP) switch in the browser with no server round trip.
- TreeSHAP is computed once with the prediction for wells of up to 2000 rows.
- Cached results are keyed by file, mapping, units, binning and view, so a stale view is never shown.

## Code structure

- The shared page layer is split into `app/ui/state.py`, `styles.py`, `widgets.py` and `readouts.py`; `app/ui/common.py` re-exports them.
- The tests are split into nine files by area, with shared set-up in `app/tests/helpers.py`, and they use a temporary history database.
- Named constants are in `app/core/constants.py`, and the public functions of `app/core/` have type hints.
- Dead code, unused constants and lint findings were removed, and comments describe the current code only.
- `setup.bat`, `run_app.bat` and `run_tests.bat` were added for one-click use on Windows. `app/data/history.db` ships empty.

## Documentation

- A new `README.md`, plus `docs/analysis/model_validity_investigation.pdf`, `docs/analysis/model_choice.md` and `docs/analysis/results_registry.md`/`.json`.
- `thesis_figures/` holds 16 main-text and 11 appendix figures, redrawn from the frozen files by `thesis_figures/03_source/make_figures.py`, with `FIGURE_LIST.md`.
- The working notes, extra screenshots and earlier analyses that the app, tests and pipeline do not use were moved out of this copy.
- `NOTICE` covers the Volve data terms, the copyright and the third-party licences.
