# 03_source: how the thesis figures are made

| File | What it does |
|---|---|
| `make_figures.py` | Draws the 16 main-text figures `Fig01`-`Fig16` (PNG 300 dpi + PDF) into `../01_main_text` and runs the figure QA on each (text >= 9 pt, no overlap or clipping, style colours only, colour-blind and greyscale safe, family order, every number equal to its source file). |
| `thesis_style.py` | The one design system: sizes, fonts, colours, hatches, legend and label helpers. |
| `thesis_qa.py` | The QA checks used by `make_figures.py`. |
| `make_preview.py` | `preview_main_text.pdf`: A4 pages with every figure at its real size and a caption box (Figure 1..16). Not part of the submission. |
| `inputs/` | Byte-identical copies of the six files the figures need that exist only in the original project (the clean base table, the EDA, EDA v3 and cleaning reports, the EDA figure list, the out-of-range table and the smoothing summary); origins and MD5s in `inputs/INPUTS_MD5.csv`. |
| `requirements.txt` | The package versions the figures were made with. |

## Data folder

`make_figures.py` has one config line, `DATA_ROOT = "../.."`: the submission root, relative to this folder (`thesis_figures/03_source`). It reads only these files of the submission:

- `data_v3/volve_17_5_rop_v3.csv` (MD5 checked)
- `results_v3/modelling/nested_full.csv`, `nested_per_type.csv`, `outer_predictions.csv`, `f4_locked_test_v3.json`, `f4_predictions_v3.csv` (MD5 checked)
- `results_v3/modelling/rolling/rolling_summary.json`, `rolling_nested.csv`, `rolling_predictions.csv`, `f4_rolling_predictions.csv`
- `app/static/validation_snapshot.json` (cross-check of numbers) and `scripts_v3/b10b_eda_figures.py` (read as text: the family colours must match)

## Run

From the submission root, with Python 3.13 and the packages of `requirements.txt` (`pip install -r thesis_figures/03_source/requirements.txt`):

```
python thesis_figures/03_source/make_figures.py
```

Options: `--out <folder>` writes the figures elsewhere (for example to compare them with `01_main_text`), `--data <folder>` reads another copy of the submission, `--qa <folder>` writes the QA tables (`checks_main.csv`, `qa_results.csv`, `shown_texts.csv`). The PNGs are pixel-identical to `01_main_text` with these package versions and the DejaVu Sans font bundled with matplotlib (IBM Plex Sans is used instead when it is installed, which changes the pixels but no number).

The appendix figures are not drawn here: they are the original pipeline figures (`scripts_v3/b10b_eda_figures.py`); `results_v3/eda/` keeps their PNGs unchanged, and `02_appendix` holds them renamed, with their PDFs.
