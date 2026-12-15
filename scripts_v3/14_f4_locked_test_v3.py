"""v3 step 13 (V3_SPEC s.6.1 + s.12 note (a)): F-4 run 2 - the held-out well, evaluated ONCE with the frozen final
v3 model. The computation is that of the original F-4 test script of the base-variable model (MODELLING_SPEC s.8 incl. additions (a)-(f)):
same functions (imported from scripts_v3/m12_nested_lowo.py: adapt_wellbore, metrics), same evaluation rows, same
coverage and interval rules. Changed only: v3 paths and file names, MD5 check against MODEL_FREEZE_v3.md,
training_ranges_v3.json, the label of every table and figure (s.12 note (a)), no v2 content, v3 limitations.
Runs ONCE: refuses to start if f4_locked_test_v3.json or its lock exists. All results are computed in memory,
then f4_predictions_v3.csv, the figure, f4_locked_test_v3.json + lock and F4_LOCKED_TEST_v3.md are written.
Dry-run (code test, MODELLING_SPEC s.8 addition): `--dry-run WELLBORE OUTDIR` runs the same code on one selection
wellbore, never uses F-4 rows, writes only to OUTDIR, never creates the lock; its numbers are not reported."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import datetime as dt  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import joblib  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", message="X does not have valid feature names")
import config_v3 as C  # noqa: E402

N = importlib.import_module("m12_nested_lowo")  # v2 functions (metrics, adaptation), settings redirected below
N.DATASET, N.DATASET_MD5 = C.FROZEN3, C.V3_DATASET_MD5
N.OUT = C.RESULTS3 / "modelling"
N.FEATURES = list(C.FEATURES_V3)
SPEC_MD5 = "497d97bb242bcaf3e8850869c2d18dda"  # MODELLING_SPEC.md (V3_SPEC s.5)
MOD = N.OUT
FREEZE_MD = MOD / "MODEL_FREEZE_v3.md"
CLEANING = C.DATA / "CLEANING_REPORT.md"  # the G5 cap counts of F-4 (v2 cleaning = v3 cleaning, asserted)
LABEL = C.F4_LABEL


def frozen_md5s():
    txt = FREEZE_MD.read_text(encoding="utf-8")
    out = dict(re.findall(r"\| `results_v3/modelling/([^`]+)` \| `([0-9a-f]{32})` \|", txt))
    return out["final_model.joblib"], out["adaptation_config.json"]


def main():
    dry = "--dry-run" in sys.argv
    rep = "--reproduce" in sys.argv  # cleanup proof: recomputation into OUTDIR; never reads/writes the real lock
    if rep:
        out_dir = Path(sys.argv[sys.argv.index("--reproduce") + 1]).resolve()
        if out_dir == MOD.resolve():
            sys.exit("STOP: --reproduce must write to its own folder, not the modelling folder")
        out_dir.mkdir(parents=True, exist_ok=True)
        if any(out_dir.iterdir()):
            sys.exit("STOP: --reproduce folder is not empty")
    elif dry:
        wb_test, out_dir = sys.argv[sys.argv.index("--dry-run") + 1], Path(sys.argv[sys.argv.index("--dry-run") + 2])
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = MOD
    res_json, lock = out_dir / "f4_locked_test_v3.json", out_dir / "f4_locked_test_v3.lock"
    if not dry and not rep and (res_json.exists() or lock.exists()):
        sys.exit("STOP (G8): F-4 run 2 has already been run (output or lock file exists)")

    # ---- checks
    if N.md5(C.V3_SPEC) != C.V3_SPEC_MD5:
        sys.exit("STOP: V3_SPEC.md MD5 mismatch")
    if N.md5(N.DATASET) != N.DATASET_MD5:
        sys.exit("STOP (G9): dataset MD5 mismatch")
    if N.md5(N.SPEC) != SPEC_MD5:
        sys.exit(f"STOP: MODELLING_SPEC.md MD5 {N.md5(N.SPEC)} != {SPEC_MD5}")
    m_md5, c_md5 = frozen_md5s()
    if N.md5(MOD / "final_model.joblib") != m_md5 or N.md5(MOD / "adaptation_config.json") != c_md5:
        sys.exit("STOP: final_model.joblib or adaptation_config.json differs from MODEL_FREEZE_v3.md")
    cfg = json.loads((MOD / "adaptation_config.json").read_text(encoding="utf-8"))
    ranges = json.loads((MOD / "training_ranges_v3.json").read_text(encoding="utf-8"))["features"]
    if cfg["dataset_md5"] != N.DATASET_MD5:
        sys.exit("STOP (G9): adaptation_config.json built from another dataset")
    model = joblib.load(MOD / "final_model.joblib")
    method, K = cfg["adaptation"]["method"], int(cfg["adaptation"]["K_m"])
    feats = cfg["features"]
    assert list(model.feature_names_in_) == feats == C.FEATURES_V3

    # ---- load the test rows once
    df = pd.read_csv(N.DATASET)
    df["locked_test"] = df["locked_test"].astype(str) == "True"
    if dry:
        t = df[(df["wellbore"] == wb_test) & ~df["locked_test"]]
        assert len(t) and not t["locked_test"].any()
    else:
        t = df[df["locked_test"]]
        assert set(t["wellbore"]) == {"15/9-F-4"} and set(t["family"]) == {C.LOCKED_FAMILY}
    del df
    t = t.sort_values("depth_m").reset_index(drop=True)
    wb = t["wellbore"].iloc[0]
    d = t["depth_m"].to_numpy(float)
    y = t[N.TARGET].to_numpy(float)
    d0 = float(d.min())
    early = d < d0 + K
    ev = d >= d0 + N.EVAL_FROM
    if ev.sum() < N.N_MIN_EVAL:
        sys.exit(f"STOP: {ev.sum()} evaluation rows (< {N.N_MIN_EVAL})")

    # ---- predict, adapt, score (in memory) - identical to the v2 step 14 computation
    p = model.predict(t[feats])
    pa, info_a = N.adapt_wellbore(y, p, early, method)
    pe, info_e = N.adapt_wellbore(y, p, early, "early_mean")
    zs, ad, em = (N.metrics(y[ev], q[ev]) for q in (p, pa, pe))
    lin = {}
    if method == "linear":
        pe_, ye_ = p[early], y[early]
        vp = float(np.var(pe_))
        lin["b_before_clip"] = float(np.mean((pe_ - pe_.mean()) * (ye_ - ye_.mean())) / vp) if vp > 0 else float("nan")
        lin["b_after_clip"] = info_a.get("b")
        lin["a"] = info_a.get("a")
    iv = (np.floor(d / 100) * 100).astype(int)
    intervals = []
    for lo in sorted(set(iv[ev])):
        m = ev & (iv == lo)
        intervals.append(dict(interval=f"{lo}-{lo + 100}", n=int(m.sum()),
                              zero_shot_MAE=float(np.abs(y[m] - p[m]).mean()),
                              adapted_MAE=float(np.abs(y[m] - pa[m]).mean())))
    cov, any_out = [], np.zeros(len(t), bool)
    for f_ in feats:
        x = t[f_].to_numpy(float)
        r = ranges[f_]
        valid = ~np.isnan(x)
        out_mm = valid & ((x < r["min"]) | (x > r["max"]))
        out_p = valid & ((x < r["p1"]) | (x > r["p99"]))
        any_out |= out_p
        ins = ev & ~out_p
        outs = ev & out_p
        cov.append(dict(feature=f_, n_all=int(valid.sum()), out_minmax_all=int(out_mm.sum()),
                        out_p1p99_all=int(out_p.sum()), n_eval=int((ev & valid).sum()),
                        out_minmax_eval=int((ev & out_mm).sum()), out_p1p99_eval=int(outs.sum()),
                        mae_zs_inside=float(np.abs(y[ins] - p[ins]).mean()) if ins.any() else float("nan"),
                        mae_zs_outside=float(np.abs(y[outs] - p[outs]).mean()) if outs.any() else float("nan"),
                        mae_ad_inside=float(np.abs(y[ins] - pa[ins]).mean()) if ins.any() else float("nan"),
                        mae_ad_outside=float(np.abs(y[outs] - pa[outs]).mean()) if outs.any() else float("nan")))
    ins, outs = ev & ~any_out, ev & any_out
    cov_any = dict(n_eval_inside=int(ins.sum()), n_eval_outside=int(outs.sum()),
                   mae_zs_inside=float(np.abs(y[ins] - p[ins]).mean()) if ins.any() else float("nan"),
                   mae_zs_outside=float(np.abs(y[outs] - p[outs]).mean()) if outs.any() else float("nan"),
                   mae_ad_inside=float(np.abs(y[ins] - pa[ins]).mean()) if ins.any() else float("nan"),
                   mae_ad_outside=float(np.abs(y[outs] - pa[outs]).mean()) if outs.any() else float("nan"),
                   n_all_outside=int(any_out.sum()), n_all=int(len(t)))
    nf = pd.read_csv(MOD / "nested_full.csv")
    assert set(nf["dataset_md5"]) == {N.DATASET_MD5}
    ctx = dict(zero_shot=float(nf["zero_shot_MAE"].mean()), adapted=float(nf["adapted_MAE"].mean()),
               early_mean=float(nf["early_mean_MAE"].mean()), n_families=int(len(nf)))
    sec2 = CLEANING.read_text(encoding="utf-8").split("## 2. High ROP", 1)[1].split("\n## ", 1)[0]
    cap = re.search(r"\| 15/9-F-4 \| (\d+) \| (\d+) \| [^|]* \| (\d+) \| ([\d.]+) \|", sec2)
    cap_txt = (f"F-4 ROP values > 200 m/h removed by the G5 cap: {cap.group(3)} of {cap.group(1)} "
               f"({cap.group(4)} %, CLEANING_REPORT.md)") if cap else "G5 cap note: see CLEANING_REPORT.md"

    result = dict(test=("F-4 run 2: final v3 model, held-out well evaluated once" if not dry else f"DRY RUN on {wb}"),
                  label=LABEL, wellbore=wb, d0=d0, K_m=K, method=method, n_rows=int(len(t)),
                  n_early=int(early.sum()), n_eval=int(ev.sum()), zero_shot=zs, adapted=ad, early_mean=em,
                  adaptation_info=info_a, early_mean_value=info_e.get("early_mean"), linear_params=lin,
                  intervals=intervals, coverage=cov, coverage_any=cov_any, context_full_nested=ctx,
                  cap_note=cap_txt, model_md5=m_md5, config_md5=c_md5, dataset_md5=N.DATASET_MD5,
                  spec_md5=SPEC_MD5, v3_spec_md5=C.V3_SPEC_MD5, versions=N.VERSIONS,
                  run_at=dt.datetime.now().isoformat(timespec="seconds"))
    md = report_md(result, cfg, dry)
    if rep:
        result["test"] = "REPRODUCTION of F-4 run 2 (recomputation with the frozen procedure; not a new evaluation)"
        md = ("> **REPRODUCTION (cleanup proof)** - recomputation only; no lock written; not a new result.\n\n" +
              md.replace("Lock file `f4_locked_test_v3.lock` written; the script refuses to run again (G8).",
                         "Reproduction: no lock file written."))

    fig_png = out_dir / "F4_1_depth_vs_rop_v3.png"
    figure(d, y, p, pa, d0, K, wb, cap_txt, method, fig_png, dry)
    pred = pd.DataFrame(dict(depth_m=d, actual_rop=y, zero_shot=p, adapted=pa, early_mean=pe, is_early=early,
                             is_eval=ev, dataset_md5=N.DATASET_MD5))
    pred.to_csv(out_dir / "f4_predictions_v3.csv", index=False, lineterminator="\n")
    result["files"] = {"f4_predictions_v3.csv": N.md5(out_dir / "f4_predictions_v3.csv"),
                       "F4_1_depth_vs_rop_v3.png": N.md5(fig_png),
                       "F4_1_depth_vs_rop_v3.pdf": N.md5(fig_png.with_suffix(".pdf"))}
    res_json.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    if not dry and not rep:
        lock.write_text(f"F-4 run 2 (v3) at {result['run_at']}; result MD5 {N.md5(res_json)}. "
                        "Do not delete: the test must not be run again (G8).\n", encoding="utf-8")
    md = (md.replace("@@JSON_MD5@@", N.md5(res_json)).replace("@@PRED_MD5@@", result["files"]["f4_predictions_v3.csv"])
          .replace("@@PNG_MD5@@", result["files"]["F4_1_depth_vs_rop_v3.png"])
          .replace("@@PDF_MD5@@", result["files"]["F4_1_depth_vs_rop_v3.pdf"]))
    (out_dir / "F4_LOCKED_TEST_v3.md").write_text(md, encoding="utf-8")
    print("wrote", out_dir / "F4_LOCKED_TEST_v3.md", "(dry run)" if dry else "")


def figure(d, y, p, pa, d0, K, wb, cap_txt, method, path, dry):
    fig, ax = plt.subplots(figsize=(16 / 2.54, 20 / 2.54), layout="constrained")
    ax.axhspan(d0, d0 + K, color="#cccccc", alpha=0.6, label=f"early segment (first {K} m, used to adapt)")
    ax.plot(y, d, ".", ms=3, color="#000000", label="actual ROP")
    ax.plot(p, d, "-", lw=1.2, color="#0072B2", label="zero-shot prediction")
    ax.plot(pa, d, "-", lw=1.2, color="#D55E00", label=f"adapted ({method}, K = {K} m)")
    ax.axvline(200, color="#999999", ls="--", lw=1)
    ax.text(0.935, 0.99, cap_txt, transform=ax.transAxes, rotation=90, ha="right", va="top", fontsize=8,
            color="#555555")
    ax.invert_yaxis()
    ax.set_xlim(0, 210)
    ax.set_xlabel("ROP (m/h)")
    ax.set_ylabel("Measured depth (m)")
    ax.grid(alpha=0.3)
    ax.legend(loc="lower right", fontsize=9)
    if dry:
        ax.set_title(f"DRY RUN ({wb}) - code test, not a result", fontweight="bold")
    else:
        ax.set_title("Figure F4_1. F-4 ROP vs depth, final v3 model", fontweight="bold", fontsize=10)
        fig.text(0.5, -0.01, LABEL, ha="center", va="top", fontsize=8, wrap=True)
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix("." + ext), dpi=300, bbox_inches="tight")
    plt.close(fig)


def f(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def report_md(r, cfg, dry):
    L = []
    w = L.append
    lab = f"*{LABEL}*\n" if not dry else "*DRY RUN - code test on a selection wellbore, NOT a result.*\n"
    w("# F-4 LOCKED TEST v3 - final model (v3 step 13)\n" if not dry else f"# {r['test']} - code test, NOT a result\n")
    w(lab)
    w(f"Run once by `scripts_v3/14_f4_locked_test_v3.py` at {r['run_at']}, after the v3 freeze (MODELLING_SPEC s.8, "
      f"MD5 `{r['spec_md5']}`; V3_SPEC.md MD5 `{r['v3_spec_md5']}`, s.6.1 and s.12 note (a)). Model "
      f"`final_model.joblib` MD5 `{r['model_md5']}` and `adaptation_config.json` MD5 `{r['config_md5']}`, both equal "
      f"to MODEL_FREEZE_v3.md; dataset `data_v3/volve_17_5_rop_v3.csv` MD5 `{r['dataset_md5']}`. Frozen configuration: "
      f"{cfg['model_type']} ({', '.join(f'{k}={v}' for k, v in cfg['hyperparameters'].items())}), 12 features "
      f"({', '.join(cfg['features'])}), adaptation {r['method']} with K = {r['K_m']} m, all read from "
      "`adaptation_config.json`. Nothing was or may be changed after this result.\n")
    w(f"Wellbore {r['wellbore']}: {r['n_rows']} rows (1 m bins), d0 = {r['d0']:g} m; early segment depth_m < "
      f"{r['d0'] + r['K_m']:g} m ({r['n_early']} rows); evaluation rows depth_m >= {r['d0'] + 150:g} m "
      f"({r['n_eval']} rows), identical for every method (G7).\n")
    w("## 1. Result (evaluation rows)\n")
    w(lab)
    w("| Prediction | MAE (m/h) | RMSE (m/h) | R2 | WMAPE (%) |")
    w("|---|---|---|---|---|")
    for name, k in (("Zero-shot", "zero_shot"), (f"Adapted ({r['method']}, K = {r['K_m']} m)", "adapted"),
                    ("Early-mean baseline (reference)", "early_mean")):
        m = r[k]
        w(f"| {name} | {m['MAE']:.2f} | {m['RMSE']:.2f} | {m['R2']:.2f} | {m['WMAPE']:.1f} |")
    dz = r["adapted"]["MAE"] - r["zero_shot"]["MAE"]
    w(f"\nAdapted - zero-shot MAE: {dz:+.2f} m/h ({100 * dz / r['zero_shot']['MAE']:+.1f} %).\n")
    w("## 2. Fitted adaptation parameters\n")
    w(lab)
    lp = r["linear_params"]
    if lp:
        w(f"Linear recalibration on the {r['n_early']} early rows: a = {f(lp['a'], 3)}, b = {f(lp['b_after_clip'], 3)} "
          f"after clipping to [0.5, 1.5] (b before clipping = {f(lp['b_before_clip'], 3)}). "
          f"Flag: {r['adaptation_info'].get('flag') or 'none'}. Early-mean value = {f(r['early_mean_value'])} m/h.\n")
    else:
        w(f"Adaptation info: {r['adaptation_info']}. Early-mean value = {f(r['early_mean_value'])} m/h.\n")
    w("## 3. Context: selection families, v3 full nested\n")
    w(lab)
    c = r["context_full_nested"]
    w("| | Zero-shot MAE | Adapted MAE | Early-mean MAE |")
    w("|---|---|---|---|")
    w(f"| F-4 ({r['n_eval']} evaluation rows) | {r['zero_shot']['MAE']:.2f} | {r['adapted']['MAE']:.2f} | "
      f"{r['early_mean']['MAE']:.2f} |")
    w(f"| Selection families, v3 full nested macro ({c['n_families']} families, `results_v3/modelling/nested_full.csv`) "
      f"| {c['zero_shot']:.2f} | {c['adapted']:.2f} | {c['early_mean']:.2f} |")
    w("\nThe nested numbers use the fold-chosen type and adaptation; F-4 uses the single frozen configuration.\n")
    w("## 4. MAE per 100 m depth interval of the evaluation rows\n")
    w(lab)
    w("| Interval (m MD) | n | Zero-shot MAE | Adapted MAE |")
    w("|---|---|---|---|")
    for iv in r["intervals"]:
        w(f"| {iv['interval']} | {iv['n']} | {iv['zero_shot_MAE']:.2f} | {iv['adapted_MAE']:.2f} |")
    w("")
    w("## 5. Training-range coverage\n")
    w(lab)
    w("Ranges from `training_ranges_v3.json` (all rows of the 8 selection families, 12 features). Counts on all F-4 "
      "rows and on the evaluation rows; MAE on the evaluation rows inside vs outside [p1, p99].\n")
    w("| Feature | Outside [min,max] all / eval | Outside [p1,p99] all / eval | ZS MAE inside / outside [p1,p99] | "
      "AD MAE inside / outside [p1,p99] |")
    w("|---|---|---|---|---|")
    for cv in r["coverage"]:
        w(f"| {cv['feature']} | {cv['out_minmax_all']} ({100 * cv['out_minmax_all'] / cv['n_all']:.1f} %) / "
          f"{cv['out_minmax_eval']} ({100 * cv['out_minmax_eval'] / cv['n_eval']:.1f} %) | {cv['out_p1p99_all']} "
          f"({100 * cv['out_p1p99_all'] / cv['n_all']:.1f} %) / {cv['out_p1p99_eval']} "
          f"({100 * cv['out_p1p99_eval'] / cv['n_eval']:.1f} %) | {f(cv['mae_zs_inside'])} / {f(cv['mae_zs_outside'])} | "
          f"{f(cv['mae_ad_inside'])} / {f(cv['mae_ad_outside'])} |")
    a = r["coverage_any"]
    w(f"| **any feature outside [p1,p99]** | | {a['n_all_outside']} of {a['n_all']} "
      f"({100 * a['n_all_outside'] / a['n_all']:.1f} %) / {a['n_eval_outside']} of {a['n_eval_inside'] + a['n_eval_outside']} | "
      f"{f(a['mae_zs_inside'])} / {f(a['mae_zs_outside'])} | {f(a['mae_ad_inside'])} / {f(a['mae_ad_outside'])} |")
    w("")
    w("## 6. Figure F4_1\n")
    w("![Figure F4_1](F4_1_depth_vs_rop_v3.png)\n")
    w(f"*Figure F4_1. F-4 ROP vs depth (increasing downward): actual (black points), zero-shot (blue) and adapted "
      f"(vermillion) predictions of the final v3 model; the shaded band is the early segment used to fit the adaptation. "
      f"{r['cap_note']}. {LABEL}*\n")
    w("## 7. Known limitations\n")
    w("- **200 m/h cap:** " + r["cap_note"] + "; the test excludes F-4's fastest intervals.")
    w("- **Motor well:** F-4 was drilled with a steerable mud motor; rpm is bit RPM (surface + motor), like F-7 and F-9 "
      "in the training data; `rotary_power_kW` therefore mixes bit RPM with surface torque (V3_SPEC s.3c).")
    w("- **Mud density:** F-4 mud density is the DDR value 1.03 g/cm3 (rule M(b)), constant over the section.")
    w("- **Shallow well:** F-4 (260-1360 m) is shallower than six of the eight selection families.")
    # Post-audit 2026-10-22: should read 23 bins (26.4 m is the distance); see post-audit note in F4_LOCKED_TEST_v3.md. String kept so the locked report stays reproducible.
    w("- **Inclination:** from the DDR survey stations (28 in the section), forward-filled; 26 bins above the first "
      "station take its value (V3_SPEC s.3b). **Hook load:** `HKLD`, plausibility-checked only (no DDR verdict).")
    w("- **One well:** F-4 is a single held-out well (n = 1); its result is not an estimate of general cross-well "
      "performance (IR 1.5.2).")
    w("")
    w("## 8. Files\n")
    w("| File | MD5 |")
    w("|---|---|")
    w("| `f4_locked_test_v3.json` | `@@JSON_MD5@@` |")
    w("| `f4_predictions_v3.csv` | `@@PRED_MD5@@` |")
    w("| `F4_1_depth_vs_rop_v3.png` | `@@PNG_MD5@@` |")
    w("| `F4_1_depth_vs_rop_v3.pdf` | `@@PDF_MD5@@` |")
    w("\nLock file `f4_locked_test_v3.lock` written; the script refuses to run again (G8)." if not dry else
      "\nDry run: no lock file.")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    main()
