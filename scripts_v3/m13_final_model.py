"""Step 2.4 + 3.1 (final selection and freeze) - MODELLING_SPEC.md section 7, then section 7a (report only).
Every choice is read from a file or computed by the pre-declared rule; no model type, hyperparameter,
method or K appears as a literal (G6). F-4 is excluded (assert, G8). Functions are imported from
m12_nested_lowo.py (one implementation). Fully single-threaded (deviation 1).
Writes results_v3/modelling/: final_lowo_scores.csv, final_adaptation_grid.csv, final_model.joblib,
adaptation_config.json, training_ranges.json, adaptation_comparison.csv, permutation_importance.csv,
MODEL_FREEZE.md."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import datetime as dt  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import warnings  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import wilcoxon  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402

sys.dont_write_bytecode = True
warnings.filterwarnings("ignore", message="X does not have valid feature names")
N = importlib.import_module("m12_nested_lowo")
FROZEN_ON = None  # set only by 13_final_model_v3.py --frozen-on (reproduction)

OUT = N.OUT
NESTED_FILES = ("nested_per_type.csv",)


def check_inputs():
    df, n_all = N.load()  # dataset MD5 + spec MD5 checked, F-4 dropped with assertions
    meta = json.loads((OUT / "nested_run.json").read_text(encoding="utf-8"))
    if meta["dataset_md5"] != N.DATASET_MD5:
        sys.exit("STOP (G9): nested_run.json built from another dataset")
    for f in NESTED_FILES:
        if N.md5(OUT / f) != meta["files"][f]:
            sys.exit(f"STOP: {f} MD5 differs from nested_run.json")
    pt = pd.read_csv(OUT / "nested_per_type.csv")
    if set(pt["dataset_md5"]) != {N.DATASET_MD5}:
        sys.exit("STOP (G9): nested_per_type.csv built from another dataset")
    return df, n_all, pt, meta


def lowo_predictions(D, cfg):
    """Plain LOWO over the 8 selection families (spec 4.2): fitted models and held-out predictions."""
    preds, models = {}, {}
    for f in D.families:
        train = [g for g in D.families if g != f]
        assert f not in train
        tr = np.concatenate([D.fam_idx[g] for g in D.families if g in train])
        m = N.pipeline(*cfg).fit(D.X.iloc[tr], D.y[tr])
        preds[f] = m.predict(D.X.iloc[D.fam_idx[f]])
        models[f] = m
    return preds, models


def save_csv(df, name):
    df = df.copy()
    df["dataset_md5"] = N.DATASET_MD5
    df.to_csv(OUT / name, index=False, lineterminator="\n")


def main():
    t0 = dt.datetime.now()
    df, n_all, pt, meta = check_inputs()
    D = N.Data(df)
    assert "F-4" not in D.families and not df["locked_test"].any()
    trace = []

    # ---- step 1-2: T* from the per-type nested results (PLAN 2.4)
    score = pt.groupby("type")["zero_shot_MAE"].mean()
    assert set(score.index) == set(N.TYPES) and pt.groupby("type").size().eq(8).all()
    T_star = N.argmin_first([(t, float(score[t])) for t in N.TYPES])
    trace.append(("1-2 model type T*", "macro over the 8 outer families of the per-type nested zero-shot MAE "
                  "(nested_per_type.csv), argmin, ties by type order",
                  ", ".join(f"{t} {score[t]:.4f}" for t in N.TYPES), T_star))

    # ---- step 3-4: h* by plain LOWO over the 8 families
    cfgs = [(cid, cfg) for cid, cfg in zip(N.CFG_IDS, N.CONFIGS) if cfg[0] == T_star]
    lowo_rows, L = [], {}
    lowo_cache = {}
    for cid, cfg in cfgs:
        preds, models = lowo_predictions(D, cfg)
        lowo_cache[cid] = (preds, models)
        maes = []
        for f in D.families:
            m = N.fam_eval(D, f, preds[f])
            maes.append(m["MAE"])
            lowo_rows.append(dict(config=cid, family=f, n_eval=int(D.eval_rel[f].sum()), **m))
        L[cid] = float(np.mean(maes))
    h_star = N.argmin_first([(cid, L[cid]) for cid, _ in cfgs])
    lr = pd.DataFrame(lowo_rows)
    lr["selected"] = lr["config"] == h_star
    save_csv(lr, "final_lowo_scores.csv")
    trace.append(("3-4 hyperparameters h*", f"plain LOWO over the 8 selection families for every configuration of "
                  f"T* ({len(cfgs)}), macro zero-shot MAE, argmin, ties by grid order",
                  "; ".join(f"{c.split(' | ')[1] if ' | ' in c else c} {L[c]:.4f}" for c, _ in cfgs), h_star))

    # ---- step 5: final model on all 8 families
    cfg_star = dict(cfgs)[h_star]
    all_idx = np.concatenate([D.fam_idx[f] for f in D.families])
    final = N.pipeline(*cfg_star).fit(D.X.iloc[all_idx], D.y[all_idx])
    assert list(final.feature_names_in_) == N.FEATURES
    joblib.dump(final, OUT / "final_model.joblib")
    model_md5 = N.md5(OUT / "final_model.joblib")
    trace.append(("5 final model", "pipeline(h*) refitted on all rows of the 8 selection families",
                  f"{len(all_idx)} rows", f"final_model.joblib MD5 {model_md5}"))

    # ---- step 6-7: (m*, K*) from the LOWO predictions of h*
    preds_star, models_star = lowo_cache[h_star]
    grid_rows, G = [], {}
    for k in N.KS:
        for m in N.METHODS + ("early_mean",):
            fam_m = []
            for f in D.families:
                pa, infos = N.adapt_family(D, f, preds_star[f], m, k)
                fm = N.fam_eval(D, f, pa)
                zs = N.fam_eval(D, f, preds_star[f])
                fam_m.append(fm["MAE"])
                flags = "; ".join(i["flag"] for i in infos if i["flag"])
                grid_rows.append(dict(method=m, K=k, level="family", unit=f, n_eval=int(D.eval_rel[f].sum()),
                                      **{f"zero_shot_{a}": b for a, b in zs.items()},
                                      **{f"adapted_{a}": b for a, b in fm.items()}, flags=flags))
                zs_wb = N.wb_eval(D, f, preds_star[f])
                for wb, g in N.wb_eval(D, f, pa).items():
                    grid_rows.append(dict(method=m, K=k, level="wellbore", unit=wb,
                                          **{f"zero_shot_{a}": b for a, b in zs_wb[wb].items()},
                                          **{f"adapted_{a}": b for a, b in g.items()}, flags=""))
            if m in N.METHODS:
                G[(m, k)] = float(np.mean(fam_m))
    m_star, K_star = N.argmin_first([((m, k), G[(m, k)]) for k in N.KS for m in N.METHODS])
    gr = pd.DataFrame(grid_rows)
    gr["selected"] = (gr["method"] == m_star) & (gr["K"] == K_star)
    save_csv(gr, "final_adaptation_grid.csv")
    trace.append(("6-7 adaptation (m*, K*)", "LOWO predictions of h*, every (method, K) of {bias, linear} x "
                  "{30, 60, 100, 150}, macro adapted MAE on the evaluation rows, argmin, ties K asc then bias",
                  "; ".join(f"{m} K={k} {G[(m, k)]:.4f}" for k in N.KS for m in N.METHODS), f"{m_star}, K={K_star}"))

    # ---- step 8: adaptation_config.json, training_ranges.json
    params = cfg_star[1]
    config = dict(
        model_type=T_star, hyperparameters=params, config_id=h_star, model_file="final_model.joblib",
        model_md5=model_md5, features=N.FEATURES, target=N.TARGET, target_unit="m/h",
        adaptation=dict(
            method=m_star, K_m=K_star,
            early_segment="rows of the well with depth_m < d0 + K_m, d0 = the well's first depth_m",
            apply_to="rows after the early segment",
            bias_formula="adapted = p + mean_early(y - p)",
            linear_formula="b = cov_early(p, y) / var_early(p) (population), clipped to [0.5, 1.5]; "
                           "a = mean_early(y) - b * mean_early(p); adapted = a + b * p",
            b_clip=list(N.B_CLIP), min_early_rows_for_adaptation=N.N_MIN_ADAPT,
            min_early_rows_for_slope=N.N_MIN_SLOPE,
            fallback="n_early < 5: no adaptation (zero-shot); linear with n_early < 10 or var = 0: b = 1"),
        selection=dict(rule="MODELLING_SPEC.md section 7", T_star_from="nested_per_type.csv",
                       h_star_from="final_lowo_scores.csv", adaptation_from="final_adaptation_grid.csv"),
        trained_on_families=D.families, trained_rows=int(len(all_idx)), locked_test_family="F-4 (not used)",
        seed=N.SEED, single_threaded=True, dataset_md5=N.DATASET_MD5, spec_md5=N.SPEC_MD5, versions=N.VERSIONS,
        frozen_on=FROZEN_ON or dt.date.today().isoformat())
    (OUT / "adaptation_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    config_md5 = N.md5(OUT / "adaptation_config.json")
    X_all = D.X.iloc[all_idx]
    ranges = {f: dict(min=float(X_all[f].min()), max=float(X_all[f].max()), p1=float(X_all[f].quantile(0.01)),
                      p99=float(X_all[f].quantile(0.99)), n=int(X_all[f].notna().sum())) for f in N.FEATURES}
    tr_json = dict(note="report-only: for the app's reliability indication (IR 3.5.1 FR); used by no selection",
                   rows="all rows of the 8 selection families", families=D.families, features=ranges,
                   dataset_md5=N.DATASET_MD5)
    (OUT / "training_ranges.json").write_text(json.dumps(tr_json, indent=2), encoding="utf-8")
    trace.append(("8 freeze", "adaptation_config.json + training_ranges.json written",
                  "", f"adaptation_config.json MD5 {config_md5}"))
    frozen_at = dt.datetime.now()

    # ---- report only (after the freeze): spec 7a comparison and permutation importance
    comp_rows, comp_summary = [], []
    variants = [("final (m*, K*)", m_star, K_star)] + [(f"{m} K={k}", m, k) for k in N.KS for m in N.METHODS]
    for label, m, k in variants:
        sub = gr[(gr.method == m) & (gr.K == k)]
        fam = sub[sub.level == "family"]
        for _, r in sub.iterrows():
            d = r["adapted_MAE"] - r["zero_shot_MAE"]
            comp_rows.append(dict(variant=label, method=m, K=k, level=r["level"], unit=r["unit"],
                                  zero_shot_MAE=r["zero_shot_MAE"], adapted_MAE=r["adapted_MAE"], difference=d,
                                  pct_change=100 * d / r["zero_shot_MAE"]))
        z, a = fam["zero_shot_MAE"].to_numpy(), fam["adapted_MAE"].to_numpy()
        dd = a - z
        p = wilcoxon(a, z, alternative="two-sided").pvalue if np.any(dd != 0) else float("nan")
        comp_summary.append(dict(variant=label, method=m, K=k, zs=z.mean(), ad=a.mean(), diff=dd.mean(),
                                 improved=int((dd < 0).sum()), worse=int((dd > 0).sum()), p=p))
    save_csv(pd.DataFrame(comp_rows), "adaptation_comparison.csv")
    pi_rows = []
    for f in D.families:
        ev = D.fam_idx[f][D.eval_rel[f]]
        res = permutation_importance(models_star[f], D.X.iloc[ev], D.y[ev], scoring="neg_mean_absolute_error",
                                     n_repeats=10, random_state=N.SEED, n_jobs=1)
        for i, feat in enumerate(N.FEATURES):
            pi_rows.append(dict(family=f, feature=feat, importance_mean=float(res.importances_mean[i]),
                                importance_std=float(res.importances_std[i]), n_eval=int(len(ev))))
    pi = pd.DataFrame(pi_rows)
    save_csv(pi, "permutation_importance.csv")
    write_md(D, n_all, trace, T_star, h_star, m_star, K_star, model_md5, config_md5, config, lr, L, cfgs, G, gr,
             comp_summary, comp_rows, pi, ranges, meta, t0, frozen_at)


def fmt(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def write_md(D, n_all, trace, T_star, h_star, m_star, K_star, model_md5, config_md5, config, lr, L, cfgs, G, gr,
             comp_summary, comp_rows, pi, ranges, meta, t0, frozen_at):
    Lm = []
    w = Lm.append
    w("# MODEL FREEZE - steps 2.4 and 3.1 (final selection)\n")
    w(f"Generated by `scripts_v3/m13_final_model.py` (started {t0:%Y-%m-%d %H:%M:%S}, freeze written "
      f"{frozen_at:%H:%M:%S}). Rule: `MODELLING_SPEC.md` section 7 (spec MD5 `{N.SPEC_MD5}`, frozen spec + "
      f"deviation 1). Dataset `data_v3/base/volve_17_5_rop_base.csv` MD5 `{N.DATASET_MD5}` (checked); {n_all} rows, "
      f"{n_all - len(D.df)} F-4 rows dropped with assertions (G8); {len(D.df)} rows of the 8 selection families. "
      f"Input `nested_per_type.csv` MD5 `{N.md5(OUT / 'nested_per_type.csv')}` (= nested_run.json). Every choice "
      "below is computed by the rule from these files; no model type, hyperparameter, method or K is written "
      "in the code (G6). F-4 has not been loaded or scored.\n")

    w("## 1. Selection trace\n")
    w("| Step | Rule | Candidate scores (macro MAE, m/h, evaluation rows) | Result |")
    w("|---|---|---|---|")
    for s, rule, cand, res in trace:
        w(f"| {s} | {rule} | {cand} | **{res}** |")
    w("")
    w("## 2. Frozen configuration\n")
    w(f"- **Model type T\\*: {T_star}**; **hyperparameters h\\*: "
      f"{', '.join(f'{k}={v}' for k, v in config['hyperparameters'].items()) or 'none'}**; fixed settings as in "
      "spec section 3 (n_estimators=500 for ensembles, seed 42, single-threaded); pipeline = median imputer -> "
      "standard scaler -> model; trained on all " + f"{config['trained_rows']} rows of the 8 selection families.")
    w(f"- **Adaptation (m\\*, K\\*): {m_star}, K = {K_star} m** (formulas in `adaptation_config.json`).")
    w(f"- Features (order): {', '.join(N.FEATURES)}; target rop (m/h).")
    w("")
    w("| Frozen file | MD5 |")
    w("|---|---|")
    w(f"| `results_v3/modelling/final_model.joblib` | `{model_md5}` |")
    w(f"| `results_v3/modelling/adaptation_config.json` | `{config_md5}` |")
    for f in ("training_ranges.json", "final_lowo_scores.csv", "final_adaptation_grid.csv"):
        w(f"| `results_v3/modelling/{f}` | `{N.md5(OUT / f)}` |")
    w("")
    w("Library versions: " + ", ".join(f"{k} {v}" for k, v in N.VERSIONS.items()) + ". Dataset MD5 "
      f"`{N.DATASET_MD5}` is stored in every CSV (`dataset_md5`) and in both JSON files.\n")

    w("## 3. LOWO of h\\* over the 8 selection families (zero-shot, evaluation rows)\n")
    sel = lr[lr.config == h_star].set_index("family").loc[D.families]
    w("| Family | n eval | MAE | RMSE | R2 | WMAPE % |")
    w("|---|---|---|---|---|---|")
    for f, r in sel.iterrows():
        w(f"| {f} | {r['n_eval']} | {r['MAE']:.2f} | {r['RMSE']:.2f} | {r['R2']:.2f} | {r['WMAPE']:.1f} |")
    w(f"| **macro** | | **{sel['MAE'].mean():.2f}** | {sel['RMSE'].mean():.2f} | {sel['R2'].mean():.2f} | "
      f"{sel['WMAPE'].mean():.1f} |")
    w("\nThis LOWO estimate is optimistic (h\\* was chosen on it); the unbiased estimate is the full nested "
      "result in `NESTED_LOWO_REPORT.md` (spec section 7).\n")

    w("## 4. Adaptation grid on the LOWO predictions of h\\* (macro MAE over 8 families, identical evaluation rows)\n")
    zs_macro = gr[(gr.level == "family") & (gr.method == m_star) & (gr.K == K_star)]["zero_shot_MAE"].mean()
    w(f"Zero-shot macro MAE on the same rows: {zs_macro:.2f}.\n")
    w("| K (m) | bias | linear | early-mean (reference) |")
    w("|---|---|---|---|")
    for k in N.KS:
        em = gr[(gr.level == "family") & (gr.method == "early_mean") & (gr.K == k)]["adapted_MAE"].mean()
        w(f"| {k} | {G[('bias', k)]:.2f} | {G[('linear', k)]:.2f} | {em:.2f} |")
    w("")

    w("## 5. Pre-registered adaptation comparison (spec 7a; REPORT ONLY, computed after the freeze)\n")
    w("Difference = adapted - zero-shot (m/h; negative = adaptation better). Wilcoxon signed-rank on the 8 paired "
      "per-family MAEs, two-sided, alpha 0.05, **exploratory** (n = 8, no correction for the 9 variants).\n")
    cr = pd.DataFrame(comp_rows)
    fin = cr[cr.variant == "final (m*, K*)"]
    w(f"**Final configuration ({m_star}, K = {K_star} m), per family and wellbore:**\n")
    w("| Unit | Zero-shot MAE | Adapted MAE | Difference | % change |")
    w("|---|---|---|---|---|")
    multi = {w_["wellbore"] for f in D.families if len(D.wbs[f]) > 1 for w_ in D.wbs[f]}
    for _, r in fin.iterrows():
        if r["level"] == "wellbore" and r["unit"] not in multi:
            continue  # single-wellbore family: identical to the family row
        name = f"**{r['unit']}**" if r["level"] == "family" else f"&nbsp;&nbsp;{r['unit']}"
        w(f"| {name} | {r['zero_shot_MAE']:.2f} | {r['adapted_MAE']:.2f} | {r['difference']:+.2f} | "
          f"{r['pct_change']:+.1f} % |")
    w("")
    w("All variants (per-family and per-wellbore detail in `adaptation_comparison.csv`):\n")
    w("| Variant | Zero-shot macro MAE | Adapted macro MAE | Difference | Improved / worse families | Wilcoxon p |")
    w("|---|---|---|---|---|---|")
    for s in comp_summary:
        w(f"| {s['variant']} | {s['zs']:.2f} | {s['ad']:.2f} | {s['diff']:+.2f} | {s['improved']} / {s['worse']} | "
          f"{fmt(s['p'], 3)} |")
    w("")

    w("## 6. Permutation feature importance (REPORT ONLY, computed after the freeze; never used to change anything)\n")
    w("h\\* LOWO model of each fold, on the held-out family's evaluation rows; increase in MAE (m/h) when the "
      "feature is permuted, `sklearn.inspection.permutation_importance`, n_repeats = 10, random_state = 42.\n")
    piv = pi.pivot(index="feature", columns="family", values="importance_mean").loc[N.FEATURES][D.families]
    piv["macro"] = piv.mean(axis=1)
    piv = piv.sort_values("macro", ascending=False)
    w("| Feature | " + " | ".join(D.families) + " | **macro** |")
    w("|---|" + "---|" * (len(D.families) + 1))
    for feat, r in piv.iterrows():
        w(f"| {feat} | " + " | ".join(f"{r[f]:.2f}" for f in D.families) + f" | **{r['macro']:.2f}** |")
    w("")

    w("## 7. Training ranges (report only; for the app's reliability indication, IR 3.5.1 FR)\n")
    w("| Feature | min | p1 | p99 | max |")
    w("|---|---|---|---|---|")
    for f, r in ranges.items():
        w(f"| {f} | {r['min']:.4g} | {r['p1']:.4g} | {r['p99']:.4g} | {r['max']:.4g} |")
    w("")
    w("## 8. Next\n")
    w("Step 14 (F-4 locked stress test, spec section 8) has NOT been run; it will load `final_model.joblib` and "
      "`adaptation_config.json` and check the MD5s above.")
    (OUT / "MODEL_FREEZE.md").write_text("\n".join(Lm) + "\n", encoding="utf-8")
    print("wrote", OUT / "MODEL_FREEZE.md")


if __name__ == "__main__":
    main()
