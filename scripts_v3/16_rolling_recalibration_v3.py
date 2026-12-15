import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import hashlib
import json
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.dont_write_bytecode = True
import config_v3 as C
import m12_nested_lowo as M

WINDOWS = (30, 60, 100, 150)
GAPS = (0, 10, 30)
N_MIN = M.N_MIN_ADAPT
OUT = C.RESULTS3 / "modelling" / "rolling"
MOD = C.RESULTS3 / "modelling"
PKG = C.RESULTS3 / "package"
TOL = 1e-6


def md5(p):
    return hashlib.md5(p.read_bytes()).hexdigest()


def rolling(depth, y, p, W, G=0):
    depth = np.asarray(depth, float)
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    out = p.copy()
    pers = np.full(len(p), np.nan)
    used = np.zeros(len(p), bool)
    ok = ~np.isnan(y)
    for i in range(len(p)):
        m = ok & (depth < depth[i] - G) & (depth >= depth[i] - G - W)
        if m.sum() >= N_MIN:
            out[i] = max(p[i] + float(np.mean(y[m] - p[m])), 0.0)
            pers[i] = float(np.mean(y[m]))
            used[i] = True
    return out, pers, used


def apply_rolling(df, pcol, W, G=0):
    df = df.copy()
    df["rolling"] = np.nan
    df["trailing_mean"] = np.nan
    df["rolling_used"] = False
    for wb, g in df.groupby("wellbore", sort=False):
        g = g.sort_values("depth_m")
        r, pers, used = rolling(g["depth_m"], g["rop"], g[pcol], W, G)
        df.loc[g.index, "rolling"] = r
        df.loc[g.index, "trailing_mean"] = np.where(used, pers, g[pcol])
        df.loc[g.index, "rolling_used"] = used
    return df


def family_metrics(df, cols):
    rows = []
    for f, g in df[df["is_eval"]].groupby("family", sort=False):
        y = g["rop"].to_numpy(float)
        row = dict(family=f, n_eval=len(g))
        for c in cols:
            p = g[c].to_numpy(float)
            m = M.metrics(y, p)
            row.update({f"{c}_{k}": v for k, v in m.items()})
            with np.errstate(invalid="ignore", divide="ignore"):
                row[f"{c}_r"] = float(np.corrcoef(y, p)[0, 1]) if np.std(p) > 0 else float("nan")
        rows.append(row)
    return pd.DataFrame(rows)


def pooled_r2(df, col):
    g = df[df["is_eval"]]
    return M.metrics(g["rop"].to_numpy(float), g[col].to_numpy(float))["R2"]


def eval_flags(df):
    d0 = df.groupby("wellbore")["depth_m"].transform("min")
    return df["depth_m"] >= d0 + M.EVAL_FROM


def cfg_from_h(h):
    t, rest = h.split(" | ")
    p = {}
    for kv in rest.split(", "):
        k, v = kv.split("=")
        p[k] = int(v) if k in ("num_leaves", "min_child_samples") else float(v)
    return t, p


def rolling_vs_trailing(fm):
    """2026-12-01 fix: paired Wilcoxon signed-rank test (exact, two-sided) of rolling recalibration vs the trailing
    mean of the actual ROP, on the per-family MAE and R2 of the outer families (n = 8). Differences are
    rolling minus trailing mean (MAE: negative = rolling better; R2: positive = rolling better)."""
    out = dict(n=int(len(fm)))
    for k in ("MAE", "R2"):
        r = fm[f"rolling_{k}"].to_numpy(float)
        t = fm[f"trailing_mean_{k}"].to_numpy(float)
        w = wilcoxon(r, t, alternative="two-sided", method="exact")
        better = (r < t) if k == "MAE" else (r > t)
        out[k] = dict(rolling_macro=float(r.mean()), trailing_macro=float(t.mean()), mean_diff=float((r - t).mean()),
                      median_diff=float(np.median(r - t)), n_rolling_better=int(better.sum()),
                      statistic=float(w.statistic), p=float(w.pvalue),
                      diff_per_family={f: float(d) for f, d in zip(fm["family"], r - t)})
    return out


def select_window(scores):
    items = [(W, scores[W]) for W in WINDOWS]
    return M.argmin_first(items)


def main():
    if md5(C.FROZEN3) != C.V3_DATASET_MD5:
        sys.exit(f"STOP (G9): dataset MD5 {md5(C.FROZEN3)} != {C.V3_DATASET_MD5}")
    OUT.mkdir(parents=True, exist_ok=True)
    M.FEATURES = list(C.FEATURES_V3)
    M.DATASET = C.FROZEN3
    df = pd.read_csv(C.FROZEN3)
    df["locked_test"] = df["locked_test"].astype(str) == "True"
    df = df[~df["locked_test"]].reset_index(drop=True)
    assert "F-4" not in set(df["family"])
    df["is_eval"] = eval_flags(df)
    M.FEATURES = list(C.FEATURES_V3)
    D = M.Data.__new__(M.Data)
    D.df = df
    D.X = df[M.FEATURES]
    D.y = df["rop"].to_numpy(float)
    D.families = list(dict.fromkeys(df["family"]))
    D.fam_idx = {f: np.where(df["family"].to_numpy() == f)[0] for f in D.families}

    npt = pd.read_csv(MOD / "nested_per_type.csv")
    npt = npt[npt["type"] == "LightGBM"].set_index("outer")
    off = pd.read_csv(MOD / "outer_predictions.csv")
    off = off[off["type"] == "LightGBM"].rename(columns={"outer": "family"})
    off["is_eval"] = off["is_eval"].astype(str) == "True"
    off = off.sort_values(["wellbore", "depth_m"]).reset_index(drop=True)

    inner_rows, outer_rows, check = [], [], []
    outer_parts = []
    for o in D.families:
        cfg = cfg_from_h(npt.loc[o, "h"])
        train = [f for f in D.families if f != o]
        p_out = M.fit_predict(D, cfg, train, [o])[o]
        sub = df.iloc[D.fam_idx[o]][["wellbore", "family", "depth_m", "rop", "is_eval"]].copy()
        sub["zero_shot"] = p_out
        ref = off[off["family"] == o].set_index(["wellbore", "depth_m"])["pred_zero_shot"]
        diff = np.abs(sub.set_index(["wellbore", "depth_m"])["zero_shot"] - ref.reindex(
            pd.MultiIndex.from_frame(sub[["wellbore", "depth_m"]]))).max()
        check.append(dict(outer=o, max_abs_diff_vs_official=float(diff)))
        if diff > TOL:
            sys.exit(f"STOP: outer {o} refit differs from official predictions by {diff}")
        inner_preds = []
        for j in train:
            tr = [f for f in train if f != j]
            pj = M.fit_predict(D, cfg, tr, [j])[j]
            s = df.iloc[D.fam_idx[j]][["wellbore", "family", "depth_m", "rop", "is_eval"]].copy()
            s["zero_shot"] = pj
            inner_preds.append(s)
        inner = pd.concat(inner_preds)
        scores = {}
        for W in WINDOWS:
            fm = family_metrics(apply_rolling(inner, "zero_shot", W), ["rolling"])
            scores[W] = float(fm["rolling_MAE"].mean())
            for _, r in fm.iterrows():
                inner_rows.append(dict(outer=o, W=W, inner_family=r["family"], MAE=r["rolling_MAE"],
                                       R2=r["rolling_R2"]))
        W_o = select_window(scores)
        o_off = off[off["family"] == o].copy()
        o_off = o_off.rename(columns={"pred_zero_shot": "zero_shot", "pred_adapted": "calibrated",
                                      "pred_early_mean": "early_mean"})
        o_roll = apply_rolling(o_off, "zero_shot", W_o)
        o_roll["W"] = W_o
        outer_parts.append(o_roll)
        fm = family_metrics(o_roll, ["zero_shot", "calibrated", "early_mean", "rolling", "trailing_mean"]).iloc[0]
        outer_rows.append(dict(family=o, W=W_o, inner_macro_MAE=scores[W_o], **fm.drop("family").to_dict()))
        print(f"{o}: W={W_o} refit diff {diff:.1e}  zero-shot R2 {fm['zero_shot_R2']:.3f} -> rolling R2 "
              f"{fm['rolling_R2']:.3f} (MAE {fm['zero_shot_MAE']:.2f} -> {fm['rolling_MAE']:.2f})", flush=True)

    outer = pd.DataFrame(outer_rows)
    preds = pd.concat(outer_parts)
    pd.DataFrame(inner_rows).assign(dataset_md5=C.V3_DATASET_MD5).to_csv(OUT / "rolling_inner_scores.csv",
                                                                            index=False, lineterminator="\n")
    outer.assign(dataset_md5=C.V3_DATASET_MD5).to_csv(OUT / "rolling_nested.csv", index=False, lineterminator="\n")
    preds[["family", "wellbore", "depth_m", "rop", "zero_shot", "calibrated", "early_mean", "rolling",
           "trailing_mean", "rolling_used", "W", "is_eval"]].assign(dataset_md5=C.V3_DATASET_MD5).to_csv(
        OUT / "rolling_predictions.csv", index=False, lineterminator="\n")
    pd.DataFrame(check).to_csv(OUT / "refit_check.csv", index=False, lineterminator="\n")

    grid = []
    for W in WINDOWS:
        for G in GAPS:
            r = apply_rolling(off.rename(columns={"pred_zero_shot": "zero_shot"}), "zero_shot", W, G)
            fm = family_metrics(r, ["rolling", "trailing_mean"])
            grid.append(dict(W=W, G=G, rolling_macro_MAE=fm["rolling_MAE"].mean(),
                             rolling_macro_R2=fm["rolling_R2"].mean(),
                             rolling_n_R2_positive=int((fm["rolling_R2"] > 0).sum()),
                             trailing_macro_MAE=fm["trailing_mean_MAE"].mean(),
                             trailing_macro_R2=fm["trailing_mean_R2"].mean()))
    pd.DataFrame(grid).assign(dataset_md5=C.V3_DATASET_MD5).to_csv(OUT / "rolling_window_gap_grid.csv",
                                                                     index=False, lineterminator="\n")

    hz = []
    rt = {}  # 2026-12-01 fix: rolling vs trailing mean, per look-ahead G
    for G in GAPS:
        parts = []
        for o in D.families:
            W_o = int(outer.loc[outer["family"] == o, "W"].iloc[0])
            parts.append(apply_rolling(off[off["family"] == o].rename(columns={"pred_zero_shot": "zero_shot"}),
                                       "zero_shot", W_o, G))
        fm = family_metrics(pd.concat(parts), ["zero_shot", "rolling", "trailing_mean"])
        rt[f"G={G}"] = rolling_vs_trailing(fm)
        hz.append(dict(G=G, zero_shot_macro_R2=fm["zero_shot_R2"].mean(),
                       rolling_macro_MAE=fm["rolling_MAE"].mean(), rolling_macro_R2=fm["rolling_R2"].mean(),
                       rolling_median_R2=fm["rolling_R2"].median(),
                       rolling_n_R2_positive=int((fm["rolling_R2"] > 0).sum()),
                       trailing_macro_MAE=fm["trailing_mean_MAE"].mean(),
                       trailing_macro_R2=fm["trailing_mean_R2"].mean()))
    pd.DataFrame(hz).assign(dataset_md5=C.V3_DATASET_MD5).to_csv(OUT / "rolling_horizon.csv", index=False, lineterminator="\n")

    cfg_final = cfg_from_h(json.loads((PKG / "adaptation_config.json").read_text())["config_id"])
    lowo = []
    for f in D.families:
        pf = M.fit_predict(D, cfg_final, [x for x in D.families if x != f], [f])[f]
        s = df.iloc[D.fam_idx[f]][["wellbore", "family", "depth_m", "rop", "is_eval"]].copy()
        s["zero_shot"] = pf
        lowo.append(s)
    lowo = pd.concat(lowo)
    fin_scores = {W: float(family_metrics(apply_rolling(lowo, "zero_shot", W), ["rolling"])["rolling_MAE"].mean())
                  for W in WINDOWS}
    W_final = select_window(fin_scores)

    f4 = pd.read_csv(MOD / "f4_predictions_v3.csv").rename(columns={"actual_rop": "rop"})
    f4["wellbore"] = "15/9-F-4"
    f4["family"] = "F-4"
    f4["is_eval"] = f4["is_eval"].astype(str) == "True"
    f4r = apply_rolling(f4, "zero_shot", W_final)
    f4m = family_metrics(f4r, ["zero_shot", "adapted", "early_mean", "rolling", "trailing_mean"]).iloc[0]
    f4r[["depth_m", "rop", "zero_shot", "adapted", "early_mean", "rolling", "trailing_mean", "rolling_used",
         "is_eval"]].assign(dataset_md5=C.V3_DATASET_MD5).to_csv(OUT / "f4_rolling_predictions.csv", index=False, lineterminator="\n")

    zs = outer["zero_shot_MAE"].to_numpy()
    rl = outer["rolling_MAE"].to_numpy()
    w = wilcoxon(rl, zs)
    summary = dict(
        method="rolling bias recalibration",
        formula="rolling(d) = max(p(d) + mean(y - p) over drilled depths in [d - G - W, d - G), 0), at least 5 depths",
        windows=list(WINDOWS), gap_m=0, selection="inner LOWO, macro MAE, ties -> smaller W",
        W_per_fold={r["family"]: int(r["W"]) for _, r in outer.iterrows()},
        W_final=int(W_final), final_lowo_macro_MAE=fin_scores,
        macro=dict(
            zero_shot=dict(MAE=float(outer["zero_shot_MAE"].mean()), R2=float(outer["zero_shot_R2"].mean()),
                           R2_median=float(outer["zero_shot_R2"].median()), r=float(outer["zero_shot_r"].mean()),
                           R2_pooled=pooled_r2(preds, "zero_shot")),
            calibrated=dict(MAE=float(outer["calibrated_MAE"].mean()), R2=float(outer["calibrated_R2"].mean()),
                            R2_median=float(outer["calibrated_R2"].median()),
                            r=float(outer["calibrated_r"].mean()), R2_pooled=pooled_r2(preds, "calibrated")),
            rolling=dict(MAE=float(outer["rolling_MAE"].mean()), R2=float(outer["rolling_R2"].mean()),
                         R2_median=float(outer["rolling_R2"].median()), r=float(outer["rolling_r"].mean()),
                         R2_pooled=pooled_r2(preds, "rolling"),
                         n_R2_positive=int((outer["rolling_R2"] > 0).sum())),
            trailing_mean=dict(MAE=float(outer["trailing_mean_MAE"].mean()),
                               R2=float(outer["trailing_mean_R2"].mean()),
                               R2_median=float(outer["trailing_mean_R2"].median()),
                               r=float(outer["trailing_mean_r"].mean()),
                               R2_pooled=pooled_r2(preds, "trailing_mean"))),
        wilcoxon_rolling_vs_zero_shot_MAE=dict(statistic=float(w.statistic), p=float(w.pvalue),
                                               n_better=int((rl < zs).sum())),
        wilcoxon_rolling_vs_trailing_mean=dict(
            test="paired Wilcoxon signed-rank, exact, two-sided, per outer family (n = 8); diff = rolling - trailing",
            **rt),
        f4=dict(W=int(W_final), n_eval=int(f4m["n_eval"]),
                **{f"{c}_{k}": float(f4m[f"{c}_{k}"]) for c in ("zero_shot", "adapted", "early_mean", "rolling",
                                                                 "trailing_mean") for k in ("MAE", "R2", "r")}),
        refit_max_abs_diff=float(max(c["max_abs_diff_vs_official"] for c in check)),
        dataset_md5=C.V3_DATASET_MD5)
    (OUT / "rolling_summary.json").write_text(json.dumps(summary, indent=2), newline="\n")  # LF on every OS
    cfg = dict(method="rolling_bias", window_m=int(W_final), gap_m=0, min_rows=N_MIN,
               formula=summary["formula"], selected_by="16_rolling_recalibration_v3.py (LOWO macro MAE over "
               "windows " + ", ".join(map(str, WINDOWS)) + " m)", final_lowo_macro_MAE=fin_scores,
               dataset_md5=C.V3_DATASET_MD5)
    (PKG / "rolling_config.json").write_text(json.dumps(cfg, indent=2), newline="\n")  # MD5 in the manifest
    print(json.dumps(summary["macro"], indent=1))
    print("W_final", W_final, fin_scores)
    print("rolling vs trailing", json.dumps({g: {k: (v[k]["n_rolling_better"], round(v[k]["p"], 4)) for k in ("MAE", "R2")}
                                             for g, v in rt.items()}))
    print("F-4", json.dumps(summary["f4"], indent=1))


if __name__ == "__main__":
    main()
