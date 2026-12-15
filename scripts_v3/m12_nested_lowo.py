"""Step 2.3 + 3.1/3.2: nested LOWO over the 8 selection families (MODELLING_SPEC.md sections 3-6, 7a, 9).
Input: data_v3/base/volve_17_5_rop_base.csv only (MD5 checked first, G9); F-4 rows dropped with assertions (G8).
Outer loop: each selection family held out once. Inner loop: LOWO over the other 7 families chooses, per
model type, the hyperparameters (inner macro zero-shot MAE) and the adaptation (method, K) (inner macro
adapted MAE); the full nested estimate also lets the inner loop choose the model type. Every score is on the
evaluation rows depth_m >= d0 + 150 of each wellbore (G7). Results are saved after every outer fold and
the run resumes from the last completed fold. Writes results_v3/modelling/ (CSV + NESTED_LOWO_REPORT.md).
No final selection is made here (that is step 13).
Deviation 1 (spec section 11): fully single-threaded (thread limits below, set before numpy/sklearn are
imported; Random Forest n_jobs=1) so that the bit-identical reproducibility check holds."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import datetime as dt  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import sys
import time
import warnings

import joblib
import lightgbm
import numpy as np
import pandas as pd
import scipy
import sklearn
from lightgbm import LGBMRegressor
from scipy.stats import wilcoxon
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.dont_write_bytecode = True
import config_v3 as C  # noqa: E402

warnings.filterwarnings("ignore", message="X does not have valid feature names")

DATASET = C.DATA / "volve_17_5_rop_base.csv"
DATASET_MD5 = "1bfb27ec4550804532eef8e333d7aa99"
SPEC = C.ROOT / "MODELLING_SPEC.md"
SPEC_MD5 = "74a245e36a495d7aa5235bb415ff6263"  # frozen spec da46879d... + deviation 1 appended (section 11)
OUT = C.ROOT / "results_v3" / "modelling"
CKPT = OUT / "checkpoint"
FEATURES = ["depth_m", "wob", "rpm", "torque", "spp", "flow", "mud_density"]
TARGET = "rop"
SEED = 42
KS = (30, 60, 100, 150)
EVAL_FROM = 150
METHODS = ("bias", "linear")  # selectable, in tie order (bias first)
B_CLIP = (0.5, 1.5)
N_MIN_ADAPT, N_MIN_SLOPE, N_MIN_EVAL = 5, 10, 50
TIE = 1e-9

# model types in tie order (simpler first) and their pre-declared grids (spec section 3)
GRIDS = [
    ("Dummy", [{}]),
    ("Ridge", [{"alpha": a} for a in (0.1, 1, 10, 100)]),
    ("Random Forest", [{"max_depth": d, "min_samples_leaf": m} for d in (None, 10, 20) for m in (1, 5, 20)]),
    ("LightGBM", [{"num_leaves": n, "learning_rate": r, "min_child_samples": m}
                  for n in (15, 31, 63) for r in (0.03, 0.1) for m in (20, 50)]),
]
TYPES = [t for t, _ in GRIDS]
CONFIGS = [(t, p) for t, grid in GRIDS for p in grid]


def cfg_id(t, p):
    return t + ("" if not p else " | " + ", ".join(f"{k}={v}" for k, v in p.items()))


CFG_IDS = [cfg_id(t, p) for t, p in CONFIGS]


def estimator(t, p):
    if t == "Dummy":
        return DummyRegressor(strategy="mean")
    if t == "Ridge":
        return Ridge(**p)
    if t == "Random Forest":
        return RandomForestRegressor(n_estimators=500, random_state=SEED, n_jobs=1, **p)  # deviation 1
    if t == "LightGBM":
        return LGBMRegressor(n_estimators=500, random_state=SEED, n_jobs=1, deterministic=True,
                             force_row_wise=True, verbose=-1, **p)
    raise ValueError(t)


def pipeline(t, p):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator(t, p)).set_output(
        transform="pandas")


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def arr_md5(a):
    return hashlib.md5(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes()).hexdigest()


VERSIONS = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scikit-learn": sklearn.__version__, "scipy": scipy.__version__, "joblib": joblib.__version__,
            "lightgbm": lightgbm.__version__}
SPEC_VERSIONS = {"python": "3.13.7", "numpy": "2.4.4", "pandas": "3.0.3", "scikit-learn": "1.9.0",
                 "scipy": "1.18.0", "joblib": "1.5.3", "lightgbm": "4.6.0"}


# ------------------------------------------------------------------ data
def load():
    if md5(DATASET) != DATASET_MD5:
        sys.exit(f"STOP (G9): {DATASET.name} MD5 {md5(DATASET)} != {DATASET_MD5}")
    if md5(SPEC) != SPEC_MD5:
        sys.exit(f"STOP: MODELLING_SPEC.md MD5 {md5(SPEC)} != frozen {SPEC_MD5}")
    df = pd.read_csv(DATASET)
    df["locked_test"] = df["locked_test"].astype(str) == "True"
    n_all = len(df)
    df = df[~df["locked_test"]].reset_index(drop=True)  # G8: F-4 never enters Sprint 2
    assert C.LOCKED_FAMILY not in set(df["family"]) and "15/9-F-4" not in set(df["wellbore"])
    assert not df["locked_test"].any()
    assert list(df.sort_values(["wellbore", "depth_m"]).index) == list(df.index), "dataset not sorted"
    return df, n_all


class Data:
    def __init__(self, df):
        self.df = df
        self.X = df[FEATURES]
        self.y = df[TARGET].to_numpy(float)
        self.families = list(dict.fromkeys(df["family"]))  # file order: F-1, F-7, F-9, ...
        assert len(self.families) == 8, self.families
        self.fam_idx = {f: np.where(df["family"].to_numpy() == f)[0] for f in self.families}
        # per family: wellbores with positions relative to the family's index array
        self.wbs = {}
        self.eval_rel, self.early_rel = {}, {}
        for f in self.families:
            idx = self.fam_idx[f]
            sub = df.iloc[idx]
            wl = []
            ev = np.zeros(len(idx), bool)
            early = {k: np.zeros(len(idx), bool) for k in KS}
            for wb in dict.fromkeys(sub["wellbore"]):
                rel = np.where(sub["wellbore"].to_numpy() == wb)[0]
                d = sub["depth_m"].to_numpy()[rel]
                d0 = d.min()
                e = d >= d0 + EVAL_FROM
                if e.sum() < N_MIN_EVAL:
                    sys.exit(f"STOP: {wb} has {e.sum()} evaluation rows (< {N_MIN_EVAL})")
                ev[rel[e]] = True
                for k in KS:
                    early[k][rel[d < d0 + k]] = True
                wl.append(dict(wellbore=wb, rel=rel, d0=float(d0), n_eval=int(e.sum()),
                               n_early={k: int((d < d0 + k).sum()) for k in KS}))
            self.wbs[f] = wl
            self.eval_rel[f] = ev
            self.early_rel[f] = early


# ------------------------------------------------------------------ metrics and adaptation
def metrics(y, p):
    err = y - p
    sst = float(((y - y.mean()) ** 2).sum())
    return dict(MAE=float(np.abs(err).mean()), RMSE=float(np.sqrt((err ** 2).mean())),
                R2=float(1 - (err ** 2).sum() / sst) if sst > 0 else float("nan"),
                WMAPE=float(100 * np.abs(err).sum() / np.abs(y).sum()))


def adapt_wellbore(y, p, early, method):
    """Spec section 6. Returns (adapted predictions for all rows of the wellbore, info)."""
    n = int(early.sum())
    info = dict(n_early=n, flag="")
    if n < N_MIN_ADAPT:
        info["flag"] = f"n_early<{N_MIN_ADAPT}: no adaptation"
        return p.copy(), info
    ye, pe = y[early], p[early]
    if method == "bias":
        delta = float(np.mean(ye - pe))
        info["delta"] = delta
        return p + delta, info
    if method == "linear":
        vp = float(np.var(pe))
        if n < N_MIN_SLOPE or vp == 0:
            b = 1.0
            info["flag"] = f"n_early<{N_MIN_SLOPE} or var=0: b=1"
        else:
            b = float(np.mean((pe - pe.mean()) * (ye - ye.mean())) / vp)
        b = float(np.clip(b, *B_CLIP))
        a = float(ye.mean() - b * pe.mean())
        info.update(a=a, b=b)
        return a + b * p, info
    if method == "early_mean":
        m = float(ye.mean())
        info["early_mean"] = m
        return np.full_like(p, m), info
    raise ValueError(method)


def adapt_family(D, f, p, method, k):
    """Adapt every wellbore of family f (its own d0 and early segment); returns predictions for the family."""
    y = D.y[D.fam_idx[f]]
    out = p.copy()
    infos = []
    for w in D.wbs[f]:
        r = w["rel"]
        early = D.early_rel[f][k][r]
        out[r], info = adapt_wellbore(y[r], p[r], early, method)
        infos.append(dict(wellbore=w["wellbore"], **info))
    return out, infos


def fam_eval(D, f, p):
    ev = D.eval_rel[f]
    return metrics(D.y[D.fam_idx[f]][ev], p[ev])


def wb_eval(D, f, p):
    y = D.y[D.fam_idx[f]]
    res = {}
    for w in D.wbs[f]:
        r = w["rel"][D.eval_rel[f][w["rel"]]]
        res[w["wellbore"]] = metrics(y[r], p[r])
    return res


def argmin_first(items):
    """items: [(key, score)] in tie order -> first key within TIE of the minimum."""
    best = min(s for _, s in items)
    return next(k for k, s in items if s < best + TIE)


# ------------------------------------------------------------------ fits
def fit_predict(D, cfg, train_fams, pred_fams):
    tr = np.concatenate([D.fam_idx[f] for f in D.families if f in train_fams])
    model = pipeline(*cfg).fit(D.X.iloc[tr], D.y[tr])
    return {f: model.predict(D.X.iloc[D.fam_idx[f]]) for f in pred_fams}


def pair_path(a, b):
    a, b = sorted((a, b))
    return CKPT / f"pair_{a}__{b}.joblib"


def atomic_dump(obj, path):
    tmp = path.with_suffix(".tmp")
    joblib.dump(obj, tmp)
    os.replace(tmp, path)


def pair_predictions(D, o, j, use_cache=True):
    """All 26 configurations fitted on S \\ {o, j}; predictions for both o and j (shared by both folds)."""
    p = pair_path(o, j)
    if use_cache and p.exists():
        return joblib.load(p)
    train = [f for f in D.families if f not in (o, j)]
    assert o not in train and j not in train
    res = {cid: fit_predict(D, cfg, train, (o, j)) for cid, cfg in zip(CFG_IDS, CONFIGS)}
    if use_cache:
        atomic_dump(res, p)
    return res


# ------------------------------------------------------------------ one outer fold
def run_fold(D, o, use_cache=True):
    I = [f for f in D.families if f != o]
    inner = {cid: {} for cid in CFG_IDS}
    for j in I:
        pp = pair_predictions(D, o, j, use_cache)
        for cid in CFG_IDS:
            inner[cid][j] = pp[cid][j]  # model trained on S \ {o, j}: never saw o
    rec_inner = []
    macro = {}
    for cid, (t, _) in zip(CFG_IDS, CONFIGS):
        maes = []
        for j in I:
            m = fam_eval(D, j, inner[cid][j])["MAE"]
            maes.append(m)
            rec_inner.append(dict(outer=o, type=t, config=cid, inner_family=j, zero_shot_MAE=m))
        macro[cid] = float(np.mean(maes))
    h = {t: argmin_first([(cid, macro[cid]) for cid, (tt, _) in zip(CFG_IDS, CONFIGS) if tt == t]) for t in TYPES}
    rec_adapt = []
    A, A_score = {}, {}
    for t in TYPES:
        items = []
        for k in KS:
            for m in METHODS:
                maes = []
                for j in I:
                    pa, _ = adapt_family(D, j, inner[h[t]][j], m, k)
                    mae = fam_eval(D, j, pa)["MAE"]
                    maes.append(mae)
                    rec_adapt.append(dict(outer=o, type=t, config=h[t], method=m, K=k, inner_family=j,
                                          adapted_MAE=mae))
                items.append(((m, k), float(np.mean(maes))))
        A[t] = argmin_first(items)
        A_score[t] = dict(items)[A[t]]
    T_o = argmin_first([(t, macro[h[t]]) for t in TYPES])
    # outer scoring: refit h_T on all 7 inner families, predict o once
    outer_pred, rec_type, rec_grid, rec_rows = {}, [], [], []
    idx_o = D.fam_idx[o]
    for t in TYPES:
        cfg = CONFIGS[CFG_IDS.index(h[t])]
        p = fit_predict(D, cfg, I, (o,))[o]
        outer_pred[t] = p
        m_, k_ = A[t]
        pa, info_a = adapt_family(D, o, p, m_, k_)
        pe, info_e = adapt_family(D, o, p, "early_mean", k_)
        ev = D.eval_rel[o]
        assert ev.sum() == sum(w["n_eval"] for w in D.wbs[o])
        zs, ad, em = fam_eval(D, o, p), fam_eval(D, o, pa), fam_eval(D, o, pe)
        rec_type.append(dict(outer=o, type=t, h=h[t], inner_macro_zero_shot_MAE=macro[h[t]], A_method=m_,
                             A_K=k_, inner_macro_adapted_MAE=A_score[t], n_eval=int(ev.sum()),
                             n_early_A=sum(i["n_early"] for i in info_a),
                             adapt_params="; ".join(f"{i['wellbore']}: " + ", ".join(
                                 f"{kk}={i[kk]:.4g}" for kk in ("delta", "a", "b") if kk in i) +
                                 (f" [{i['flag']}]" if i["flag"] else "") for i in info_a),
                             is_full_nested_choice=(t == T_o),
                             **{f"zero_shot_{k}": v for k, v in zs.items()},
                             **{f"adapted_{k}": v for k, v in ad.items()},
                             **{f"early_mean_{k}": v for k, v in em.items()}))
        # 7a grid on the outer family: every method x K, family and wellbore level
        zs_wb = wb_eval(D, o, p)
        for k in KS:
            for m in METHODS + ("early_mean",):
                pg, infos = adapt_family(D, o, p, m, k)
                g_f = fam_eval(D, o, pg)
                rec_grid.append(dict(outer=o, type=t, method=m, K=k, level="family", unit=o,
                                     zero_shot_MAE=zs["MAE"], adapted_MAE=g_f["MAE"],
                                     flags="; ".join(i["flag"] for i in infos if i["flag"])))
                for wb, g in wb_eval(D, o, pg).items():
                    rec_grid.append(dict(outer=o, type=t, method=m, K=k, level="wellbore", unit=wb,
                                         zero_shot_MAE=zs_wb[wb]["MAE"], adapted_MAE=g["MAE"], flags=""))
        sub = D.df.iloc[idx_o]
        rec_rows.append(pd.DataFrame(dict(outer=o, type=t, wellbore=sub["wellbore"].to_numpy(),
                                          depth_m=sub["depth_m"].to_numpy(), rop=D.y[idx_o],
                                          pred_zero_shot=p, pred_adapted=pa, pred_early_mean=pe,
                                          A_method=m_, A_K=k_, is_eval=D.eval_rel[o],
                                          is_early_A=D.early_rel[o][k_])))
    full = next(r for r in rec_type if r["type"] == T_o)
    fp = {"inner": {cid: {j: arr_md5(inner[cid][j]) for j in I} for cid in CFG_IDS},
          "outer": {t: arr_md5(outer_pred[t]) for t in TYPES}}
    return dict(outer=o, inner=rec_inner, adapt=rec_adapt, per_type=rec_type, grid=rec_grid,
                rows=pd.concat(rec_rows, ignore_index=True), full=dict(full), T_o=T_o, h=h, A=A,
                fingerprint=fp)


# ------------------------------------------------------------------ timing
def time_estimate(D, done_folds):
    o, j = D.families[0], D.families[1]
    train = [f for f in D.families if f not in (o, j)]
    t_type = {}
    for t, grid in GRIDS:
        t0 = time.perf_counter()
        fit_predict(D, (t, grid[0]), train, (j,))
        t_type[t] = time.perf_counter() - t0
    n_cfg = {t: len(g) for t, g in GRIDS}
    per_pair = sum(t_type[t] * n_cfg[t] for t in TYPES)
    pairs_left = sum(1 for a in range(8) for b in range(a + 1, 8)
                     if not pair_path(D.families[a], D.families[b]).exists())
    outer_left = (8 - len(done_folds)) * sum(t_type.values())
    repro = 7 * per_pair + sum(t_type.values())
    total = pairs_left * per_pair + outer_left + repro
    print("Timing of one inner fit per model type (first configuration, train = S minus "
          f"{{{o}, {j}}}): " + ", ".join(f"{t} {s:.2f} s" for t, s in t_type.items()))
    print(f"Estimated runtime: {pairs_left} inner pair fits x {per_pair:.0f} s + outer fits {outer_left:.0f} s "
          f"+ reproducibility check {repro:.0f} s = {total / 60:.1f} min")
    return dict(per_fit_s=t_type, estimate_min=total / 60, pairs_left=pairs_left)


# ------------------------------------------------------------------ main
def main():
    t_start = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    df, n_all = load()
    D = Data(df)
    print(f"Dataset MD5 {DATASET_MD5} OK; spec MD5 {SPEC_MD5} OK; {n_all} rows, {n_all - len(df)} F-4 rows "
          f"dropped; {len(df)} selection rows, families {D.families}")
    mism = {k: (v, SPEC_VERSIONS[k]) for k, v in VERSIONS.items() if v != SPEC_VERSIONS[k]}
    if mism:
        print("NOTE library versions differ from the spec (logged):", mism)
    done = [f for f in D.families if (CKPT / f"fold_{f}.joblib").exists()]
    if done:
        print("Resuming: completed outer folds", done)
    timing = time_estimate(D, done)
    folds = {}
    for o in D.families:
        p = CKPT / f"fold_{o}.joblib"
        if p.exists():
            folds[o] = joblib.load(p)
            continue
        t0 = time.time()
        folds[o] = run_fold(D, o)
        atomic_dump(folds[o], p)
        print(f"outer fold {o} done in {time.time() - t0:.0f} s; T(o) = {folds[o]['T_o']}", flush=True)
    # reproducibility: outer fold 1 anew (no cache), compare fingerprints
    t0 = time.time()
    o1 = D.families[0]
    rerun = run_fold(D, o1, use_cache=False)
    repro_ok = rerun["fingerprint"] == folds[o1]["fingerprint"]
    repro = dict(fold=o1, identical=repro_ok, seconds=time.time() - t0,
                 n_arrays=sum(len(v) for v in rerun["fingerprint"]["inner"].values()) + len(TYPES))
    print(f"Reproducibility check (outer fold {o1} recomputed without cache): "
          f"{'IDENTICAL' if repro_ok else 'DIFFERENT'}")
    if not repro_ok:
        sys.exit("STOP: reproducibility check failed")
    runtime = time.time() - t_start
    write_outputs(D, folds, timing, repro, runtime, n_all)


# ------------------------------------------------------------------ outputs
def save_csv(df, name):
    df = df.copy()
    df["dataset_md5"] = DATASET_MD5
    df.to_csv(OUT / name, index=False, lineterminator="\n")


def fmt(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def write_outputs(D, folds, timing, repro, runtime, n_all):
    fams = D.families
    inner = pd.DataFrame([r for f in fams for r in folds[f]["inner"]])
    adapt = pd.DataFrame([r for f in fams for r in folds[f]["adapt"]])
    per_type = pd.DataFrame([r for f in fams for r in folds[f]["per_type"]])
    full = pd.DataFrame([folds[f]["full"] for f in fams])
    grid = pd.DataFrame([r for f in fams for r in folds[f]["grid"]])
    rows = pd.concat([folds[f]["rows"] for f in fams], ignore_index=True)
    save_csv(inner, "nested_inner_scores.csv")
    save_csv(adapt, "nested_inner_adaptation.csv")
    save_csv(per_type, "nested_per_type.csv")
    save_csv(full, "nested_full.csv")
    save_csv(grid, "nested_outer_adaptation_grid.csv")
    save_csv(rows, "outer_predictions.csv")
    meta = dict(dataset_md5=DATASET_MD5, spec_md5=SPEC_MD5, versions=VERSIONS, spec_versions=SPEC_VERSIONS,
                runtime_s=runtime, timing=timing, reproducibility=repro,
                written=dt.datetime.now().isoformat(timespec="seconds"),
                files={n: md5(OUT / n) for n in ("nested_inner_scores.csv", "nested_inner_adaptation.csv",
                                                 "nested_per_type.csv", "nested_full.csv",
                                                 "nested_outer_adaptation_grid.csv", "outer_predictions.csv")})
    (OUT / "nested_run.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    write_report(D, folds, per_type, full, grid, meta, n_all)


def write_report(D, folds, per_type, full, grid, meta, n_all):
    fams = D.families
    L = []
    w = L.append
    w("# NESTED LOWO REPORT - steps 2.3 and 3.1/3.2 (nested part)\n")
    w(f"Generated by `scripts_v3/m12_nested_lowo.py` on {meta['written']}. Spec `MODELLING_SPEC.md` (frozen, MD5 "
      f"`{SPEC_MD5}`). Dataset `data_v3/base/volve_17_5_rop_base.csv`, MD5 `{DATASET_MD5}` (checked first): "
      f"{n_all} rows, {n_all - len(D.df)} F-4 rows dropped with assertions (G8), {len(D.df)} rows of the 8 "
      f"selection families. **No final selection is made here** (step 13).\n")
    w("Every MAE/RMSE/R2/WMAPE is on the evaluation rows `depth_m >= d0 + 150` of each wellbore (identical "
      "rows for zero-shot, adapted and early-mean, G7); per family = pooled evaluation rows of its wellbores; "
      "macro = unweighted mean over the 8 outer families. MAE, RMSE in m/h; WMAPE in %.\n")
    w("Evaluation rows per wellbore: " + "; ".join(
        f"{w_['wellbore'].replace('15/9-', '')} {w_['n_eval']} (d0 {w_['d0']:g} m; early rows K=30/60/100/150: "
        + "/".join(str(w_['n_early'][k]) for k in KS) + ")" for f in fams for w_ in D.wbs[f]) + ".\n")

    w("## 1. Choices of the inner loop per outer fold\n")
    w("h_T = hyperparameters of type T with the lowest inner macro zero-shot MAE; A_T = (method, K) with the "
      "lowest inner macro adapted MAE for h_T; T(o) = type with the lowest inner macro zero-shot MAE "
      "(full nested). Inner macro MAE in brackets.\n")
    w("| Outer family | " + " | ".join(f"{t}: h_T [inner MAE] / A_T [inner MAE]" for t in TYPES) + " | T(o) |")
    w("|---|" + "---|" * len(TYPES) + "---|")
    for f in fams:
        cells = []
        for t in TYPES:
            r = per_type[(per_type.outer == f) & (per_type.type == t)].iloc[0]
            hh = r["h"].split(" | ")[1] if " | " in r["h"] else "-"
            cells.append(f"{hh} [{r['inner_macro_zero_shot_MAE']:.2f}] / {r['A_method']} K={r['A_K']} "
                         f"[{r['inner_macro_adapted_MAE']:.2f}]")
        w(f"| {f} | " + " | ".join(cells) + f" | **{folds[f]['T_o']}** |")
    w("")

    w("## 2. Per-type nested results (outer families)\n")
    w("Per model type T: in each outer fold the inner loop chose h_T and A_T; the model was refitted on the 7 "
      "inner families and scored once on the outer family. Early-mean = mean ROP of the early segment with "
      "A_T's K (reference only). These macro values are the input of the PLAN 2.4 rule in step 13 (not "
      "applied here).\n")
    for t in TYPES:
        sub = per_type[per_type.type == t].set_index("outer").loc[fams]
        w(f"### {t}\n")
        w("| Family | n eval | ZS MAE | ZS RMSE | ZS R2 | ZS WMAPE | AD MAE | AD RMSE | AD R2 | AD WMAPE | EM MAE | "
          "EM RMSE | EM R2 | EM WMAPE | A_T |")
        w("|---|" + "---|" * 14)
        for f, r in sub.iterrows():
            w(f"| {f} | {r['n_eval']} | " + " | ".join(
                fmt(r[f"{v}_{m}"]) for v in ("zero_shot", "adapted", "early_mean")
                for m in ("MAE", "RMSE", "R2", "WMAPE")) + f" | {r['A_method']} K={r['A_K']} |")
        w(f"| **macro** | | " + " | ".join(
            f"**{fmt(sub[f'{v}_{m}'].mean())}**" for v in ("zero_shot", "adapted", "early_mean")
            for m in ("MAE", "RMSE", "R2", "WMAPE")) + " | |")
        w("")
    w("Per-type macro summary (8 outer families):\n")
    w("| Model type | Zero-shot macro MAE | Adapted macro MAE | Early-mean macro MAE | Zero-shot macro R2 |")
    w("|---|---|---|---|---|")
    for t in TYPES:
        sub = per_type[per_type.type == t]
        w(f"| {t} | {sub['zero_shot_MAE'].mean():.3f} | {sub['adapted_MAE'].mean():.3f} | "
          f"{sub['early_mean_MAE'].mean():.3f} | {sub['zero_shot_R2'].mean():.3f} |")
    w("")

    w("## 3. Full nested result (headline: the inner loop chooses type, hyperparameters and adaptation)\n")
    w("| Outer family | T(o) | h | A | n eval | ZS MAE | AD MAE | EM MAE | ZS RMSE | AD RMSE | ZS R2 | AD R2 | "
      "ZS WMAPE | AD WMAPE |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for _, r in full.iterrows():
        w(f"| {r['outer']} | {r['type']} | {r['h'].split(' | ')[1] if ' | ' in r['h'] else '-'} | "
          f"{r['A_method']} K={r['A_K']} | {r['n_eval']} | {r['zero_shot_MAE']:.2f} | {r['adapted_MAE']:.2f} | "
          f"{r['early_mean_MAE']:.2f} | {r['zero_shot_RMSE']:.2f} | {r['adapted_RMSE']:.2f} | "
          f"{r['zero_shot_R2']:.2f} | {r['adapted_R2']:.2f} | {r['zero_shot_WMAPE']:.1f} | {r['adapted_WMAPE']:.1f} |")
    mz, ma, me = full["zero_shot_MAE"].mean(), full["adapted_MAE"].mean(), full["early_mean_MAE"].mean()
    w(f"| **macro** | | | | | **{mz:.2f}** | **{ma:.2f}** | **{me:.2f}** | {full['zero_shot_RMSE'].mean():.2f} | "
      f"{full['adapted_RMSE'].mean():.2f} | {full['zero_shot_R2'].mean():.2f} | {full['adapted_R2'].mean():.2f} | "
      f"{full['zero_shot_WMAPE'].mean():.1f} | {full['adapted_WMAPE'].mean():.1f} |")
    w("")
    w(f"**Headline (full nested, 8 outer families, evaluation rows): zero-shot macro MAE {mz:.2f} m/h; adapted "
      f"(fold-chosen method and K) {ma:.2f} m/h ({ma - mz:+.2f}); early-mean reference {me:.2f} m/h.**\n")

    w("## 4. Pre-registered adaptation comparison, full nested (spec 7a; report only, never used to choose)\n")
    w("Built from the outer predictions of T(o) with h_T(o) in each fold. Difference = adapted - zero-shot "
      "(m/h; negative = adaptation better). Wilcoxon signed-rank on the 8 paired per-family MAEs, two-sided, "
      "alpha 0.05: **exploratory** (n = 8, no correction for the 8 (method, K) variants).\n")
    fam_rows = []
    for f in fams:
        T_o = folds[f]["T_o"]
        g = grid[(grid.outer == f) & (grid.type == T_o)]
        fam_rows.append((f, T_o, g))

    def comparison(sel_fn, title):
        w(f"**{title}**\n")
        w("| Unit | Zero-shot MAE | Adapted MAE | Difference | % change |")
        w("|---|---|---|---|---|")
        zs_f, ad_f = [], []
        for f, T_o, g in fam_rows:
            m, k = sel_fn(f)
            gg = g[(g.method == m) & (g.K == k)]
            fr = gg[gg.level == "family"].iloc[0]
            zs_f.append(fr["zero_shot_MAE"])
            ad_f.append(fr["adapted_MAE"])
            d = fr["adapted_MAE"] - fr["zero_shot_MAE"]
            w(f"| **{f}** ({m}, K={k}) | {fr['zero_shot_MAE']:.2f} | {fr['adapted_MAE']:.2f} | {d:+.2f} | "
              f"{100 * d / fr['zero_shot_MAE']:+.1f} % |")
            for _, wr in gg[gg.level == "wellbore"].iterrows():
                if len(gg[gg.level == "wellbore"]) > 1:
                    dd = wr["adapted_MAE"] - wr["zero_shot_MAE"]
                    w(f"| &nbsp;&nbsp;{wr['unit']} | {wr['zero_shot_MAE']:.2f} | {wr['adapted_MAE']:.2f} | "
                      f"{dd:+.2f} | {100 * dd / wr['zero_shot_MAE']:+.1f} % |")
        zs_f, ad_f = np.array(zs_f), np.array(ad_f)
        d = ad_f - zs_f
        try:
            pval = wilcoxon(ad_f, zs_f, alternative="two-sided").pvalue if np.any(d != 0) else float("nan")
        except ValueError:
            pval = float("nan")
        w(f"| **macro** | {zs_f.mean():.2f} | {ad_f.mean():.2f} | {d.mean():+.2f} | "
          f"{100 * d.mean() / zs_f.mean():+.1f} % |")
        w(f"\nFamilies improved / worse / equal: {int((d < 0).sum())} / {int((d > 0).sum())} / "
          f"{int((d == 0).sum())}; Wilcoxon p = {fmt(pval, 3)} (exploratory).\n")
        return dict(zs=zs_f.mean(), ad=ad_f.mean(), imp=int((d < 0).sum()), worse=int((d > 0).sum()), p=pval)

    comparison(lambda f: folds[f]["A"][folds[f]["T_o"]], "Fold-chosen adaptation A_T(o) (as in the headline)")
    summ = []
    for k in KS:
        for m in METHODS:
            summ.append(((m, k), comparison(lambda f, m=m, k=k: (m, k), f"Method {m}, K = {k} m (all folds)")))
    w("Summary of the fixed (method, K) variants, full nested:\n")
    w("| Method | K (m) | Zero-shot macro MAE | Adapted macro MAE | Difference | Improved / worse families | "
      "Wilcoxon p (exploratory) |")
    w("|---|---|---|---|---|---|---|")
    for (m, k), s in summ:
        w(f"| {m} | {k} | {s['zs']:.2f} | {s['ad']:.2f} | {s['ad'] - s['zs']:+.2f} | {s['imp']} / {s['worse']} | "
          f"{fmt(s['p'], 3)} |")
    em = {k: np.mean([g[(g.method == "early_mean") & (g.K == k) & (g.level == "family")]["adapted_MAE"].iloc[0]
                      for _, _, g in fam_rows]) for k in KS}
    w("\nEarly-mean reference (full nested, macro MAE): " + ", ".join(f"K={k}: {v:.2f}" for k, v in em.items()) +
      ".\n")
    flags = grid[grid["flags"].fillna("") != ""]
    w("Adaptation flags (too few early rows, spec section 6): " +
      ("none" if flags.empty else f"{len(flags)} cases: " + "; ".join(
          sorted(set(flags["flags"]))[:5])) + ".\n")

    w("## 5. Reproducibility, runtime, versions\n")
    rp = meta["reproducibility"]
    w(f"- Reproducibility check (spec section 9): outer fold {rp['fold']} recomputed anew without the "
      f"cache; MD5 of all {rp['n_arrays']} prediction arrays (182 inner, 4 outer) compared with the first run: "
      f"**{'IDENTICAL' if rp['identical'] else 'DIFFERENT'}** ({rp['seconds']:.0f} s).")
    w("- Deviation 1 (spec section 11, logged before any result was seen): the first run failed this check "
      "only through the multi-threaded Random Forest (max |difference| 2.8e-14 m/h, every inner choice "
      "identical); this run is fully single-threaded (RF n_jobs=1; OMP/OPENBLAS/MKL threads = 1). The first "
      "run's checkpoints are kept unreported as deviation-1 evidence (`evidence_deviation1/`).")
    tm = meta["timing"]
    w(f"- Runtime: {meta['runtime_s'] / 60:.1f} min in this run (estimate before the run "
      f"{tm['estimate_min']:.1f} min; one-fit timing " +
      ", ".join(f"{t} {s:.2f} s" for t, s in tm["per_fit_s"].items()) + ").")
    w("- Inner fits with identical training sets (S minus {o, j}) are computed once and reused by folds o and j "
      "(spec section 9); 28 x 26 = 728 inner fits + 32 outer fits.")
    w("- Library versions: " + ", ".join(f"{k} {v}" for k, v in meta["versions"].items()) +
      (" (as in the spec)" if meta["versions"] == meta["spec_versions"] else " (DIFFER from the spec)") + ".")
    w("- Output files (MD5): " + "; ".join(f"`{k}` `{v}`" for k, v in meta["files"].items()) +
      ". Every CSV carries the column `dataset_md5`.")
    (OUT / "NESTED_LOWO_REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT / "NESTED_LOWO_REPORT.md")


if __name__ == "__main__":
    main()
