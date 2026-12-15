"""Unit tests of the ROP prediction app, package, frozen files and guards: MD5 checks, versions, banned words, no
training call, the history database setting, the validation snapshot, the frozen rolling outputs (UT-01, UT-02,
UT-03, UT-20, UT-21, UT-27, UT-35, UT-36, UT-57).

Shared set-up (temporary history database, the package, ev) in helpers.py, imported first.
Run from the project folder:  python -B -m unittest discover -s app/tests -v"""
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

import helpers  # first: temporary history database and sys.path, before any app module is imported
from helpers import APP, PROJECT, DATASET, REAL_DB, REAL_DB_BEFORE, _db_state, ev
from core import adaptation, explain, history, loading, texts

PKG = None


def setUpModule():
    global PKG
    PKG = helpers.module_setup()


def tearDownModule():
    helpers.module_teardown(__name__)


class CoreTests(helpers.Helpers, unittest.TestCase):
    # ---------------------------------------------------------------- package
    def test_ut01_md5_check(self):
        found = loading.verify_package()
        man = loading.load_manifest()
        self.assertEqual(found, man["package_files"])
        demo = loading.verify_demo()
        ev("UT-01", "; ".join(f"{k} {v}" for k, v in found.items()) + f"; f4_demo.csv {demo} = manifest")

    def test_ut02_md5_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            for f in loading.PACKAGE_DIR.iterdir():
                shutil.copy2(f, tmp)
            target = Path(tmp) / "training_ranges_v3.json"
            b = bytearray(target.read_bytes())
            b[-2] = ord(" ") if b[-2] != ord(" ") else ord("\t")
            target.write_bytes(bytes(b))
            with self.assertRaises(loading.PackageError) as cm:
                loading.verify_package(tmp)
            e = cm.exception
            self.assertEqual(e.file, "training_ranges_v3.json")
            self.assertEqual(e.expected, "5a18d4531d898026aaca62b00d3e1819")
            self.assertNotEqual(e.found, e.expected)
            self.assertIn(e.expected, str(e))
            self.assertIn(e.found, str(e))
            with self.assertRaises(loading.PackageError):
                loading.load_package(tmp)  # the loader (the only way to the model) refuses too
        ev("UT-02", f"one byte changed in a temp copy -> PackageError: {e}")

    def test_ut03_versions(self):
        loading.check_versions(PKG.config)
        bad = json.loads(json.dumps(PKG.config))
        bad["versions"]["lightgbm"] = "0.0.0"
        with self.assertRaises(loading.VersionError):
            loading.check_versions(bad)
        ev("UT-03", "installed = frozen: " + ", ".join(f"{k} {PKG.config['versions'][k]}"
                                                     for k in loading.VERSION_PACKAGES)
           + "; changed frozen version -> VersionError")

    def test_ut35_validation_snapshot_equals_sources(self):
        """Every number of app/static/validation_snapshot.json equals the frozen source files
        (read here directly, read-only), and the snapshot passes its manifest MD5 check."""
        snap = loading.verify_snapshot()
        mod = PROJECT / "results_v3" / "modelling"
        full = pd.read_csv(mod / "nested_full.csv")
        f4 = json.loads((mod / "f4_locked_test_v3.json").read_text(encoding="utf-8"))
        per_type = pd.read_csv(mod / "nested_per_type.csv")
        for s in ("zero_shot", "adapted", "early_mean"):
            self.assertEqual(snap["macro"][s], float(full[f"{s}_MAE"].mean()))
            self.assertEqual([r[s] for r in snap["families"]], full[f"{s}_MAE"].astype(float).tolist())
            self.assertEqual(snap["f4"][s], f4[s]["MAE"])
        self.assertEqual([r["family"] for r in snap["families"]], full["outer"].tolist())
        self.assertEqual([f"{snap['macro'][s]:.2f}" for s in ("zero_shot", "adapted", "early_mean")],
                         ["9.48", "12.70", "11.94"])
        ridge = per_type[per_type["type"] == "Ridge"]["zero_shot_MAE"]
        self.assertEqual(snap["per_type"]["Ridge"], float(ridge.mean()))
        self.assertEqual((f"{snap['per_type']['Ridge']:.2f}", f"{snap['per_type']['LightGBM']:.2f}"), ("9.76", "9.59"))
        self.assertEqual(snap["calibration_helped"], {"n": int((full["adapted_MAE"] < full["zero_shot_MAE"]).sum()),
                                                      "of": 8})
        self.assertEqual(snap["calibration_helped"]["n"], 2)
        report = (mod / "NESTED_LOWO_REPORT_v3.md").read_text(encoding="utf-8")
        self.assertIn(f"Families improved / worse / equal: 2 / 6 / 0; Wilcoxon p = {snap['wilcoxon']['p']:.3f}",
                      report.split("**Fold-chosen adaptation A_T(o) (as in the headline)**", 1)[1][:2000])
        self.assertEqual(snap["wilcoxon"]["p"], 0.109)
        cov = f4["coverage_any"]
        self.assertEqual(snap["f4"]["inside"], {"n": cov["n_eval_inside"], "mae": cov["mae_zs_inside"]})
        self.assertEqual(snap["f4"]["outside"], {"n": cov["n_eval_outside"], "mae": cov["mae_zs_outside"]})
        self.assertEqual((snap["f4"]["inside"]["n"], snap["f4"]["outside"]["n"]), (359, 465))
        self.assertEqual((f"{snap['f4']['inside']['mae']:.2f}", f"{snap['f4']['outside']['mae']:.2f}"),
                         ("17.18", "60.58"))
        self.assertEqual((snap["f4"]["a"], snap["f4"]["b"], snap["f4"]["b_fitted"]),
                         (f4["linear_params"]["a"], f4["linear_params"]["b_after_clip"],
                          f4["linear_params"]["b_before_clip"]))
        for rel, m in snap["sources"].items():
            self.assertEqual(loading.md5(PROJECT / rel), m, rel)
        # contributions: recomputed on the 8979 training rows with the frozen model
        d = pd.read_csv(DATASET)
        d = d[d["locked_test"].astype(str) != "True"]
        c = explain.contributions(PKG.model, d[PKG.features].astype(float), PKG.features)
        mean_abs = c.drop(columns="expected_value").abs().mean()
        self.assertEqual(snap["contributions"]["rows"], 8979)
        self.assertEqual(snap["contributions"]["mean_abs"], {f: float(mean_abs[f]) for f in PKG.features})
        ev("UT-35", f"snapshot MD5 ok; macro 9.48 / 12.70 / 11.94, per type Ridge 9.76 / LightGBM 9.59, helped 2 of 8, "
                    f"Wilcoxon p 0.109, F-4 41.67 / 37.76 / 32.64, inside 17.18 (359) / outside 60.58 (465), "
                    f"contributions over 8979 rows: all equal to the source files; {len(snap['sources'])} source MD5s")

    def test_ut36_validation_snapshot_md5_check(self):
        """A changed snapshot is refused at startup (PackageError naming the file)."""
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "validation_snapshot.json"
            shutil.copyfile(loading.SNAPSHOT_JSON, bad)
            bad.write_bytes(bad.read_bytes().replace(b'"n": 2', b'"n": 3', 1))
            with self.assertRaises(loading.PackageError) as cm:
                loading.verify_snapshot(path=bad)
        self.assertIn("validation_snapshot.json", str(cm.exception))
        ev("UT-36", f"one value changed in a temp copy -> {cm.exception}")

    # ---------------------------------------------------------------- wording and code rules
    def test_ut20_banned_words(self):
        strings = []
        for k, v in vars(texts).items():
            if k.startswith("_") or k == "BANNED_WORDS":
                continue
            if isinstance(v, str):
                strings.append(v)
            elif isinstance(v, dict):
                strings += [x for x in v.values() if isinstance(x, str)]
        pages = list((APP / "app_pages").glob("*.py"))  # folder renamed from pages/
        self.assertEqual(len(pages), 6)  # the scan must cover all 6 page files
        strings += [p.read_text(encoding="utf-8") for p in pages]
        pat = re.compile(r"\b(" + "|".join(re.escape(w) for w in texts.BANNED_WORDS) + r")\b", re.I)
        hits = [m.group(0) for s in strings for m in pat.finditer(s)]
        self.assertEqual(hits, [])
        ev("UT-20", f"{len(strings)} UI strings in core/texts.py + {len(pages)} page files: 0 matches of "
                    f"{', '.join(texts.BANNED_WORDS)}")

    def test_ut21_no_training_call(self):
        files = [p for p in APP.rglob("*.py") if "tests" not in p.parts]
        hits = [str(p) for p in files if re.search(r"\.fit\(|fit_transform\(", p.read_text(encoding="utf-8"))]
        self.assertEqual(hits, [])
        ev("UT-21", f"{len(files)} app source files: no .fit( / fit_transform(")

    # ---------------------------------------------------------------- history location setting (option A)
    def test_ut27_history_db_env(self):
        import os
        import subprocess
        code = ("import sys; sys.dont_write_bytecode = True; sys.path.insert(0, sys.argv[1]); "
                "from core import history; print(history.DB_PATH)")
        env = {k: v for k, v in os.environ.items() if k != "ROP_APP_HISTORY_DB"}
        default = subprocess.run([sys.executable, "-I", "-B", "-c", code, str(APP)], env=env, capture_output=True,
                                 text=True, check=True).stdout.strip()
        self.assertEqual(Path(default), APP / "data" / "history.db")
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "e2e_history.db"
            redirected = subprocess.run([sys.executable, "-B", "-c", code, str(APP)],
                                        env=dict(env, ROP_APP_HISTORY_DB=str(target)), capture_output=True,
                                        text=True, check=True).stdout.strip()
            self.assertEqual(Path(redirected), target)
            # in-process: connect() writes to the redirected file, not to app/data
            saved = history.DB_PATH
            try:
                history.DB_PATH = target
                conn = history.connect()
                conn.close()
                self.assertTrue(target.exists())
            finally:
                history.DB_PATH = saved
        # the test run must not create or change the real app/data/history.db (it may exist from the author's use)
        after = _db_state(REAL_DB)
        if not REAL_DB_BEFORE[0]:
            self.assertFalse(after[0], "the test run created app/data/history.db")
            real = "did not exist before the run and was not created"
        else:
            self.assertTrue(after[0], "the test run removed app/data/history.db")
            self.assertEqual(after[1], REAL_DB_BEFORE[1], "the test run changed the MD5 of app/data/history.db")
            self.assertEqual(after[2], REAL_DB_BEFORE[2], "the test run changed the modified time of app/data/history.db")
            real = f"existed before the run; MD5 {after[1]} and modified time unchanged"
        ev("UT-27", f"without ROP_APP_HISTORY_DB: {default}; with it: {redirected} (temp file created there); "
                    f"app/data/history.db {real}")

    def test_ut57_rolling_step_outputs_frozen(self):
        """Outputs of scripts_v3/16_rolling_recalibration_v3.py against a frozen reference: the MD5s of
        its result files, the key numbers of rolling_summary.json (incl. the rolling vs trailing-mean Wilcoxon tests),
        and a recomputation of every rolling / trailing-mean prediction and per-family metric with the app's own
        function from the frozen out-of-fold predictions."""
        import hashlib
        R = PROJECT / "results_v3" / "modelling" / "rolling"
        frozen = {
                  "f4_rolling_predictions.csv": "ae313a629aaa541e94ca853886d5679f",
                  "refit_check.csv": "ab49de5d05a76e088723aa8164d93c25",
                  "rolling_config.json": "9a193f4c0eff014c952531b951fdf9eb",
                  "rolling_horizon.csv": "5207c60914faf66e64607d5a7cf796c4",
                  "rolling_inner_scores.csv": "b853a1a5126c2d24d708246d84d0c77b",
                  "rolling_nested.csv": "79d5ed5fe9cc3e60f2e650fd151a651a",
                  "rolling_predictions.csv": "ab438d950f51c218836e7dc1163bf108",
                  "rolling_window_gap_grid.csv": "f467e4862d774394bc5dccfaf321fc36",
                  "rolling_summary.json": "3f5fec157b39b0d6140030dbe7201b9a"}
        for name, h in frozen.items():
            path = (PROJECT / "results_v3" / "package" / name) if name == "rolling_config.json" else R / name
            self.assertEqual(hashlib.md5(path.read_bytes()).hexdigest(), h, name)
        s = json.loads((R / "rolling_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(set(s["W_per_fold"].values()), {30})
        self.assertEqual(s["W_final"], 30)
        m = s["macro"]
        for key, mae, r2 in (("zero_shot", 9.592, -1.044), ("rolling", 5.182, 0.397), ("trailing_mean", 5.129, 0.402)):
            self.assertAlmostEqual(m[key]["MAE"], mae, places=3)
            self.assertAlmostEqual(m[key]["R2"], r2, places=3)
        self.assertAlmostEqual(s["wilcoxon_rolling_vs_zero_shot_MAE"]["p"], 2 / 256, places=12)
        wt = s["wilcoxon_rolling_vs_trailing_mean"]
        expect = {"G=0": (3, 82 / 128, 3, 108 / 128), "G=10": (3, 108 / 128, 4, 95 / 128),
                  "G=30": (3, 95 / 128, 4, 1.0)}
        for g, (nm, pm, nr, pr) in expect.items():
            self.assertEqual((wt[g]["MAE"]["n_rolling_better"], wt[g]["R2"]["n_rolling_better"]), (nm, nr), g)
            self.assertAlmostEqual(wt[g]["MAE"]["p"], pm, places=9)
            self.assertAlmostEqual(wt[g]["R2"]["p"], pr, places=9)
            self.assertEqual(wt[g]["n"], 8)
        off = pd.read_csv(PROJECT / "results_v3" / "modelling" / "outer_predictions.csv")
        off = off[off["type"] == "LightGBM"]
        rp = pd.read_csv(R / "rolling_predictions.csv").merge(off[["wellbore", "depth_m", "pred_zero_shot"]],
                                                              on=["wellbore", "depth_m"])
        self.assertEqual(len(rp), len(off))
        worst = 0.0
        for _, g in rp.groupby("wellbore"):
            r, t = adaptation.rolling_and_trailing(g["depth_m"], g["rop"], g["pred_zero_shot"], 30, 5)
            worst = max(worst, float(np.abs(r - g["rolling"].to_numpy(float)).max()),
                        float(np.abs(t - g["trailing_mean"].to_numpy(float)).max()))
        self.assertLess(worst, 1e-9)
        nested = pd.read_csv(R / "rolling_nested.csv").set_index("family")
        for f, g in rp[rp["is_eval"]].groupby("family"):
            for col in ("rolling", "trailing_mean"):
                mt = adaptation.metrics(g["rop"].to_numpy(float), g[col].to_numpy(float))
                self.assertAlmostEqual(mt["MAE"], nested.loc[f, f"{col}_MAE"], places=9)
                self.assertAlmostEqual(mt["R2"], nested.loc[f, f"{col}_R2"], places=9)
        f4 = pd.read_csv(R / "f4_rolling_predictions.csv")
        r, t = adaptation.rolling_and_trailing(f4["depth_m"], f4["rop"], f4["zero_shot"], 30, 5)
        self.assertLess(max(float(np.abs(r - f4["rolling"]).max()), float(np.abs(t - f4["trailing_mean"]).max())), 1e-9)
        ev("UT-57", f"{len(frozen)} step-16 files match their frozen MD5s; W = 30 in all folds; macro MAE rolling "
                    f"{m['rolling']['MAE']:.2f} / trailing {m['trailing_mean']['MAE']:.2f}; rolling vs trailing "
                    f"Wilcoxon p (MAE) G=0/10/30 = {wt['G=0']['MAE']['p']:.3f} / {wt['G=10']['MAE']['p']:.3f} / "
                    f"{wt['G=30']['MAE']['p']:.3f}; {len(rp)} + {len(f4)} predictions recomputed (max diff {worst:.1e})")


if __name__ == "__main__":
    unittest.main(verbosity=2)
