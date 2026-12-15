"""Unit tests of the ROP prediction app, input data: column order, required inputs, valid ranges, units, binning,
medians, reliability flags and the combination pre-check (UT-04, UT-05, UT-06, UT-07, UT-08, UT-09, UT-10, UT-14,
UT-15, UT-23, UT-25, UT-26, UT-28, UT-29, UT-30).

Shared set-up (temporary history database, the package, ev) in helpers.py, imported first.
Run from the project folder:  python -B -m unittest discover -s app/tests -v"""
import math
import unittest

import numpy as np
import pandas as pd

import helpers  # first: temporary history database and sys.path, before any app module is imported
from helpers import F4_PRED, DATASET, CLEAN_V3, CONVERTED_F10, ev, f4_core, template_frame, VALID
from core import adaptation, explain, features, loading, reliability, texts, validation

PKG = None


def setUpModule():
    global PKG
    PKG = helpers.module_setup()


def tearDownModule():
    helpers.module_teardown(__name__)


class CoreTests(helpers.Helpers, unittest.TestCase):
    # ---------------------------------------------------------------- inputs
    def test_ut04_column_order(self):
        app_order = [f["name"] for f in PKG.app_features["features"]]
        X = features.build_model_frame(template_frame([VALID]).apply(pd.to_numeric), PKG.features)
        self.assertEqual(list(X.columns), PKG.features)
        self.assertEqual(PKG.features, app_order)
        ev("UT-04", "model frame = adaptation_config.json = app_features_v3.json: " + ", ".join(PKG.features))

    def test_ut05_required_inputs(self):
        rows = []
        for c in features.REQUIRED_VALUES:
            r = dict(VALID, depth_m=str(1000 + len(rows)))
            r[c] = ""
            rows.append(r)
        rows.append(dict(VALID, depth_m="1100", torque=""))  # empty torque value: kept, filled, flagged
        rows.append(dict(VALID, depth_m="1101"))
        res = validation.validate(template_frame(rows), PKG.app_features)
        self.assertEqual(sorted(r.column for r in res.rejected), sorted(features.REQUIRED_VALUES))
        self.assertEqual(list(res.data["depth_m"]), [1100.0, 1101.0])
        self.assertTrue(np.isnan(res.data["torque"].iloc[0]))
        X = features.build_model_frame(res.data, PKG.features)
        fl = reliability.flags(X, PKG.ranges, features.filled_columns(res.data))
        self.assertIn(texts.FLAG_FILLED.format(features=texts.feature_name("torque")),
                      fl["reliability_flag"].iloc[0])
        self.assertEqual(fl["reliability_flag"].iloc[1], texts.FLAG_INSIDE)
        no_col = validation.validate(template_frame([VALID]).drop(columns=["torque"]), PKG.app_features)
        self.assertFalse(no_col.ok)
        self.assertIn(texts.MSG_MISSING_COLUMN.format(label=texts.LABELS["torque"]), no_col.blocking)
        ev("UT-05", f"4 rows each missing one required value (depth/WOB/RPM/flow) -> 4 rejected, e.g. "
                    f"'{res.rejected[1].message}'; empty torque value -> kept, flag "
                    f"'{fl['reliability_flag'].iloc[0]}'; torque column absent -> blocked: '{no_col.blocking[0]}'")

    def test_ut06_g5_rejects(self):
        cases = [("wob", "80"), ("rpm", "301"), ("mud_density", "0.79"), ("rop", "201"), ("hook_load", "5001"),
                 ("inclination", "91")]
        rows = [dict(VALID, depth_m=str(1000 + i), **{c: v}) for i, (c, v) in enumerate(cases)]
        res = validation.validate(template_frame(rows), PKG.app_features)
        self.assertEqual(len(res.rejected), len(cases))
        self.assertIn(texts.MSG_NO_ROWS, res.blocking)  # every row rejected -> nothing reaches the model
        self.assertTrue(res.data is None or len(res.data) == 0)
        for rej, (c, v) in zip(res.rejected, cases):
            self.assertEqual(rej.column, c)
            for part in (f"Row {rej.row}", texts.LABELS[c], f'"{v}"', "Valid range:"):
                self.assertIn(part, rej.message)
        ev("UT-06", " | ".join(r.message for r in res.rejected))

    def test_ut07_non_numeric(self):
        res = validation.validate(template_frame([dict(VALID, torque="abc"), dict(VALID, depth_m="1001")]),
                                  PKG.app_features)
        self.assertEqual(len(res.rejected), 1)
        self.assertIn('"abc"', res.rejected[0].message)
        self.assertIn(texts.REASON_NOT_NUMERIC, res.rejected[0].message)
        X = features.build_model_frame(res.data, PKG.features)
        features.predict(PKG.model, X, PKG.features)  # the accepted row predicts without ValueError
        ev("UT-07", res.rejected[0].message)

    def test_ut08_unit_factors(self):
        import config_v3 as C
        U = validation.UNIT_OPTIONS
        expect = {("spp", "psi"): C.ALLOWED_CORRECTIONS["psi->kPa"]["factor"],
                  ("wob", "kN"): C.ALLOWED_CORRECTIONS["kN->t"]["factor"],
                  ("mud_density", "ppg"): C.ALLOWED_CORRECTIONS["ppg->g/cm3"]["factor"],
                  ("torque", "kft.lbf"): C.ALLOWED_CORRECTIONS["kft.lbf->kN.m"]["factor"]}
        for (col, unit), f in expect.items():
            self.assertEqual(U[col][unit], f)
        self.assertEqual(U["spp"]["psi"], 6.894757)
        self.assertEqual(U["wob"]["kN"], 1 / 9.80665)
        self.assertEqual(U["mud_density"]["ppg"], 1 / 8.345)
        self.assertEqual(U["torque"]["kft.lbf"], 1.355818)
        res = validation.validate(template_frame([dict(VALID, spp="3000")]), PKG.app_features, units={"spp": "psi"})
        self.assertAlmostEqual(float(res.data["spp"].iloc[0]), 3000 * 6.894757, places=9)
        # X-2: the live Status of the mapping step uses the same rules - invalid rows per column = validate()'s
        # rejections per column, outside rows = the run's reliability flags; the chosen unit is applied first
        import re
        from collections import Counter
        from core import pipeline
        from ui import readouts
        g5 = validation.valid_ranges(PKG.app_features)
        demo = pd.read_csv(loading.DEMO_CSV, dtype=str, keep_default_na=False)
        bad = demo.copy()
        bad.loc[3, "wob"], bad.loc[5, "rpm"], bad.loc[7, "flow"], bad.loc[9, "spp"] = "abc", "9999", "", ""
        rej = Counter(r.column for r in validation.validate(bad, PKG.app_features).rejected)
        for c in validation.TEMPLATE_COLUMNS:
            self.assertEqual(validation.column_status(bad[c], c, None, g5, PKG.ranges)["invalid"], rej.get(c, 0), c)
        out = pipeline.run_well(demo, PKG).result["outside_features"]
        for c in validation.MEASURED:
            s = validation.column_status(demo[c], c, None, g5, PKG.ranges)
            self.assertEqual(s["outside"], int(out.map(lambda f, c=c: c in f).sum()), c)
        self.assertIsNone(validation.column_status(demo["rop"], "rop", None, g5, PKG.ranges)["outside"])
        psi = validation.column_status(demo["spp"], "spp", "psi", g5, PKG.ranges)
        self.assertNotEqual(psi, validation.column_status(demo["spp"], "spp", "kPa", g5, PKG.ranges))
        tq = validation.column_status(demo["torque"], "torque", None, g5, PKG.ranges)
        plain = lambda h: re.sub("<[^>]+>", "", h)  # noqa: E731
        self.assertEqual(plain(readouts.map_status(tq)), f"✓ {tq['rows'] - tq['empty']} of {tq['rows']} rows valid"
                         f"{tq['empty']} empty (filled)▲ {tq['outside']} rows outside typical range")
        self.assertIn('rop-msg-err">✕ 1 row not valid', readouts.map_status(
            validation.column_status(bad["wob"], "wob", None, g5, PKG.ranges)))
        page = (helpers.APP / "app_pages" / "predict_well.py").read_text(encoding="utf-8")
        self.assertIn("common.cached_col_status(md5, mapping[c], c, u, raw, G5, pkg.ranges)", page)
        self.assertIn("summary_slot.markdown(common.map_summary(", page)
        ev("UT-08", "psi->kPa 6.894757, kN->t 1/9.80665, ppg->g/cm3 1/8.345, kft.lbf->kN.m 1.355818 "
                    "(all read from config_v3); 3000 psi -> %.4f kPa; X-2 mapping status = validate() rejections "
                    "and run flags per column (torque: %s)" % (res.data["spp"].iloc[0], plain(readouts.map_status(tq))))

    def test_ut09_duplicates_and_order(self):
        dup = validation.validate(template_frame([dict(VALID, depth_m="1000"), dict(VALID, depth_m="1000"),
                                                  dict(VALID, depth_m="1001")]), PKG.app_features)
        self.assertFalse(dup.ok)
        self.assertTrue(any("Duplicate depths: 1000" in m for m in dup.blocking))
        self.assertTrue(dup.offer_binning)
        uns = validation.validate(template_frame([dict(VALID, depth_m=str(d)) for d in (1002, 1000, 1001)]),
                                  PKG.app_features)
        self.assertTrue(uns.ok)
        self.assertEqual(list(uns.data["depth_m"]), [1000.0, 1001.0, 1002.0])
        self.assertIn(texts.SORTED_NOTICE, uns.notices)
        ev("UT-09", f"duplicates -> blocked: '{dup.blocking[0]}'; unsorted -> sorted with notice")

    def test_ut10_numpy_guard(self):
        X = features.build_model_frame(template_frame([VALID]).apply(pd.to_numeric), PKG.features)
        with self.assertRaises(AssertionError):
            features.predict(PKG.model, X.to_numpy(), PKG.features)
        with self.assertRaises(AssertionError):
            features.predict(PKG.model, X[list(reversed(PKG.features))], PKG.features)
        with self.assertRaises(AssertionError):
            explain.contributions(PKG.model, X.to_numpy(), PKG.features)
        ev("UT-10", "numpy array, reversed columns -> AssertionError before the model is called")

    # ---------------------------------------------------------------- reliability, explain
    def test_ut14_reliability_flags(self):
        med = {f: PKG.medians[f] for f in features.MEASURED}
        rows = pd.DataFrame([med, dict(med, flow=3000.0)])
        X = features.build_model_frame(rows, PKG.features)
        fl = reliability.flags(X, PKG.ranges, features.filled_columns(rows))
        self.assertTrue(fl["inside_training_range"].iloc[0])
        self.assertFalse(fl["inside_training_range"].iloc[1])
        self.assertIn("flow", fl["outside_features"].iloc[1])
        s = reliability.summary(fl)
        self.assertEqual(s["pct_inside"], 50.0)
        d, Xf, p, r = f4_core()
        ff = reliability.flags(Xf, PKG.ranges, features.filled_columns(d))
        s_all, s_ev = reliability.summary(ff), reliability.summary(ff, r.eval)
        self.assertEqual((s_all["n_outside"], s_all["n"]), (598, 957))
        self.assertEqual((s_ev["n_outside"], s_ev["n"]), (465, 824))
        ev("UT-14", f"row at the medians inside; flow 3000 L/min (p1 3434.5) -> '{fl['reliability_flag'].iloc[1]}'; "
                    f"pct inside 50.0; F-4 rows outside {s_all['n_outside']}/957, eval {s_ev['n_outside']}/824 "
                    f"(= RESULTS_SUMMARY s.5 598/957, 465/824)")

    def test_ut15_filled_flag(self):
        med = {f: PKG.medians[f] for f in features.MEASURED}
        row = pd.DataFrame([dict(med, hook_load=np.nan)])
        X = features.build_model_frame(row, PKG.features)
        p = features.predict(PKG.model, X, PKG.features)[0]
        direct = float(PKG.model.predict(X)[0])  # the pipeline's own imputation
        self.assertEqual(p, direct)
        self.assertEqual(round(p, 2), 35.26)
        fl = reliability.flags(X, PKG.ranges, features.filled_columns(row))
        self.assertIn(texts.FLAG_FILLED.format(features=texts.feature_name("hook_load")),
                      fl["reliability_flag"].iloc[0])
        ev("UT-15", f"hook load missing -> {p:.4f} m/h (pipeline imputer, = SMOKE 35.26); flag "
                    f"'{fl['reliability_flag'].iloc[0]}'")

    def test_ut23_medians(self):
        self.assertEqual(loading.md5(DATASET), "fb223b181139cfb1b533302e229ee9e3")
        df = pd.read_csv(DATASET)
        df["locked_test"] = df["locked_test"].astype(str) == "True"
        sel = df[~df["locked_test"]]
        assert "F-4" not in set(sel["family"]) and "15/9-F-4" not in set(sel["wellbore"])  # G8, as m13
        self.assertEqual(len(sel), 8979)
        recomputed = {f: float(np.nanmedian(sel[f].to_numpy(float))) for f in PKG.features}
        self.assertEqual(recomputed, PKG.medians)  # exact float equality
        ev("UT-23", "statistics_ = medians of the 8979 selection rows, exact: "
           + ", ".join(f"{f} {v:g}" for f, v in PKG.medians.items()))

    # ---------------------------------------------------------------- binning
    def test_ut25_binning_equals_pipeline(self):
        import b09_clean as M9
        import config_v3 as C
        wb = "15/9-F-10"
        self.assertEqual(loading.md5(CLEAN_V3), "224287608118ffafd8113af265023834")
        vars3 = list(C.TARGET_UNITS) + ["hook_load"]

        class View:  # as 09_clean_v3._ConfigView: the v3 G5 ranges
            G5_RANGES = C.G5_RANGES_V3

            def __getattr__(self, name):
                return getattr(C, name)
        saved_vars, saved_c = M9.VARS, M9.C
        try:
            M9.VARS, M9.C = vars3, View()
            raw = [dict(depth_md=float(r["depth_md"]), **{v: M9.fnum(r[v]) for v in vars3})
                   for r in pd.read_csv(CONVERTED_F10, dtype=str, keep_default_na=False).to_dict("records")]
            cfg = C.WELLBORES[wb]
            top, bot = cfg["top_md"], min(cfg["bottom_md"], C.LOG_END_MD.get(wb, math.inf))
            rows = [dict(r) for r in raw if top <= r["depth_md"] <= bot]          # a) section clip
            rows = [r for r in rows if not M9.off_bottom(r)]                      # b) row-level on-bottom
            rows = M9.range_filter(rows)                                          # c) G5 ranges
        finally:
            M9.VARS, M9.C = saved_vars, saved_c
        n_rows = len(rows)
        frame = pd.DataFrame([dict(depth_m=r["depth_md"], **{v: (np.nan if r[v] is None else r[v]) for v in vars3})
                              for r in rows])
        binned = validation.bin_to_1m(frame)                                      # d) the app's binning
        as_bins = {int(b["depth_m"]): {v: (None if pd.isna(b[v]) else float(b[v])) for v in validation.BIN_VARS}
                   for b in binned.to_dict("records")}
        kept = M9.bin_on_bottom(as_bins)                                          # e) for the comparison only
        clean = pd.read_csv(CLEAN_V3, dtype=str, keep_default_na=False)
        clean = clean[clean["wellbore"] == wb]
        ref = {int(r["depth_m"]): {v: (None if r[v] == "" else float(r[v])) for v in vars3}
               for r in clean.to_dict("records")}
        self.assertEqual(sorted(kept), sorted(ref))
        mism = [(b, v) for b in ref for v in vars3 if kept[b][v] != ref[b][v]]
        self.assertEqual(mism, [])
        ev("UT-25", f"{wb}: {n_rows} rows after steps a-c -> {len(binned)} bins by b09_clean.bin_rows via the app "
                    f"-> {len(kept)} on-bottom bins; = {len(ref)} rows of volve_17_5_clean_v3.csv, all "
                    f"{len(ref) * len(vars3)} values equal")

    # ---------------------------------------------------------------- demo through the normal input path
    def test_ut26_f4_demo_through_validation(self):
        raw = pd.read_csv(loading.DEMO_CSV, dtype=str, keep_default_na=False)
        res = validation.validate(raw, PKG.app_features, units=dict(validation.DEFAULT_UNITS))
        self.assertTrue(res.ok)
        self.assertEqual(res.rejected, [])
        self.assertEqual(len(res.data), 957)
        X = features.build_model_frame(res.data, PKG.features)
        p = features.predict(PKG.model, X, PKG.features)
        r = adaptation.run(res.data["depth_m"], res.data["rop"], p, PKG.method, PKG.K)
        fl = reliability.flags(X, PKG.ranges, features.filled_columns(res.data))
        flagged = fl["reliability_flag"].str.contains(
            texts.FLAG_FILLED.format(features=texts.feature_name("torque")), regex=False)
        self.assertEqual(int(flagged.sum()), 13)
        self.assertEqual(r.n_eval, 824)
        mae = [round(r.metrics[k]["MAE"], 2) for k in ("zero_shot", "adapted", "early_mean")]
        self.assertEqual(mae, [41.67, 37.76, 32.64])
        self.assertEqual(round(r.a, 3), 11.501)
        self.assertEqual(r.b, 1.5)
        self.assertTrue(r.b_clipped)
        ref = pd.read_csv(F4_PRED)
        diff = float(np.max(np.abs(ref["adapted"].to_numpy() - r.adapted)))
        self.assertLess(diff, 1e-9)
        depths = ", ".join(f"{d:g}" for d in res.data.loc[flagged.to_numpy(), "depth_m"])
        ev("UT-26", f"f4_demo.csv read as text -> validate -> predict -> adapt: 0 rejected, 957 rows, 13 flagged "
                    f"filled torque (depths {depths}); 824 eval rows; MAE {mae[0]} / {mae[1]} / {mae[2]}; "
                    f"a {r.a:.3f}, b {r.b} clipped from {r.b_unclipped:.3f}; adapted max diff {diff:.2e}")

    def test_ut28_displayed_ranges_inward(self):
        """A value equal to a displayed typical bound is inside [p1, p99] for the flag; one display
        step beyond it is outside. Displayed valid bounds are accepted by the G5 check."""
        rows = []
        for f, r in PKG.ranges.items():
            lo_s, hi_s = texts.range_bounds(f, r["p1"], r["p99"])
            d, step = texts.RANGE_DEC[f], texts.range_step(f)
            lo, hi = float(lo_s), float(hi_s)
            vals = [lo, hi, round(lo - step, d), round(hi + step, d)]
            fl = reliability.flags(pd.DataFrame({f: vals}), PKG.ranges, [[]] * 4)
            self.assertEqual(list(fl["inside_training_range"]), [True, True, False, False],
                             f"{f}: shown {lo_s} - {hi_s}, exact {r['p1']!r} - {r['p99']!r}")
            rows.append(f"{f} {lo_s}-{hi_s} (exact {r['p1']:.6g}-{r['p99']:.6g})")
        self.assertEqual(texts.range_bounds("wob", PKG.ranges["wob"]["p1"], PKG.ranges["wob"]["p99"]),
                         ("0.21", "19.36"))
        self.assertEqual(texts.range_bounds("rpm", PKG.ranges["rpm"]["p1"], PKG.ranges["rpm"]["p99"])[0], "71")
        self.assertEqual(texts.range_bounds("spp", PKG.ranges["spp"]["p1"], PKG.ranges["spp"]["p99"]),
                         ("9904", "33023"))
        g5 = validation.valid_ranges(PKG.app_features)
        for c, (lo, hi) in g5.items():
            a, b = texts.range_bounds(c, lo, hi)
            self.assertTrue(lo <= float(a) and (b is None or float(b) <= hi), c)
        ev("UT-28", f"{len(rows)} features: displayed bound inside, one step beyond outside; " + "; ".join(rows))

    def test_ut29_combination_precheck(self):
        """Every typed input at its displayed typical lower bound -> no input outside, but the
        derived features that are really outside are listed as unusual combinations; the flag after Predict
        agrees. Hydraulic power (9904 × 3435 / 60000 = 567.0 kW >= p1 565.4) is inside and not listed."""
        r = PKG.ranges
        vals = {c: float(texts.range_bounds(c, r[c]["p1"], r[c]["p99"])[0]) for c in features.MEASURED}
        pre = reliability.precheck(vals, r)
        self.assertEqual(pre["fields_outside"], [])
        X = features.build_model_frame(pd.DataFrame([vals]), PKG.features)
        truly_out = [f for f in reliability.DERIVED if not r[f]["p1"] <= X[f].iloc[0] <= r[f]["p99"]]
        self.assertEqual([c["feature"] for c in pre["combinations"]], truly_out)
        self.assertEqual(truly_out, ["wob_x_rpm", "rotary_power_kW"])
        first = pre["combinations"][0]["text"]
        self.assertTrue(first.startswith("WOB × RPM = 0.21 × 71 = 14.9 t·rev/min is below its typical range "
                                         "28.6 – 2938.8 t·rev/min (both WOB and RPM are at the low end"), first)
        self.assertEqual(set(pre["combinations"][1]["inputs"]), {"rpm", "torque"})
        fl = reliability.flags(X, r, [[]]).iloc[0]
        self.assertEqual(fl["unusual_combinations"], truly_out)
        self.assertTrue(fl["reliability_flag"].startswith("Outside typical range (combination): WOB × RPM = 0.21 × 71"))
        ev("UT-29", f"inputs at the displayed lower bounds ({', '.join(f'{c} {v:g}' for c, v in vals.items())}): "
                    f"0 inputs outside; box: " + " | ".join(c["text"] for c in pre["combinations"])
                    + f"; flag: '{fl['reliability_flag']}'")

    def test_ut30_combination_precheck_typical(self):
        """All inputs at the training medians -> no input outside and no combination box."""
        med = {c: PKG.medians[c] for c in features.MEASURED}
        pre = reliability.precheck(med, PKG.ranges)
        self.assertEqual(pre, dict(fields_outside=[], combinations=[]))
        empty = dict(med, torque=None, spp=None)  # empty optional inputs: their derived features are not judged
        self.assertEqual(reliability.precheck(empty, PKG.ranges)["combinations"], [])
        ev("UT-30", "medians: no input outside, no combination; torque and SPP empty: no combination")


if __name__ == "__main__":
    unittest.main(verbosity=2)
