"""Unit tests of the ROP prediction app, prediction path: F-4 regression, calibration edges, contributions, exports,
rolling recalibration, summary sentences, speed changes and cache keys (UT-11, UT-12, UT-13, UT-16, UT-22, UT-24,
UT-39, UT-44, UT-45, UT-55, UT-56, UT-58, UT-59, UT-86).

Shared set-up (temporary history database, the package, ev) in helpers.py, imported first.
Run from the project folder:  python -B -m unittest discover -s app/tests -v"""
import html
import io
import json
import math
import re
import socket
import time
import unittest

import numpy as np
import pandas as pd

import helpers  # first: temporary history database and sys.path, before any app module is imported
from helpers import APP, PROJECT, F4_PRED, ev, f4_core, ui_common_src
from core import adaptation, charts, explain, export, features, loading, pipeline, texts, validation

PKG = None


def setUpModule():
    global PKG
    PKG = helpers.module_setup()


def tearDownModule():
    helpers.module_teardown(__name__)


class CoreTests(helpers.Helpers, unittest.TestCase):
    # ---------------------------------------------------------------- regression and adaptation
    def test_ut11_f4_regression(self):
        d, X, p, r = f4_core()
        ref = pd.read_csv(F4_PRED)
        self.assertEqual(loading.md5(F4_PRED), "6ccfe380e3c2aad04c7e2299fab5796e")
        self.assertEqual(len(ref), len(d))
        self.assertTrue(np.array_equal(ref["depth_m"].to_numpy(float), d["depth_m"].to_numpy(float)))
        diffs = {"zero_shot": np.max(np.abs(ref["zero_shot"].to_numpy() - p)),
                 "adapted": np.max(np.abs(ref["adapted"].to_numpy() - r.adapted)),
                 "early_mean": np.max(np.abs(ref["early_mean"].to_numpy() - r.early_mean_pred))}
        for k, v in diffs.items():
            self.assertLess(v, 1e-9, k)
        self.assertTrue(np.array_equal(ref["is_early"].to_numpy(bool), r.early))
        self.assertTrue(np.array_equal(ref["is_eval"].to_numpy(bool), r.eval))
        mae = {k: r.metrics[k]["MAE"] for k in ("zero_shot", "adapted", "early_mean")}
        self.assertEqual([round(mae[k], 2) for k in ("zero_shot", "adapted", "early_mean")], [41.67, 37.76, 32.64])
        self.assertEqual((r.n_early, r.n_eval), (133, 824))
        self.assertEqual(round(r.a, 3), 11.501)
        self.assertEqual(r.b, 1.5)
        self.assertTrue(r.b_clipped)
        self.assertEqual(round(r.b_unclipped, 3), 1.551)
        ev("UT-11", "max abs diff zero_shot %.2e, adapted %.2e, early_mean %.2e; is_early/is_eval equal; "
                    "MAE %.4f / %.4f / %.4f on 824 eval rows; n_early 133; a %.6f, b %.1f clipped from %.4f"
           % (diffs["zero_shot"], diffs["adapted"], diffs["early_mean"], mae["zero_shot"], mae["adapted"],
              mae["early_mean"], r.a, r.b, r.b_unclipped))

    def _f4_with_early(self, n):
        d = pd.read_csv(loading.DEMO_CSV)
        X = features.build_model_frame(d, PKG.features)
        p = features.predict(PKG.model, X, PKG.features)
        y = d["rop"].to_numpy(float).copy()
        early_idx = np.where(d["depth_m"].to_numpy() < d["depth_m"].min() + PKG.K)[0]
        y[early_idx[n:]] = np.nan  # only the first n early rows have actual ROP
        return adaptation.run(d["depth_m"], y, p, PKG.method, PKG.K), p

    def test_ut12_adaptation_edges(self):
        r3, p = self._f4_with_early(3)
        self.assertEqual(r3.rule, "none")
        self.assertIn("n_early<5", r3.info["flag"])
        self.assertTrue(np.array_equal(r3.adapted, p))
        r8, _ = self._f4_with_early(8)
        self.assertEqual(r8.rule, "shift")
        self.assertEqual(r8.b, 1.0)
        r60, _ = self._f4_with_early(60)
        self.assertEqual(r60.rule, "linear")
        self.assertTrue(0.5 <= r60.b <= 1.5)
        ev("UT-12", f"3 rows: '{r3.info['flag']}', adapted == zero-shot; 8 rows: '{r8.info['flag']}', "
                    f"b = {r8.b}, a = {r8.a:.4f}; 60 rows: a = {r60.a:.4f}, b = {r60.b:.4f}")

    def test_ut13_short_well(self):
        d = pd.read_csv(loading.DEMO_CSV).iloc[:106]
        X = features.build_model_frame(d, PKG.features)
        p = features.predict(PKG.model, X, PKG.features)
        r = adaptation.run(d["depth_m"], d["rop"], p, PKG.method, PKG.K)
        self.assertEqual(r.n_eval, 0)
        self.assertEqual(r.metrics, {})
        self.assertEqual(len(r.adapted), 106)
        ev("UT-13", f"106 rows ({d.depth_m.min()}-{d.depth_m.max()} m): predictions returned, n_eval 0, no metrics; "
                    f"status '{texts.ADAPT_STATUS['no_eval']}'")

    def test_ut16_contributions_sum(self):
        d, X, p, r = f4_core()
        c = explain.contributions(PKG.model, X, PKG.features)
        diff = float(np.max(np.abs(c.sum(axis=1).to_numpy() - p)))
        self.assertLess(diff, 1e-9)
        top, others, base = explain.top_contributions(c.iloc[200])
        ev("UT-16", f"12 contributions + expected value = zero-shot on all 957 F-4 rows, max abs diff {diff:.2e} m/h; "
                    f"overall top 3 {explain.top_features_overall(c)}; baseline {base:.2f} m/h")

    def test_ut44_lightgbm_first(self):
        """The snapshot's "lightgbm" block (the deployed model type) equals nested_per_type.csv (type
        LightGBM): 9.59 / 11.11 / 11.94 m/h, calibration helped F-1, F-12, F-15 (3 of 8), marked in the family chart;
        it carries no p-value (none is stored for it). The freeze date has one source (adaptation_config.json
        "frozen_on"): no date is typed in core/texts.py or the Model page, and the run report uses it."""
        import inspect
        from ui import model_style
        snap = loading.verify_snapshot()
        lgb = snap["lightgbm"]
        per_type = pd.read_csv(PROJECT / "results_v3" / "modelling" / "nested_per_type.csv")
        ref = per_type[per_type["type"] == "LightGBM"]
        for s_ in ("zero_shot", "adapted", "early_mean"):
            self.assertEqual([f[s_] for f in lgb["families"]], ref[f"{s_}_MAE"].astype(float).tolist())
            self.assertEqual(lgb["macro"][s_], float(ref[f"{s_}_MAE"].mean()))
        self.assertEqual([f"{lgb['macro'][s_]:.2f}" for s_ in ("zero_shot", "adapted", "early_mean")],
                         ["9.59", "11.11", "11.94"])
        self.assertEqual(lgb["macro"]["zero_shot"], snap["per_type"]["LightGBM"])
        helped = ref.loc[ref["adapted_MAE"] < ref["zero_shot_MAE"], "outer"].tolist()
        self.assertEqual(lgb["calibration_helped"], {"n": 3, "of": 8, "families": helped})
        self.assertEqual(helped, ["F-1", "F-12", "F-15"])
        self.assertNotIn("p", json.dumps(lgb["calibration_helped"]).replace('"families"', ""))
        # The LightGBM Wilcoxon p is computed by the snapshot generator from the per-family values
        from scipy.stats import wilcoxon
        self.assertEqual(lgb["wilcoxon"]["p"], float(wilcoxon(ref["adapted_MAE"], ref["zero_shot_MAE"]).pvalue))
        self.assertEqual((lgb["wilcoxon"]["p"], lgb["wilcoxon"]["n"]), (0.3125, 8))
        # marked in the Validation tab's per-group chart (calibration_dots, as Model & limitations draws it)
        spec = charts.calibration_dots(lgb["families"])
        rows_ = next(v for v in spec["datasets"].values() if v and "verdict" in v[0])
        self.assertEqual(sorted(d["family"] for d in rows_ if d["verdict"].startswith("helped")), sorted(helped))
        self.assertIn(json.dumps(charts.helped_families(lgb["families"])),
                      spec["layer"][0]["encoding"]["y"]["axis"]["labelFontWeight"]["condition"]["test"])  # bold label
        # One calibration sentence for the deployed type (LightGBM); labelled "deployed LightGBM" and shown on the
        # Validation tab of Model & limitations only; Home, Predict well, the run report and the Limitations tab give
        # the headline nested result (texts.calibration_headline, as Home's card)
        deployed = ("The 150 m adjustment does not always help. For the deployed LightGBM, it lowered the error in 3 "
                    "of 8 well groups (F-1, F-12, F-15) and raised it in 5; on average it was worse (9.59 → 11.11 "
                    "m/h; Wilcoxon p = 0.31, not significant).")
        self.assertEqual(texts.calibration_sentence(lgb, PKG.K), deployed)
        self.assertEqual(texts.calibration_short(lgb), "For the deployed LightGBM it lowered the error in 3 of 8 and "
                         "raised it in 5; on average worse (9.59 → 11.11 m/h; Wilcoxon p = 0.31, not significant).")
        sentence = ("The 150 m adjustment does not always help. In the pre-registered nested procedure it lowered the "
                    "error in only 2 of 8 well groups; on average it was worse (9.48 → 12.70 m/h; Wilcoxon p = "
                    "0.109, not significant).")
        self.assertEqual(texts.calibration_headline(snap, PKG.K), sentence)
        pw_src = (APP / "app_pages" / "predict_well.py").read_text(encoding="utf-8")
        self.assertIn("texts.calibration_headline(snap, K)", pw_src)
        self.assertNotIn("calibration_sentence", pw_src)
        for gone in ("calibration_note", "full_nested_sentence", "lgb_calibration_sentence", "ADAPTATION_HELP"):
            self.assertFalse(hasattr(texts, gone), gone)
        removed = ("full nested", "9.48", "12.70", "0.109", "2 of 8", "Ridge 5", "5 rounds")  # never typed
        for page in ("home.py", "model_limitations.py", "predict_well.py", "replay.py", "single_point.py",
                     "history.py"):
            src = (APP / "app_pages" / page).read_text(encoding="utf-8")
            self.assertNotIn("not statistically tested", src)
            self.assertNotIn("0.3125", src)  # read from the snapshot, never typed
            # Home's key findings show the headline nested result and its p (read from the snapshot, never typed: the
            # "removed" check below still holds for Home)
            # The headline nested keys are read by ui/findings.py only (Home's key findings, also shown on Model &
            # limitations); no page reads them itself
            home_ok = ()
            for k in ('snap["macro"]', 'snap["families"]', 'snap["calibration_helped"]', 'snap["wilcoxon"]'):
                if k not in home_ok:
                    self.assertNotIn(k, src, (page, k))  # the full nested keys are never read by another page
            code = "\n".join(l for l in src.splitlines() if not l.lstrip().startswith("#"))
            code = code.split('"""', 2)[-1] if code.lstrip().startswith('"""') else code  # skip the docstring
            for r in removed:
                self.assertNotIn(r, code.lower() if r == "full nested" else code, (page, r))
        fsrc = (APP / "ui" / "findings.py").read_text(encoding="utf-8")
        for k in ('snap["macro"]', 'snap["wilcoxon"]', 'snap["calibration_helped"]'):
            self.assertIn(k, fsrc)
        for typed in ("9.48", "12.70", "0.109", "2 of 8"):
            self.assertNotIn(typed, fsrc.split('"""', 2)[-1])
        # one freeze date: adaptation_config.json "frozen_on"
        self.assertEqual(texts.model_id(PKG.config["frozen_on"]), texts.model_id("2026-10-21"))
        self.assertEqual(texts.model_id("2026-10-21"), "LightGBM v3, fixed on 21 Oct 2026")  # UAT section 2: no "frozen"
        self.assertFalse(hasattr(texts, "MODEL_ID"))
        for src in (inspect.getsource(texts), (APP / "app_pages" / "model_limitations.py").read_text(encoding="utf-8"),
                    ui_common_src()):
            for typed in (str(PKG.config["frozen_on"]), "2026-10-31"):  # the freeze date, and a date that must not appear
                self.assertNotIn(typed, src)
        run = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        ctx = pipeline.report_context(run, PKG, "demo_f4", file_name="f4_demo.csv", is_demo=True)
        report = export.html_report(ctx, "<svg></svg>")
        self.assertIn(texts.fixed_on(PKG.config['frozen_on']), report)
        self.assertIn(html.escape(sentence), report)  # the headline nested result
        for r in ("9.59", "11.11", "3 of 8", "full nested"):  # the deployed LightGBM pair is not in the report
            self.assertNotIn(r, report.lower() if r == "full nested" else report, r)
        inner = model_style.CSS[len("<style>"):-len("</style>")]
        self.assertEqual(inner.count("<"), 0)
        ev("UT-44", f"lightgbm 9.59 / 11.11 / 11.94, helped {helped} (= nested_per_type.csv), Wilcoxon p "
                    f"{lgb['wilcoxon']['p']} (n = 8, recomputed); "
                    f"freeze date {PKG.config['frozen_on']} from adaptation_config.json only")

    def test_ut45_speed_changes_same_numbers(self):
        """The cached pipeline gives exactly the numbers of a direct run for F-4
        (41.67 / 37.76 / 32.64 m/h, a = 11.501, b = 1.500); the list-based validation equals the former per-cell
        loop (text[c].iloc[i] / num[c].iloc[i]) on the demo and the test fixtures; TreeSHAP with several threads
        equals one thread bit for bit; each single-file export equals pipeline.exports."""
        import logging
        logging.disable(logging.WARNING)
        try:
            from ui import common
        finally:
            logging.disable(logging.NOTSET)
        mapping = {c: c for c in validation.TEMPLATE_COLUMNS}
        units_t = tuple(sorted(validation.DEFAULT_UNITS.items()))
        data = loading.DEMO_CSV.read_bytes()
        md5 = loading.md5(loading.DEMO_CSV)
        frame = pipeline.apply_mapping(common.cached_read(md5, data), mapping)
        key = (md5, tuple(sorted(mapping.items())))
        direct = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        for _ in range(2):  # computed, then read from the cache
            run = common.cached_run(key, units_t, False, frame)
            k = pipeline.kpis(run)
            self.assertEqual([f"{k[s]['MAE']:.2f}" for s in ("zero_shot", "adapted", "early_mean")],
                             ["41.67", "37.76", "32.64"])
            self.assertEqual((f"{run.adapt.a:.3f}", f"{run.adapt.b:.3f}"), ("11.501", "1.500"))
            for c in ("zero_shot", "adapted", "rop", "depth_m"):
                self.assertTrue(np.array_equal(run.result[c].to_numpy(float), direct.result[c].to_numpy(float),
                                               equal_nan=True), c)
            self.assertEqual(run.result["reliability_flag"].tolist(), direct.result["reliability_flag"].tolist())

        def old_rejections(raw):  # the former loop, kept here as the reference
            rng = validation.valid_ranges(PKG.app_features)
            cols = [c for c in validation.TEMPLATE_COLUMNS if c in raw.columns]
            text = raw[cols].astype("string")
            num = raw[cols].apply(pd.to_numeric, errors="coerce").astype(float)
            out = []
            for i in range(len(raw)):
                for c in cols:
                    t, v = text[c].iloc[i], num[c].iloc[i]
                    if not (pd.notna(t) and str(t).strip() != ""):
                        if c in validation.REQUIRED_VALUES:
                            out.append((i + 1, c, "missing"))
                        continue
                    if math.isnan(v):
                        out.append((i + 1, c, "text"))
                        continue
                    lo, hi = rng.get(c, (-math.inf, math.inf))
                    if not (lo <= v <= hi):
                        out.append((i + 1, c, "range"))
            return out
        fixtures = [loading.DEMO_CSV] + [APP / "e2e" / "fixtures" / n for n in ("rejected.csv", "three_rows.csv")]
        for f in fixtures:
            raw = pd.read_csv(f, dtype=str, keep_default_na=False)
            v = validation.validate(raw, PKG.app_features)
            got = [(r.row, r.column) for r in v.rejected]
            self.assertEqual(got, [(r, c) for r, c, _ in old_rejections(raw)], f.name)
        bad = pd.read_csv(APP / "e2e" / "fixtures" / "rejected.csv", dtype=str, keep_default_na=False)
        self.assertGreater(len(validation.validate(bad, PKG.app_features).rejected), 0)
        c1 = explain.contributions(PKG.model, run.X, PKG.features, num_threads=1)
        c4 = explain.contributions(PKG.model, run.X, PKG.features)
        self.assertTrue(np.array_equal(c1.to_numpy(), c4.to_numpy()))
        ctx = pipeline.report_context(run, PKG, "demo_f4", file_name="f4_demo.csv", is_demo=True)
        allx = pipeline.exports(run, PKG, ctx)
        chart = pipeline.export_chart(run, PKG)
        def ids(text):  # vl-convert numbers clip paths with a counter that keeps rising between renders
            if isinstance(text, bytes):
                return text
            seen = {}
            return re.sub(r"clip(\d+)", lambda m: f"clip#{seen.setdefault(m.group(1), len(seen))}", text)
        for kind in ("csv", "svg", "html"):
            self.assertEqual(ids(pipeline.export_one(kind, run, PKG, ctx, chart=chart)), ids(allx[kind]), kind)
        # the prefetch worker runs pipeline.build_chart_job(pipeline.chart_spec_job(...)): the same spec
        job = pipeline.chart_spec_job(run, PKG, inputs=True)
        import pickle
        self.assertEqual(pipeline.build_chart_job(pickle.loads(pickle.dumps(job))), pipeline.chart_spec(run, PKG, inputs=True))
        ev("UT-45", f"cached F-4 run x2 = direct run (41.67 / 37.76 / 32.64, a 11.501, b 1.500); validation = former "
                    f"loop on {len(fixtures)} files; TreeSHAP {explain.CONTRIB_THREADS} threads = 1 thread; per-file "
                    f"exports = exports()")

    def test_ut39_calibration_helped_families(self):
        """The "calibration helped" families are computed from the snapshot (calibrated MAE <
        model MAE), agree with the frozen nested_full.csv and with the snapshot count, and are the ones marked in
        the Validation tab's per-group chart (calibration_dots: a bold axis label by a Vega condition and a "helped"
        verdict) for the families it is given; a changed snapshot changes the marks."""
        snap = loading.verify_snapshot()
        helped = charts.helped_families(snap["families"])
        full = pd.read_csv(PROJECT / "results_v3" / "modelling" / "nested_full.csv")
        self.assertEqual(helped, full.loc[full["adapted_MAE"] < full["zero_shot_MAE"], "outer"].tolist())
        self.assertEqual(len(helped), snap["calibration_helped"]["n"])
        # a changed snapshot changes the marks (nothing is typed in the code)
        flipped = [dict(f, adapted=f["zero_shot"] + 1.0) if f["family"] == helped[0] else f for f in snap["families"]]
        self.assertNotIn(helped[0], charts.helped_families(flipped))
        def marks(families):
            spec = charts.calibration_dots(families)
            rows_ = next(v for v in spec["datasets"].values() if v and "verdict" in v[0])
            return spec, rows_, sorted(d["family"] for d in rows_ if d["verdict"].startswith("helped"))
        spec, rows_, marked = marks(snap["families"])
        self.assertEqual(marked, sorted(helped))
        self.assertEqual({d["family"] for d in rows_}, {f["family"] for f in snap["families"]})  # one row per group
        self.assertEqual(spec["layer"][0]["encoding"]["y"]["axis"]["labelFontWeight"],
                         {"condition": {"test": f"indexof({json.dumps(helped)}, datum.value) >= 0",
                                        "value": charts.HELPED_WEIGHT}, "value": 400})
        self.assertNotIn(helped[0], marks(flipped)[2])  # the chart follows the data
        # the families the page draws (deployed LightGBM): computed the same way, marked the same way
        lgb = snap["lightgbm"]
        lgb_helped = charts.helped_families(lgb["families"])
        self.assertEqual(marks(lgb["families"])[2], sorted(lgb_helped))
        self.assertEqual(len(lgb_helped), lgb["calibration_helped"]["n"])
        ev("UT-39", f"helped = {helped} (calibrated < model in the snapshot = nested_full.csv; count "
                    f"{snap['calibration_helped']['n']}); deployed LightGBM {lgb_helped}; the Validation chart "
                    f"(calibration_dots) marks exactly these; a changed snapshot changes them")

    def test_ut22_exports(self):
        res, r, top, fl = self._result_frame()
        csv = export.predictions_csv(res).decode("utf-8")
        header = csv.splitlines()[0].split(",")
        self.assertEqual(header, export.CSV_COLUMNS)
        self.assertEqual(len(csv.splitlines()), 958)
        # UAT C-21: names with units, values rounded to 2 decimals, same values as the run (to 2 decimals)
        self.assertEqual(header[10:15], ["rop_actual_m_h", "lightgbm_zero_shot_m_h", "a_calibrated_m_h",
                                         "b_rolling_m_h", "trailing_mean_m_h"])  # X-7: current names
        # X-7: the History CSV header, the chart tooltips (Predict well + Replay) and the report in the current names
        from core import history
        hdr = export.history_csv(pd.DataFrame([{c: 1 for c in ["id"] + history.RUN_COLUMNS}])).decode().splitlines()[0]
        self.assertFalse(re.search(r"adapt|zero_shot|early_mean|frozen|freeze", hdr), hdr)
        for want in ("mae_lightgbm", "mae_a_calibrated", "mae_baseline", "mae_b_rolling", "mae_trailing_mean",
                     "calibration_used", "lightgbm_single_m_h", "b_rolling_window_m"):
            self.assertIn(want, hdr.split(","))
        run = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        spec = json.dumps(pipeline.chart_spec(run, PKG, rolling=True), ensure_ascii=False)
        for name in (texts.NAME_ZS, texts.NAME_CAL, "Baseline", texts.NAME_ROLL, "Trailing mean"):
            self.assertIn(f'\\"{name} (m/h)\\"', spec, name)
        for old in ("Model, zero", "Calibrated, adapted", "Rolling recalibration (m/h)", "Trailing mean of measured"):
            self.assertNotIn(old, spec)
        from ui import replay_player
        self.assertIn("rows.push([D.labels.kpi_em,", replay_player.JS)
        rep = pipeline.report_context(run, PKG, "demo_f4", file_name="f4_demo.csv", is_demo=True)
        self.assertFalse(re.search(r"(?i)adapted|early-mean|unusual inputs|post-freeze|frozen",
                                   json.dumps(rep["reliability"]) + json.dumps(rep["counts"]) + " ".join(rep["summary"])))
        back = pd.read_csv(io.StringIO(csv))
        for old, new in export.CSV_RENAME.items():
            if old in res:
                np.testing.assert_allclose(back[new].to_numpy(float), res[old].astype(float).round(2).to_numpy(),
                                           atol=1e-9, err_msg=new)
        for line in csv.splitlines()[1:50]:
            for v in line.split(","):
                if re.fullmatch(r"-?\d+\.\d+", v):
                    self.assertLessEqual(len(v.split(".")[1]), 2, line)
        html = export.html_report(self._ctx(r, fl), "<svg></svg>")
        for must in list(PKG.md5s.values()) + [loading.md5(loading.DEMO_CSV), texts.SCOPE_TEXT[:60],
                                               texts.F4_SENTENCE[:60]]:
            self.assertIn(must, html)
        ev("UT-22", f"CSV {len(csv.splitlines()) - 1} rows, columns {', '.join(header)}; report holds model/config/"
                    "ranges/file MD5s, limitations text and the F-4 sentence")

    def test_ut24_offline_export(self):
        res, r, top, fl = self._result_frame()
        real_connect = socket.socket.connect
        blocked = []

        def no_network(self_, *a, **k):
            blocked.append(a)
            raise OSError("network blocked by UT-24")
        socket.socket.connect = no_network
        try:
            t0 = time.perf_counter()
            ch = charts.build_track_view(res, r.d0, PKG.K, PKG.ranges, PKG.medians, preset="wide",
                                         early_mean_value=r.early_mean_value, contrib_features=top, interactive=False)
            svg = export.chart_svg(ch)
            png = export.chart_png(ch)
            dt = time.perf_counter() - t0
            html = export.html_report(self._ctx(r, fl), svg)
        finally:
            socket.socket.connect = real_connect
        self.assertEqual(blocked, [])
        self.assertTrue(png.startswith(b"\x89PNG"))
        w, h = int.from_bytes(png[16:20], "big"), int.from_bytes(png[20:24], "big")
        self.assertGreater(w, 1000)
        self.assertIn("IBM Plex Sans", svg)
        self.assertIn("IBM Plex Mono", svg)
        ext = re.findall(r"<script[^>]*src=|<link[^>]*href=|@import|url\(\s*['\"]?https?:|src=['\"]https?:", html)
        self.assertEqual(ext, [])
        ev("UT-24", f"socket connect blocked during build + export: 0 attempts; PNG {w}x{h} px, SVG {len(svg)} bytes "
                    f"with IBM Plex Sans / Mono (fonts registered from app/static/fonts); report {len(html)} bytes, "
                    f"0 external script/style/font references; {dt:.2f} s")

    def test_ut55_rolling_recalibration(self):
        ref = pd.read_csv(PROJECT / "results_v3" / "modelling" / "rolling" / "f4_rolling_predictions.csv")
        run = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        self.assertEqual(PKG.rolling["window_m"], 30)
        res = run.result.merge(ref[["depth_m", "rolling", "trailing_mean"]], on="depth_m", suffixes=("", "_ref"))
        self.assertEqual(len(res), len(ref))
        # Same fallback as the pipeline (zero-shot), so every row is compared, scored or not
        diff = max(float(np.abs(res[c].to_numpy(float) - res[f"{c}_ref"].to_numpy(float)).max())
                   for c in ("rolling", "trailing_mean"))
        self.assertLess(diff, 1e-9)
        k = pipeline.kpis(run)
        self.assertIn("rolling", k)
        self.assertGreater(k["rolling"]["R2"], 0)
        self.assertLess(k["rolling"]["MAE"], k["zero_shot"]["MAE"])
        header = export.predictions_csv(run.result).decode("utf-8").splitlines()[0].split(",")
        self.assertIn("b_rolling_m_h", header)  # UAT C-21 / X-7: app names with units
        self.assertIn("trailing_mean_m_h", header)
        self.assertIn("trailing_mean", k)
        self.assertAlmostEqual(k["trailing_mean"]["MAE"], 23.36, places=2)
        y = np.array([10.0] * 40 + [20.0] * 10)
        p = np.full(50, 15.0)
        d = np.arange(50, dtype=float)
        r = adaptation.rolling(d, y, p, 30, 5)
        np.testing.assert_array_equal(r[:5], p[:5])  # < 5 drilled depths -> zero-shot
        tr = adaptation.trailing_mean(d, y, p, 30, 5)
        np.testing.assert_array_equal(tr[:5], p[:5])
        self.assertAlmostEqual(tr[39], 10.0)
        self.assertAlmostEqual(tr[45], (25 * 10.0 + 5 * 20.0) / 30)
        self.assertAlmostEqual(r[39], 10.0)
        self.assertAlmostEqual(r[45], 15.0 + (25 * -5 + 5 * 5) / 30)
        ev("UT-55", f"F-4 rolling (W 30 m) equals 16_rolling_recalibration_v3.py output (max diff {diff:.1e}); "
                    f"MAE {k['rolling']['MAE']:.2f} vs zero-shot {k['zero_shot']['MAE']:.2f}, R2 "
                    f"{k['rolling']['R2']:.3f}; CSV has the rolling column")


    def test_ut56_summary_names_real_best(self):
        """The result summary and the Predict well headline name the most accurate of ALL shown
        predictions (rolling recalibration and trailing mean of the measured ROP included); a later prediction wins
        only when more than 0.05 m/h below every earlier one. Without rolling / trailing the wording is unchanged."""
        import ast
        import types
        run = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        k = pipeline.kpis(run)
        mae = {x: k[x]["MAE"] for x in pipeline.BEST_ORDER if x in k}
        self.assertEqual(tuple(mae), pipeline.BEST_ORDER)
        self.assertEqual(pipeline.best_prediction(mae), min(mae, key=mae.get))
        self.assertEqual(pipeline.best_prediction(mae), "rolling")
        text = " ".join(pipeline.run_summary(run, k, PKG.K))
        self.assertNotIn("did best", text)
        self.assertIn("Lowest average error on this well: B · Rolling (22.2 m/h).", text)
        self.assertIn("The trailing mean of the measured ROP over the same last 30 m (no model) was off by "
                      "23.4 m/h", text)
        self.assertIn(texts.ROLLING_CAVEAT, text)
        self.assertIn("The baseline (mean of first 150 m) was off by 32.6 m/h.", text)
        kw = dict(calibrated=True, status="", pct_inside=100.0, pct_filled=0.0, has_actual=True, scope="Below 1 m",
                  no_eval_text="")

        def best_line(zs, ad, em, rl, tm):
            s = pipeline.summary_sentences(zs, ad, em, rl=rl, tm=tm, rl_r2=0.1, tm_r2=0.2, **kw)
            return [x for x in s if x.startswith("Lowest average error")]
        self.assertEqual(best_line(10, 9, 8, 7, 6),
                         ["Lowest average error on this well: the trailing mean (no model) (6.0 m/h)."])
        self.assertEqual(best_line(10, 9, 5, 7, 6), ["Lowest average error on this well: the baseline (mean of first 150 m) (5.0 m/h)."])
        self.assertEqual(best_line(5, 9, 8, 7, 6), ["Lowest average error on this well: LightGBM (zero‑shot) (5.0 m/h)."])
        self.assertEqual(best_line(10, 9, 8, 6.0, 5.98),  # within 0.05 m/h -> the earlier one
                         ["Lowest average error on this well: B · Rolling (6.0 m/h)."])
        s3 = pipeline.summary_sentences(10, 9, 5, **kw)  # the three pre-registered predictions: unchanged wording
        self.assertIn("The baseline (mean of first 150 m) did best at 5.0 m/h.", s3)
        self.assertFalse(any(x.startswith("Lowest average error") for x in s3))
        src = (APP / "app_pages" / "predict_well.py").read_text(encoding="utf-8")
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "headline")

        from core import history_view as hv  # Predict well calls history_view.headline

        def headline(m):
            ns = dict(mae=m, a=types.SimpleNamespace(used=True, has_actual=True), k={"pct_inside": 37.5}, K=PKG.K,
                      history_view=hv)
            exec(compile(ast.Module([fn], []), "predict_well.py", "exec"), ns)
            return ns["headline"]()
        self.assertTrue(headline(mae).startswith("On this well, B · Rolling was most accurate."))
        self.assertTrue(headline(dict(mae, trailing_mean=20.0)).startswith(
            "On this well, the trailing mean (no model) was most accurate."))
        three = {x: mae[x] for x in ("zero_shot", "adapted", "early_mean")}
        self.assertTrue(headline(three).startswith("On this well, the baseline (mean of first 150 m) was most accurate."))
        # X-5: rejected rows are named (accepted depths + the rejected rows, red on the page), saved with the run,
        # and shown on History and Replay; without rejections the wording is unchanged
        from core import history_view as hv, replay as rp
        from ui import readouts
        bad = pd.read_csv(loading.DEMO_CSV, dtype=str)
        bad.loc[3, "wob"], bad.loc[5, "rpm"], bad.loc[8, "rpm"] = "abc", "9999", "-5"
        rb = pipeline.run_well(bad, PKG)
        kb = pipeline.kpis(rb)
        nb, acc = pipeline.n_rejected(rb), len(rb.result)
        self.assertEqual((nb, acc), (3, len(bad) - 3))
        mb = {x: kb[x]["MAE"] for x in pipeline.BEST_ORDER if x in kb}
        hb = hv.headline(mb["zero_shot"], mb["adapted"], mb["early_mean"], True, True, kb["pct_inside"], PKG.K,
                         rl=mb["rolling"], tm=mb["trailing_mean"], accepted=acc, rejected=nb)
        self.assertTrue(hb.endswith(f"most of the {acc} accepted depths had inputs outside typical range; "
                                    "3 rows were rejected as not valid."), hb)
        self.assertIn('<span class="pw-rej">3 rows were rejected as not valid</span>', readouts.headline_html(hb, nb))
        self.assertEqual(hv.headline(41.67, 37.76, 50.0, True, True, 100.0, PKG.K, accepted=500, rejected=6),
                         "On this well, A · Calibrated was most accurate. Calibration helped, and all 500 accepted "
                         "depths had inputs inside the typical range; 6 rows were rejected as not valid.")
        self.assertEqual(hv.headline(41.67, 37.76, 50.0, True, True, 100.0, PKG.K, accepted=500, rejected=0),
                         hv.headline(41.67, 37.76, 50.0, True, True, 100.0, PKG.K))  # nothing rejected: as before
        sb = pipeline.run_summary(rb, kb, PKG.K)
        self.assertEqual(sb[-1], "3 rows were rejected as not valid and not predicted.")
        self.assertIn(f"of the {acc} accepted depths had inputs", sb[-2])
        self.assertNotIn("rejected", " ".join(pipeline.run_summary(run, k, PKG.K)))
        self.assertEqual(readouts.rejected_box(nb), '<p class="pw-rejbox">✕ 3 rows rejected (not valid) and not '
                                                    'predicted</p>')
        self.assertEqual(readouts.rejected_box(0), "")
        self.assertEqual(pipeline.history_record(rb, PKG, "s", "csv")["rows_rejected"], 3)
        pb = rp.payload(rb, PKG)
        self.assertEqual((pb["rejected"], pb["texts"]["rejected"]), (3, "✕ 3 rows rejected (not valid) and not predicted"))
        self.assertEqual(rp.payload(run, PKG)["rejected"], 0)
        for page, frag in (("predict_well.py", "common.rejected_box(n_rej)"),
                           ("predict_well.py", "texts.accepted_depths(n_acc)"),
                           ("history.py", 'texts.rejected_box(r["rows_rejected"])'),
                           ("history.py", 'accepted=r["rows_predicted"], rejected=n_rej')):
            self.assertIn(frag, (helpers.APP / "app_pages" / page).read_text(encoding="utf-8"), frag)
        ev("UT-56", "F-4: summary and headline name the rolling recalibration (22.2 m/h, lowest of 41.67 / 37.76 / "
                    "32.64 / 22.21 / 23.36), no 'did best'; trailing-mean sentence and caveat shown; 4 synthetic "
                    "cases name the true best; 3-prediction wording unchanged")

    def test_ut58_rolling_per_wellbore_no_lookahead(self):
        """The rolling window is taken within ONE wellbore (F-1 and F-1 C are not mixed) and only from
        depths strictly above d (no look-ahead), in the pipeline step's output and in the app function."""
        R = PROJECT / "results_v3" / "modelling" / "rolling"
        rp = pd.read_csv(R / "rolling_predictions.csv")
        f1 = rp[rp["family"] == "F-1"]
        self.assertEqual(sorted(f1["wellbore"].unique()), ["15/9-F-1", "15/9-F-1 C"])
        # mixing both wellbores of F-1 into one depth series gives different predictions on scored rows
        mixed = f1.sort_values(["depth_m", "wellbore"])
        rmix = adaptation.rolling(mixed["depth_m"], mixed["rop"], mixed["zero_shot"], 30, 5)
        ev_m = mixed["is_eval"].to_numpy(bool)
        self.assertGreater(float(np.abs(rmix - mixed["rolling"].to_numpy(float))[ev_m].max()), 1.0)
        for wb, g in f1.groupby("wellbore"):
            r = adaptation.rolling(g["depth_m"], g["rop"], g["zero_shot"], 30, 5)
            self.assertLess(float(np.abs(r - g["rolling"].to_numpy(float)).max()), 1e-9, wb)
        src = (PROJECT / "scripts_v3" / "16_rolling_recalibration_v3.py").read_text(encoding="utf-8")
        self.assertIn('df.groupby("wellbore", sort=False)', src)
        self.assertIn("(depth < depth[i] - G) & (depth >= depth[i] - G - W)", src)
        # no look-ahead: changing the actual ROP at depth d and deeper leaves every prediction at and above d unchanged
        g = f1[f1["wellbore"] == "15/9-F-1"].sort_values("depth_m").reset_index(drop=True)
        r0, t0 = adaptation.rolling_and_trailing(g["depth_m"], g["rop"], g["zero_shot"], 30, 5)
        i = 600
        y2 = g["rop"].to_numpy(float).copy()
        y2[i:] = y2[i:] * 10 + 99
        r1, t1 = adaptation.rolling_and_trailing(g["depth_m"], y2, g["zero_shot"], 30, 5)
        np.testing.assert_array_equal(r0[:i + 1], r1[:i + 1])
        np.testing.assert_array_equal(t0[:i + 1], t1[:i + 1])
        self.assertNotAlmostEqual(r0[i + 1], r1[i + 1])
        ev("UT-58", f"F-1 / F-1 C each reproduced alone (max diff < 1e-9), mixed series differs by "
                    f"{float(np.abs(rmix - mixed['rolling'].to_numpy(float))[ev_m].max()):.1f} m/h; actual ROP changed "
                    f"from row {i}: rows 0..{i} unchanged, row {i + 1} changed")

    def test_ut59_rolling_short_window_fallback(self):
        """Where fewer than 5 drilled depths lie in the 30 m window, the app's rolling recalibration
        and trailing mean fall back to the zero-shot prediction (as the pipeline step), so the KPI never disappears."""
        d = np.array([0, 1, 2, 3, 40, 41, 42, 43, 44, 45, 46, 47, 48, 100], dtype=float)
        y = np.arange(len(d), dtype=float) + 10.0
        p = np.full(len(d), 12.0)
        r, t = adaptation.rolling_and_trailing(d, y, p, 30, 5)
        short = np.array([True] * 9 + [False] * 4 + [True])  # depth 45: window 15-44 holds 5 depths (40-44)
        np.testing.assert_array_equal(r[short], p[short])
        np.testing.assert_array_equal(t[short], p[short])
        self.assertAlmostEqual(t[10], np.mean(y[4:10]))  # depth 46: 40..45
        self.assertAlmostEqual(r[10], 12.0 + np.mean(y[4:10] - 12.0))
        # a real well with a 60 m gap just below the first 150 m: rows after the gap have no 30 m history
        raw = pd.read_csv(loading.DEMO_CSV, dtype=str)
        dep = raw["depth_m"].astype(float)
        cut = (dep > dep.min() + 160) & (dep <= dep.min() + 220)
        run = pipeline.run_well(raw[~cut].reset_index(drop=True), PKG)
        res = run.result
        self.assertFalse(res["rolling"].isna().any() or res["trailing_mean"].isna().any())
        dd = res["depth_m"].to_numpy(float)
        n_win = np.array([((dd < x) & (dd >= x - 30)).sum() for x in dd])
        few = n_win < 5
        self.assertGreater(int((few & res["is_eval"].to_numpy(bool)).sum()), 0)
        np.testing.assert_array_equal(res["rolling"].to_numpy(float)[few], res["zero_shot"].to_numpy(float)[few])
        np.testing.assert_array_equal(res["trailing_mean"].to_numpy(float)[few], res["zero_shot"].to_numpy(float)[few])
        k = pipeline.kpis(run)
        self.assertIn("rolling", k)
        self.assertIn("trailing_mean", k)
        ev("UT-59", f"synthetic: {int(short.sum())} short-window rows = zero-shot; F-4 with a 60 m gap: "
                    f"{int((few & res['is_eval'].to_numpy(bool)).sum())} scored rows fall back to zero-shot, rolling "
                    f"and trailing KPIs still shown")

    # ----------------------------------------------------------------
    def test_ut86_cache_keys_follow_inputs(self):
        """Toggle speed: every cached result is keyed by everything that changes it, so another well, file
        or setting never reads a stale result. cached_run: another file (F-4, first 600 rows) or another unit gives
        another result, the same key the same numbers (F-4 41.67 / 37.76 / 32.64 / 22.21 / 23.36). TreeSHAP
        (contrib_for) per file key, computed once and then reused (contrib_ready). A track view's spec id differs for
        each file, units, binning, track width, fitted width and each of the three toggles; its ready-to-send copy
        holds exactly the spec's data (Arrow bytes made by Streamlit's own converter) and is a fresh copy each time."""
        import logging
        import pyarrow as pa
        logging.disable(logging.WARNING)
        try:
            from ui import common
        finally:
            logging.disable(logging.NOTSET)
        mapping = {c: c for c in validation.TEMPLATE_COLUMNS}
        map_t = tuple(sorted(mapping.items()))
        units_t = tuple(sorted(validation.DEFAULT_UNITS.items()))
        full_b = loading.DEMO_CSV.read_bytes()
        part_b = pd.read_csv(loading.DEMO_CSV).head(600).to_csv(index=False).encode("utf-8")
        k_full, k_part = (common.file_md5(full_b), map_t), (common.file_md5(part_b), map_t)
        self.assertNotEqual(k_full, k_part)
        f_full = pipeline.apply_mapping(common.read_csv_bytes(full_b), mapping)
        f_part = pipeline.apply_mapping(common.read_csv_bytes(part_b), mapping)
        r_full = common.cached_run(k_full, units_t, False, f_full)
        r_part = common.cached_run(k_part, units_t, False, f_part)
        mae = lambda r: [f"{pipeline.kpis(r)[s]['MAE']:.2f}" for s in pipeline.BEST_ORDER]  # noqa: E731
        self.assertEqual(mae(r_full), ["41.67", "37.76", "32.64", "22.21", "23.36"])
        self.assertEqual((len(r_full.result), len(r_part.result)), (957, 600))
        self.assertNotEqual(mae(r_part), mae(r_full))
        again = common.cached_run(k_full, units_t, False, f_full)  # same key: the same numbers
        self.assertTrue(np.array_equal(again.result["zero_shot"].to_numpy(float), r_full.result["zero_shot"].to_numpy(float)))
        self.assertEqual(mae(again), mae(r_full))
        units_kn = tuple(sorted(dict(validation.DEFAULT_UNITS, wob="kN").items()))  # another unit: another result
        r_kn = common.cached_run(k_full, units_kn, False, f_full)
        self.assertFalse(np.array_equal(r_kn.result["zero_shot"].to_numpy(float),
                                        r_full.result["zero_shot"].to_numpy(float)))
        # TreeSHAP: per file key, computed once, then the same object
        for k in (k_full, k_part):
            common._CONTRIB.pop((k, units_t, False), None)
        self.assertFalse(common.contrib_ready(k_part, units_t, False))
        c_part, top_part = common.contrib_for(k_part, units_t, False, r_part)
        self.assertTrue(common.contrib_ready(k_part, units_t, False))
        self.assertFalse(common.contrib_ready(k_full, units_t, False))
        c_full, _ = common.contrib_for(k_full, units_t, False, r_full)
        self.assertEqual((len(c_part), len(c_full)), (600, 957))
        self.assertIs(common.contrib_for(k_part, units_t, False, r_part)[0], c_part)
        self.assertTrue(np.array_equal(c_full.to_numpy(), pipeline.contributions(r_full, PKG)[0].to_numpy()))
        # track views: one id per file and setting
        ids = {common._spec_id(k, u, b, preset, why, None, fit, inputs, None, rolling)
               for k in (k_full, k_part) for u in (units_t, units_kn) for b in (False, True)
               for preset in ("standard", "wide") for fit in (None, 800)
               for inputs in (False, True) for rolling in (False, True) for why in (False, True)}
        self.assertEqual(len(ids), 2 ** 8)  # 8 settings, each with 2 values: all ids distinct
        specs = {}
        for name, run in (("full", r_full), ("part", r_part)):
            spec = pipeline.chart_spec(run, PKG, inputs=False)
            values = json.loads(json.dumps(spec["datasets"]))
            ready = common.arrow_datasets(spec)
            self.assertEqual(json.loads(json.dumps(spec["datasets"])), values)  # the spec itself is not changed
            self.assertEqual({k: v for k, v in ready.items() if k != "datasets"},
                             {k: v for k, v in spec.items() if k != "datasets"})
            for ds, rows in values.items():
                got = pa.ipc.open_stream(ready["datasets"][ds]).read_all().to_pylist()
                self.assertEqual(len(got), len(rows), ds)
                for g, r in zip(got, rows):
                    for c, v in r.items():
                        if isinstance(v, float) or isinstance(g.get(c), float):
                            self.assertTrue((v is None and (g[c] is None or math.isnan(g[c])))
                                            or (g[c] is not None and math.isclose(g[c], v, rel_tol=0, abs_tol=0)),
                                            (ds, c, v, g[c]))
                        else:
                            self.assertEqual(g.get(c), v, (ds, c))
            specs[name] = ready
            sid = common._spec_id(k_full if name == "full" else k_part, units_t, False, "standard", False, None,
                                  None, False, None, False)
            common._READY.pop(sid, None)
            self.assertIsNone(common.ready_view(k_full if name == "full" else k_part, units_t, False, "standard",
                                                False, None, None, inputs=False))
            common._READY[sid] = ready
            a = common.ready_view(k_full if name == "full" else k_part, units_t, False, "standard", False, None, None,
                                  inputs=False)
            b = common.ready_view(k_full if name == "full" else k_part, units_t, False, "standard", False, None, None,
                                  inputs=False)
            self.assertEqual(a, b)
            self.assertIsNot(a["vconcat"], b["vconcat"])  # a fresh copy to send each time
            a["datasets"].clear()
            self.assertTrue(ready["datasets"])
            common._READY.pop(sid, None)
        self.assertNotEqual(specs["full"]["datasets"]["well"], specs["part"]["datasets"]["well"])
        ev("UT-86", f"cached_run: F-4 {mae(r_full)}, first 600 rows {mae(r_part)}, wob in kN differs; TreeSHAP per "
                    f"file key, once (600 / 957 rows); {len(ids)} distinct view ids; Arrow datasets = spec values")


if __name__ == "__main__":
    unittest.main(verbosity=2)
