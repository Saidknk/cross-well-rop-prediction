"""Unit tests of the ROP prediction app, Replay: the replay core, its comparison with the full run, the player and the
rolling series (UT-19, UT-31, UT-32, UT-42, UT-63, UT-67, UT-68, UT-69).

Shared set-up (temporary history database, the package, ev) in helpers.py, imported first.
Run from the project folder:  python -B -m unittest discover -s app/tests -v"""
import json
import unittest

import numpy as np
import pandas as pd

import helpers  # first: temporary history database and sys.path, before any app module is imported
from helpers import APP, ev, f4_core, _replay_series
from core import adaptation, charts, loading, pipeline, texts

PKG = None


def setUpModule():
    global PKG
    PKG = helpers.module_setup()


def tearDownModule():
    helpers.module_teardown(__name__)


class CoreTests(helpers.Helpers, unittest.TestCase):
    # ---------------------------------------------------------------- replay
    def test_ut19_replay(self):
        d, X, p, r = f4_core()
        early_state, _ = adaptation.replay(d["depth_m"], d["rop"], p, PKG.method, PKG.K, 400.0)
        self.assertIsNone(early_state)
        st, above = adaptation.replay(d["depth_m"], d["rop"], p, PKG.method, PKG.K, 800.0)
        below = ~above
        self.assertTrue(np.array_equal(st.adapted[below], r.adapted[below]))
        self.assertEqual((st.a, st.b), (r.a, r.b))
        ev("UT-19", f"bit 400 m (< d0 + 150 = 410): adapted absent; bit 800 m: a, b identical, adapted below the bit "
                    f"identical to the full run ({int(below.sum())} rows)")

    def test_ut31_replay_comparison(self):
        """In Replay the model prediction is drawn at every depth, the calibrated one
        at the scored depths once bit >= d0 + K, actual ROP only above the bit; above the bit at full opacity,
        below it lighter; the baseline only once bit >= d0 + K."""
        run = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        a, depth = run.adapt, run.result["depth_m"].to_numpy(float)
        spec = pipeline.chart_spec(run, PKG, bit_depth=depth[0])
        start = a.d0 + PKG.K
        for bit in (400.0, 800.0):
            s = _replay_series(spec, bit)
            self.assertTrue(np.array_equal(~np.isnan(s["actual"]), (depth < bit) & ~np.isnan(run.result["rop"])))
            self.assertFalse(np.isnan(s["model"]).any())
            full, light = s["opacity"]["model"]
            self.assertTrue(np.array_equal(full, depth <= bit) and np.array_equal(light, depth >= bit))
            on = bit >= start
            self.assertTrue(np.array_equal(~np.isnan(s["calibrated"]), np.asarray(a.eval) & on))
            self.assertEqual(s["baseline_on"], on)
        ev("UT-31", f"bit 400 / 800 m: actual above the bit only, model at all {len(depth)} depths (full opacity "
                    f"<= bit, {charts.BELOW_BIT_OPACITY} >= bit), calibrated at the {a.n_eval} scored depths only "
                    f"once bit >= {start:.0f} m, baseline likewise")

    def test_ut32_replay_end_equals_full_run(self):
        """At the end of the well (bit = last depth + 1 m, the page's ▶| value, so the last row is
        above the bit) every Replay series - actual, model, calibrated, baseline - equals the Predict well
        full-run series exactly."""
        run = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        depth = run.result["depth_m"].to_numpy(float)
        end = float(depth.max()) + 1
        rp = _replay_series(pipeline.chart_spec(run, PKG, bit_depth=depth[0]), end)
        pw = _replay_series(pipeline.chart_spec(run, PKG), None)
        for k in ("actual", "model", "calibrated"):
            self.assertTrue(np.array_equal(rp[k], pw[k], equal_nan=True), k)
        self.assertTrue(rp["baseline_on"] and pw["baseline_on"])
        self.assertEqual(rp["baseline"], pw["baseline"])
        self.assertEqual(rp["baseline"][0]["x"], run.adapt.early_mean_value)
        n = {k: int((~np.isnan(rp[k])).sum()) for k in ("actual", "model", "calibrated")}
        ev("UT-32", f"bit {end:.0f} m: actual {n['actual']}, model {n['model']}, calibrated {n['calibrated']} "
                    f"values and the baseline rule ({rp['baseline'][0]['x']:.2f} m/h from "
                    f"{rp['baseline'][0]['y']:.0f} m) identical to the Predict well spec")
    def test_ut42_replay_player_scores(self):
        """Replay: the browser player's scores above the bit (core.replay.metrics_at = the
        running-sum lookup of the player's JavaScript) equal pipeline.kpis on the depths above the bit, and at the end
        of the well the Predict well values (F-4: 41.67 / 37.76 / 32.64 m/h, 37.5 % inside). The calibrated values
        and a, b of the one full-well payload equal adaptation.replay once the bit has passed d0 + K."""
        from core import replay as rp
        from ui import replay_player
        run = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        p = rp.payload(run, PKG)
        json.dumps(p, allow_nan=False)  # plain JSON for the browser (no NaN)
        depth = run.result["depth_m"].to_numpy(float)
        start = run.adapt.d0 + PKG.K
        names = {"zs": "zero_shot", "ad": "adapted", "em": "early_mean"}
        for bit in (300.0, start - 0.5, start, 600.3, 900.0, p["d_last"]):
            m, k = rp.metrics_at(p, bit), pipeline.kpis(run, mask=depth < bit)
            self.assertEqual(m["n_eval"], k["n_eval"])
            self.assertAlmostEqual(m["pct_inside"], k["pct_inside"], places=9)
            for s, full in names.items():
                if full in k:
                    self.assertAlmostEqual(m[s], k[full]["MAE"], places=9)
                else:
                    self.assertIsNone(m[s])
            self.assertEqual(m["ad"] is not None, rp.calibration_on(p, bit) and k["n_eval"] > 0)
        end, full = rp.metrics_at(p, p["d_last"]), pipeline.kpis(run)
        shown = [f"{end[s]:.2f}" for s in names] + [f"{end['pct_inside']:.1f}"]
        self.assertEqual(shown, ["41.67", "37.76", "32.64", "37.5"])
        self.assertEqual(shown, [f"{full[x]['MAE']:.2f}" for x in names.values()] + [f"{full['pct_inside']:.1f}"])
        state, _ = adaptation.replay(depth, run.result["rop"], run.zero_shot, PKG.method, PKG.K, 800.0)
        self.assertEqual((p["a"], p["b"]), (state.a, state.b))
        ad = np.array([np.nan if v is None else v for v in p["ad"]])
        ev_rows = np.asarray(run.adapt.eval)
        self.assertTrue(np.allclose(ad[ev_rows], state.adapted[ev_rows], atol=1e-4))
        self.assertTrue(np.isnan(ad[~ev_rows]).all())
        self.assertIsNone(adaptation.replay(depth, run.result["rop"], run.zero_shot, PKG.method, PKG.K,
                                            start - 0.5)[0])
        for frag in ("const n = bisectLeft(S.dArr, bit);", "const on = bit >= D.start;",
                     "vals.zs = D.cum.zs[n - 1] / c;", "100 * D.cum.inside[n - 1] / n"):
            self.assertIn(frag, replay_player.JS)
        # the Replay page CSS is sent with st.html: a "<" inside the style text makes Streamlit drop the whole block
        from ui import replay_style
        inner = replay_style.CSS[len("<style>"):-len("</style>")]
        self.assertTrue(replay_style.CSS.startswith("<style>") and replay_style.CSS.endswith("</style>"))
        self.assertEqual(inner.count("<"), 0)
        self.assertIn('html:not([data-rp-at-end="1"]) .st-key-rp_end { display: none !important; }', inner)
        self.assertIn("document.documentElement.dataset.rpAtEnd = atEnd", replay_player.JS)
        ev("UT-42", f"bits 300 / {start - 0.5:.1f} / {start:.0f} / 600.3 / 900 / {p['d_last']:.0f} m: player scores = "
                    f"pipeline.kpis above the bit; end of well {' / '.join(shown)} = Predict well; a, b and the "
                    f"calibrated values = adaptation.replay at 800 m")

    def test_ut63_grouped_legend_replay(self):
        """The Replay legend has the same groups, labels and line samples as Predict
        well (charts.legend_groups) plus the group "Replay" (lighter line below the bit, Out, Fill). "While
        drilling" is shown only while the Replay toggle is on (when="rolling", hidden by the player's JavaScript);
        Replay has no input-effect (SHAP) key."""
        from core import replay as rp
        from ui import replay_player
        run = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        p = rp.payload(run, PKG)
        t = charts.TOKENS["light"]
        ref = charts.legend_groups(t, True, run.adapt.d0, PKG.K, replay=True, rolling=True)
        self.assertEqual([(g["key"], g["title"], [i["label"] for i in g["items"]]) for g in p["legend"]],
                         [(k, h, [x[1] for x in items]) for k, h, items in ref])
        self.assertEqual([g["key"] for g in p["legend"]], ["pred", "rolling", "areas", "replay"])
        self.assertEqual([i["label"] for i in p["legend"][3]["items"]],
                         ["Lighter line below the bit = not drilled yet", "Out = outside typical range",
                          "Fill = a missing value was filled"])
        self.assertEqual([g["when"] for g in p["legend"]], [None, "rolling", None, None])
        # UAT C-32: the player shows the chart guide's key row with only the lines of the chosen method
        self.assertEqual(rp.METHOD_SERIES, {"model": ("actual", "zs"), "a": ("actual", "zs", "ad", "em"),
                                            "b": ("actual", "zs", "rl", "tm"),
                                            "both": ("actual", "zs", "ad", "em", "rl", "tm")})
        self.assertEqual([m["label"] for m in p["methods"]], ["Model only", "A · Calibrate once",
                                                              "B · Track while drilling (rolling)", "Compare A and B"])
        self.assertEqual(rp.default_method(p), "both")
        pc = replay_player.cached_payload.__wrapped__(None, None, None, run, PKG)
        for m, ser in rp.METHOD_SERIES.items():
            key = pc["keys"][m]
            self.assertEqual(texts.NAME_CAL in key, "ad" in ser, m)
            self.assertEqual(texts.NAME_ROLL in key and texts.NAME_TM in key, "rl" in ser, m)
            self.assertIn("Less reliable", key)
        self.assertIn('class="cg-keys"', pc["guide"])
        self.assertNotIn("Input effects (SHAP)", pc["guide"])  # Replay has no input effects
        self.assertIn("if (keys) keys.innerHTML = D.keys[S.method];", replay_player.JS)
        self.assertNotIn("Show rolling and trailing mean", replay_player.HTML)  # C-31: one control, the buttons
        # the bands: A's window (fixed) and B's last W m above the bit (moves with it)
        self.assertEqual((p["texts"]["a_band"], p["texts"]["b_band"], p["texts"]["mark"]),
                         ("A fitted here (260–410 m, first 150 m)", "B uses these 30 m",
                          "410 m · A switches on, B starts"))
        # X-3: the band is A's calibration window d0 .. d0 + K (adaptation.run: early = depth < d0 + K, with ROP),
        # exactly 150 m; its depths come from the run, and the depth axis has a tick at each end
        run = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        early = run.result.loc[np.asarray(run.adapt.early, bool), "depth_m"]
        self.assertEqual(p["band_ticks"], [run.adapt.d0, run.adapt.d0 + PKG.K])
        self.assertEqual(p["band_ticks"][1] - p["band_ticks"][0], 150.0)
        self.assertTrue(early.min() >= p["band_ticks"][0] and early.max() < p["band_ticks"][1])
        self.assertEqual(p["texts"]["a_band_short"], "A fitted here (260–410 m)")
        # X-3b: the Predict well chart uses the same band (charts.a_band): label, light-blue tint, blue depth
        # ticks at both ends (a 100 m label that would overlap one left out), the dashed line at the end
        ab = charts.a_band(run.adapt.d0, PKG.K, float(run.result["depth_m"].max() + 1))
        self.assertEqual((p["texts"]["a_band"], p["texts"]["a_band_short"], p["band_ticks"], p["band_opacity"]),
                         (ab["label"], ab["short"], ab["ticks"], ab["opacity"]))
        spec = json.dumps(pipeline.chart_spec(run, PKG, rolling=True), ensure_ascii=False)
        self.assertIn('"A fitted here (260–410 m, first 150 m)"', spec)
        self.assertIn('"color": "%s", "opacity": %s' % (charts.TOKENS["light"]["adapted"], ab["opacity"]), spec)
        self.assertIn('"label": "260"', spec)
        self.assertIn('"label": "410"', spec)
        self.assertIn('{"param": "brush", "empty": true}', spec)  # ticks only inside the zoom window
        self.assertEqual(charts.depth_labels([300, 400, 500], ab, 0.55), [300, 500])  # 400 is 10 m from 410
        self.assertEqual(charts.a_band_label(ab, 120), ab["short"])
        for frag in ("const bt = S.showA ? D.band_ticks.filter(", "bt.forEach(v =>",
                     "D.texts.a_band : D.texts.a_band_short"):
            self.assertIn(frag, replay_player.JS, frag)
        self.assertIn("const yT = Y(Math.max(bit - D.window_m, D.dmin)), yB = Y(bit);", replay_player.JS)
        ev("UT-63", "payload legend = charts.legend_groups; the player key row follows the method (Model only / A / B "
                    "/ Compare); no SHAP key; A and B bands")

    def test_ut67_replay_rolling_equals_predict_well(self):
        """Replay's rolling recalibration and trailing mean are Predict well's values
        (run.result, adaptation.rolling_and_trailing, same window and rules) on the scored depths ABOVE the bit,
        nothing below it; recomputed with only the actual ROP above the bit they are the same (no look-ahead); the
        two new tiles equal pipeline.kpis on the same depths; the player draws them only on rows above the bit."""
        from core import replay as rp
        from ui import replay_player
        run = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        p = rp.payload(run, PKG)
        depth = run.result["depth_m"].to_numpy(float)
        y = run.result["rop"].to_numpy(float)
        ev_rows = np.asarray(run.adapt.eval, bool)
        cfg = PKG.rolling
        for bit in (420.0, 600.3, 900.0, 1200.0, p["d_last"]):
            rl, tm = rp.rolling_above_bit(p, bit)
            above = depth < bit
            # nothing below the bit, nothing on depths that are not scored
            self.assertTrue(all(v is None for v, a, e in zip(rl, above, ev_rows) if not (a and e)))
            self.assertTrue(all(v is None for v, a, e in zip(tm, above, ev_rows) if not (a and e)))
            idx = np.flatnonzero(above & ev_rows)
            self.assertTrue(len(idx) > 0)
            got_rl, got_tm = np.array([rl[i] for i in idx]), np.array([tm[i] for i in idx])
            self.assertTrue(np.allclose(got_rl, run.result["rolling"].to_numpy(float)[idx], atol=1e-4))
            self.assertTrue(np.allclose(got_tm, run.result["trailing_mean"].to_numpy(float)[idx], atol=1e-4))
            # only depths above the bit: the same with the actual ROP below the bit removed
            r2, t2 = adaptation.rolling_and_trailing(depth, np.where(above, y, np.nan), run.zero_shot, cfg["window_m"],
                                                     cfg["min_rows"], cfg["gap_m"])
            self.assertTrue(np.allclose(got_rl, r2[idx], atol=1e-4) and np.allclose(got_tm, t2[idx], atol=1e-4))
            m, k = rp.metrics_at(p, bit), pipeline.kpis(run, mask=above)
            self.assertAlmostEqual(m["rl"], k["rolling"]["MAE"], places=9)
            self.assertAlmostEqual(m["tm"], k["trailing_mean"]["MAE"], places=9)
        end = rp.metrics_at(p, p["d_last"])
        self.assertEqual((f"{end['rl']:.2f}", f"{end['tm']:.2f}"), ("22.21", "23.36"))  # = Predict well
        self.assertEqual(p["labels"]["kpi_rl"], "B · Rolling")
        self.assertEqual(p["texts"]["kpi_tm"], "Trailing mean (no model)")  # C-33 row name
        self.assertEqual(p["caveat"], texts.ROLLING_HONEST)
        js, src = replay_player.JS, (APP / "ui" / "replay_player.py").read_text(encoding="utf-8")
        for frag in ("const hiRl = Math.min(n - 1, v1);", "if (S.rolling && D.has_rl && hiRl >= v0)",
                     "series(ctx, D.rl, d, v0, hiRl, sx, Y);", "series(ctx, D.tm, d, v0, hiRl, sx, Y);",
                     "if (D.cum.rl) vals.rl = D.cum.rl[n - 1] / c;",
                     "|| ((s === 'rl' || s === 'tm') && !D.has_rl);  // rolling and trailing mean always together",
                     "S.row('tm').title = ((tips.tm || '') + ' ' + D.caveat).trim();"):
            self.assertIn(frag, js)
        self.assertIn('class="rp-mbtns"', replay_player.HTML)  # C-31: the method buttons replace the switch
        self.assertIn("S.rolling = ser.includes('rl') && !!D.has_rl;", js)
        for s in ("rl", "tm"):
            self.assertIn(f'data-s="{s}"', replay_player.HTML)
        self.assertIn('.rp-row[data-s="rl"] .bar { background: ' + charts.ERROR_BAR["rolling"]["fill"],
                      replay_player._ROW_CSS)
        self.assertIn('.rp-row[data-s="tm"] .bar { background: ' + charts.ERROR_BAR["trailing_mean"]["fill"],
                      replay_player._ROW_CSS)
        self.assertIn("method: S.method", src)  # the choice survives a re-render
        ev("UT-67", "bits 420 / 600.3 / 900 / 1200 / end: Replay rolling / trailing = Predict well's values on the "
                    "scored depths above the bit, None below; same with the ROP below the bit removed; tiles = "
                    "pipeline.kpis above the bit; end 22.21 / 23.36 m/h")

    def test_ut68_replay_best_of_five(self):
        """The "✓ Best" mark of Replay considers all five shown predictions (model,
        calibrated, baseline, rolling, trailing mean), as the player's JavaScript."""
        from core import replay as rp
        from ui import replay_player
        base = dict(zs=10.0, ad=9.0, em=8.0, rl=7.0, tm=6.0)
        self.assertEqual(rp.best_at(base), "tm")
        self.assertEqual(rp.best_at(dict(base, rl=5.0)), "rl")
        self.assertEqual(rp.best_at(dict(base, rl=None, tm=None)), "em")
        self.assertEqual(rp.best_at(dict(zs=10.0, ad=None, em=None, rl=None, tm=None)), None)
        self.assertEqual(rp.best_at(base, "a"), "em")  # C-33: only the rows of the chosen method
        self.assertEqual(rp.best_at(base, "model"), None)
        self.assertIn("for (const s of Object.keys(vals)) if (!ser.includes(s)) vals[s] = null;", replay_player.JS)
        run = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        p = rp.payload(run, PKG)
        got = {bit: rp.best_at(rp.metrics_at(p, bit)) for bit in (500.0, 900.0, p["d_last"])}
        self.assertEqual(got[p["d_last"]], "rl")  # 22.21 < 23.36 < 32.64 < 37.76 < 41.67
        self.assertEqual(got[500.0], "ad")
        js = replay_player.JS
        self.assertIn("const vals = { zs: null, ad: null, em: null, rl: null, tm: null };", js)
        self.assertIn("const best = known.length > 1 ? known.reduce((a, b) => (b[1] < a[1] ? b : a))[0] : null;", js)
        ev("UT-68", f"best_at: synthetic cases tm / rl / em / none; F-4 at 500 / 900 / end m: {list(got.values())}")

    def test_ut69_honest_caveat_with_rolling(self):
        """The rolling recalibration and the trailing mean are always shown together and always
        with the honest caveat - summary, Predict well tiles, chart (toggle on), the rolling card, Replay tiles and
        the Replay "How replay works" text."""
        honest = texts.ROLLING_HONEST
        self.assertEqual(honest, "Without the model, a simple average of the last 30 m of measured ROP does about as "
                                 "well as rolling recalibration (tested on 8 folds: 5.13 vs 5.18 m/h; the difference "
                                 "is not significant, p = 0.64).")  # C-8; numbers read from rolling_summary.json
        self.assertTrue(texts.ROLLING_CAVEAT.endswith(honest))
        run = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        k = pipeline.kpis(run)
        self.assertIn(honest, " ".join(pipeline.run_summary(run, k, PKG.K)))
        pw = (APP / "app_pages" / "predict_well.py").read_text(encoding="utf-8")
        self.assertEqual(pw.count("texts.ROLLING_HONEST"), 4)  # tiles, toggle help, under the chart, B card (C-15)
        self.assertIn('if "rolling" in mae and "trailing_mean" in mae:', pw)
        self.assertIn('with explore_card, st.container(key="pw_cav"):', pw)  # shown with the lines
        # Replay (C-29 / C-33): no "How replay works" and no long paragraph; the caveat stays on the B rows (hover)
        rpg = (APP / "app_pages" / "replay.py").read_text(encoding="utf-8")
        self.assertNotIn('st.expander("How replay works")', rpg)
        from ui import replay_player
        self.assertIn("S.row('rl').title = ((tips.rl || '') + ' ' + D.caveat).trim();", replay_player.JS)
        from core import replay as rp
        pl = rp.payload(run, PKG)
        self.assertEqual(pl["caveat"], honest)
        # UAT C-4: each prediction row explains its term on hover
        self.assertEqual(pl["tips"], {"zs": texts.TERM_HELP["zero_shot"], "ad": texts.TERM_HELP["calibrated"],
                                      "rl": texts.TERM_HELP["rolling"], "tm": texts.TERM_HELP["trailing_mean"]})
        self.assertIn('help=texts.TERM_HELP["shap"]', (APP / "app_pages" / "single_point.py").read_text(encoding="utf-8"))
        ev("UT-69", "honest caveat in the summary, Predict well tiles / toggle help / under the chart, the rolling card "
                    "(UT-64), Replay B rows (hover)")


if __name__ == "__main__":
    unittest.main(verbosity=2)
