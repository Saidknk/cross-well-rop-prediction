"""Unit tests of the ROP prediction app, pages run through AppTest: Predict well, Single point, empty states, page
illustrations and the Model & limitations page (UT-47, UT-48, UT-64, UT-66, UT-74, UT-75, UT-76, UT-90, UT-92).

Shared set-up (temporary history database, the package, ev) in helpers.py, imported first.
Run from the project folder:  python -B -m unittest discover -s app/tests -v"""
import json
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import helpers  # first: temporary history database and sys.path, before any app module is imported
from helpers import APP, PROJECT, ev, f4_core, html_escape, COMMON_PARTS
from core import adaptation, charts, history, loading, pipeline, texts

PKG = None


def setUpModule():
    global PKG
    PKG = helpers.module_setup()


def tearDownModule():
    helpers.module_teardown(__name__)


class CoreTests(helpers.Helpers, unittest.TestCase):
    def test_ut47_f4_details_only_for_demo(self):
        """Bug: the expander "Details for test well F-4" showed after an uploaded CSV. Driven through the
        real Predict well page (Streamlit AppTest): after uploading test1_normal_well.csv and pressing Run
        prediction the page runs to the end without the expander; with the source "Try the demo well F-4" it
        is there. The page's chart-prefetch worker runs in a thread here (a spawned process would re-run the page
        script as its __main__ under AppTest); it builds the same specs. ui.common is imported afresh by the page
        inside AppTest (its custom components are registered at import time, per runtime)."""
        from concurrent.futures import ThreadPoolExecutor

        from streamlit.testing.v1 import AppTest
        import ui
        label = f"Details for test well F{texts.NBH}4"
        self._fresh_ui(*COMMON_PARTS)  # the modules ui.common re-exports (they register its components)
        old = sys.modules.pop("ui.common", None)
        had_attr = hasattr(ui, "common")
        if had_attr:
            delattr(ui, "common")

        def restore():
            if old is not None:
                sys.modules["ui.common"] = old
                ui.common = old
        self.addCleanup(restore)
        pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(pool.shutdown)
        at = AppTest.from_file(str(APP / "app_pages" / "predict_well.py"), default_timeout=600)
        at.run()  # empty state: imports ui.common; no chart job yet
        sys.modules["ui.common"]._chart_pool = lambda: pool
        own = pd.read_csv(loading.DEMO_CSV).head(600).to_csv(index=False).encode("utf-8")
        at.file_uploader[0].upload("test1_normal_well.csv", own, "text/csv").run()
        at.button(key="pw_run").click().run()
        self.assertEqual([e.message for e in at.exception], [])
        upload_labels = [e.label for e in at.expander]
        self.assertIn("Predictions CSV", [b.label for b in at.get("download_button")])  # the page ran to section 5
        self.assertNotIn(label, upload_labels)
        at.radio[0].set_value(f"Try the demo well F{texts.NBH}4").run()
        self.assertEqual([e.message for e in at.exception], [])
        demo_labels = [e.label for e in at.expander]
        self.assertNotIn(label, demo_labels)  # UAT C-9: removed for the demo too (on Model & limitations)
        # UAT C-13 / C-14: Explain one depth works with the SHAP switch off; both quick buttons draw the sentence,
        # the waterfall and the three cards without an exception (a depth with no input pushing ROP up included)
        for b in ("pw_jump_err", "pw_jump_out"):
            at.button(key=b).click().run()
            self.assertEqual([e.message for e in at.exception], [], b)
            md = " ".join(m.value for m in at.markdown)
            self.assertIn('<p class="pw-why-s">At <b>', md, b)
            self.assertEqual(len(re.findall(r'<div class="pw-wf-card(?: sel)?">', md)), 3, b)
        # UAT C-18 / C-19 / C-20: no results table, a one-line exports note, one Chart card with PNG and SVG
        self.assertFalse([e for e in at.expander if e.label.startswith("Results table")])
        self.assertIn("To print this run, use the Run report.", [c.value for c in at.caption])
        self.assertEqual(sum('<span class="t">Chart</span>' in m.value for m in at.markdown), 1)
        ev("UT-47", f"upload test1_normal_well.csv (600 rows) + Run: expanders {upload_labels}, no F-4 details; "
                    f"demo source: no '{label}' either (UAT C-9)")

    def test_ut48_short_well_not_calibrated_on_both_pages(self):
        """A well that ends before d0 + 150 m is not calibrated on Predict well, as on Replay (where a
        and b are fitted only once the bit passes d0 + 150 m). No a, b on the Calibration card, in the Replay
        payload or in the history row; adaptation.run itself (the validated calibration code) still fits
        (UT-13), and a well longer than 150 m keeps its a, b. Both pages are driven through Streamlit AppTest."""
        from concurrent.futures import ThreadPoolExecutor

        from streamlit.testing.v1 import AppTest
        import ui
        from core import replay as core_replay
        short = pd.read_csv(loading.DEMO_CSV).iloc[:106]
        d0 = float(short["depth_m"].min())
        end = d0 + PKG.K
        want = f"Not calibrated: the well ends before {end:.0f} m (the first {PKG.K:g} m are not complete)"
        self.assertLess(float(short["depth_m"].max()), end)
        # core: the pipeline run both pages use
        run = pipeline.run_well(short.copy(), PKG)
        a = run.adapt
        self.assertTrue(a.has_actual)
        self.assertEqual((a.rule, a.used, a.a, a.b, a.b_unclipped, a.early_mean_value), ("short_well", False, None,
                                                                                          None, None, None))
        self.assertEqual(a.status_text(), want)
        self.assertTrue(run.result["adapted"].isna().all())
        raw = adaptation.run(short["depth_m"], short["rop"], run.zero_shot, PKG.method, PKG.K)
        self.assertTrue(raw.used and raw.a is not None)  # the calibration code is unchanged: it still fits
        rec = pipeline.history_record(run, PKG, "s", "csv", file_name="short.csv")
        self.assertEqual((rec["adaptation_used"], rec["adaptation_rule"], rec["a"], rec["b"], rec["b_unclipped"],
                          rec["b_clipped"]), (0, "short_well", None, None, None, None))
        # a well longer than 150 m: unchanged (same a, b as adaptation.run)
        _, _, p4, r4 = f4_core()
        full = pipeline.run_well(pd.read_csv(loading.DEMO_CSV), PKG).adapt
        self.assertEqual((full.rule, full.a, full.b), (r4.rule, r4.a, r4.b))
        # Replay payload: no a, b, the same status text
        pl = core_replay.payload(run, PKG)
        self.assertEqual((pl["used"], pl["a"], pl["b"], pl["not_used_text"]), (False, None, None, want))
        # Predict well page (AppTest), as UT-47
        self._fresh_ui(*COMMON_PARTS)  # the modules ui.common re-exports (they register its components)
        old = sys.modules.pop("ui.common", None)
        had_attr = hasattr(ui, "common")
        if had_attr:
            delattr(ui, "common")

        def restore():
            if old is not None:
                sys.modules["ui.common"] = old
                ui.common = old
        self.addCleanup(restore)
        pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(pool.shutdown)
        at = AppTest.from_file(str(APP / "app_pages" / "predict_well.py"), default_timeout=600)
        at.run()
        sys.modules["ui.common"]._chart_pool = lambda: pool
        name = "test_short_well_with_a_long_file_name_100m.csv"
        at.file_uploader[0].upload(name, short.to_csv(index=False).encode("utf-8"), "text/csv").run()
        at.button(key="pw_run").click().run()
        self.assertEqual([e.message for e in at.exception], [])
        md = " ".join(m.value for m in at.markdown)
        self.assertIn(html_escape(want) + ".", md)
        # no "Calibrated = a + b × Model" with a, b (the rolling card has a formula of its own)
        self.assertNotIn('aria-label="Calibrated equals a plus b times Model', md)
        self.assertNotIn(f"{raw.a:.2f}", md)
        # Replay page (AppTest), with the well just run on Predict well. ui.replay_player registers its component in
        # the Streamlit runtime that is current when the module is imported; another test (UT-42) may have imported
        # it already, outside this AppTest's runtime, so it is imported afresh here (and the old module put back).
        old_rp = sys.modules.pop("ui.replay_player", None)
        if hasattr(ui, "replay_player"):
            delattr(ui, "replay_player")

        def restore_rp():
            if old_rp is not None:
                sys.modules["ui.replay_player"] = old_rp
                ui.replay_player = old_rp
        self.addCleanup(restore_rp)
        rp = AppTest.from_file(str(APP / "app_pages" / "replay.py"), default_timeout=600)
        rp.session_state["pw_last"] = at.session_state["pw_last"]
        rp.session_state["rp_player"] = {"well": f"Last uploaded well: {name}"}
        rp.run()
        self.assertEqual([e.message for e in rp.exception], [])
        self.assertEqual([w.value for w in rp.warning], [])
        src = (APP / "ui" / "replay_player.py").read_text(encoding="utf-8")
        self.assertIn("S.el.sel.title = D.well", src)  # full well name as a tooltip on the selector
        ev("UT-48", f"106 rows ({d0:.0f}-{short.depth_m.max():.0f} m): rule short_well, a/b None (adaptation.run "
                    f"alone: a {raw.a:.2f}, b {raw.b:.2f}, not shown); card '{want}.'; Replay payload used False, "
                    f"a/b None; history a/b/b_unclipped None; F-4 a {full.a:.3f}, b {full.b:.3f} unchanged; Replay "
                    f"page with '{name}': no exception")

    def test_ut64_rolling_card(self):
        """Predict well card "Rolling recalibration (while drilling)" under the
        Calibration card: shown when the well has actual ROP (formula, three short lines, the honest caveat, this
        well's rolling and trailing-mean errors = the error tiles, More detail), not shown without actual ROP.
        Driven through the real page (AppTest) for both cases."""
        from concurrent.futures import ThreadPoolExecutor

        from streamlit.testing.v1 import AppTest
        demo = pd.read_csv(loading.DEMO_CSV, dtype=str)
        run = pipeline.run_well(demo, PKG)
        k = pipeline.kpis(run)
        c = pipeline.rolling_card(run, k, PKG)
        self.assertEqual(c["title"], "B · Track while drilling (rolling)")
        self.assertEqual((c["window"], c["min_rows"], c["gap"]), (30.0, 5, 0.0))
        self.assertEqual(c["caveat"], "Without the model, a simple average of the last 30 m of measured ROP does about "
                                      "as well as rolling recalibration (tested on 8 folds: 5.13 vs 5.18 m/h; the "
                                      "difference is not significant, p = 0.64).")
        self.assertEqual((f"{c['rolling']['MAE']:.2f}", f"{c['trailing']['MAE']:.2f}"), ("22.21", "23.36"))
        self.assertEqual(c["rolling"], k["rolling"])
        self.assertEqual(len(c["lines"]), 3)
        self.assertIn("nothing below the bit is used", c["lines"][0])
        self.assertIn("nested validation", c["lines"][1])
        self.assertIn("added later", c["lines"][2])
        # the caveat numbers are those of the pipeline step
        summ = json.loads((PROJECT / "results_v3" / "modelling" / "rolling" / "rolling_summary.json").read_text())
        w = summ["wilcoxon_rolling_vs_trailing_mean"]["G=0"]["MAE"]
        self.assertEqual((f"{w['trailing_macro']:.2f}", f"{w['rolling_macro']:.2f}", f"{w['p']:.2f}"),
                         ("5.13", "5.18", "0.64"))
        no_rop = demo.drop(columns=["rop"])
        self.assertIsNone(pipeline.rolling_card(pipeline.run_well(no_rop, PKG), pipeline.kpis(
            pipeline.run_well(no_rop, PKG)), PKG))
        pw = (APP / "app_pages" / "predict_well.py").read_text(encoding="utf-8")
        self.assertIn("        adjust_cards()", pw)  # UAT C-15: A and B side by side
        # the page (AppTest): no actual ROP -> no card; the demo well -> the card with its values
        self._fresh_ui("common")
        pool = ThreadPoolExecutor(max_workers=1)
        self.addCleanup(pool.shutdown)
        at = AppTest.from_file(str(APP / "app_pages" / "predict_well.py"), default_timeout=600)
        at.run()
        sys.modules["ui.common"]._chart_pool = lambda: pool
        at.file_uploader[0].upload("no_rop.csv", pd.read_csv(loading.DEMO_CSV).drop(columns=["rop"]).head(500)
                                   .to_csv(index=False).encode("utf-8"), "text/csv").run()
        at.button(key="pw_run").click().run()
        self.assertEqual([e.message for e in at.exception], [])
        md = " ".join(m.value for m in at.markdown)
        self.assertIn("No accuracy check for this file", md)  # the page ran on
        self.assertIn(texts.METHOD_B, md)  # C-15: the B card is always there, next to A
        self.assertIn("Needs actual ROP in the file.", md)
        self.assertNotIn('<span class="n">Rolling</span>', md)
        at.radio[0].set_value(f"Try the demo well F{texts.NBH}4").run()
        self.assertEqual([e.message for e in at.exception], [])
        md = " ".join(m.value for m in at.markdown)
        self.assertIn("How the prediction is adjusted", md)
        self.assertIn("its error over the last <b>30 m</b>", md)
        self.assertIn(html_escape(c["caveat"]), md)  # the honest caveat, in amber
        self.assertIn('<span class="n">Rolling</span><span class="bar"><i style="width:', md)
        self.assertIn('<span class="v">22.21</span>', md)
        self.assertIn('<span class="v">23.36</span>', md)
        self.assertEqual([e.label for e in at.expander].count("Details for reviewers"), 2)  # A + B, collapsed
        self.assertLess(md.index(texts.METHOD_A), md.index(texts.METHOD_B))
        # C-15: a and b once (the formula); C-16: no fixed F-4 numbers; C-17: no inclination / mud density note
        self.assertEqual(md.count("Calibrated = <b>"), 1)
        self.assertNotIn("a = 11.501", md)
        self.assertNotIn(texts.ADAPTATION_F4_HELP, md)
        self.assertNotIn("No look-ahead (chronological safety)", " ".join(c.value for c in at.caption))
        ev("UT-64", f"cards A/B side by side: demo -> formula, error bars, caveat, rolling 22.21 / trailing 23.36 m/h, "
                    f"Details for reviewers; upload without ROP -> B says it needs actual ROP")

    def test_ut66_single_point_rounding_keeps_prediction(self):
        """"Load example" shows the values rounded with one rule per unit
        (texts.VALUE_DEC) and the model still receives the exact values of the file, so the example prediction
        stays 50.45 m/h. Item 5: the info box says that calibration (first 150 m) and rolling recalibration (last
        30 m drilled) need actual ROP, so neither applies to a single depth, and links to Predict well and Replay.
        Driven through the real page (AppTest)."""
        from streamlit.testing.v1 import AppTest
        demo = pd.read_csv(loading.DEMO_CSV, dtype=str, keep_default_na=False)
        row = demo[pd.to_numeric(demo["depth_m"]) == 693].iloc[0]
        cols = ["depth_m", "wob", "rpm", "flow", "torque", "spp", "mud_density", "hook_load", "inclination"]
        shown = {c: texts.display_value(row[c], c) for c in cols}
        self.assertEqual(shown, dict(depth_m="693", wob="4.73", rpm="189", flow="4495", torque="5.37", spp="14188",
                                     mud_density="1.03", hook_load="999.4", inclination="9.54"))
        exact = pipeline.single_point({c: float(row[c]) for c in cols}, PKG)["prediction"]
        rounded = pipeline.single_point({c: float(shown[c]) for c in cols}, PKG)["prediction"]
        self.assertEqual(f"{exact:.2f}", "50.45")
        info = texts.SINGLE_POINT_INFO.format(K=PKG.K, w=PKG.rolling["window_m"])
        self.assertEqual(info, "Calibration and rolling need ROP already measured in the well, so they can't be "
                               "used for a single depth. Use Predict well ROP or Replay for them.")  # C-27
        self._fresh_ui("common")
        at = AppTest.from_file(str(APP / "app_pages" / "single_point.py"), default_timeout=600)
        at.run()
        at.button(key="sp_example").click().run()
        self.assertEqual({c: at.text_input(key=f"sp_{c}").value for c in cols}, shown)
        next(b for b in at.button if b.label == "Predict").click().run()
        # AppTest runs the page without the app's st.navigation, so st.page_link cannot resolve a page there (as for
        # the Predict well link before this change); it is the last element of the page. No other exception.
        excs = [e.message for e in at.exception]
        self.assertTrue(all(m.startswith("Could not find page: `app_pages/") for m in excs), excs)
        self.assertEqual(at.metric[0].value, "50.45 m/h")
        self.assertEqual(at.session_state["sp_result"]["prediction"], exact)  # exact values reached the model
        md = " ".join(m.value for m in at.markdown)
        self.assertIn(html_escape(info), md)
        # UAT C-22 (fallback): the hint under a box without a status; C-24: the orange values are counted too
        self.assertIn("Press Enter to check the value", md)
        from core import reliability
        n_out = len(reliability.precheck({c: float(shown[c]) for c in cols}, PKG.ranges)["fields_outside"])
        self.assertEqual("outside the typical range, so the prediction will be less reliable." in md, n_out > 0)
        at.text_input(key="sp_rpm").set_value("1").run()  # valid, far below the typical range
        md = " ".join(m.value for m in at.markdown)
        n2 = len(reliability.precheck({**{c: float(shown[c]) for c in cols}, "rpm": 1.0}, PKG.ranges)["fields_outside"])
        self.assertGreater(n2, n_out)
        self.assertIn(f"▲ {texts.count(n2, 'value')} {'is' if n2 == 1 else 'are'} outside the typical range, so the "
                      "prediction will be less reliable.", md)
        sp = (APP / "app_pages" / "single_point.py").read_text(encoding="utf-8")
        self.assertIn('st.page_link("app_pages/predict_well.py", label="Go to Predict well ROP →")', sp)
        self.assertIn('st.page_link("app_pages/replay.py", label="Go to Replay →")', sp)
        self.assertLess(sp.index("texts.SINGLE_POINT_INFO.format"), sp.index('st.page_link("app_pages/replay.py"'))
        ev("UT-66", f"Load example shows {list(shown.values())}; prediction with the exact file values "
                    f"{exact:.4f} -> 50.45 m/h on the page (rounded values alone would give {rounded:.4f}); info box "
                    "text and links to Predict well and Replay")

    def test_ut74_page_illustrations(self):
        """Each of the five pages shows its own original illustration in its header card (Predict well
        calibration_vs_rolling, Single point single_point_bit, Replay replay_drilling, History history_logbook, Model &
        limitations model_pipeline): a self-contained SVG (no image, link or script) drawn only in the palette of
        hero_rig.svg / Home and the app's chart and input colours, inlined from
        app/static/images (not in the MD5 manifest). The page CSS has no "<" (UT-37 rule)."""
        import xml.etree.ElementTree as ET
        from ui import page_art
        imgs = APP / "static" / "images"
        hexes = lambda s: {h.upper() for h in re.findall(r"#[0-9A-Fa-f]{6}\b", s)}
        palette = set().union(*(hexes(p.read_text(encoding="utf-8")) for p in (
            imgs / "hero_rig.svg", APP / "app_pages" / "home.py",
            APP / "ui" / "home_style.py", APP / "ui" / "findings.py")))
        # colours of Home elements since removed (the validation drawing, the old step band), still used by the art
        palette |= {"#C9D4E2", "#F0F3F7"}
        palette |= {charts.ERROR_BAR["adapted"]["fill"], charts.ERROR_BAR["rolling"]["fill"]}
        palette |= {c.upper() for k in ("wob", "rpm", "flow") for c in charts.VAR_COLORS[k]}
        manifest = (APP / "package_manifest.json").read_text(encoding="utf-8")
        ns = "{http://www.w3.org/2000/svg}"
        self.assertEqual(page_art.ART, {"predict_well": "calibration_vs_rolling.svg",
                                        "single_point": "single_point_bit.svg", "replay": "replay_drilling.svg",
                                        "history": "history_logbook.svg", "model_limitations": "model_pipeline.svg"})
        for page, name in page_art.ART.items():
            raw = (imgs / name).read_text(encoding="utf-8")
            root = ET.fromstring(raw)
            tags = {el.tag.replace(ns, "") for el in root.iter()}
            for bad in ("image", "foreignObject", "script", "a", "use", "style"):
                self.assertNotIn(bad, tags, name)
            self.assertNotIn("href", raw)
            self.assertEqual(raw.count("http://"), 1, name)
            self.assertEqual(root.get("role"), "img")
            self.assertTrue(root.find(ns + "title").text and root.find(ns + "desc").text, name)
            self.assertLessEqual(hexes(raw), palette, (name, hexes(raw) - palette))
            self.assertNotIn(name, manifest)
            src = (APP / "app_pages" / f"{page}.py").read_text(encoding="utf-8")
            hero = src[src.index('with st.container(key="' + ("rp" if page == "replay" else "pw") + '_hero")'):]
            hero = hero[:hero.index(f'page_art.hero_art("{page}"')]
            self.assertIn('with st.container(key="pa_text"):', hero)  # the header card: text, then the art
            self.assertIn('with st.container(key="pa_art' + ('_wide' if page == "model_limitations" else '') + '"):',
                          hero)
            self.assertIn("st.html(page_art.CSS)", src)
            at = self._run_page(f"{page}.py")
            excs = [e.message for e in at.exception]
            self.assertEqual(excs, [], page)
            md = next((m.value for m in at.markdown if f'data-art="{name}"' in m.value), "")
            self.assertIn(f'<title id="{name[:-4]}-title">', md, page)
            self.assertIn('role="img" style="display:block;max-width:100%;height:auto"', md)
        css = page_art.CSS[len("<style>"):-len("</style>")]
        self.assertEqual(css.count("<"), 0)
        self.assertEqual(css.count("{"), css.count("}"))
        self.assertIn(".pa-art svg { display: block; height: 160px !important;", css)
        self.assertIn("@media screen and (max-width: 900px) {\n  .st-key-pw_hero:has(.st-key-pa_art), "
                      ".st-key-rp_hero:has(.st-key-pa_art) { grid-template-columns: minmax(0, 1fr); }", css)
        ev("UT-74", "five pages show their own illustration in the header card (text | art, below on a narrow "
                    "screen, 160 px); SVGs self-contained, palette = Home page colours (hero_rig.svg, Home styles) + "
                    "chart and input colours; not in the manifest; page CSS without '<'")

    def test_ut75_empty_states(self):
        """With an EMPTY history database (a temporary one; the shipped app/data/history.db is never used): History
        shows the empty state (the logbook drawing, "No saved runs yet. Run Predict well or Single point and your runs
        will appear here." and a Predict well button) and Home's recent-runs card shows its small empty state with
        the same button. After one saved run neither empty state appears: Home shows "1 saved run" and its Open
        history button, History its overview. Home keeps "150 m" together (no-break space)."""
        from ui import page_art
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        db = Path(tmp) / "empty_history.db"
        saved = history.DB_PATH
        history.DB_PATH = db
        self.addCleanup(setattr, history, "DB_PATH", saved)
        history.connect(db).close()  # the app's own schema, 0 rows
        conn = history.connect(db)
        self.assertEqual(history.read_runs(conn), [])
        conn.close()
        self.assertEqual(page_art.EMPTY_RUNS, "No saved runs yet. Run Predict well ROP or Single point and your runs "
                                              "will appear here.")
        # empty: History
        at = self._run_page("history.py")
        self.assertEqual([e.message for e in at.exception], [])
        md = " ".join(m.value for m in at.markdown)
        self.assertIn('<div class="pa-logbook">', md)
        self.assertIn('<p class="pa-empty-t">No saved runs yet.</p><p class="pa-empty-d">Run Predict well ROP or Single '
                      'point and your runs will appear here.</p>', md)
        self.assertEqual([b.label for b in at.button if b.key == "hs_empty_predict"], ["Predict a well →"])
        # empty: Home
        at = self._run_page("home.py")
        self.assertEqual([e.message for e in at.exception], [])
        runs_md = next(m.value for m in at.markdown if 'class="hm-runs' in m.value)
        self.assertIn('<div class="hm-runs hm-runs-empty"><div class="pa-logbook-s">', runs_md)
        self.assertIn('<p class="hm-runs-t">No saved runs yet</p><p class="hm-runs-d">Run Predict well ROP or Single point '
                      'and your runs will appear here.</p>', runs_md)
        self.assertNotIn("0 saved runs", runs_md)
        # X-6: renamed "Predict well ROP →"; it opens Predict well at step 1 - upload source, no earlier upload or
        # run kept, the demo neither chosen nor run
        self.assertEqual([b.label for b in at.button if b.key == "hm_empty_predict"], [f"{texts.PAGE_PREDICT} →"])
        at.session_state["pw_upload"], at.session_state["pw_run_key"] = "old", ("m",)
        next(b for b in at.button if b.key == "hm_empty_predict").click().run()  # switch_page fails without navigation
        self.assertEqual(at.session_state["pw_source"], "upload")
        self.assertFalse("pw_upload" in at.session_state or "pw_run_key" in at.session_state)
        pw = self._run_page("predict_well.py")  # how Predict well opens: upload chosen, no file, no run
        self.assertEqual([e.message for e in pw.exception], [])
        self.assertEqual(pw.radio(key="pw_src_radio").value, "Upload a CSV")
        self.assertIn("No file yet.", " ".join(m.value for m in pw.markdown))
        self.assertFalse(any("pwc_head" in str(getattr(c, "key", "")) for c in pw.main.children.values()))
        self.assertEqual([b for b in at.button if b.key == "hm_history"], [])
        # one saved run: no empty state
        conn = history.connect(db)
        history.write_run(conn, dict(session_id=history.new_session_id(), timestamp_utc=history.now_utc(),
                                     input_mode="demo_f4", binned=0, rows_total=957, rows_rejected=0,
                                     rows_predicted=957, model_md5=PKG.md5s["final_model.joblib"],
                                     config_md5=PKG.md5s["adaptation_config.json"],
                                     ranges_md5=PKG.md5s["training_ranges_v3.json"], app_version="core-0.1",
                                     adaptation_used=1, pct_rows_inside=37.5, pct_rows_filled=1.4))
        conn.close()
        at = self._run_page("home.py")
        self.assertEqual([e.message for e in at.exception], [])
        runs_md = next(m.value for m in at.markdown if 'class="hm-runs' in m.value)
        self.assertNotIn("hm-runs-empty", runs_md)
        self.assertIn("<b>1</b> saved run ·", runs_md)
        self.assertEqual([b.key for b in at.button if b.key in ("hm_history", "hm_empty_predict")], ["hm_history"])
        at = self._run_page("history.py")
        self.assertEqual([e.message for e in at.exception], [])
        md = " ".join(m.value for m in at.markdown)
        self.assertNotIn("pa-empty-t", md)
        # UAT C-36: the run is of another session - "This session" (default) has none and points to "All sessions"
        self.assertIn("No runs in this session yet", md)
        self.assertIn("Choose “All sessions”", md)
        self.assertEqual([b for b in at.button if b.key == "hs_empty_predict"], [])
        at.segmented_control(key="hist_scope").set_value("All sessions").run()
        self.assertEqual([e.message for e in at.exception], [])
        md = " ".join(m.value for m in at.markdown)
        self.assertIn('<div class="hs-stats">', md)
        self.assertIn("Runs saved · all sessions", md)
        ev("UT-75", "temporary empty database: History and Home show their empty states (logbook, text, Predict well "
                    "button); after one saved run: Home '1 saved run' + Open history, History overview, no empty "
                    "state; Home step 3 keeps '150 m' together")

    def test_ut76_page_art_numbers(self):
        """The numbers and colours in the page illustrations come from the project files: model_pipeline.svg - the
        wellbores of the dataset, the model inputs and model type of adaptation_config.json, the families of the
        nested validation (snapshot) and the locked test well (dataset locked_test); calibration_vs_rolling.svg -
        the calibration window K and the rolling window, in the chart colours of calibrated and rolling;
        single_point_bit.svg - WOB, RPM and flow in the shared input colours."""
        import xml.etree.ElementTree as ET
        imgs = APP / "static" / "images"
        ns = "{http://www.w3.org/2000/svg}"
        words = lambda name: [t.text for t in ET.fromstring((imgs / name).read_text(encoding="utf-8")).iter(ns + "text")]
        d = pd.read_csv(PROJECT / "data_v3" / "volve_17_5_rop_v3.csv", usecols=["wellbore", "family", "locked_test"])
        locked = sorted(d.loc[d["locked_test"], "family"].unique())
        self.assertEqual(locked, ["F-4"])
        snap = json.loads((APP / "static" / "validation_snapshot.json").read_text(encoding="utf-8"))
        n_fam = snap["lightgbm"]["calibration_helped"]["of"]
        self.assertEqual(n_fam, d.loc[~d["locked_test"], "family"].nunique())
        # UAT C-42: two plain caption lines per step
        want = ["Volve data", f"{d['wellbore'].nunique()} real wellbores", "North Sea", "Clean & features",
                f"{len(PKG.config['features'])} drilling inputs", "→ ROP", "Nested validation",
                f"tested on {n_fam} well groups,", "each left out in turn", "Final model",
                f"{PKG.config['model_type']}, fixed after", "testing (no more changes)", "Locked test",
                f"{locked[0]}, never seen,", "evaluated once"]
        self.assertEqual(words("model_pipeline.svg"), want)
        self.assertEqual(want[1::3], ["10 real wellbores", "12 drilling inputs", "tested on 8 well groups,",
                                      "LightGBM, fixed after", "F-4, never seen,"])
        cal = words("calibration_vs_rolling.svg")
        self.assertIn(f"Calibration: first {PKG.K:g} m", cal)
        self.assertIn(f"Rolling: last {PKG.rolling['window_m']:g} m drilled", cal)
        self.assertEqual([w for w in cal if w.startswith("(")], ["(once)", "(every metre)"])
        raw = (imgs / "calibration_vs_rolling.svg").read_text(encoding="utf-8")
        for k in ("adapted", "rolling"):
            self.assertIn(f'fill="{charts.ERROR_BAR[k]["fill"]}"', raw)
        raw = (imgs / "single_point_bit.svg").read_text(encoding="utf-8")
        for k in ("wob", "rpm", "flow"):
            self.assertIn(f'"{charts.VAR_COLORS[k][0]}"', raw)
        self.assertIn("one depth", words("single_point_bit.svg"))
        self.assertEqual([w for w in words("replay_drilling.svg")],
                         ["drilled", "bit", "moves down metre by metre", "not drilled yet"])
        ev("UT-76", f"model_pipeline labels {want[1::3]} = dataset / adaptation_config / snapshot; calibration "
                    f"{PKG.K:g} m and rolling {PKG.rolling['window_m']:g} m in the chart colours; WOB / RPM / flow in "
                    "the input colours; Replay labels")

    # ---------------------------------------------------------------- Model & limitations tidy
    def test_ut90_model_page_tidy(self):
        """Model & limitations (UAT C-46 to C-54). Validation: the dot chart "Did calibration help? One row per well
        group" (group headings, verdicts from the snapshot, helped groups bold), "Exact numbers and statistics" (the two
        tests side by side, the model comparison), the flag card (inside green, outside striped orange, 3.5× in an
        orange box) and "How the flag is defined" without the two error numbers. Inputs: one table sorted by
        importance. Limitations: Model, Data, Use, three cards each with "More"; no "Full limitation details".
        Technical: the reproducibility message, MD5s behind a button, the glossary without result numbers."""
        import json as _json
        ml = self._run_page("model_limitations.py")
        self.assertEqual([e.message for e in ml.exception], [])
        self.assertEqual([e.label for e in ml.expander],
                         ["Exact numbers and statistics", "How F‑4 was tested", "How the flag is defined",
                          "Exact values for reviewers (p1 / p99, model column names, SHAP method)",
                          "Show file hashes (MD5)"])
        exp = {e.label: " ".join(m.value for m in e.markdown) for e in ml.expander}
        md = [m.value for m in ml.markdown]
        allmd = " ".join(md)
        snap = loading.verify_snapshot()
        lgb, f4 = snap["lightgbm"], snap["f4"]
        # C-46: the dot chart, from the snapshot
        spec = charts.calibration_dots(lgb["families"])
        vl = [_json.loads(c.proto.spec) for c in ml.get("vega_lite_chart")]
        self.assertEqual(len(vl), 1)
        self.assertEqual(vl[0]["layer"][0]["encoding"]["y"]["sort"], spec["layer"][0]["encoding"]["y"]["sort"])
        self.assertEqual(spec["layer"][0]["encoding"]["y"]["sort"],
                         ["MOTOR, SHALLOW", "F-7", "F-9", "RSS, DEEP", "F-1", "F-10", "F-11", "F-12", "F-14", "F-15"])
        rows = spec["datasets"][(spec.get("data") or spec["layer"][0]["data"])["name"]]
        verdict = {r["family"]: r["verdict"] for r in rows}
        self.assertEqual(verdict, {f["family"]: charts.calibration_verdict(f["zero_shot"], f["adapted"])[0]
                                   for f in lgb["families"]})
        self.assertEqual((verdict["F-7"], verdict["F-9"], verdict["F-1"], verdict["F-15"]),
                         ("worse +6.2", "about the same", "helped −0.8", "helped −2.4"))
        helped = charts.helped_families(lgb["families"])
        self.assertEqual(helped, ["F-1", "F-12", "F-15"])
        self.assertIn(_json.dumps(helped), spec["layer"][0]["encoding"]["y"]["axis"]["labelFontWeight"]["condition"]["test"])
        self.assertEqual([r["family"] for r in rows if r["verdict"].startswith("helped")], helped)
        self.assertIn("Calibration helped in <b>3 of 8</b> groups (F-1, F-12, F-15)", allmd)
        self.assertIn("Average error: LightGBM <b>9.59</b> · A · Calibrated <b>11.11</b> · Baseline <b>11.94</b> m/h",
                      allmd)
        # C-50: the two tests and the model comparison
        st_ = exp["Exact numbers and statistics"]
        for s in ('9.59 → <b class="up">11.11</b>', '9.48 → <b class="up">12.70</b>', "<b>3</b> of 8", "<b>2</b> of 8",
                  "p = 0.31 · not significant", "p = 0.109 · not significant",
                  "Both say the same: on average, calibration did not help.", "type fixed in every group"):
            self.assertIn(s, st_, s)
        bars = re.findall(r'<span class="l">(.*?)</span><span class="trk">.*?<span class="v">(.*?)</span>', st_)
        self.assertEqual(bars, [("Training average", "15.18"), ("Random Forest", "12.53"), ("Ridge", "9.76"),
                                ("LightGBM ✓", "9.59")])
        # C-48: the flag card
        flag = next(m for m in md if "larger error" in m)
        self.assertIn(f"background:{charts.RELI_INSIDE}", flag)
        self.assertIn("repeating-linear-gradient", flag)
        self.assertIn('<p class="n">3.5× larger error</p>', flag)
        fd = exp["How the flag is defined"]
        for s in ("▲ Out", "● Fill", "Read it as"):
            self.assertIn(s, fd)
        for s in (f"{f4['inside']['mae']:.2f}", f"{f4['outside']['mae']:.2f}"):
            self.assertNotIn(s, fd)
        f4d = exp["How F‑4 was tested"]
        for s in ("training", "tuning", "model selection", "calibration settings", f"<b>{f4['n_eval']}</b>",
                  f"a = {f4['a']:.2f} · b = {f4['b']:.2f}", f"b hit its limit (fitted {f4['b_fitted']:.2f}, capped "
                  f"at {f4['b']:g})"):
            self.assertIn(s, f4d, s)
        # C-51: one inputs table, sorted by importance, each row in its input's colour
        tbl = next(m for m in md if 'class="ml-tbl ml-rtbl"' in m)
        rank = sorted(snap["contributions"]["mean_abs"].items(), key=lambda kv: -kv[1])
        names = re.findall(r'<td class="nm"><span class="ml-idot"[^>]*></span><b>(.*?)</b>', tbl)
        self.assertEqual(names, [html_escape(texts.feature_name(f)) for f, _ in rank])
        self.assertEqual(tbl.count("<th>"), 6)
        for f, v in rank:
            self.assertIn(f"background:{charts.why_color(f)}\"></span><span class=\"v\">{v:.2f}</span>", tbl, f)
        for c, _, _ in charts.INPUT_TRACKS:
            self.assertIn(f"background:{charts.input_tint(c)}", tbl, c)
        self.assertEqual(tbl.count('<span class="ml-derived">derived: '), 3)
        self.assertFalse([m for m in md if "How ranges are used" in m])
        xv = exp["Exact values for reviewers (p1 / p99, model column names, SHAP method)"]
        for f in PKG.features:
            self.assertIn(f"{PKG.ranges[f]['p1']:.6g}", xv)
            self.assertIn(f"{PKG.ranges[f]['p99']:.6g}", xv)
        # C-52: limitations, Model first
        heads = re.findall(r'<span class="t">(Model|Data|Use)</span>', allmd)
        self.assertEqual(heads, ["Model", "Data", "Use"])
        titles = re.findall(r'<div class="ml-lcard"[^>]*><p class="t">(.*?)</p>', allmd)
        self.assertEqual(titles, ["Cannot predict beyond what it saw", "Gets the trend right, not the level",
                                  "Calibration did not help on average", "Only 8 well groups and 1 test well",
                                  "Very high ROP removed", "Some inputs are approximate",
                                  "Volve, 17½-inch section, offline", "Two inputs may contain future information",
                                  "Rolling (B) needs measured ROP"])
        acts = re.findall(r'<p class="a">→ (.*?)</p>', allmd)
        self.assertEqual(acts, ["Trust depths flagged Out less.", "Use the model prediction as the default.",
                                "Read the numbers as indications, not guarantees.",
                                "Enter values as they were known at each depth."])
        self.assertIn("Inclination is also the input the model relies on most.", allmd)
        self.assertEqual(rank[0][0], "inclination")
        for s in (texts.CHRONOLOGY_HELP, texts.SCOPE_TEXT):
            self.assertIn(html_escape(s), allmd)
        src = (APP / "app_pages" / "model_limitations.py").read_text(encoding="utf-8")
        self.assertIn('st.popover("More"', src)
        self.assertNotIn("Full limitation details", src)
        # C-53 / C-54
        self.assertIn(f"✓ All {len(PKG.md5s)} model files match the manifest", allmd)
        for v in PKG.md5s.values():
            self.assertIn(v, exp["Show file hashes (MD5)"])
        gl = next(m for m in md if "Glossary: app name → thesis term" in m)
        self.assertIn("Results and numbers are on the other tabs.", gl)
        self.assertEqual(re.findall(r"\d+\.\d{2}", gl), [])
        self.assertEqual(re.findall(r'<p class="ml-k">(.*?)</p>', gl), ["Predictions", "Testing", "Inputs and measures"])
        ev("UT-90", f"Validation dot chart (verdicts {verdict}), two tests + model comparison, flag card green / striped; "
                    "Inputs one table by importance; Limitations Model/Data/Use 3 cards each with More; Technical "
                    "reproducibility + glossary mapping without numbers")

    def test_ut92_f4_rolling_in_details_not_in_card(self):
        """Model & limitations. The F-4 card (UAT C-47): LightGBM, A · Calibrated and Baseline, then B · Rolling and the
        trailing mean under "Added later · not in main results", always both, equal to Predict well's numbers for the
        F-4 demo, with the honest caveat; neither in any chart. Inputs: the 3 derived inputs have a range bar on the
        range implied by their source inputs' valid ranges (display only)."""
        import itertools

        from core import features, validation
        ml = self._run_page("model_limitations.py")
        self.assertEqual([e.message for e in ml.exception], [])
        run = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        k = pipeline.kpis(run)
        snap = loading.verify_snapshot()["f4"]
        self.assertEqual(k["n_eval"], snap["n_eval"])
        md = [m.value for m in ml.markdown]
        card = next(m for m in md if 'class="ml-later"' in m)
        bars = re.findall(r'<span class="l">(.*?)</span><span class="trk">.*?<span class="v">(.*?)</span>', card)
        rl, tm = f"{k['rolling']['MAE']:.2f}", f"{k['trailing_mean']['MAE']:.2f}"
        self.assertEqual(bars, [(texts.NAME_ZS, f"{snap['zero_shot']:.2f}"), (texts.NAME_CAL, f"{snap['adapted']:.2f}"),
                                (texts.NAME_BASE, f"{snap['early_mean']:.2f}"), (texts.NAME_ROLL, rl),
                                ("Trailing mean", tm)])
        self.assertIn('<p class="ml-later">Added later · not in main results</p>', card)
        self.assertLess(card.index("ml-later"), card.index(texts.NAME_ROLL))
        self.assertIn(html_escape(texts.ROLLING_HONEST), card)
        vl = [json.loads(c.proto.spec) for c in ml.get("vega_lite_chart")]
        self.assertFalse([s for s in vl if rl in json.dumps(s) or tm in json.dumps(s)])
        tbl = next(m for m in md if 'class="ml-tbl ml-rtbl"' in m)
        g5 = validation.valid_ranges(PKG.app_features)
        src_in = ("wob", "rpm", "torque", "flow", "spp")
        corners = [dict(zip(src_in, c)) for c in itertools.product(*(g5[c] for c in src_in))]
        hi = {"wob_x_rpm": max(c["wob"] * c["rpm"] for c in corners),
              "rotary_power_kW": max(2 * 3.141592653589793 * c["rpm"] * c["torque"] / 60 for c in corners),
              "hydraulic_power_kW": max(c["spp"] * c["flow"] / 60000 for c in corners)}
        for f in features.ENGINEERED:
            a, b = texts.range_bounds(f, 0.0, hi[f])
            self.assertIn(f'<span class="ml-implied">implied {a} – {b}</span>', tbl, f)
            self.assertIn(f"implied valid range {a} – {b}", tbl, f)  # the bar's text alternative
        self.assertEqual(tbl.count('<div class="rop-rbar"'), len(PKG.features))
        ev("UT-92", f"F-4 card: three bars, then 'Added later' B · Rolling {rl} and trailing mean {tm} m/h (= Predict "
                    f"well, {k['n_eval']} depths) + caveat; in no chart; implied ranges WOB x RPM 0-{hi['wob_x_rpm']:g}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
