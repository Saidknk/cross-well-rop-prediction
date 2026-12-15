"""Unit tests of the ROP prediction app, Home and the Model & limitations overview: the Home cards, hero, findings,
labels, numbers and sidebar icons (UT-40, UT-70, UT-71, UT-72, UT-73, UT-81, UT-82, UT-85).

Shared set-up (temporary history database, the package, ev) in helpers.py, imported first.
Run from the project folder:  python -B -m unittest discover -s app/tests -v"""
import json
import re
import unittest

import helpers  # first: temporary history database and sys.path, before any app module is imported
from helpers import APP, PROJECT, ev
from core import loading, texts

PKG = None


def setUpModule():
    global PKG
    PKG = helpers.module_setup()


def tearDownModule():
    helpers.module_teardown(__name__)


class CoreTests(helpers.Helpers, unittest.TestCase):
    def test_ut40_home_cards_from_snapshot(self):
        """The Home "What to expect" numbers come from the MD5-checked validation snapshot, read the way home.py
        reads them (findings.numbers of the package's snapshot), and none is typed in home.py: LightGBM's MAE on
        the 8 held-out groups, the training mean (Dummy) and the outside / inside error ratio on F-4. The rendered
        Home page shows exactly these values; large counts (the trained-row count on Model & limitations) are
        grouped with a no-break space."""
        from ui import common, findings
        snap = loading.verify_snapshot()  # raises PackageError unless the MD5 equals the manifest's
        self.assertEqual(snap, json.loads(loading.SNAPSHOT_JSON.read_text(encoding="utf-8")))
        # as home.py: pkg.snapshot (set by common._load_package), then findings.numbers
        pkg = common.package()
        self.assertIsNotNone(pkg)
        self.assertEqual(pkg.snapshot, snap)
        n = findings.numbers(pkg.snapshot)
        lgb, dummy, f4 = n["per_type"]["LightGBM"], n["per_type"]["Dummy"], n["f4"]
        self.assertEqual(lgb, snap["per_type"]["LightGBM"])
        self.assertEqual(dummy, snap["per_type"]["Dummy"])
        self.assertEqual(f4["outside"]["mae"], snap["f4"]["outside"]["mae"])
        self.assertEqual(f4["inside"]["mae"], snap["f4"]["inside"]["mae"])
        self.assertEqual(n["ratio"], snap["f4"]["outside"]["mae"] / snap["f4"]["inside"]["mae"])
        # the values reported in the thesis
        self.assertEqual(f"{lgb:.2f}", "9.59")
        self.assertEqual(f"{dummy:.2f}", "15.18")
        self.assertEqual((f"{f4['outside']['mae']:.2f}", f"{f4['inside']['mae']:.2f}"), ("60.58", "17.18"))
        self.assertEqual(f"{n['ratio']:.1f}", "3.5")
        # not hard-coded: none of these numbers is typed in home.py
        src = (APP / "app_pages" / "home.py").read_text(encoding="utf-8")
        for typed in ("9.59", "15.18", "3.5", "60.58", "17.18"):
            self.assertNotIn(typed, src)
        # the rendered "What to expect" cards show the snapshot values
        h = self._home_page()
        self.assertEqual(h["exc"], [])
        expect = next(m for m in h["md"] if 'class="hm-expect"' in m)
        self.assertIn(f'<p class="hm-exp-n">{lgb:.2f}<span class="hm-find-u"> m/h</span></p>', expect)
        self.assertIn(f"Better than predicting the training mean ({dummy:.2f} m/h).", expect)
        self.assertIn(f'<p class="hm-exp-n">{n["ratio"]:.1f}×<span class="hm-find-u"> higher error</span></p>',
                      expect)
        self.assertEqual(common.thousands(8979), "8 979")
        ev("UT-40", f"Home cards from the MD5-checked snapshot: LightGBM {lgb:.2f} m/h, training mean {dummy:.2f} "
                    f"m/h, outside/inside {n['ratio']:.1f}x ({f4['outside']['mae']:.2f} / {f4['inside']['mae']:.2f}); "
                    "none typed in home.py")

    # ---------------------------------------------------------------- Home landing page
    _home = None

    def _home_page(self):
        """Run Home once through AppTest (shared by UT-70 to UT-72). AppTest has no st.navigation, so st.page_link
        cannot resolve a page there: it is replaced for the run by a recorder of (page, label); nothing else is
        changed, and the page must run to the end without an exception."""
        if CoreTests._home is None:
            import streamlit
            from streamlit.testing.v1 import AppTest
            self._fresh_ui("common")
            links, saved = [], streamlit.page_link
            streamlit.page_link = lambda page, label=None, **kw: links.append((page, label))
            try:
                at = AppTest.from_file(str(APP / "app_pages" / "home.py"), default_timeout=600)
                at.run()
            finally:
                streamlit.page_link = saved
            CoreTests._home = {"exc": [e.message for e in at.exception], "links": links,
                               "md": [m.value for m in at.markdown], "title": [t.value for t in at.title]}
        return CoreTests._home

    def test_ut70_home_hero_illustration(self):
        """Home, item 1: the hero has the title, the subtitle and the "Predict a well" button,
        and no chips; the illustration app/static/images/hero_rig.svg is an original, self-contained
        SVG (no image, no link, no external reference; one text, "17.5-in section"; the 17.5-in section in the app
        accent) and Home shows it inline. It is not in the MD5 manifest (the app does not need it to start)."""
        import xml.etree.ElementTree as ET
        svg_path = APP / "static" / "images" / "hero_rig.svg"
        raw = svg_path.read_text(encoding="utf-8")
        root = ET.fromstring(raw)
        ns = "{http://www.w3.org/2000/svg}"
        self.assertEqual(root.tag, ns + "svg")
        self.assertEqual(root.get("viewBox"), "0 0 560 420")
        self.assertEqual(root.get("role"), "img")
        tags = {el.tag.replace(ns, "") for el in root.iter()}
        for bad in ("image", "foreignObject", "script", "a", "use", "style"):
            self.assertNotIn(bad, tags)
        self.assertNotIn("href", raw)
        self.assertNotIn("https://", raw)
        self.assertEqual(raw.count("http://"), 1)  # the SVG namespace only
        self.assertEqual([t.text for t in root.iter(ns + "text")], ["17.5-in section"])
        self.assertIn('stroke="#1F3A5F" stroke-width="8"', raw)  # the 17.5-in section in the accent
        manifest = (APP / "package_manifest.json").read_text(encoding="utf-8")
        self.assertNotIn("hero_rig", manifest)
        h = self._home_page()
        self.assertEqual(h["exc"], [])
        self.assertEqual(h["title"], [texts.APP_NAME])
        art = next(m for m in h["md"] if 'class="hm-art"' in m)
        self.assertIn('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 560 420"', art)
        self.assertIn("17.5-in section</text>", art)
        self.assertNotIn("<!--", art)
        self.assertNotIn("\n", art)  # one line: a blank or indented line would end the HTML block in Markdown
        # a fresh loader: -k filters do not apply; the test cases of all test files
        n_tests = unittest.TestLoader().discover(str(APP / "tests"), pattern="test_*.py").countTestCases()
        self.assertEqual(n_tests, 93)
        lead = next(m for m in h["md"] if "hm-lead" in m)
        self.assertEqual(lead, f'<p class="hm-lead">Predicts the <b>rate of penetration (ROP)</b> at every depth of a '
                               f'new well from {len(PKG.features)} drilling inputs, using a <b>LightGBM</b> model trained '
                               'only on other wells of the Volve field, and shows where to trust it less.</p>')  # C-55
        self.assertNotIn("<ul", lead)
        self.assertNotIn("<li", lead)
        self.assertIn('role="img" style="display:block;width:100%;height:auto;max-width:100%"', art)
        src = (APP / "app_pages" / "home.py").read_text(encoding="utf-8")
        hero = src[src.index('with st.container(key="hm_hero")'):src.index("# ---", src.index('key="hm_hero"'))]
        self.assertNotIn("st.columns", hero)  # one card: a grid of the two keyed containers (home_style)
        self.assertLess(hero.index('key="hm_text"'), hero.index('key="hm_art"'))
        # the chips are gone: not rendered, no code and no style left for them
        for m in h["md"]:
            for gone in ("Equinor Volve · 17.5-inch section", "LightGBM · frozen model",
                         "Nested leave-one-well-family-out", f"{n_tests} unit tests"):
                self.assertNotIn(gone, m)
        for gone in ("CHIPS", "def test_count", "unit tests"):
            self.assertNotIn(gone, src)
        from ui import home_style
        self.assertIn('key="hm_predict"', hero)  # C-55: the demo button + "Download CSV template"
        # X-1 / X-6: the hero button is named after the page and opens it at step 1, nothing loaded or run
        self.assertIn('st.button(f"{texts.PAGE_PREDICT} →", type="primary", key="hm_predict", on_click=open_predict,', hero)
        self.assertIn('st.session_state["pw_source"] = "upload"', src)
        self.assertNotIn('"pw_source"] = "demo"', src)
        self.assertIn('key="hm_template"', hero)
        self.assertIn("A research tool for a final year project. Predictions only, not drilling recommendations.",
                      " ".join(h["md"]))
        ev("UT-70", f"hero_rig.svg: {len(raw)} bytes, {len(tags)} element types, no image / link / external "
                    f"reference, one text '17.5-in section', not in the manifest; Home shows it inline; no chips")

    def test_ut71_home_five_findings(self):
        """Home, items 2, 3 and 6: five key-finding cards, each with its title, one main number
        and one sentence, every number equal to the result files (the MD5-checked snapshot and the frozen step-16
        rolling_summary.json); the 5-step flow; the one-sentence "Good to know"."""
        snap = json.loads((APP / "static" / "validation_snapshot.json").read_text(encoding="utf-8"))
        rs = json.loads((PROJECT / "results_v3" / "modelling" / "rolling" / "rolling_summary.json")
                        .read_text(encoding="utf-8"))
        lgb, pt, mac, f4 = snap["lightgbm"], snap["per_type"], snap["macro"], snap["f4"]
        zs, wt = rs["macro"]["zero_shot"], rs["wilcoxon_rolling_vs_trailing_mean"]["G=0"]["MAE"]
        # the numbers of the request, checked against the files
        got = {"9.48": mac["zero_shot"], "9.59": pt["LightGBM"], "15.18": pt["Dummy"], "9.76": pt["Ridge"],
               "11.94": mac["early_mean"], "11.11": lgb["macro"]["adapted"], "12.70": mac["adapted"],
               "0.31": lgb["wilcoxon"]["p"], "5.18": wt["rolling_macro"], "5.13": wt["trailing_macro"],
               "0.64": wt["p"], "41.67": f4["zero_shot"], "60.58": f4["outside"]["mae"], "17.18": f4["inside"]["mae"]}
        for s, v in got.items():
            self.assertEqual(f"{v:.2f}", s, s)
        self.assertEqual(f"{snap['wilcoxon']['p']:.3f}", "0.109")
        self.assertEqual(f"{zs['R2']:+.2f}", "-1.04")
        self.assertEqual(f"{zs['R2_pooled']:+.2f}", "+0.33")
        self.assertEqual(f"{f4['outside']['mae'] / f4['inside']['mae']:.1f}", "3.5")
        self.assertEqual((lgb["calibration_helped"]["n"], lgb["calibration_helped"]["of"]), (3, 8))
        self.assertAlmostEqual(lgb["macro"]["zero_shot"], pt["LightGBM"], places=9)
        h = self._home_page()
        self.assertEqual(h["exc"], [])
        # UAT C-55: the key findings, the validation diagram and "Good to know" moved off Home (Model & limitations)
        for gone in ('class="hm-findings"', 'class="hm-valid"', 'class="hm-note"', "Good to know"):
            self.assertFalse([m for m in h["md"] if gone in m], gone)
        heads = [m for m in h["md"] if m.startswith('<h2 class="hm-h2">')]
        self.assertEqual(heads, ['<h2 class="hm-h2">What to expect</h2>', '<h2 class="hm-h2">How it works</h2>',
                                 '<h2 class="hm-h2">What you can do</h2>'])
        # "What to expect": three cards, LightGBM numbers read from the snapshot
        md = next(m for m in h["md"] if 'class="hm-expect"' in m)
        cards = md.split('<div class="hm-exp" role="listitem"')[1:]
        self.assertEqual(len(cards), 3)
        part = lambda c, cls: re.sub(r"<[^>]+>", "", re.search(rf'<p class="{cls}"[^>]*>(.*?)</p>', c).group(1))
        chip = lambda c: re.search(r'<span class="hm-chip">(.*?)</span>', c).group(1)
        ratio = f4["outside"]["mae"] / f4["inside"]["mae"]
        self.assertEqual([(chip(c), part(c, "hm-exp-n"), part(c, "hm-exp-k"), part(c, "hm-exp-s")) for c in cards], [
            ("LightGBM · the model this app uses", f"{pt['LightGBM']:.2f} m/h", "average error",
             f"On 8 well groups the model never saw in training. Better than predicting the training mean "
             f"({pt['Dummy']:.2f} m/h)."),
            ("Outside typical range", f"{ratio:.1f}× higher error", "on the test well F\u20114",
             "Where an input is outside the range seen in training. The app flags these depths, so trust them less."),
            ("Where it applies", "17½-in section", "Volve field, North Sea",
             "Trained on one hole section of one field, and works offline on recorded data. Other fields or sections "
             "need new testing.")])
        self.assertIn("--c:#D55E00", cards[1])  # the "Outside typical range" orange
        # "How it works" (C-2): three steps, the divider, A and B with their honest caveats (C-3)
        how = next(m for m in h["md"] if 'class="hm-how"' in m)
        steps = re.findall(r'<p class="hm-step-t">(.*?)</p>', how)
        self.assertEqual(steps, ["Upload", "Predict", "Check"])
        self.assertEqual(how.count('class="hm-arrow"'), 2)
        plain = re.sub(r"<[^>]+>", "", how)
        for s in ("Optional · correct the model with ROP already measured in this well", "Calibrate once",
                  f"uses the first {PKG.K:g} m", "fitted one time",
                  f"On average it did not help: {lgb['macro']['zero_shot']:.2f} → {lgb['macro']['adapted']:.2f} m/h, "
                  f"better in {lgb['calibration_helped']['n']} of {lgb['calibration_helped']['of']} groups.",
                  "Track while drilling", "Added later", f"uses the last {PKG.rolling['window_m']:g} m",
                  "updated every metre", f"just drilled: {wt['rolling_macro']:.2f} m/h.",
                  f"The gain comes from the measured ROP: a trailing mean of it does as well "
                  f"({wt['trailing_macro']:.2f} m/h).",
                  f"A and B are two separate methods: B does not use the {PKG.K:g} m correction from A."):
            self.assertIn(s, plain, s)
        self.assertLess(plain.index("Calibrate once"), plain.index("Track while drilling"))
        # nothing typed: the numbers of home.py come from the files
        src = (APP / "app_pages" / "home.py").read_text(encoding="utf-8").split('"""', 2)[-1]
        for typed in ("9.59", "15.18", "11.11", "5.18", "5.13", "3.5", "17.18", "60.58", "3 of 8"):
            self.assertNotIn(typed, src, typed)
        ev("UT-71", "Home (UAT C-55/C-2/C-3): What to expect 9.59 m/h vs 15.18 / 3.5x outside / 17.5-in, read from the "
                    "snapshot; How it works Upload, Predict, Check + A (9.59 -> 11.11, 3 of 8) and B (5.18 vs trailing "
                    "5.13) with caveats; findings, validation diagram and Good to know no longer on Home")

    def test_ut72_home_labels_not_cut_and_layout(self):
        """Home, items 3-5: the four "What you can do" links carry their full label ("Open <page>",
        a no-break space and the arrow) and the Home CSS lets them wrap instead of cutting them (no ellipsis, no
        nowrap, no hidden overflow); the cards stretch to equal heights; the flow is across by default and down only
        on a narrow SCREEN (every max-width rule is screen-only), so print keeps the compact wide layout; print rules
        remove the shadows and keep cards whole; the CSS has no "<" inside (UT-37 rule)."""
        from ui import home_style
        h = self._home_page()
        self.assertEqual(h["exc"], [])
        self.assertEqual(h["links"], [("app_pages/model_limitations.py", "Full results in Model & limitations →"),
                                      ("app_pages/predict_well.py", "Open\u00a0→"),
                                      ("app_pages/single_point.py", "Open\u00a0→"), ("app_pages/replay.py", "Open\u00a0→"),
                                      ("app_pages/model_limitations.py", "Open\u00a0→")])
        css = home_style.CSS
        inner = css[len("<style>"):-len("</style>")]
        self.assertTrue(css.startswith("<style>") and css.endswith("</style>"))
        self.assertEqual(inner.count("<"), 0)
        self.assertEqual(inner.count("{"), inner.count("}"))
        self.assertNotIn("ellipsis", inner)
        self.assertNotIn("nowrap", inner)
        self.assertIn('[class*="st-key-hm_nav_"] [data-testid="stPageLink-NavLink"] * { white-space: normal !important; '
                      'overflow: visible !important;\n  text-overflow: clip !important; max-width: none !important; }',
                      inner)
        self.assertIn('.st-key-hm_nav [data-testid="stHorizontalBlock"] { align-items: stretch; }', inner)
        self.assertIn(".hm-flow { display: flex; align-items: stretch;", inner)
        widths = re.findall(r"@media ([^{]*max-width[^{]*)\{", inner)
        self.assertEqual(len(widths), 3)
        self.assertTrue(all(w.startswith("screen and ") for w in widths), widths)
        pr = inner[inner.index("@media print {"):]
        self.assertIn("break-inside: avoid; box-shadow: none !important;", pr)
        self.assertIn("h2.hm-h2 { margin-top: 10px; break-after: avoid; }", pr)
        self.assertIn('[data-testid="stMain"] .block-container { max-width: 1180px; padding-bottom: 40px !important; }',
                      inner)
        self.assertEqual((home_style.SECTION_GAP, home_style.NUMBER_PX), (24, 34))
        self.assertIn("h2.hm-h2 { font-size: 22px; line-height: 30px; font-weight: 600; color: #17233D; margin: 24px 0 0;",
                      inner)
        for rule in (".st-key-hm_runs { background: #FFFFFF; border-radius: 14px; padding: 18px 24px !important; "
                     "margin-top: 24px;",
                     # the hero: one card, a two-cell grid, the art below the text on a narrow screen
                     ".st-key-hm_hero { display: grid !important; grid-template-columns: minmax(0, 1.2fr) minmax(0, 1fr);",
                     "@media screen and (max-width: 1100px) {\n  .st-key-hm_hero { grid-template-columns: minmax(0, 1fr); }",
                     # findings: 3 + 2, no empty cell, equal heights; the number at the Predict well size
                     ".hm-findings { display: grid; grid-template-columns: repeat(6, minmax(0, 1fr)); align-items: stretch;",
                     ".hm-find { grid-column: span 2;", ".hm-find:nth-child(n+4) { grid-column: span 3; }",
                     ".hm-find:last-child { grid-column: span 2; }",
                     ".hm-find-n { font-size: 34px !important; line-height: 40px !important; font-weight: 600 !important; "
                     "color: var(--c) !important;",
                     ".hm-find-h { display: block; width: 100%;",
                     # the Markdown sections give back Streamlit's -1rem, so every section gap is the same
                     ".hm-findings { margin-bottom: 16px !important; }"):
            self.assertIn(rule, inner)
        for gone in (".hm-note", ".hm-valid", ".hm-flow-wrap", ".hm-scope", ".hm-step-k"):  # off Home (UAT C-55)
            self.assertNotIn(gone, inner)
        pw_size = re.search(r"\.st-key-pw_inside \[data-testid=\"stMetricValue\"\] p \{\{ font-size: (\d+)px",
                            (APP / "ui" / "predict_style.py").read_text(encoding="utf-8")).group(1)
        self.assertEqual(int(pw_size), home_style.NUMBER_PX)
        ev("UT-72", "four full link labels with a no-break space before the arrow; Home CSS wraps them (no ellipsis, "
                    "nowrap or hidden overflow); cards stretch; flow across, down only on a narrow screen (3 "
                    "screen-only max-width rules); print rules compact; no '<' in the CSS; hero one grid card; "
                    "findings 3 + 2 with the number at 34 px (as Predict well); 24 px above every section")

    def test_ut73_validation_tab_groups_and_f4(self):
        """Model & limitations, Validation tab (what the user sees about the validation design): the per-group
        calibration chart has one row for each of the 8 selection well groups (under their two group headings), the
        pill "Calibration helped in N of 8 groups" equals the snapshot (3 of 8 for the deployed LightGBM, with the
        helped groups named), and the F-4 locked-test card shows the snapshot errors (LightGBM, A · Calibrated,
        baseline: 41.67 / 37.76 / 32.64). Values are read as the page reads them (pkg.snapshot, MD5-checked)."""
        from ui import common
        snap = common.package().snapshot
        self.assertEqual(snap, loading.verify_snapshot())
        lgb, f4 = snap["lightgbm"], snap["f4"]
        helped = lgb["calibration_helped"]
        fams = texts.family_order(f["family"] for f in lgb["families"])
        self.assertEqual(fams, ["F-7", "F-9", "F-1", "F-10", "F-11", "F-12", "F-14", "F-15"])  # the thesis order
        self.assertEqual((helped["n"], helped["of"]), (3, 8))
        self.assertEqual([f"{f4[k]:.2f}" for k in ("zero_shot", "adapted", "early_mean")], ["41.67", "37.76", "32.64"])
        ml = self._run_page("model_limitations.py")
        self.assertEqual([e.message for e in ml.exception], [])
        # the per-group chart (the only chart on the page): 8 well-group rows under "MOTOR, SHALLOW" and "RSS, DEEP"
        charts_ = ml.get("vega_lite_chart")
        self.assertEqual(len(charts_), 1)
        spec = json.loads(charts_[0].proto.spec)
        domains = [ly["encoding"]["y"]["scale"]["domain"] for ly in spec["layer"]
                   if "y" in ly.get("encoding", {}) and "domain" in ly["encoding"]["y"].get("scale", {})]
        self.assertTrue(domains)
        self.assertEqual(domains[0], ["MOTOR, SHALLOW", "F-7", "F-9", "RSS, DEEP", "F-1", "F-10", "F-11", "F-12",
                                      "F-14", "F-15"])
        self.assertEqual([d for d in domains[0] if d.startswith("F-")], fams)
        self.assertNotIn("F-4", domains[0])  # the locked test well is not one of the selection groups
        # the pill: "Calibration helped in 3 of 8 groups (F-...)"
        md = " ".join(m.value for m in ml.markdown)
        named = ", ".join(texts.family_order(f["family"] for f in lgb["families"]
                                             if float(f["adapted"]) < float(f["zero_shot"])))
        self.assertEqual(len(named.split(", ")), helped["n"])
        self.assertIn(f'Calibration helped in <b>{helped["n"]} of {helped["of"]}</b> groups ({named})', md)
        # the F-4 locked-test card: the three bars with the snapshot values
        card = next(m.value for m in ml.markdown if f'<span class="v">{f4["zero_shot"]:.2f}</span>' in m.value)
        rows = re.findall(r'<span class="l">(.*?)</span>.*?<span class="v">(.*?)</span>', card)
        self.assertEqual(rows[:3], [(texts.SERIES[k], f"{f4[k]:.2f}") for k in ("zero_shot", "adapted", "early_mean")])
        self.assertIn(f'<p class="pw-card-t">Test well F{texts.NBH}4</p>', md)
        ev("UT-73", f"Validation tab: per-group chart rows {fams} (no F-4); 'Calibration helped in {helped['n']} of "
                    f"{helped['of']} groups ({named})'; F-4 card {f4['zero_shot']:.2f} / {f4['adapted']:.2f} / "
                    f"{f4['early_mean']:.2f} m/h; all from the MD5-checked snapshot")

    def test_ut81_model_overview_five_findings(self):
        """Model & limitations, Overview tab (UAT C-43, C-44): three key findings from ui/findings.py, each number with
        "m/h average error" under it. Strength is led by LightGBM, the model this app uses (9.59), with its early
        calibration in a red box and the pre-registered nested headline in a dashed box marked "not the app's model";
        While drilling (B · Rolling, added later) always with the trailing mean; Test well F-4. No "How to read the
        results" box. Every number is read from the snapshot or rolling_summary.json."""
        from ui import findings
        ml = self._run_page("model_limitations.py")
        self.assertEqual([e.message for e in ml.exception], [])
        ml_md = next(m.value for m in ml.markdown if 'class="hm-findings three"' in m.value)
        self.assertFalse([m for m in self._home_page()["md"] if 'class="hm-findings' in m])  # UAT C-55
        snap = loading.verify_snapshot()
        self.assertEqual(ml_md, findings.findings_html(snap, PKG.K, PKG.rolling["window_m"]))
        self.assertEqual(ml_md.count('<div class="hm-find" role="listitem"'), 3)
        rs = json.loads((PROJECT / "results_v3" / "modelling" / "rolling" / "rolling_summary.json").read_text())
        wt = rs["wilcoxon_rolling_vs_trailing_mean"]["G=0"]["MAE"]
        plain = [re.sub(r"<[^>]+>", "", n) for n in re.findall(r'<p class="hm-find-n">(.*?)</p>', ml_md)]
        lgb = snap["lightgbm"]["macro"]
        self.assertEqual(plain, [f"{v:.2f} m/h average error" for v in (lgb["zero_shot"], wt["rolling_macro"],
                                                                        snap["f4"]["zero_shot"])])
        self.assertEqual(plain, ["9.59 m/h average error", "5.18 m/h average error", "41.67 m/h average error"])
        for s in ("LightGBM · the model this app uses", "LightGBM with early calibration (first 150\u00a0m)",
                  "11.11<span> m/h · worse ↑", "Helped in only 3 of 8 groups. The difference is not significant.",
                  "Pre-registered headline · not the app's model", "<b>9.48 m/h</b>", "<b>12.70 m/h</b>",
                  "helped in 2 of 8", "training mean (15.18 m/h)", "mean (11.94 m/h)", "Added later · not in main "
                  "results", "While drilling (B · rolling)", "5.13 m/h, p = 0.64, not significant",
                  "gain comes from the measured ROP", "3.5×", "One unseen well", "On 8 well groups never used in "
                  "training", "Uses the ROP already measured above the bit"):
            self.assertIn(s, ml_md, s)
        self.assertLess(ml_md.index("9.59"), ml_md.index("9.48"))  # LightGBM leads; the nested pair is secondary
        sentences = [re.sub(r"<[^>]+>", "", s) for s in re.findall(r'<p class="hm-find-s">(.*?)</p>', ml_md)]
        self.assertEqual(len(sentences), 3)
        for s in sentences:
            self.assertLessEqual(len(s.split()), 30, s)
            self.assertEqual(s.count(". "), 0, s)  # one sentence
        md = " ".join(m.value for m in ml.markdown)
        self.assertNotIn("hm-scope", md)  # C-43
        self.assertNotIn("How to read the results", md)
        src = (APP / "app_pages" / "model_limitations.py").read_text(encoding="utf-8")
        self.assertIn("findings.findings_html(snap, K, W_ROLL)", src)
        self.assertNotIn("def finding(", src)
        self.assertNotIn('class="hm-find"', src)  # no copy of the card markup
        home = (APP / "app_pages" / "home.py").read_text(encoding="utf-8")
        self.assertNotIn("findings_html", home)
        from ui import home_style
        self.assertIn(".hm-find:nth-child(n+4) { grid-column: span 3; }",
                      home_style.CSS.replace("{{", "{").replace("}}", "}"))
        ev("UT-81", f"Model & limitations Overview: three findings from ui/findings.py: {plain}; LightGBM leads, nested "
                    "9.48 → 12.70 in a dashed 'not the app's model' box; no How-to-read box")

    def test_ut93_scope_labels_and_registry(self):
        """Every result names its source (docs/analysis/results_registry.md). The app's scope labels equal the
        registry's; every registry value the app shows equals the app's own source value, and its display string is on
        the page. The cards name their source under each number; the Validation note tells the deployed LightGBM from
        the nested procedure; the glossary maps each app name to its thesis term (UAT C-54)."""
        import csv
        from ui import findings
        reg = json.loads((PROJECT / "docs" / "analysis" / "results_registry.json").read_text(encoding="utf-8"))
        R = {r["id"]: r for r in reg["rows"]}
        norm = lambda s: s.replace("\u2011", "-")  # noqa: E731 - no-break hyphen in F-4
        self.assertEqual(set(reg["scopes"]), set("ABCDE"))
        for k, (short, name, _d) in findings.SCOPES.items():
            self.assertEqual(norm(short), norm(reg["scopes"][k]["short"]), k)
            self.assertTrue(norm(reg["scopes"][k]["label"]).startswith(norm(name)), k)
        snap = loading.verify_snapshot()
        rs = json.loads((PROJECT / "results_v3" / "modelling" / "rolling" / "rolling_summary.json").read_text())
        with open(PROJECT / "results_v3" / "modelling" / "nested_full.csv", encoding="utf-8", newline="") as fh:
            r2n = [float(r["zero_shot_R2"]) for r in csv.DictReader(fh)]
        wt = rs["wilcoxon_rolling_vs_trailing_mean"]["G=0"]
        app = {"A1": snap["macro"]["zero_shot"], "A2": snap["macro"]["adapted"], "A3": snap["macro"]["early_mean"],
               "A4": snap["wilcoxon"]["p"], "A5": snap["calibration_helped"]["n"], "A6": sum(r2n) / len(r2n),
               "B1": snap["lightgbm"]["macro"]["zero_shot"], "B2": snap["lightgbm"]["macro"]["adapted"],
               "B3": snap["lightgbm"]["macro"]["early_mean"], "B4": snap["lightgbm"]["wilcoxon"]["p"],
               "B5": snap["lightgbm"]["calibration_helped"]["n"], "B6": rs["macro"]["zero_shot"]["R2"],
               "B7": rs["macro"]["zero_shot"]["R2_pooled"],
               "D-zero_shot": snap["f4"]["zero_shot"], "D-adapted": snap["f4"]["adapted"],
               "D-early_mean": snap["f4"]["early_mean"], "D-in": snap["f4"]["inside"]["mae"],
               "D-out": snap["f4"]["outside"]["mae"], "D-n": snap["f4"]["n_eval"],
               "E-rolling-MAE": rs["macro"]["rolling"]["MAE"], "E-trailing_mean-MAE": rs["macro"]["trailing_mean"]["MAE"],
               "E-rolling-R2": rs["macro"]["rolling"]["R2"], "E-trailing_mean-R2": rs["macro"]["trailing_mean"]["R2"],
               "E-p-MAE": wt["MAE"]["p"], "E-better": wt["MAE"]["n_rolling_better"],
               "E-F4-rolling_MAE": rs["f4"]["rolling_MAE"], "E-F4-trailing_mean_MAE": rs["f4"]["trailing_mean_MAE"]}
        app.update({f"C-{t}": v for t, v in snap["per_type"].items()})
        app.update({f"B-shap-{f}": v for f, v in snap["contributions"]["mean_abs"].items()})
        for k, v in app.items():
            self.assertAlmostEqual(float(R[k]["value"]), float(v), places=9, msg=k)
            self.assertEqual(R[k]["scope"], k[0], k)
        ml = self._run_page("model_limitations.py")
        self.assertEqual([e.message for e in ml.exception], [])
        md = " ".join(m.value for m in ml.markdown)
        text = re.sub(r"<[^>]+>", " ", " ".join([m.value for m in ml.markdown] + [c.value for c in ml.caption]))
        shown = ("A1", "A2", "A3", "A4", "A6", "B1", "B2", "B3", "B4", "B6", "B7", "D-zero_shot", "D-adapted",
                 "D-early_mean", "D-in", "D-out", "E-rolling-MAE", "E-trailing_mean-MAE", "E-p-MAE",
                 "E-F4-rolling_MAE", "E-F4-trailing_mean_MAE", "C-Dummy", "C-Ridge", "C-Random Forest", "C-LightGBM")
        for k in shown:
            d = R[k]["display"].replace("−", "-").lstrip("+")
            self.assertIn(d, text.replace("−", "-"), k)
        cards = re.findall(r'<p class="hm-find-k"[^>]*>(.*?)</p>', md)
        self.assertEqual(cards, ["On 8 well groups never used in training", "Uses the ROP already measured above the "
                                 "bit", "F‑4, never seen by the model, tested once"])
        self.assertIn("These numbers are for the deployed LightGBM. The Key findings use the nested procedure (model "
                      "type chosen again for each group), so their numbers differ slightly.", md)
        gl = next(m.value for m in ml.markdown if "Glossary: app name → thesis term" in m.value)
        for app_name, thesis in (("Nested procedure", "pre-registered nested procedure"),
                                 ("Deployed LightGBM", "per-type nested result (LightGBM)"),
                                 ("Model comparison", "per-type comparison"), ("Test well F‑4", "locked test well"),
                                 ("Added later", "post-freeze extension")):
            self.assertIn(f'<td class="a">{app_name}</td><td class="th">{thesis}</td>', gl, app_name)
        ev("UT-93", f"scope labels = registry; {len(app)} registry values equal the app's sources; {len(shown)} "
                    "display strings on the page; a source line under every card number; glossary app → thesis")

    def test_ut82_model_numbers_agree_with_home(self):
        """No result number on Model & limitations disagrees with its source or the README: every MAE (m/h), p-value
        and R² stated on the page (all tabs) is a value of the snapshot or of rolling_summary.json; the per-well R²
        explanation (with the investigation PDF) and the rolling result (added later, always with the trailing mean)
        are on the Limitations tab; "post-freeze" is only the thesis term in the glossary; no number is typed."""
        import math
        ml = self._run_page("model_limitations.py")
        self.assertEqual([e.message for e in ml.exception], [])
        text = " ".join([m.value for m in ml.markdown] + [c.value for c in ml.caption])
        text = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", text).replace("&amp;", "&"))
        snap = loading.verify_snapshot()
        rs = json.loads((PROJECT / "results_v3" / "modelling" / "rolling" / "rolling_summary.json").read_text())

        def floats(o):
            if isinstance(o, dict):
                for v in o.values():
                    yield from floats(v)
            elif isinstance(o, list):
                for v in o:
                    yield from floats(v)
            elif isinstance(o, (int, float)) and not isinstance(o, bool) and not math.isnan(o):
                yield float(o)
        import csv
        with open(PROJECT / "results_v3" / "modelling" / "nested_full.csv", encoding="utf-8", newline="") as fh:
            r2n = [float(r["zero_shot_R2"]) for r in csv.DictReader(fh)]
        vals = list(floats(snap)) + list(floats(rs)) + [sum(r2n) / len(r2n)]  # + the nested mean per-well R²
        ok2 = {f"{v:.2f}" for v in vals} | {f"{abs(v):.2f}" for v in vals}
        okp = ok2 | {f"{v:.3f}" for v in vals}
        mah = re.findall(r"(\d+\.\d{2})(?=\s*(?:m/h|→))", text)
        self.assertTrue(len(mah) >= 20, len(mah))
        self.assertEqual([v for v in mah if v not in ok2], [])
        ps_ = re.findall(r"p = (\d\.\d+)", text)
        self.assertTrue(ps_)
        self.assertEqual([v for v in ps_ if v not in okp], [])
        r2s = re.findall(r"R² ([+−-]\d\.\d{2})", text)
        self.assertTrue(r2s)
        self.assertEqual([v for v in r2s if v.replace("−", "-").lstrip("+").lstrip("-") not in ok2], [])
        readme = (PROJECT / "README.md").read_text(encoding="utf-8")
        for s in ("9.48", "9.59", "15.18", "9.76", "11.94", "11.11", "12.70", "0.31", "0.109", "−1.04", "+0.33",
                  "5.18", "5.13", "0.64", "41.67", "60.58", "17.18"):
            self.assertIn(s, text, s)
            self.assertIn(s, readme, s)
        n_tests = sum(len(re.findall(r"^    def test_", p.read_text(encoding="utf-8-sig"), re.M))
                      for p in (APP / "tests").glob("test_*.py"))
        self.assertIn(f"{n_tests} unit tests", readme)
        for link in re.findall(r"\]\(([^)#:]+)\)", readme):
            self.assertTrue((PROJECT / link).exists(), link)
        reg = json.loads((PROJECT / "docs" / "analysis" / "results_registry.json").read_text(encoding="utf-8"))
        shown = {v.replace("−", "-") for r in reg["rows"] for v in re.findall(r"[+−-]?\d+\.\d+", r["display"])}
        key = readme[readme.index("## Key results"):readme.index("## How to reproduce")]
        nums = [v.replace("−", "-") for v in re.findall(r"[+−-]?\d+\.\d+", key)]
        self.assertTrue(nums)
        self.assertEqual([v for v in nums if v not in shown and v.lstrip("+") not in shown], [])
        for sc in reg["scopes"].values():
            self.assertIn(sc["label"], readme)
        # Limitations (C-52, C-49): the R² explanation with the PDF, the rolling result with the trailing mean
        md = [m.value for m in ml.markdown]
        r2 = next(m for m in md if "level offset" in m)
        for s in ("R² −1.04", "R² +0.33", "R² −1.02", "docs/analysis/model_validity_investigation.pdf"):
            self.assertIn(s, r2, s)
        self.assertTrue((PROJECT / "docs" / "analysis" / "model_validity_investigation.pdf").exists())
        src = (APP / "app_pages" / "model_limitations.py").read_text(encoding="utf-8")
        self.assertIn('st.download_button("Open the R² investigation (PDF)", data', src)
        roll = next(m for m in md if "B · Rolling vs the trailing mean" in m)
        for s in ("5.18 vs 5.13 m/h", "Wilcoxon p = 0.64, not significant", "22.21 m/h", "23.36 m/h",
                  "the gain comes from that ROP, not from the model"):
            self.assertIn(s, roll, s)
        tbl = next(m for m in md if 'class="ml-tbl ml-cmp"' in m)
        self.assertIn('9.48 → <b class="up">12.70</b>', tbl)
        self.assertIn("p = 0.109 · not significant", tbl)
        # "post-freeze" (the thesis term) only in the glossary's thesis column
        plain = " ".join(md).lower()
        self.assertEqual(plain.count("post-freeze"), len(re.findall(r'<td class="th">[^<]*post-freeze', " ".join(md))))
        code = src.split('"""', 2)[-1]
        for typed in ("5.18", "5.13", "0.64", "1.04", "0.33", "+0.40", "9.48", "12.70", "9.59", "11.11", "41.67"):
            self.assertNotIn(typed, code, typed)  # read from the files, never typed
        ev("UT-82", f"{len(mah)} m/h values, {len(ps_)} p-values and {len(r2s)} R² on Model & limitations are all "
                    "source values; README numbers; R² and rolling in Limitations (PDF, trailing mean); "
                    "'post-freeze' only as the glossary's thesis term")

    def test_ut85_sidebar_page_icons_and_colours(self):
        """Sidebar: one Material icon per page (Home home, Predict well query_stats, Single point pin_drop, Replay
        timeline, History manage_history, Model & limitations fact_check), the same icons on the Home cards that
        link to the pages; inactive pages slate (>= 4.5:1 on the sidebar and on hover), hover = light grey only, the
        active page in config.toml's primaryColor on a 9 % tint of it with a 3 px bar of it on the left edge, text
        semibold; icons 20 px. All in the shared CSS (ui.common.inject_css)."""
        import tomllib
        from ui import common
        want = {"home": "home", "predict_well": "query_stats", "single_point": "pin_drop", "replay": "timeline",
                "history": "manage_history", "model_limitations": "fact_check"}
        self.assertEqual(common.PAGE_ICONS, want)
        app_src = (APP / "app.py").read_text(encoding="utf-8")
        for page in want:
            self.assertIn(f'st.Page("app_pages/{page}.py"', app_src)
            self.assertRegex(app_src, rf'st.Page\("app_pages/{page}.py",[^)]*icon=icon\("{page}"\)')
        self.assertIn("icon = common.page_material", app_src)
        self.assertEqual(common.page_material("replay"), ":material/timeline:")
        for old in ("table_chart", "my_location", "play_circle", ":material/history:", ":material/info:"):
            self.assertNotIn(old, app_src)
        cfg = tomllib.loads((APP / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
        primary = cfg["theme"]["primaryColor"]
        sb = common.SIDEBAR
        self.assertEqual(sb["primary"], primary)
        self.assertEqual(sb["active_bg"], "#EBEDF1")  # 9 % of #1F3A5F over white

        def lum(h):
            c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
            c = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
            return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

        def ratio(a, b):
            la, lb = sorted((lum(a), lum(b)), reverse=True)
            return (la + 0.05) / (lb + 0.05)
        pairs = {"slate on white": (sb["slate"], "#FFFFFF"), "slate on hover": (sb["slate"], sb["hover"]),
                 "primary on active": (sb["primary"], sb["active_bg"])}
        got = {k: round(ratio(*v), 2) for k, v in pairs.items()}
        for k, r in got.items():
            self.assertGreaterEqual(r, 4.5, k)
        import streamlit as st
        captured, saved = [], st.html
        st.html = captured.append
        try:
            common.inject_css()
        finally:
            st.html = saved
        css = captured[0]
        for rule in ('[data-testid="stSidebarNavLink"] p, [data-testid="stSidebarNavLink"] span { font-size: 15px !important;',
                     f"color: {sb['slate']} !important;",
                     f'[data-testid="stSidebarNavLink"]:not([aria-current="page"]):hover {{ background: {sb["hover"]} !important; }}',
                     f'[data-testid="stSidebarNavLink"][aria-current="page"] {{ background: {sb["active_bg"]} !important;\n'
                     f'  box-shadow: inset 3px 0 0 {primary};',
                     f"[data-testid=\"stIconMaterial\"] {{ color: {primary} !important;\n  font-weight: 600; }}",
                     '[data-testid="stSidebarNavLink"] [data-testid="stIconMaterial"] { font-size: 20px !important; width: 20px; height: 20px;',
                     '.rop-msym { font-family: "Material Symbols Rounded";'):
            self.assertIn(rule.replace("{{", "{").replace("}}", "}"), css)
        side = css[css.index('[data-testid="stSidebarNavLink"] {'):css.index("/* order: logo, status card")]
        self.assertEqual(sorted(set(re.findall(r"#[0-9A-Fa-f]{6}", side))),
                         sorted({sb["slate"], sb["hover"], sb["active_bg"], primary}))  # no other colour
        # the Home cards that link to a page show that page's icon
        h = self._home_page()
        nav = " ".join(m for m in h["md"] if "hm-nav-ico" in m)
        for page in ("predict_well", "single_point", "replay", "model_limitations"):
            self.assertIn(f'<span class="rop-msym" aria-hidden="true" style="font-size:24px">{want[page]}</span>', nav)
        ev("UT-85", f"page icons {want}; Home cards use the same; slate {sb['slate']}, hover {sb['hover']}, active "
                    f"{primary} on {sb['active_bg']} with a 3 px bar; contrast {got}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
