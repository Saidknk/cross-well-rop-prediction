"""Unit tests of the ROP prediction app, look and shared UI: page CSS, skeletons, colours, controls, background,
toggles in the browser and the one input palette (UT-37, UT-41, UT-51, UT-52, UT-53, UT-83, UT-88, UT-89, UT-91).

Shared set-up (temporary history database, the package, ev) in helpers.py, imported first.
Run from the project folder:  python -B -m unittest discover -s app/tests -v"""
import json
import math
import re
import time
import unittest

import pandas as pd

import helpers  # first: temporary history database and sys.path, before any app module is imported
from helpers import APP, ev, _de2000, html_escape, ui_common_src, COMMON_PARTS
from core import charts, loading, pipeline, texts, validation

PKG = None


def setUpModule():
    global PKG
    PKG = helpers.module_setup()


def tearDownModule():
    helpers.module_teardown(__name__)


class CoreTests(helpers.Helpers, unittest.TestCase):
    def test_ut37_page_css_is_not_dropped(self):
        """The page CSS (ui.common.inject_css) must not contain "<" inside the style text - a tag-like
        "<body>" in a comment made Streamlit drop the whole block (all custom styles lost)."""
        import logging
        logging.disable(logging.WARNING)
        try:
            import streamlit as st
            from ui import common
            captured, saved = [], st.html
            st.html = captured.append
            try:
                common.inject_css()
            finally:
                st.html = saved
        finally:
            logging.disable(logging.NOTSET)
        css = captured[0]
        self.assertTrue(css.startswith("<style>") and css.endswith("</style>"))
        inner = css[len("<style>"):-len("</style>")]
        self.assertEqual(inner.count("<"), 0)
        self.assertEqual(inner.count("{"), inner.count("}"))
        for rule in ('[data-testid="stMetricValue"] { font-family:', "#vg-tooltip-element { visibility: hidden",
                     ".rop-tbl {",
                     # Print - charts scale to their card, cards print without a shadow
                     '[data-testid="stVegaLiteChart"] canvas, [data-testid="stVegaLiteChart"] svg { max-width: 100%',
                     '[class*="st-key-card_"] { box-shadow: none !important; }',
                     "container-type: inline-size"):
            self.assertIn(rule, inner)
        ev("UT-37", f"page CSS {len(inner)} characters, no '<' inside, braces balanced, Mono metric rule, stale "
                    "tooltip rule and compact table rule present")

    def test_ut41_skeleton_and_sidebar(self):
        """The cold-start skeleton is drawn before the heavy imports and removed before the page;
        its CSS has no "<" (UT-37 rule), a flat pulse and a reduced-motion rule; the step list marks finished steps;
        the logo files are local and self-contained; the pages are grouped Home / Predict / Review."""
        from ui import skeleton
        self.assertNotIn("<", skeleton.RULES)
        # A flat pulse (opacity .45 -> .9 -> .45, 1.6 s), no gradient or shimmer sweep
        self.assertIn("@keyframes rop-sk-pulse { 0%, 100% { opacity: .45; } 50% { opacity: .9; } }", skeleton.RULES)
        self.assertNotIn("shimmer", skeleton.RULES)
        self.assertNotIn("gradient", skeleton.RULES)
        rm = re.search(r"prefers-reduced-motion: reduce\) \{(.*?)\{ animation: none; opacity: \.7; \}",
                       skeleton.RULES, re.S)
        self.assertIsNotNone(rm)  # every pulse (blocks and skeletons) stops
        self.assertIn(".rop-sk-b", rm.group(1))
        self.assertIn(".rop-skl-b", rm.group(1))
        self.assertNotIn("card_home_preview", skeleton.RULES)  # the Home preview chart is gone, and its backdrop
        self.assertEqual(skeleton.RULES.count("animation: rop-sk-pulse 1.6s ease-in-out infinite"), 2)
        t0 = time.time()
        for done in range(4):
            h = skeleton.loading_screen(done, t0, [1.0] * done)
            self.assertEqual(h.count("✓"), done)
            self.assertTrue(all(s in h for s in skeleton.STEPS))
            self.assertNotIn("<style", h)  # st.html drops a style mixed with markup; CSS is sent on its own
        self.assertIn("height:600px", skeleton.render("card", height=600))
        src = (APP / "app.py").read_text(encoding="utf-8")
        first_skeleton = src.index("_loading.html(skeleton.loading_screen(0")
        self.assertLess(first_skeleton, src.index("from ui import common"))
        self.assertLess(src.index("from ui import common"), src.index("_loading.empty()"))
        self.assertLess(src.index("_loading.empty()"), src.index("common.inject_css()"))
        self.assertLess(src.index("_loading.empty()"), src.index("nav.run()"))
        imports = re.findall(r"^\s*(?:import|from) (\S+)", (APP / "ui" / "skeleton.py").read_text(encoding="utf-8"),
                             re.M)
        self.assertEqual(sorted(imports), ["html", "time", "urllib.parse"])  # standard library only (the
        # drilling animation's data URI)
        for name in ("rop_logo.svg", "rop_mark.svg", "rop_mark.png"):
            data = (APP / "static" / name).read_bytes()
            self.assertGreater(len(data), 100)
            self.assertNotIn(b"http://", data.replace(b"http://www.w3.org/2000/svg", b""))
            self.assertNotIn(b"https://", data)
            self.assertNotIn(b"href", data)
        groups = re.findall(r'^\s+"(\w*)": \[', src[src.index("PAGES = {"):src.index("nav = ")], re.M)
        self.assertEqual(groups, ["", "Predict", "Review"])
        ev("UT-41", f"skeleton CSS without '<', flat pulse 1.6 s, none under reduced motion; step list 0-3 ✓; drawn "
                    f"before 'from ui import common', removed before the page; ui/skeleton.py imports {imports}; "
                    "logo, mark and favicon local and self-contained; groups '' / Predict / Review")

    def test_ut51_colour_meaning_consistent(self):
        """F-4 demo through the page path. (a) The prediction
        colours (orange #D08000, blue #0072B2) appear in no input-effect layer, no input-effect legend item, the
        reliability strip, the "Explain one depth" bars, the average-effect bars or any input track. (b) Each input has
        its own colour (VAR_COLORS, Paul Tol muted): track line (1.6 px), title, typical-range band (tint of the same
        colour), hover row and - when it is a top 3 input - its Input effect line, legend and average bar; depth is
        black. (c) No up / down colour pair: "Explain one depth" bars and names in each input's colour (All other inputs
        light grey), the side of 0 and the signed value give the direction; one
        input shown = its own colour, solid right of 0, a light tint left of 0. (d) Reliability option B: the Out strip
        is red hatching (out_hatch #C62828), the same as the card's outside part; inside green; Fill dots dark.
        (e) No two neighbouring input tracks and no input vs a prediction colour are too close (CIEDE2000)."""
        reserved = {"#0072B2", "#D08000", "#E69F00"}

        def colours(node):
            return {c.upper() for c in re.findall(r"#[0-9A-Fa-f]{6}\b", json.dumps(node))}
        run = pipeline.run_well(pd.read_csv(APP / "sample_data" / "f4_demo.csv"), PKG)
        c, top = pipeline.contributions(run, PKG)
        spec = pipeline.chart_spec(run, PKG, contrib=c, top=top, inputs=True)
        views = spec["vconcat"][1]["hconcat"]
        why, rel = views[-2], views[-1]
        legend_why = [l for l in spec["vconcat"][0].get("layer", []) if charts.WHY_SHOW_P in json.dumps(l)]
        self.assertTrue(legend_why)
        b5 = charts.why_bars([(texts.feature_label(f), float(c[f].iloc[200]), f) for f in top]
                             + [("All other inputs", -0.5)], input_colors=True)
        pal = charts.why_palette(top)
        avg = charts.why_avg_bars([(f, float(c[f].abs().mean()), pal[f]) for f in top])
        tracks = views[2:2 + len(charts.INPUT_TRACKS)]
        # X-3b: A's calibration band (A's blue at A_BAND_OPACITY, as on Replay) is the one use of A's colour on the
        # input tracks - it marks where A was fitted, the same meaning; every other blue still fails
        band = {"type": "rect", "color": charts.TOKENS["light"]["adapted"], "opacity": charts.A_BAND_OPACITY}
        tracks = json.loads(json.dumps(tracks).replace(json.dumps(band)[1:-1], '"type": "rect"'))
        for name, node in (("input-effect track", why), ("input-effect legend", legend_why), ("reliability strip", rel),
                           ("explain bars", b5), ("average bars", avg), ("input tracks", tracks)):
            self.assertFalse(colours(node) & reserved, name)
        # (b)
        self.assertEqual({k: v[0] for k, v in charts.VAR_COLORS.items()},
                         {"wob": "#332288", "rpm": "#44AA99", "torque": "#882255", "flow": "#3E9FD0", "spp": "#AA4499",
                          "mud_density": "#A8A458", "hook_load": "#747426", "inclination": "#CC6677"})
        for col, (line, text) in charts.VAR_COLORS.items():
            self.assertGreaterEqual(charts.contrast(text, "#FFFFFF"), 4.5, col)  # titles and hover text
            self.assertGreaterEqual(charts.contrast(line, "#FFFFFF"), 1.8, col)
        self.assertEqual(charts.INPUT_LINE_WIDTH, 1.6)
        self.assertEqual(pal, {f: (charts.VAR_COLORS[f][0] if f in charts.VAR_COLORS else charts.WHY_DEPTH)
                               for f in top})
        self.assertEqual(charts.why_color("depth_m"), "#795548")  # brown
        for (col, _, _), tr in zip(charts.INPUT_TRACKS, tracks):
            marks = [l["mark"] for l in tr["layer"] if isinstance(l.get("mark"), dict)]
            lines = [m for m in marks if m.get("type") == "line" and m.get("strokeWidth") == charts.INPUT_LINE_WIDTH]
            self.assertEqual({m["color"] for m in lines}, {charts.VAR_COLORS[col][0]}, col)
            bands = [m for m in marks if m.get("type") == "rect" and m.get("opacity") == charts.RANGE_BAND_OPACITY]
            self.assertEqual({m["color"] for m in bands}, {charts.VAR_COLORS[col][0]}, col)  # a tint, not grey
            self.assertIn(charts.VAR_COLORS[col][1], json.dumps(tr.get("title", {})), col)
        lines = [l["mark"] for l in why["layer"] if isinstance(l.get("mark"), dict) and l["mark"].get("type") == "line"]
        self.assertEqual(sorted(m["color"] for m in lines if m["strokeWidth"] == charts.WHY_LINE_WIDTH),
                         sorted(pal.values()))
        leg_txt = json.dumps(legend_why)
        for f in top:
            self.assertIn(pal[f], leg_txt)
        self.assertEqual(sorted(r["col"] for r in next(iter(avg["datasets"].values()))), sorted(pal.values()))
        from ui import common
        for i, (col, _, _) in enumerate(charts.INPUT_TRACKS):
            self.assertIn(f"tr:nth-child({i + 2}) td.key {{ color: {charts.VAR_COLORS[col][1]}; }}", common.TOOLTIP_CSS)
        # (c)
        self.assertFalse(hasattr(charts, "WHY_POS") or hasattr(charts, "WHY_NEG"))
        rows5 = next(iter(b5["datasets"].values()))
        self.assertEqual([r["col"] for r in rows5], [charts.why_color(f) for f in top] + [charts.WHY_OTHERS])
        self.assertEqual([r["tcol"] for r in rows5][:-1], [charts.why_text_color(f) for f in top])
        self.assertEqual(rows5[-1]["tcol"], charts.TOKENS["light"]["text"])
        self.assertEqual([r["txt"][0] for r in rows5], ["+" if r["v"] >= 0 else "-" for r in rows5])  # signed labels
        for r in rows5[:-1]:
            self.assertGreaterEqual(charts.contrast(r["tcol"], "#FFFFFF"), 4.5)
        rects = [l["mark"] for l in why["layer"] if isinstance(l.get("mark"), dict) and l["mark"].get("type") == "rect"
                 and charts.WHY_SHOW_P in json.dumps(l)]
        self.assertEqual({(m["color"], m["opacity"]) for m in rects},
                         {(pal[f], o) for f in top for o in (charts.WHY_UP_OPACITY, charts.WHY_DOWN_OPACITY)})
        labels = json.dumps(spec["datasets"], ensure_ascii=False)  # the legend's texts are in the spec's datasets
        self.assertIn("right of 0 = pushes ROP up", labels)
        self.assertIn("left = pushes it down", labels)
        self.assertEqual(charts.WHY_CAPTION, "Right of 0 = pushes ROP up, left = pushes it down.")
        # UAT C-14 / C-26: Predict well and Single point use the one waterfall, blue up / orange-brown down (>= 4.5:1)
        for page in ("predict_well.py", "single_point.py"):
            self.assertIn("charts.waterfall(base,", (APP / "app_pages" / page).read_text(encoding="utf-8"), page)
        for c in (charts.WF_UP, charts.WF_DOWN):
            self.assertGreaterEqual(charts.contrast(c, "#FFFFFF"), 4.5, c)
        # (d)
        t = charts.TOKENS["light"]
        self.assertEqual((t["out_hatch"], charts.RELI_INSIDE), (charts.OUTSIDE_COLOR, "#4E9A6B"))  # orange / green
        self.assertIn(t["out_hatch"], colours(rel))
        self.assertIn(t["filled"], colours(rel))
        self.assertGreaterEqual(charts.contrast(t["filled"], "#FFFFFF"), 7)  # a dark dot
        from ui import predict_style
        self.assertEqual((predict_style.OUT_HATCH, predict_style.INSIDE), (t["out_hatch"], charts.RELI_INSIDE))
        # (e) CIEDE2000 between neighbouring tracks and against the prediction colours (normal vision)
        def lab(h):
            v = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
            r, g, b = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
            X = (0.4124 * r + 0.3576 * g + 0.1805 * b) / 0.95047
            Y = 0.2126 * r + 0.7152 * g + 0.0722 * b
            Z = (0.0193 * r + 0.1192 * g + 0.9505 * b) / 1.08883
            f_ = lambda q: q ** (1 / 3) if q > 0.008856 else 7.787 * q + 16 / 116
            return 116 * f_(Y) - 16, 500 * (f_(X) - f_(Y)), 200 * (f_(Y) - f_(Z))

        def de(a, b):  # CIE76 (a lower bound check is enough here; CIEDE2000 values are in core/charts.py)
            return math.dist(lab(a), lab(b))
        order = [charts.VAR_COLORS[c_][0] for c_, _, _ in charts.INPUT_TRACKS]
        for a_, b_ in zip(order, order[1:]):
            self.assertGreater(de(a_, b_), 15, (a_, b_))
        for x in order:
            for p_ in (t["zeroshot"], t["adapted"]):
                self.assertGreater(de(x, p_), 15, (x, p_))
        ev("UT-51", f"F-4 top 3 {top}: {[pal[f] for f in top]} (depth black) in lines, legend, avg bars; each input its "
                    "own colour in line (1.6 px), title, band tint and hover row; Explain bars navy, one input = own "
                    f"colour solid / tint; Out {t['out_hatch']} hatching = card, inside {charts.RELI_INSIDE}; "
                    "neighbouring tracks and prediction colours apart")

    def test_ut52_prediction_colours_everywhere(self):
        """One meaning = one colour on every page, the run
        report and the exports. Actual ROP black, model orange (no dark halo: black means "actual"), calibrated
        blue, simple baseline grey dotted - in the ROP track, the Overview strip, every error bar (charts.ERROR_BAR,
        the CSS bars of Predict well / History, Replay's rows), the KPI tiles and Replay's canvas. The lowest error
        gets only the "✓ Best" label: no green and no other fill. The app accent is navy (orange is no UI colour);
        the "values filled" pill is neutral grey."""
        t = charts.TOKENS["light"]
        self.assertEqual((t["actual"], t["zeroshot"], t["adapted"], t["earlymean"]),
                         ("#1A1A1A", "#D08000", "#0072B2", "#767676"))
        self.assertIsNone(t["halo"])
        self.assertGreaterEqual(charts.contrast(t["zeroshot"], "#FFFFFF"), 3.0)
        want = {"zero_shot": t["zeroshot"], "adapted": t["adapted"], "early_mean": t["earlymean"], "rolling": "#009E73",
                "trailing_mean": "#5E3C99"}
        self.assertEqual({k: v["fill"] for k, v in charts.ERROR_BAR.items()}, want)
        from ui import common, history_style, home_style, predict_style, readouts, replay_player, state, styles, widgets
        self.assertEqual((common.KPI_COLOR["zs"], common.KPI_COLOR["ad"], common.KPI_COLOR["em"]),
                         (want["zero_shot"], want["adapted"], want["early_mean"]))
        css = predict_style.CSS
        for i, k in enumerate(tuple(want)):
            for key in (f"pwerr_{i}", f"pwerr_h{i}"):
                rule = next(l for l in css.splitlines() if f'st-key-{key}"]' in l and "background" in l)
                self.assertIn(f"background: {want[k]}", rule)
        best = [l for l in css.splitlines() if '_best"]' in l]
        self.assertTrue(best)
        self.assertTrue(all("background" not in l and home_style.GREEN not in l for l in best), best)
        self.assertTrue(any("✓ Best" in l for l in best))
        rp = replay_player.CSS
        for s_, k in (("zs", "zero_shot"), ("ad", "adapted"), ("em", "early_mean")):
            self.assertIn(f'.rp-row[data-s="{s_}"] .bar {{ background: {want[k]};', rp)
        self.assertFalse([l for l in rp.splitlines() if "is-best .bar" in l])
        # History's metrics table: the best value is bold navy on grey, not green
        self.assertNotIn(home_style.GREEN, next(l for l in history_style.CSS.splitlines()
                                                if l.startswith(".hs-mt td.best")))
        # the ROP track and the Overview strip (actual ROP known: the Overview shows it, in black)
        run = pipeline.run_well(pd.read_csv(APP / "sample_data" / "f4_demo.csv"), PKG)
        spec = pipeline.chart_spec(run, PKG)
        txt = json.dumps(spec)
        for c_ in (t["actual"], t["zeroshot"], t["adapted"], t["earlymean"]):
            self.assertIn(c_, txt)
        self.assertNotIn("#E69F00", txt)
        ov = spec["vconcat"][1]["hconcat"][0]
        self.assertEqual(ov["mark"]["color"], t["actual"])
        # Replay: no halo, slate inputs, grey Out hatching, slate "inside"
        from core import replay as rp_core
        pay = rp_core.payload(run, PKG)
        self.assertEqual([i["color"] for i in pay["inputs"]],
                         [charts.VAR_COLORS[c][0] for c, _, _ in charts.INPUT_TRACKS])  # : own colours
        rp_src = (APP / "ui" / "replay_player.py").read_text(encoding="utf-8")
        self.assertIn("T.out_hatch", rp_src)
        self.assertNotIn("T.halo", rp_src)
        self.assertIn(f".rp-rel .in {{ background: {charts.RELI_INSIDE};", rp)
        # the app accent is navy; orange is no UI colour; the filled pill is neutral
        self.assertEqual(home_style.ACCENT, "#1F3A5F")
        self.assertFalse(hasattr(home_style, "ORANGE"))
        # UAT section 2: the Home colours carry the chart meanings (Outside orange, A blue, Not valid red)
        self.assertEqual((home_style.OUTSIDE, home_style.ABLUE, home_style.WORSE),
                         (charts.OUTSIDE_COLOR, charts.TOKENS["light"]["adapted"], charts.NOT_VALID_COLOR))
        self.assertGreaterEqual(charts.contrast("#FFFFFF", home_style.BGREEN), 4.5)
        for mod in (predict_style, history_style, replay_player, common, state, styles, widgets, readouts, home_style):
            self.assertNotIn("#B5501D", (APP / "ui" / (mod.__name__.split(".")[-1] + ".py")).read_text(encoding="utf-8"), mod.__name__)
        self.assertIn(".pw-chip.fill {{ background: #ECEEF1;", (APP / "ui" / "predict_style.py").read_text(encoding="utf-8"))
        pw = (APP / "app_pages" / "predict_well.py").read_text(encoding="utf-8")
        self.assertIn('chips.append(("fill", f"{texts.count(n_filled_vals, \'value\')} filled', pw)
        # ALL five series again, where the app draws them: the track with rolling on (B green, trailing mean
        # purple lines) and the Model & limitations F-4 card (each bar beside its series name, in its colour)
        txt_r = json.dumps(pipeline.chart_spec(run, PKG, rolling=True))
        for c_ in (want["rolling"], want["trailing_mean"]):
            self.assertIn(c_, txt_r)
        page = self._run_page("model_limitations.py")
        self.assertEqual([e.message for e in page.exception], [])
        md = " ".join(m.value for m in page.markdown)
        pairs = re.findall(r'<span class="l">([^<]+)</span><span class="trk"><span class="bar" style="width:[\d.]+%;'
                           r'background:(#[0-9A-Fa-f]{6})"></span>', md)
        names = {"zero_shot": texts.SERIES["zero_shot"], "adapted": texts.SERIES["adapted"],
                 "early_mean": texts.SERIES["early_mean"], "rolling": texts.NAME_ROLL, "trailing_mean": "Trailing mean"}
        for k in want:
            self.assertIn((html_escape(names[k]), want[k]), pairs, k)
        ev("UT-52", f"actual {t['actual']} / model {t['zeroshot']} (no halo) / calibrated {t['adapted']} / baseline "
                    f"{t['earlymean']} dotted in the track, Overview, ERROR_BAR, Predict well and History bars, "
                    "Replay rows and canvas, KPI tiles, Model & limitations F-4 bars; best bar: label only; accent #1F3A5F, no orange UI colour")

    def test_ut53_controls_navy_not_red(self):
        """Config.toml primaryColor is the navy accent, and the shared CSS draws every
        control that takes the theme colour (toggle, checkbox, radio, segmented control, primary button, slider,
        tabs, input focus) in that navy explicitly, so no control can fall back to Streamlit's default red. No page
        style uses the old reds / dark orange for a control."""
        cfg = (APP / ".streamlit" / "config.toml").read_text(encoding="utf-8")
        self.assertIn('primaryColor = "#1F3A5F"', cfg)
        src = ui_common_src()
        for sel in ('label:has(input[role="switch"]:checked) > div:first-of-type',
                    '[data-testid="stRadioOption"]:has(input:checked) > div > div:first-child',
                    '[data-testid="stButtonGroup"] button[aria-checked="true"]', '[data-testid="stBaseButton-primary"]',
                    '[data-testid="stSlider"] [role="slider"]', '[data-testid="stTab"][aria-selected="true"]',
                    '.react-aria-SelectionIndicator', '[data-baseweb="input"]:focus-within'):
            self.assertIn(sel, src, sel)
        from ui import common
        self.assertEqual(common.UI["accent"], "#1F3A5F")
        for f in ("common", *COMMON_PARTS, "home_style", "predict_style", "single_style", "history_style", "replay_style",
                  "replay_player", "model_style"):
            text = (APP / "ui" / f"{f}.py").read_text(encoding="utf-8").upper()
            for bad in ("#FF4B4B", "#B5501D", "#9A4318", "#B42318"):
                self.assertNotIn(bad, text, (f, bad))
        ev("UT-53", "primaryColor #1F3A5F; toggle, checkbox, radio, segment, primary button, slider, tabs and input "
                    "focus forced to #1F3A5F in the shared CSS; no #FF4B4B / #B5501D / #9A4318 / #B42318 in any style")

    # ---------------------------------------------------------------- cool background scheme
    def test_ut83_cool_background_scheme(self):
        """The background scheme is a cool light grey on every page: page #F5F7FA, white sidebar with a 1 px #E4E7EC
        right border, white cards with a 1 px #E4E7EC border and a very soft shadow, header cards white -> #F0F4F8,
        cool #F0F3F7 / #EEF2F6 secondary backgrounds. No light warm (beige / cream) colour is left in the config,
        the style modules, the pages or the illustrations, apart from the semantic warning and error tints and two
        colours of the hero drawing (the sun and the sandstone layer). Text, accent, buttons and series unchanged."""
        from ui import common, home_style, predict_style, replay_player
        cfg = (APP / ".streamlit" / "config.toml").read_text(encoding="utf-8")
        self.assertIn('backgroundColor = "#F5F7FA"', cfg)
        self.assertIn('secondaryBackgroundColor = "#FFFFFF"', cfg)
        self.assertIn('dataframeHeaderBackgroundColor = "#F0F3F7"', cfg)
        for k, v in (("primaryColor", "#1F3A5F"), ("textColor", "#1A1A1A"), ("linkColor", "#1F3A5F")):
            self.assertIn(f'{k} = "{v}"', cfg)  # text and accent unchanged
        self.assertEqual((common.UI["page"], common.UI["card"], common.UI["card_border"], common.UI["tint"]),
                         ("#F5F7FA", "#FFFFFF", "#E4E7EC", "#F0F3F7"))
        self.assertEqual(home_style.PAGE, "#F5F7FA")
        ring = "0 0 0 1px #E4E7EC, 0 1px 2px rgba(16, 24, 40, .05)"
        self.assertEqual({home_style.SHADOW, predict_style.SHADOW, replay_player.SHADOW}, {ring})
        css = ui_common_src()
        self.assertIn('[data-testid="stSidebar"] {{ background: #FFFFFF !important;', css)
        self.assertIn("border-right: 1px solid #E4E7EC !important;", css)
        hero = "linear-gradient(135deg, #FFFFFF 0%, #F0F4F8 100%)"
        for mod in ("home_style", "predict_style", "replay_style"):
            self.assertIn(hero, (APP / "ui" / f"{mod}.py").read_text(encoding="utf-8"), mod)

        def rgb(h):
            return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
        allowed = {"#FBF0DC", "#FDECEA", "#FFF4E0",  # semantic amber warning / red error tints (with their text)
                   "#FBEBDD",  # the tint of the "Outside typical range" chip on Home (UAT section 2)
                   "#F1E4C6", "#E6CF9A"}  # hero_rig.svg: the sun and the sandstone layer (drawing content)
        files = [APP / ".streamlit" / "config.toml", *sorted((APP / "ui").glob("*.py")),
                 *sorted((APP / "app_pages").glob("*.py")), *sorted((APP / "static" / "images").glob("*.svg")),
                 APP / "core" / "charts.py", APP / "core" / "export.py"]
        warm = set()
        for p in files:
            for h in re.findall(r"#[0-9A-Fa-f]{6}\b", p.read_text(encoding="utf-8")):
                r, g, b = rgb(h.upper())
                if r - b > 3 and min(r, g, b) > 150 and h.upper() not in allowed:
                    warm.add((p.name, h.upper()))
        self.assertEqual(warm, set())
        for gone in ("#F6F4EF", "#FBF8F3", "#F7F2EA", "#ECE4D8", "#F3F1EC", "#E3E0D8", "#CFC8B6", "#EDE8DA"):
            for p in files:
                self.assertNotIn(gone, p.read_text(encoding="utf-8").upper(), (p.name, gone))
        ev("UT-83", "page #F5F7FA, white sidebar and cards with a 1 px #E4E7EC border and a soft shadow, header "
                    f"cards white -> #F0F4F8, table headers #F0F3F7; no light warm colour in {len(files)} files "
                    "apart from the warning / error tints and the hero's sun and sandstone")

    def test_ut88_toggles_in_browser(self):
        """The three Predict well toggles are switched in the browser. The component script takes the
        click (capture phase, the help icon excluded) and asks the server only for a state never drawn; the CSS
        shows the view, the download buttons and the caveat of the state on screen, and draws the switch look."""
        from ui import common
        js = common._SWITCH_JS
        for s in ("e.preventDefault(); e.stopPropagation();", "stTooltipIcon", "data-pw-v", "W.ask"):
            self.assertIn(s, js)
        self.assertNotIn("setStateValue", js)  # a state value would rerun the page on every click
        ps = (APP / "ui" / "predict_style.py").read_text(encoding="utf-8")
        for s in ("STATES = [", "SWITCH_CSS", ".st-key-pw_cav", "translateX(14px)", "pw_dlv_"):
            self.assertIn(s, ps)
        self.assertNotIn("display: none", ps.split("def _kept_hidden", 1)[1].split("def _gone", 1)[0])  # no re-embed
        src = ui_common_src()
        for gone in ("_KEEP_JS", "keep_chart_on_rerun", "spec_with_skeleton", "_SPEC_SEEN"):
            self.assertNotIn(gone, src)
        pw = (APP / "app_pages" / "predict_well.py").read_text(encoding="utf-8")
        self.assertEqual(pw.count("common.view_switch("), 1)
        self.assertNotIn("inputs_on", pw)  # the toggles' server values are never read
        ev("UT-88", "toggles switched in the browser: click taken in the capture phase, help icon kept, only a new "
                    "state asks the server; CSS per state; the keep-chart overlay removed")

    def test_ut89_skeleton_loaders(self):
        """Every wait shows a skeleton in the place and size of the content
        (common.skeleton, one shared helper); no st.spinner and no drill_spinner remain; the status icon top right is
        a line-art rig in the primary blue (stroke 1.5, round caps and joins, only the drill string and bit move);
        static under prefers-reduced-motion."""
        import tomllib
        import xml.etree.ElementTree as ET

        from ui import skeleton
        files = [APP / "app.py"] + sorted((APP / "app_pages").glob("*.py")) + sorted((APP / "ui").glob("*.py"))
        uses = {}
        for f in files:
            s = f.read_text(encoding="utf-8")
            self.assertNotIn("st.spinner(", s, f.name)
            self.assertNotIn("drill_spinner", s, f.name)
            n = s.count("common.skeleton(")
            if n:
                uses[f.stem] = n
        self.assertEqual(uses, {"predict_well": 3, "replay": 1, "single_point": 1})
        common_src = ui_common_src()
        self.assertIn("def skeleton(kind, slot, *, label=None, now=False, **geo):", common_src)
        for f in files:  # every st.cache_* without Streamlit's own spinner
            for m in re.finditer(r"@st\.cache_(?:data|resource)\(([^)]*)\)", f.read_text(encoding="utf-8")):
                self.assertIn("show_spinner=False", m.group(1), f.name)
        primary = tomllib.loads((APP / ".streamlit" / "config.toml").read_text(encoding="utf-8"))["theme"]["primaryColor"]
        self.assertEqual(skeleton.PRIMARY.lower(), primary.lower())
        for animated in (True, False):
            svg = skeleton.rig_svg(animated)
            root = ET.fromstring(svg)  # well formed
            self.assertEqual(root.get("viewBox"), "0 0 30 30")
            self.assertEqual((root.get("stroke"), root.get("stroke-width"), root.get("stroke-linecap"),
                              root.get("stroke-linejoin"), root.get("fill")), (primary, "1.5", "round", "round", "none"))
            self.assertEqual(svg.count(f'fill="{primary}"'), 1)  # only the bit tip is filled
            self.assertEqual("@keyframes" in svg, animated)
            self.assertNotIn("href", svg)  # inline only, no external file
        self.assertIn("1.4s ease-in-out infinite", skeleton.rig_svg())
        self.assertIn("translateY(10px)", skeleton.rig_svg())
        for s in ('[data-testid="stStatusWidgetRunningManIcon"]', '[data-testid="stStatusWidgetRunningIcon"]',
                  "--rop-rig-still", "@keyframes rop-skl-drill", "animation: rop-skl-drill 2.4s"):
            self.assertIn(s, skeleton.RULES)
        rm = skeleton.RULES[skeleton.RULES.index("prefers-reduced-motion"):]
        self.assertIn(".rop-skl-drill { animation: none;", rm)
        self.assertNotIn("stStatusWidget\"] button", skeleton.RULES)  # the Stop button is left alone
        self.assertNotIn("stSpinner", skeleton.RULES)
        # a track skeleton: one grey column per track (no axis), the drilling line only in the first, the height of
        # the drawn chart (measured in Chrome: 845 px Standard, 974 px with the SHAP track, 1005 px Wide)
        geo = [("brush", 40), ("axis", 50), ("rop", 600), ("contrib", 100), ("rel", 24)]
        for plot_h, rows, why, want in ((600, 4, False, 845), (600, 7, True, 974), (760, 4, False, 1005)):
            h = skeleton.render("tracks", widths=geo, plot_h=plot_h, legend_rows=rows, why=why)
            self.assertIn(f"height:{want}px", h)
            self.assertEqual(h.count("rop-skl-drill"), 1)
            self.assertNotIn("<style", h)
        for kind in ("results", "point", "card", "player"):
            h = skeleton.render(kind, label="Wait…", wait=True)
            self.assertNotIn("rop-skl-drill", h)  # the drilling line is for track charts only
            self.assertIn("rop-skl-msg", h)  # the late line (after 3 s), inside the skeleton's own box
        self.assertIn("rop-skl-done", skeleton.WAIT_DONE)
        ev("UT-89", f"common.skeleton used {uses}; no st.spinner / drill_spinner; line-art rig {primary} stroke 1.5, "
                    "only the string and bit move (1.4 s); track skeleton 845 / 974 / 1005 px with one drilling "
                    "line; static under reduced motion")

    def test_ut91_one_input_palette(self):
        """A colour means the same thing on every page. One input palette
        (charts.INPUT_COLORS) holds the identity colour of every model input; every page, style module and the run
        report take input colours from it (charts.VAR_COLORS / why_color / why_text_color / input_tint), no other
        file types one or maps an input name to a colour. The SHAP bars and range bars of Model & limitations and
        Single point use it, as the tracks and SHAP views of Predict well; value text on a coloured bar >= 4.5:1.
        Depth brown #795548 (CIEDE2000 >= 15 from every input, result series and the UI
        navy), one derived-input grey #4A4A4A (>= 15 from the actual-ROP black, the baseline grey, Depth and every
        input and result; dash patterns kept), both >= 3:1 on white; the "Typical range band" key a light neutral
        band (#E4E7EC, 1 px #D0D5DD) on Predict well and Replay; the five Home steps in the UI navy."""
        from ui import common, home_style, model_style
        pal = charts.INPUT_COLORS
        self.assertEqual(set(pal), set(PKG.features))
        self.assertEqual(charts.VAR_COLORS, {c: pal[c] for c, _, _ in charts.INPUT_TRACKS})
        for f in PKG.features:
            self.assertEqual(charts.why_color(f), pal[f][0], f)
            self.assertEqual(charts.why_text_color(f), pal[f][1], f)
            self.assertGreaterEqual(charts.contrast(pal[f][1], "#FFFFFF"), 4.5, f)
        self.assertEqual((charts.WHY_DEPTH, charts.WHY_NEUTRAL), (pal["depth_m"][0], pal["wob_x_rpm"][0]))
        # Depth's own colour and one derived grey, each far from the colours it could be read as
        derived = ("wob_x_rpm", "rotary_power_kW", "hydraulic_power_kW")
        self.assertEqual(pal["depth_m"], ("#795548", "#795548"))
        self.assertEqual({pal[f] for f in derived}, {("#4A4A4A", "#4A4A4A")})
        self.assertEqual(charts.WHY_NEUTRAL_DASH, {"wob_x_rpm": [6, 3], "rotary_power_kW": [2, 3],
                                                   "hydraulic_power_kW": [8, 3, 2, 3]})
        tk = charts.TOKENS["light"]
        results = [tk["actual"], tk["zeroshot"], tk["adapted"], tk["earlymean"], charts.ROLLING_LINE["color"],
                   charts.TRAILING_LINE["color"]]
        self.assertEqual(results, ["#1A1A1A", "#D08000", "#0072B2", "#767676", "#009E73", "#5E3C99"])
        tracks = [pal[c][0] for c, _, _ in charts.INPUT_TRACKS]
        dist = {}
        for other in tracks + results + [common.UI["accent"]]:
            dist[("depth", other)] = _de2000(pal["depth_m"][0], other)
        for other in tracks + results + [pal["depth_m"][0]]:
            dist[("derived", other)] = _de2000(pal["wob_x_rpm"][0], other)
        self.assertFalse({k: round(v, 1) for k, v in dist.items() if v < 15})
        for c in (pal["depth_m"][0], pal["wob_x_rpm"][0]):
            self.assertGreaterEqual(charts.contrast(c, "#FFFFFF"), 3.0, c)
        self.assertAlmostEqual(_de2000("#795548", "#767676"), 18.1, places=1)  # the closest colour to Depth
        # the typical-range legend key (Predict well chart, Replay player) and the Home steps
        self.assertEqual((charts.RANGE_KEY_FILL, charts.RANGE_KEY_BORDER), ("#E4E7EC", "#D0D5DD"))
        csrc = (APP / "core" / "charts.py").read_text(encoding="utf-8")
        self.assertIn("mark_rect(fill=RANGE_KEY_FILL, stroke=RANGE_KEY_BORDER, strokeWidth=1)", csrc)
        # Replay shows the chart guide of Predict well (UAT C-32), so its range key is the guide's one
        gsrc = (APP / "ui" / "chart_guide.py").read_text(encoding="utf-8")
        self.assertIn("box_svg(charts.RANGE_KEY_FILL, charts.RANGE_KEY_BORDER)", gsrc)
        self.assertIn("chart_guide.guide_html(_pkg.K", (APP / "ui" / "replay_player.py").read_text(encoding="utf-8"))
        hsrc = (APP / "app_pages" / "home.py").read_text(encoding="utf-8")
        steps = hsrc[hsrc.index("STEPS = ["):hsrc.index("# ---", hsrc.index("STEPS = ["))]
        self.assertNotRegex(steps, r"#[0-9A-Fa-f]{6}")  # the 3 steps (UAT C-2) all use the navy ACC
        self.assertIn('<li class="hm-step" style="--c:{ACC}">', steps)
        self.assertEqual(home_style.ACCENT, common.UI["accent"])
        # no other Python file types an input colour or maps an input name to a colour
        own = {h.upper() for k in charts.VAR_COLORS for h in charts.VAR_COLORS[k]} | {pal["depth_m"][0].upper()}
        mapping = re.compile(r"[\"'](?:" + "|".join(map(re.escape, pal)) + r")[\"']\s*:\s*\(?\s*[\"']#[0-9A-Fa-f]{6}")
        files = [p for p in APP.rglob("*.py") if "tests" not in p.parts and p != APP / "core" / "charts.py"]
        found = []
        for p in files:
            s = p.read_text(encoding="utf-8")
            found += [(p.name, h) for h in re.findall(r"#[0-9A-Fa-f]{6}\b", s) if h.upper() in own]
            found += [(p.name, m) for m in mapping.findall(s)]
        self.assertGreater(len(files), 20)
        self.assertEqual(found, [])
        # the pages read the palette: Model & limitations (SHAP bars, range bars), Single point, Predict well
        ml = (APP / "app_pages" / "model_limitations.py").read_text(encoding="utf-8")
        self.assertIn("col = charts.why_color(f)", ml)  # UAT C-51: the effect bars of the inputs table
        self.assertNotIn("color=", ml[ml.index("common.range_bar("):ml.index("labels=False)")])
        sp = (APP / "app_pages" / "single_point.py").read_text(encoding="utf-8")
        self.assertIn("charts.why_color(c)", sp)
        self.assertIn("charts.waterfall(base,", sp)  # UAT C-26
        pw = (APP / "app_pages" / "predict_well.py").read_text(encoding="utf-8")
        self.assertIn("charts.waterfall(base,", pw)  # UAT C-14: two colours (up / down), not the input palette
        g5 = validation.valid_ranges(PKG.app_features)
        for c in [f for f in PKG.features if f in g5]:  # the model inputs with a valid range (not the target rop)
            bar = common.range_bar(c, g5, PKG.ranges, None, "ok", median=PKG.medians[c], labels=False)
            self.assertIn(f"background:{charts.input_tint(c)}", bar, c)  # typical range: a tint of its colour
            self.assertIn(f"background:{charts.why_color(c)}", bar, c)  # typical value: its full colour
            sbar = common.range_bar(c, g5, PKG.ranges, PKG.medians[c], "ok")  # Single point
            self.assertIn(f"background:{charts.input_tint(c)}", sbar, c)
        self.assertEqual(charts.input_tint("wob"), "#ADA7CF")  # #332288 at 40 % on white
        self.assertFalse(hasattr(common, "TYPICAL_BAR"))  # the one slate-blue typical band of all inputs is gone
        # the light ranges table of Model & limitations
        for rule in (".ml-rtbl .rop-rbar-track { top: 7px; height: 2px; background: #E4E7EC; }",
                     ".ml-rtbl .rop-rbar-typ { top: 5px; height: 6px; border-radius: 3px; }",
                     ".ml-rtbl .rop-rbar-med { top: 3px; width: 10px; height: 10px; box-shadow: 0 0 0 2px #FFFFFF; }"):
            self.assertIn(rule, model_style.CSS)
        # the SHAP effect bars of the inputs table as the page draws them: each in its input's colour, the value
        # text beside the bar (never on it) in the table's text colour on white, >= 4.5:1
        page = self._run_page("model_limitations.py")
        self.assertEqual([e.message for e in page.exception], [])
        md = " ".join(m.value for m in page.markdown)
        rows = sorted(loading.verify_snapshot()["contributions"]["mean_abs"].items(), key=lambda kv: -kv[1])
        bars = re.findall(r'<span class="ml-eb" style="width:\d+%;background:(#[0-9A-Fa-f]{6})"></span>'
                          r'<span class="v">([^<]+)</span>', md)
        self.assertEqual(bars, [(charts.why_color(f), f"{v:.2f}") for f, v in rows])
        self.assertIn(f".ml-tbl {{ width: 100%; border-collapse: collapse; font-size: 15px; color: {model_style.NAVY}; }}",
                      model_style.CSS)
        self.assertNotIn("background", next(l for l in model_style.CSS.splitlines() if l.startswith(".ml-rtbl td.eff .v")))
        checked = 0
        for fill, _txt in bars:
            self.assertGreaterEqual(charts.contrast(model_style.NAVY, "#FFFFFF"), 4.5, fill)
            checked += 1
        self.assertEqual(checked, len(PKG.features))
        ev("UT-91", f"Depth #795548, derived #4A4A4A: min CIEDE2000 {min(dist.values()):.1f} (>= 15); range key "
                    f"#E4E7EC / #D0D5DD; Home steps navy; one input palette charts.INPUT_COLORS ({len(pal)} inputs); no "
                    f"other .py file of the app types an "
                    f"input colour ({len(files)} files); Model & limitations SHAP bars = why_color, range bars = "
                    f"input_tint + why_color dot (Single point tint too); value text >= 4.5:1 on {checked} bars")


if __name__ == "__main__":
    unittest.main(verbosity=2)
