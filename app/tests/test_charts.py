"""Unit tests of the ROP prediction app, charts: bar charts, the Why track, the track view toggles, the legends and the
Single point bars (UT-38, UT-46, UT-49, UT-50, UT-54, UT-60, UT-61, UT-62, UT-65).

Shared set-up (temporary history database, the package, ev) in helpers.py, imported first.
Run from the project folder:  python -B -m unittest discover -s app/tests -v"""
import json
import re
import unittest

import numpy as np
import pandas as pd

import helpers  # first: temporary history database and sys.path, before any app module is imported
from helpers import APP, ev, html_escape, ui_common_src
from core import charts, explain, export, loading, pipeline, texts

PKG = None


def setUpModule():
    global PKG
    PKG = helpers.module_setup()


def tearDownModule():
    helpers.module_teardown(__name__)


class CoreTests(helpers.Helpers, unittest.TestCase):
    def test_ut38_bar_charts_fit(self):
        """Every bar chart fits its card - the Vega charts (Why bars, the Validation tab's per-group chart): container
        width, wrapped labels inside the label column, x-domain headroom >= 15 %, and >= 30 % past the last mark where
        text is printed beside it; the HTML / CSS bars the pages draw (Predict well's error bars, the Model &
        limitations F-4, flag and comparison bars and the inputs-table effect bars): every bar <= 100 % of its track,
        with a fixed column or reserved room for its value text; value text inside a bar only in a colour that reads
        >= 4.5:1 on its fill."""
        import streamlit
        from streamlit.testing.v1 import AppTest
        from ui import model_style, predict_style
        snap = loading.verify_snapshot()
        specs = {
            "why": charts.why_bars([("Surface torque (kN.m) (filled)", 3.2, "torque"), ("Depth (m)", -1.1, "depth_m"),
                                    ("All other inputs", 0.4, None)]),
            "family": charts.calibration_dots(snap["lightgbm"]["families"]),  # as on the Validation tab
        }
        checked = []
        for name, spec in specs.items():
            self.assertEqual(spec["width"], "container", name)
            self.assertEqual(spec["autosize"]["type"], "fit-x", name)
            layers = spec.get("layer", [spec])
            for l in layers:
                enc = l.get("encoding", {})
                ax = enc.get("y", {}).get("axis") or {}
                if "labelExpr" in ax:  # wrapped labels: every line fits the label column
                    data = spec["datasets"][l["data"]["name"]] if "data" in l else []
                    yf = enc["y"]["field"]  # "label", or "family" in the family chart
                    lines = [ln for d in data for ln in str(d[yf]).split("\n")]
                    self.assertTrue(all(len(ln) <= charts.LABEL_CHARS or " " not in ln for ln in lines), (name, lines))
                    self.assertGreaterEqual(ax["labelLimit"], charts.CHAR_PX_SANS * max(map(len, lines)), name)
                xs = enc.get("x", {}).get("scale", {}).get("domain")
                if xs and xs[0] == 0 and l["mark"]["type"] in ("bar", "text"):
                    vals = [d["v"] for d in spec["datasets"][l["data"]["name"]] if "v" in d] if "data" in l else []
                    if vals:
                        self.assertGreaterEqual(xs[1], 1.149 * max(vals), name)
                m = l.get("mark", {})
                if m.get("type") == "text" and m.get("align") == "left" and "data" in l and xs:
                    v = spec["datasets"][l["data"]["name"]][0]["v"]
                    self.assertGreaterEqual(xs[1], 1.299 * v, (name, "outside label needs room"))
            checked.append(name)
        # the per-group chart: every label fits its column; the verdict text starts after the last dot or tick and
        # has >= 30 % of the largest value to its right
        fam = specs["family"]
        rows_ = next(v for v in fam["datasets"].values() if v and "verdict" in v[0])
        vmax = max(max(d["zs"], d["ad"], d["em"]) for d in rows_)
        y = fam["layer"][0]["encoding"]["y"]
        self.assertGreaterEqual(y["axis"]["labelLimit"], charts.CHAR_PX_SANS * max(map(len, y["scale"]["domain"])))
        dom = fam["layer"][0]["encoding"]["x"]["scale"]["domain"][1]
        text_x = next(l["encoding"]["x"]["datum"] for l in fam["layer"] if l["mark"]["type"] == "text")
        self.assertGreater(text_x, vmax)
        self.assertGreaterEqual(dom, 1.299 * vmax)
        # Predict well's error bars (CSS, F-4 demo through AppTest): --w <= 100 %, the bar takes at most 62 % of
        # the value column, so the value and "✓ Best" always fit beside it
        self._fresh_ui("common")
        saved = streamlit.page_link
        streamlit.page_link = lambda *a, **kw: None
        try:
            at = AppTest.from_file(str(APP / "app_pages" / "predict_well.py"), default_timeout=600)
            at.run()
            at.radio[0].set_value(f"Try the demo well F{texts.NBH}4").run()
        finally:
            streamlit.page_link = saved
        self.assertEqual([e.message for e in at.exception], [])
        ws = [float(w) for w in re.findall(r"\.st-key-pwerr_\d(?:_best|_na)? \{ --w: ([\d.]+)%; \}",
                                           " ".join(str(h.proto.body) for h in at.get("html")))]
        self.assertEqual(len(ws), 5)
        self.assertTrue(all(0 <= w <= 100 for w in ws) and max(ws) == 100.0, ws)
        self.assertIn("width: calc(var(--w, 0%) * 0.62)", predict_style.CSS)
        self.assertIn('[class*="st-key-pwerr_"] [data-testid="stMetricValue"] > div { flex: none; white-space: nowrap; }',
                      predict_style.CSS)
        checked.append("errors")
        # Model & limitations: the HTML bars (F-4, flag, model comparison) and the inputs-table effect bars
        ml = self._run_page("model_limitations.py")
        self.assertEqual([e.message for e in ml.exception], [])
        md = " ".join(m.value for m in ml.markdown)
        hb = re.findall(r'<span class="bar" style="width:([\d.]+)%;[^"]*"></span></span><span class="v">([^<]+)</span>',
                        md)
        self.assertGreaterEqual(len(hb), 2 + 3 + 4)  # flag 2, F-4 3 (+ 2 added later), comparison 4
        self.assertTrue(all(float(w) <= 100 for w, _ in hb), hb)
        for v in ("17.18", "60.58", "41.67", "9.59", "15.18"):
            self.assertIn(v, [t for _, t in hb])
        css = model_style.CSS
        self.assertIn(".ml-hb { display: grid; grid-template-columns: 12.5em minmax(0, 1fr) 3.6em;", css)
        self.assertLessEqual(max(len(t) for _, t in hb) * 0.62, 3.6)  # mono digits ~0.6 em: the value column fits
        eb = re.findall(r'<span class="ml-eb" style="width:(\d+)%;[^"]*"></span><span class="v">([^<]+)</span>', md)
        self.assertEqual(len(eb), len(PKG.features))
        self.assertTrue(all(int(w) <= 100 for w, _ in eb), eb)
        self.assertIn("max-width: calc(100% - 46px)", css)  # room for the value text beside the longest bar
        self.assertLessEqual(max(len(t) for _, t in eb) * 13 * 0.62 + 6, 46)
        checked += ["flag", "compare", "contrib"]
        # value text sits beside its bar (never on the fill), in a text colour that reads >= 4.5:1 on the white card
        why_txt = [l["mark"] for l in specs["why"]["layer"] if l["mark"]["type"] == "text"]
        self.assertTrue(why_txt)
        for m in why_txt:
            self.assertEqual(m["align"], "left")
            self.assertGreaterEqual(charts.contrast(m["color"], "#FFFFFF"), 4.5)
        self.assertIn(f"align-items: center; margin: 6px 0; font-size: 14px; color: {model_style.NAVY}; }}", css)  # .ml-hb
        self.assertGreaterEqual(charts.contrast(model_style.NAVY, "#FFFFFF"), 4.5)
        ev("UT-38", f"{', '.join(checked)}: container width, labels within the label column, headroom >= 15 % "
                    f"(30 % past outside labels); HTML / CSS bars <= 100 % with room for the value; value text "
                    f"beside the bars >= 4.5:1")

    # ---------------------------------------------------------------- Why track, F-4 expander
    def test_ut46_why_track_next_to_rop(self):
        """Track order ... Inclination | ROP | Why | Out/Fill on the page spec and in the exported chart (same
        build): the Why view follows the ROP view and the Out/Fill strip is last; the Why track is 1.5x its old
        width (84 / 136 px -> 126 / 204), keeps its zero line, carries the header "Why (input effect, m/h)" and its
        own legend (the 3 feature names in their colours, above the plot); the top legend does not list them.
        The rendered export (vl-convert scenegraph) has the same left-to-right order. The run report adds the
        Why-track note only when the chart has the Why track. No number of the chart data changes.
        The long title, caption and legend are on the page above the chart; the
        track keeps a short title ("Why: effect" / "m/h"), "← slower" / "faster →" under its axis ends, a dark 0
        line, and thick lines (each in its input's own colour, charts.why_color). The page spec's top legend still does not list the inputs;
        the file export (no page around it) has them as one Why row in its top legend."""
        import vl_convert as vlc
        res, r, top, fl = self._result_frame()
        self.assertEqual((charts.PRESETS["standard"]["contrib"], charts.PRESETS["wide"]["contrib"]), (126, 204))
        names = [texts.feature_name(f) for f in top]

        def texts_of(node):
            out = []
            if isinstance(node, dict):
                enc = node.get("encoding") if isinstance(node.get("encoding"), dict) else {}
                if isinstance(enc.get("text"), dict) and "value" in enc["text"]:
                    out.append(enc["text"]["value"])
                if node.get("mark") == "text" or (isinstance(node.get("mark"), dict) and node["mark"].get("type") == "text"):
                    out += [d.get("label") for d in node.get("data", {}).get("values", []) if d.get("label")]
                for v in node.values():
                    out += texts_of(v)
            elif isinstance(node, list):
                for v in node:
                    out += texts_of(v)
            return out

        def title(v):
            t = v.get("title")
            t = t.get("text") if isinstance(t, dict) else t
            return [s for s in ([t] if isinstance(t, str) else (t or [])) if s]

        for kw in (dict(preset="standard"), dict(preset="standard", inputs=False), dict(preset="wide", interactive=False)):
            spec = charts.build_track_view(res, r.d0, PKG.K, PKG.ranges, PKG.medians, early_mean_value=r.early_mean_value,
                                           contrib_features=top, **kw)
            views = spec["vconcat"][1]["hconcat"]
            titles = [title(v) for v in views]
            i_rop = titles.index(["ROP", "m/h"])
            self.assertEqual(titles[-1], ["Out", "Fill"])
            self.assertEqual(i_rop, len(views) - 3)
            why = views[i_rop + 1]
            self.assertEqual(titles[i_rop + 1], ["Input effect", "m/h"])  # a short title, aligned with the others
            w = why["width"]
            self.assertEqual(w, charts.PRESETS[kw["preset"]]["contrib"])
            why_txt = texts_of(why)
            self.assertEqual(why_txt, [charts.WHY_SLOWER, charts.WHY_FASTER])  # under the axis ends
            zero = [l for l in why["layer"] if isinstance(l.get("mark"), dict) and l["mark"].get("type") == "rule"
                    and l.get("data", {}).get("name") and spec["datasets"][l["data"]["name"]][0].get("v") == 0.0]
            self.assertEqual(len(zero), 1)  # the vertical zero line, dark
            self.assertEqual((zero[0]["mark"]["color"], zero[0]["mark"]["strokeWidth"]), (charts.WHY_ZERO, 1.5))
            lines = [l["mark"] for l in why["layer"] if isinstance(l.get("mark"), dict)
                     and l["mark"].get("type") == "line"]
            thick = [m for m in lines if m["strokeWidth"] == charts.WHY_LINE_WIDTH]  # All top 3
            self.assertEqual([m["color"] for m in thick], [charts.why_color(f, top) for f in top])
            self.assertEqual([m.get("strokeDash") for m in thick], [charts.why_dash(f) for f in top])
            outl = [m for m in lines if m["strokeWidth"] != charts.WHY_LINE_WIDTH]  # one-input outlines
            self.assertEqual([m["color"] for m in outl], [charts.why_color(f, top) for f in top])
            # legend texts: the legend's data are moved into spec["datasets"]; read them by name
            leg_names = {m for m in re.findall(r'"name": "([^"]+)"', json.dumps(spec["vconcat"][0]))}
            top_legend = texts_of(spec["vconcat"][0]) + [row.get("label") for n in leg_names
                                                         for row in spec["datasets"].get(n, []) if row.get("label")]
            self.assertIn(texts.SERIES["actual"], top_legend)  # the lookup finds the legend labels
            # Page and export alike, the Why legend is the last row of the top legend (larger text), its items shown by
            # the why_show parameter
            self.assertTrue(all(n in top_legend for n in names))
            self.assertIn(charts.LEGEND_SHAP_HEAD, top_legend)  # : the SHAP key's own heading
            self.assertIn(f"{charts.WHY_SHOW_P} == '{charts.WHY_ALL}'", json.dumps(spec["vconcat"][0]))
            self.assertEqual(len(spec["datasets"]["well"]), len(res))
        # rendered export: left-to-right order of the last three views, legend text over the Why plot
        sg = vlc.vegalite_to_scenegraph(spec)["scenegraph"]  # the last build = pipeline.export_chart's arguments
        groups = []

        def walk(item, ox=0.0):
            for m in item.get("items", []):
                if m.get("marktype") != "group":
                    continue
                for it in m.get("items", []):
                    x = ox + it.get("x", 0)
                    if m.get("role") == "scope" and it.get("height", 0) > 300:
                        groups.append((m.get("name"), x, it["width"], it))
                    walk(it, x)
        walk({"items": [sg]})
        xs = [(x, wd) for _, x, wd, _ in groups]
        self.assertEqual(xs, sorted(xs))
        rop_w, why_w, rel_w = (wd for _, wd in xs[-3:])
        self.assertEqual((rop_w, why_w, rel_w), (charts.PRESETS["wide"]["rop"], 204, charts.PRESETS["wide"]["rel"]))
        why_x, why_end = xs[-2][0], xs[-2][0] + why_w
        self.assertGreater(xs[-1][0], why_end)  # the Out/Fill strip starts right of the Why plot
        # report note only with the Why track
        ctx = self._ctx(r, fl)
        self.assertIn(texts.WHY_TRACK_NOTE, export.html_report(ctx, "<svg></svg>", why=True))
        self.assertNotIn(texts.WHY_TRACK_NOTE, export.html_report(ctx, "<svg></svg>"))
        self.assertEqual(texts.WHY_TRACK_NOTE,
                         "Input effect track: the 3 inputs that moved the LightGBM prediction most along this well (TreeSHAP).")
        ev("UT-46", f"order ... ROP | Why | Out/Fill in 3 builds (Standard, Standard without inputs, Wide export); "
                    f"Why widths 126 / 204 px, short title, dark zero line, slower/faster labels, thick solid lines "
                    f"{[charts.why_color(f, top) for f in top]}; legend ({', '.join(names)}) on the page, export: Why row in the top "
                    f"legend; rendered Wide: ROP x {xs[-3][0]:.0f}, Why x {why_x:.0f}, Out/Fill x "
                    f"{xs[-1][0]:.0f}; report note only with Why")

    # ---------------------------------------------------------------- Why track upgrade (display only)
    def test_ut49_why_track_display_options(self):
        """Display-only Why track options. (a) Smoothing: rolling_depth_mean equals a centred 10-row rolling mean
        on 1 m bins (window d-5 .. d+4), handles gaps and NaN. (b) The chart data keep the TreeSHAP values
        unchanged (c_<f> == contributions) and add s_<f> (10 m mean) and x_<f> (model input value). (c) One input
        selected: rects in the input's own colour, solid where the effect is > 0, a light tint where < 0, outlined in that colour; smoothing off draws c_<f>,
        on draws s_<f>. (d) Tooltip row per shown input "<value> <unit> → <effect> m/h". (e) Average-effect bars
        sorted largest first. (f) Out / Fill strip carries a hover explanation on the page, not in the export."""
        res, r, top, fl = self._result_frame()
        # (a)
        d = np.arange(100.0, 160.0)
        v = np.sin(d / 3.0)
        exp = np.array([v[max(0, i - 5):i + 5].mean() for i in range(len(d))])
        np.testing.assert_allclose(charts.rolling_depth_mean(d, v), exp, rtol=0, atol=1e-12)
        sh = np.random.default_rng(0).permutation(len(d))
        np.testing.assert_allclose(charts.rolling_depth_mean(d[sh], v[sh]), exp[sh], rtol=0, atol=1e-12)
        vn = v.copy()
        vn[10] = np.nan
        self.assertTrue(np.isfinite(charts.rolling_depth_mean(d, vn)).all())
        # (b) through the page path (pipeline.chart_spec), F-4 demo
        run =pipeline.run_well(pd.read_csv(APP / "sample_data" / "f4_demo.csv"), PKG)
        c, top4 = pipeline.contributions(run, PKG)
        for show in [charts.WHY_ALL] + top4:
            for smooth in (True, False):
                spec = pipeline.chart_spec(run, PKG, contrib=c, top=top4, why=(show, smooth))
                data = pd.DataFrame(spec["datasets"]["well"])
                for f in top4:  # the TreeSHAP values themselves are untouched
                    np.testing.assert_array_equal(data[f"c_{f}"].to_numpy(float), c[f].to_numpy(float))
                for f in top4:  # every view is in the spec, so all 3 inputs carry s_ and x_
                    np.testing.assert_allclose(data[f"s_{f}"], charts.rolling_depth_mean(data["depth_m"], data[f"c_{f}"]))
                    np.testing.assert_array_equal(data[f"x_{f}"].to_numpy(float), run.X[f].to_numpy(float))
                views = spec["vconcat"][1]["hconcat"]
                why = views[-2]
                marks = [l["mark"] for l in why["layer"] if isinstance(l.get("mark"), dict)]
                calc = json.dumps(why["layer"])
                # the starting view is the requested one (parameter values); smoothing picks s_ or c_ in the browser
                pv = {p["name"]: p.get("value") for p in spec["params"]}
                self.assertEqual((pv[charts.WHY_SHOW_P], pv[charts.WHY_SMOOTH_P]), (show, smooth))
                for f in top4:
                    self.assertIn(f"({charts.WHY_SMOOTH_P} ? datum['s_{f}'] : datum['c_{f}'])", calc)
                    self.assertIn(f"{charts.WHY_SHOW_P} == '{f}'", calc)  # (c) its filled area
                self.assertEqual([m["color"] for m in marks if m["type"] == "line" and
                                  m["strokeWidth"] == charts.WHY_LINE_WIDTH], [charts.why_color(f, top4) for f in top4])
                rects = [m for m in marks if m["type"] == "rect"]  # : own colour, solid up / tint down
                self.assertEqual([m["color"] for m in rects], [charts.why_color(f) for f in top4 for _ in (0, 1)])
                self.assertEqual([m["opacity"] for m in rects],
                                 [charts.WHY_UP_OPACITY, charts.WHY_DOWN_OPACITY] * len(top4))
                self.assertIn("datum.v > 0", calc)
                self.assertIn("datum.v < 0", calc)
                # (d) tooltip: one row per input, left out (undefined) while that input is not shown
                tts = [l["mark"]["tooltip"]["expr"] for v in views for l in v.get("layer", [])
                       if isinstance(l.get("mark"), dict) and isinstance(l["mark"].get("tooltip"), dict)]
                self.assertTrue(tts)
                for f in top4:
                    self.assertIn(f'"{texts.feature_name(f)}": (datum.datum || datum)[\'tt_why_{f}\']', tts[0])
                self.assertNotIn("Effect of", json.dumps(spec))
        expr = json.dumps(pipeline.chart_spec(run, PKG, contrib=c, top=top4, why=(top4[0], True)))
        self.assertIn("\\u2192", expr)
        self.assertIn("10 m avg", expr)
        self.assertIn("datum.__none__", expr)
        # (e)
        bars = charts.why_avg_bars([(f, float(c[f].abs()[run.adapt.eval].mean()), charts.why_color(f, top4))
                                    for f in top4])
        vals = [row["v"] for row in next(iter(bars["datasets"].values()))]
        self.assertEqual(vals, sorted(vals, reverse=True))
        # (f)
        page = json.dumps(pipeline.chart_spec(run, PKG, contrib=c, top=top4))
        export_spec = json.dumps(pipeline.export_chart(run, PKG, c, top4))
        self.assertIn(charts.OUT_TIP, page)
        self.assertIn(charts.FILL_TIP, page)
        self.assertNotIn(charts.OUT_TIP, export_spec)
        ev("UT-49", f"F-4 top 3 {top4}: smoothing = centred 10 m mean (max diff 0); c_<f> equal to pred_contrib in "
                    f"{2 * (1 + len(top4))} builds; one input -> own-colour rects, solid up / tint down; tooltip 'value → "
                    f"effect m/h'; average-effect bars {[round(x, 2) for x in vals]} largest first; Out/Fill hover "
                    f"text on the page only")

    # ---------------------------------------------------------------- Why track speed (no rerun)
    def test_ut50_why_views_in_one_spec(self):
        """The Why selector and smoothing switch are Vega parameters of one spec. (a) On the page they are bound to
        a radio (All top 3 + the 3 inputs, plain names) and a checkbox "Smooth (10 m average)"; in a file export
        they are fixed (no inputs drawn). (b) For each of the 8 views, the x domain half-width why_m and tick why_r
        that the browser computes (rendered with vl-convert, the parameter set to that view) equal the values the
        view had when it was built on its own (why_scales: the per-view rule). (c) The chart data are the
        same whatever view the page starts with (one spec serves every view). (d) The Why-on spec built in the
        background (prefetch path: pipeline.chart_spec_job + build_chart_job) equals the page's own build."""
        import vl_convert as vlc
        run = pipeline.run_well(pd.read_csv(APP / "sample_data" / "f4_demo.csv"), PKG)
        c, top = pipeline.contributions(run, PKG)
        spec = pipeline.chart_spec(run, PKG, contrib=c, top=top)
        p = {q["name"]: q for q in spec["params"]}
        self.assertEqual(p[charts.WHY_SHOW_P]["bind"]["input"], "radio")
        self.assertEqual(p[charts.WHY_SHOW_P]["bind"]["options"], [charts.WHY_ALL] + top)
        self.assertEqual(p[charts.WHY_SHOW_P]["bind"]["labels"], ["All top 3"] + [texts.feature_name(f) for f in top])
        self.assertEqual(p[charts.WHY_SMOOTH_P]["bind"]["input"], "checkbox")
        self.assertEqual(p[charts.WHY_SMOOTH_P]["bind"]["name"].strip(), "Smooth (10 m average)")
        self.assertEqual((p[charts.WHY_SHOW_P]["value"], p[charts.WHY_SMOOTH_P]["value"]), (charts.WHY_ALL, True))
        ex = {q["name"]: q for q in pipeline.export_chart(run, PKG, c, top)["params"]}
        self.assertNotIn("bind", ex[charts.WHY_SHOW_P])
        self.assertNotIn("bind", ex[charts.WHY_SMOOTH_P])
        # (b)
        df = charts.prepare(pipeline.with_contributions(run.result, c, top, run.X))
        for f in top:
            df[f"s_{f}"] = charts.rolling_depth_mean(df["depth_m"], df[f"c_{f}"])
        scales = charts.why_scales(df, top)
        got = {}
        for (show, smooth), (m, r) in scales.items():
            probe = {"$schema": spec["$schema"], "params": [
                {"name": charts.WHY_SHOW_P, "value": show}, {"name": charts.WHY_SMOOTH_P, "value": smooth},
                {"name": "why_m", "expr": p["why_m"]["expr"]}, {"name": "why_r", "expr": p["why_r"]["expr"]}],
                "data": {"values": [{}]}, "mark": "text",
                "encoding": {"text": {"value": {"expr": "format(why_m, '.12g') + '|' + format(why_r, '.12g')"}}}}
            svg = vlc.vegalite_to_svg(probe)
            txt = re.search(r">([0-9.e+-]+\|[0-9.e+-]+)<", svg).group(1)
            gm, gr = (float(x) for x in txt.split("|"))
            self.assertAlmostEqual(gm, m, places=9)
            self.assertAlmostEqual(gr, r, places=9)
            got[(show, smooth)] = (round(gm, 3), gr)
            # (c)
            if smooth is False or show != charts.WHY_ALL:
                other = pipeline.chart_spec(run, PKG, contrib=c, top=top, why=(show, smooth))
                self.assertEqual(other["datasets"]["well"], spec["datasets"]["well"])
        # (d)
        job = pipeline.chart_spec_job(run, PKG, contrib=c, top=top)
        self.assertEqual(json.dumps(pipeline.build_chart_job(job), sort_keys=True), json.dumps(spec, sort_keys=True))
        ev("UT-50", f"Why parameters bound on the page (radio {['All top 3'] + [texts.feature_name(f) for f in top]}, "
                    f"checkbox), fixed in the export; why_m / why_r per view in the browser = per-view build: {got}; "
                    f"chart data identical for every starting view; prefetch build = page build")

    def test_ut54_reliability_card_and_chart_fit(self):
        """(1) "How reliable is this well?": inside = solid green, outside = solid red (out_hatch, the colour of the
        chart's Out strip), in the bar and in the legend; no hatching; the big % in the normal text colour. (2) Both track widths are fitted to the space inside the chart card: Wide is
        fitted like Standard (no horizontal scrollbar), and the width sensor sits inside the card."""
        from ui import home_style, predict_style
        t = charts.TOKENS["light"]
        self.assertEqual((charts.RELI_INSIDE, t["out_hatch"]), ("#4E9A6B", charts.OUTSIDE_COLOR))  # green / orange (UAT section 2)
        self.assertFalse(hasattr(charts, "OUT_PATTERN_CSS"))
        css = predict_style.CSS
        self.assertIn(f".pw-rel .in {{ background: {charts.RELI_INSIDE}; }}", css)
        self.assertIn(f".pw-rel .out {{ background: {t['out_hatch']}; }}", css)
        self.assertIn(f".pw-rel-leg .sw.out {{ background: {t['out_hatch']};", css)
        self.assertNotIn("repeating-linear-gradient", css)
        num = [l for l in css.splitlines() if l.startswith(".st-key-pw_inside [data-testid=\"stMetricValue\"]")]
        self.assertTrue(num)
        self.assertTrue(all(home_style.NAVY in l or "color" not in l for l in num), num)
        self.assertTrue(all(charts.RELI_INSIDE not in l for l in num), num)
        src = (APP / "app_pages" / "predict_well.py").read_text(encoding="utf-8")
        self.assertIn('<span class="sw in"></span>', src)
        self.assertIn('<span class="sw out"></span>', src)
        # (2) Wide is fitted too; a column that fits leaves both presets as they are
        for preset in ("standard", "wide"):
            for why in (False, True):
                need = charts.total_width(charts.PRESETS[preset], why)
                self.assertEqual(charts.fit_preset(preset, need + 10, why), charts.PRESETS[preset])
                for avail in (1018, 1200):
                    if need > avail:
                        self.assertLessEqual(charts.total_width(charts.fit_preset(preset, avail, why), why), avail,
                                             (preset, why, avail))
        self.assertIn("with explore_card:  # the sensor sits inside the chart card", src)
        self.assertIn("return fit if (fit and fit < need) else None", ui_common_src())
        ev("UT-54", f"inside {charts.RELI_INSIDE} solid, outside {t['out_hatch']} solid in bar and legend, % in the text colour; Standard and Wide fitted to 1018 / 1200 px, sensor "
                    "inside the chart card")

    def test_ut60_track_rolling_toggle(self):
        """Predict well toggle "Show rolling and trailing mean" (off by default). Off: the depth chart has no
        rolling / trailing-mean series, legend entry or hover row. On: both lines on the ROP track, each once, in the
        colour of its error tile, on the scored depths only, with their legend entries; never one without the
        other; Replay never draws them."""
        run = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        lab_rl, lab_tm = texts.TRACK_SERIES["rolling"], texts.TRACK_SERIES["trailing_mean"]
        self.assertEqual(lab_rl, "B · Rolling")
        self.assertEqual(lab_tm, "Trailing mean (no model)")
        self.assertEqual(texts.ROLLING_TOGGLE, "Show rolling and trailing mean")

        def lines(spec, col):
            out = []
            for v in spec["vconcat"][1]["hconcat"]:
                for lay in v.get("layer", []):
                    if any(tr.get("calculate") == f"datum['{col}']" and tr.get("as") == "x"
                           for tr in lay.get("transform", [])):
                        out.append(lay["mark"])
            return out
        def legend_text(spec):  # the legend's labels are rows of the top-level datasets its layers name
            names = set(re.findall(r'"name": "(data-[0-9a-f]+)"', json.dumps(spec["vconcat"][0])))
            return json.dumps([spec["datasets"][n] for n in sorted(names)])
        off = pipeline.chart_spec(run, PKG)
        self.assertEqual(off, pipeline.chart_spec(run, PKG, rolling=False))
        off_txt = json.dumps(off)
        for s in ("rolling_plot", "trailing_plot", lab_rl, lab_tm, "Rolling recalibration (m/h)"):
            self.assertNotIn(s, off_txt)
        self.assertEqual((lines(off, "rolling_plot"), lines(off, "trailing_plot")), ([], []))
        on = pipeline.chart_spec(run, PKG, rolling=True)
        rl, tm = lines(on, "rolling_plot"), lines(on, "trailing_plot")
        self.assertEqual([m["color"] for m in rl], [charts.ERROR_BAR["rolling"]["fill"]])
        self.assertEqual([m["color"] for m in tm], [charts.ERROR_BAR["trailing_mean"]["fill"]])
        self.assertEqual((tm[0]["strokeDash"], tm[0]["strokeCap"], tm[0]["strokeWidth"]),
                         (charts.DASH_TM, "round", 3.5))  # UAT C-11: larger round purple dots
        self.assertIn(json.dumps(lab_rl)[1:-1], legend_text(on))  # json.dumps escapes "·"
        self.assertIn(json.dumps(lab_tm)[1:-1], legend_text(on))
        self.assertIn(json.dumps(f"{texts.NAME_ROLL} (m/h)")[1:-1], json.dumps(on))  # X-7: the tooltip row's name
        rows = on["datasets"]["well"]
        scored = set(run.result.loc[run.result["is_eval"].astype(bool), "depth_m"].astype(float))
        for col in ("rolling_plot", "trailing_plot"):
            drawn = {float(r["depth_m"]) for r in rows if r.get(col) is not None and r[col] == r[col]}
            self.assertEqual(drawn, scored, col)
        # never one without the other: without trailing-mean values neither line is drawn
        res = run.result.copy()
        res["trailing_mean"] = np.nan
        one = charts.build_track_view(res, run.adapt.d0, PKG.K, PKG.ranges, PKG.medians, rolling=True)
        self.assertEqual((lines(one, "rolling_plot"), lines(one, "trailing_plot")), ([], []))
        self.assertNotIn(lab_rl, json.dumps(one))
        # Replay: never
        rp = pipeline.chart_spec(run, PKG, bit_depth=float(run.result["depth_m"].iloc[300]), rolling=True)
        self.assertNotIn("rolling_plot", json.dumps(rp))
        ev("UT-60", f"F-4: toggle off -> no rolling / trailing series, legend or hover row; on -> one line each "
                    f"({charts.ERROR_BAR['rolling']['fill']}, {charts.ERROR_BAR['trailing_mean']['fill']} dotted) on "
                    f"the {len(scored)} scored depths, legend '{lab_rl}' and '{lab_tm}'; one series missing -> "
                    f"neither; Replay never")

    def test_ut61_rolling_in_chart_export_and_page(self):
        """The exported chart (SVG, PNG, HTML report) follows the toggle; the page wires the toggle (off by
        default) to the chart (since to its mounted views, one per toggle state) and the downloads; the summary caveat says the rolling gain comes from
        the measured ROP (no "mainly")."""
        run = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        labs = (texts.TRACK_SERIES["rolling"], texts.TRACK_SERIES["trailing_mean"])
        svg_off = export.chart_svg(pipeline.export_chart(run, PKG))
        svg_on = export.chart_svg(pipeline.export_chart(run, PKG, rolling=True))
        for lab in labs:
            self.assertNotIn(html_escape(lab), svg_off)
            self.assertIn(html_escape(lab), svg_on)
        for col in ("#009e73", "#5e3c99"):
            self.assertNotIn(col, svg_off.lower())
            self.assertIn(col, svg_on.lower())
        ctx = pipeline.report_context(run, PKG, "demo_f4", is_demo=True)
        def no_ids(s):  # vl-convert numbers the clip paths anew on every render
            return re.sub(r"clip\d+", "clip", s)
        self.assertEqual(no_ids(pipeline.export_one("svg", run, PKG, ctx, rolling=True)), no_ids(svg_on))
        self.assertEqual(no_ids(pipeline.export_one("svg", run, PKG, ctx)), no_ids(svg_off))
        pw = (APP / "app_pages" / "predict_well.py").read_text(encoding="utf-8")
        call = pw.split("st.toggle(texts.ROLLING_TOGGLE", 1)[1].split("\n\n", 1)[0]
        self.assertIn('key="pw_rolling"', call)
        self.assertNotIn("value=True", call)
        for s in ('v_inputs, v_rolling, v_why = (ch == "1" for ch in c)', "inputs=v_inputs, rolling=v_rolling)",
                  "for rl in (False, True) if rl_ok else (False,):",
                  'key=f"pw_dlv_{int(rl)}{int(why)}_{kind}"', "_ex(kind, why, rl)"):  # browser switch
            self.assertIn(s, pw)
        self.assertLess(pw.index('st.toggle("Show all drilling inputs"'), pw.index("st.toggle(texts.ROLLING_TOGGLE"))
        self.assertTrue(texts.ROLLING_CAVEAT.startswith("The rolling gain comes from the measured ROP. "))
        self.assertTrue(texts.ROLLING_CAVEAT.endswith(texts.ROLLING_HONEST))
        self.assertNotIn("mainly", texts.ROLLING_CAVEAT)
        ml = (APP / "app_pages" / "model_limitations.py").read_text(encoding="utf-8")
        self.assertNotIn("comes mainly from", ml)
        ev("UT-61", "SVG export: no rolling / trailing series when off; both labels and colours when on; export_one "
                    "follows the flag; page toggle off by default, next to 'Show all drilling inputs', wired to the "
                    "chart views and downloads; caveat without 'mainly'")

    # ----------------------------------------------------------------
    @staticmethod
    def _legend_items(spec):
        """Text layers of the top legend of a track-view spec: [(label, x, font size, weight, Vega filter or None)]."""
        out = []
        for lay in spec["vconcat"][0]["layer"]:
            mark = lay.get("mark", {})
            if not (isinstance(mark, dict) and mark.get("type") == "text"):
                continue
            rows = lay["data"].get("values") or spec["datasets"][lay["data"]["name"]]
            filt = [t["filter"] for t in lay.get("transform", []) if "filter" in t]
            for r in rows:
                out.append((r["label"], float(r["x"]), mark.get("fontSize"), mark.get("fontWeight"),
                            filt[0] if filt else None))
        return out

    def test_ut62_grouped_legend_predict_well(self):
        """The Predict well chart legend in groups - "Predictions" (actual, model,
        calibrated, baseline), "While drilling" (rolling and trailing mean, ONLY with the toggle on), "Chart areas"
        (calibration window, scoring starts, typical range band) and the input-effect (SHAP) key with its own
        heading ONLY when the input effects are on. Headings in the left column, entries at 13 px in aligned
        columns (x = heading column + j x one column width), the same in the SVG export."""
        run = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        L, H = texts.LEGEND, charts.LEGEND_HEADS
        d0 = run.adapt.d0
        want = {"pred": [L["actual"], L["zero_shot"], L["adapted"], L["early_mean"]],
                "rolling": [texts.TRACK_SERIES["rolling"], texts.TRACK_SERIES["trailing_mean"]],
                "areas": [L["window"].format(K=PKG.K), L["scoring"].format(d=d0 + PKG.K), L["range"]]}
        self.assertEqual(want["pred"], ["Actual ROP", f"LightGBM (zero{texts.NBH}shot)",
                                        "A · Calibrated", "Baseline (mean of first 150 m)"])
        self.assertEqual(want["areas"][:2], ["Calibration window (first 150 m)", "Scoring starts (410 m)"])
        self.assertTrue(want["areas"][2].startswith("Typical range band (1st–99th percentile of training; a line "
                                                    "outside the band is outside the typical range"))
        contrib, top = pipeline.contributions(run, PKG)
        cases = {(False, False): pipeline.chart_spec(run, PKG), (True, False): pipeline.chart_spec(run, PKG, rolling=True),
                 (False, True): pipeline.chart_spec(run, PKG, contrib=contrib, top=top),
                 (True, True): pipeline.chart_spec(run, PKG, contrib=contrib, top=top, rolling=True)}
        for (rl_on, shap_on), spec in cases.items():
            items = self._legend_items(spec)
            heads = [lab for lab, x, fs, fw, _ in items if x == 0]
            exp_heads = [H["pred"]] + ([H["rolling"]] if rl_on else []) + [H["areas"]] + \
                ([charts.LEGEND_SHAP_HEAD] if shap_on else [])
            self.assertEqual(heads, exp_heads, (rl_on, shap_on))
            self.assertTrue(all(fs == charts.LEGEND_HEAD_FONT and fw == 600 for lab, x, fs, fw, _ in items if x == 0))
            labels = [lab for lab, x, fs, fw, w in items if x > 0 and w is None]
            exp = want["pred"] + (want["rolling"] if rl_on else []) + want["areas"]
            self.assertEqual(labels, exp, (rl_on, shap_on))
            self.assertTrue(all(fs == charts.LEGEND_FONT == 13 for lab, x, fs, fw, _ in items if x > 0))
            # aligned columns: every entry text starts at one of a few x positions shared by all groups
            xs = sorted({x for lab, x, fs, fw, w in items if x > 0 and w is None})
            self.assertLessEqual(len(xs), 3)
            why = [lab for lab, x, fs, fw, w in items if w is not None]
            self.assertEqual(bool(why), shap_on)
            if shap_on:
                for f in top:
                    self.assertIn(texts.feature_name(f), why)
            txt = json.dumps(spec)
            for s in want["rolling"]:
                self.assertEqual(json.dumps(s)[1:-1] in txt, rl_on)  # json.dumps escapes "·" 
        # the exports show the same legend as the page
        for rl_on in (False, True):
            svg = export.chart_svg(pipeline.export_chart(run, PKG, rolling=rl_on))
            for s in [H["pred"], H["areas"]] + want["pred"] + want["areas"][:2]:
                self.assertIn(html_escape(s), svg)
            self.assertEqual(html_escape(H["rolling"]) in svg, rl_on)
            self.assertNotIn(html_escape(charts.LEGEND_SHAP_HEAD), svg)
        svg_why = export.chart_svg(pipeline.export_chart(run, PKG, contrib, top, rolling=True))
        self.assertIn(html_escape(charts.LEGEND_SHAP_HEAD), svg_why)
        # UAT C-10: on the Predict well ROP page the chart has no series legend (the HTML key row + guide above it),
        # only the input-effect key with SHAP; the exports keep the full legend (above)
        page = pipeline.chart_spec(run, PKG, legend=False)
        self.assertEqual(len(page["vconcat"]), 1)  # the chart starts right after the key row
        self.assertNotIn(json.dumps(H["pred"])[1:-1], json.dumps(page))
        from ui import chart_guide
        g = chart_guide.guide_html(PKG.K, d0 + PKG.K, True)
        self.assertTrue(g.startswith('<details class="cg" id="pw-guide"><summary>'))  # closed by default
        self.assertNotIn("<details class=\"cg\" id=\"pw-guide\" open", g)
        key = g[g.index("<summary>"):g.index("</summary>")]
        self.assertEqual([re.sub(r"<[^>]+>", "", k).rstrip("?") for k in re.findall(r'<span class="cg-k">(.*?)</span>(?=<span class="cg-k">|<span class="cg-btn">)', key)],
                         ["Actual ROP", texts.NAME_ZS, texts.NAME_CAL, "Less reliable"])
        self.assertIn("How to read this chart", key)
        heads = [re.sub(r"<[^>]+>", "", h) for h in re.findall(r'<p class="cg-h">(.*?)</p>', g)]
        self.assertEqual(heads, ["1Lines: what was predicted", "2Shaded areas: where to look",
                                 "3Side strips: reliability and zoom", "4Extra layers (switch on above)"])
        self.assertEqual(g.count('<span class="cg-badge"><span class="off">OFF</span><span class="on">ON</span>'), 2)
        self.assertIn("Replay page only:", g)
        self.assertIn(f"({d0 + PKG.K:.0f} m)", g)
        # the swatches are the chart's own marks (C-11: the trailing-mean dots match the chart exactly)
        tm = charts.TRAILING_LINE
        self.assertIn(f'stroke="{tm["color"]}" stroke-width="{tm["strokeWidth"]}" stroke-linecap="round" '
                      f'stroke-dasharray="{" ".join(str(x) for x in tm["strokeDash"])}"', g)
        self.assertIn(charts.OUTSIDE_COLOR, key)
        css = chart_guide.CSS[len("<style>"):-len("</style>")]
        self.assertEqual(css.count("<"), 0)
        self.assertIn('html[data-pw-r="1"] .cg-layer.rl .cg-badge .on', css)  # badges follow the switches only
        src = (APP / "app_pages" / "predict_well.py").read_text(encoding="utf-8")
        self.assertNotIn('st.expander("How to read this chart"', src)
        # X-8: "Show them" on the same line as the Out text: one horizontal, centred row; no markdown margin in it
        self.assertIn('st.container(key="pw_outrow", horizontal=True, vertical_alignment="center"', src)
        from ui import predict_style
        self.assertIn('.st-key-pw_outrow [data-testid="stMarkdownContainer"]:has(> .pw-outline) { margin-bottom: 0',
                      predict_style.CSS if hasattr(predict_style, "CSS") else "".join(
                          str(v) for v in vars(predict_style).values() if isinstance(v, str)))
        # UAT C-56: the Out spans (computed from the run's flags), the zoom of "Show them" leaves the cached spec alone
        import numpy as np
        self.assertEqual(charts.out_spans(np.array([1, 0, 0, 1, 0, 1], bool), np.arange(6.0) + 100),
                         [(101.0, 102.0), (104.0, 104.0)])
        inside = run.flags["inside_training_range"].to_numpy(bool)
        spans = charts.out_spans(inside, run.result["depth_m"].to_numpy(float))
        self.assertEqual(sum(1 for _ in spans) > 0, True)
        self.assertEqual(int((~inside).sum()), sum(int(np.sum((run.result["depth_m"] >= a) & (run.result["depth_m"] <= b)
                                                              & ~inside)) for a, b in spans))
        self.assertEqual(charts.follow_window(100, 50, 1000), [50, 350])
        self.assertEqual(charts.follow_window(990, 50, 1000), [700, 1000])
        z = charts.zoomed(page, [400, 700])
        self.assertEqual(next(p for p in z["params"] if p["name"] == "brush")["value"], {"y": [400, 700]})
        self.assertNotIn("value", next(p for p in page["params"] if p["name"] == "brush"))
        ev("UT-62", f"F-4 legend groups: off {[H['pred'], H['areas']]}; rolling on + '{H['rolling']}'; SHAP on + "
                    f"'{charts.LEGEND_SHAP_HEAD}'; entries 13 px in <= 3 aligned columns; SVG export follows")

    def test_ut65_single_point_bar_colours(self):
        """Single point "Why this prediction" - each bar in its input's colour from the
        one colour map (charts.why_color: VAR_COLORS; depth black; derived inputs dark grey), "All other inputs"
        neutral grey; the form shows a dot in the same colour next to each input label."""
        demo = pd.read_csv(loading.DEMO_CSV, dtype=str)
        row = demo[demo["depth_m"].astype(float) == 693].iloc[0]
        cols = ["depth_m", "wob", "rpm", "flow", "torque", "spp", "mud_density", "hook_load", "inclination"]
        res = pipeline.single_point({c: float(row[c]) for c in cols}, PKG)
        top, others, base = explain.top_contributions(res["contrib"], k=5)
        items = [(texts.feature_label(f), v, f) for f, v in top] + [("All other inputs", others, None)]
        # UAT C-26: the Predict well waterfall (one function), stopping at the model prediction: the steps add up
        spec = charts.waterfall(base, [(i[0], i[1]) for i in items], res["prediction"], model_label=texts.NAME_ZS)
        rows = next(v for v in spec["datasets"].values() if v and "kind" in v[0])
        self.assertEqual([r["kind"] for r in rows][-1], "result")
        self.assertNotIn("cal", [r["kind"] for r in rows])
        self.assertNotIn("Actual ROP", [r["label"] for r in rows])
        self.assertAlmostEqual(base + sum(v for _, v, _ in items), res["prediction"], places=6)
        self.assertAlmostEqual(rows[-2]["x2"], res["prediction"], places=6)
        self.assertEqual([r["col"] for r in rows[1:-1]], [charts.WF_UP if v >= 0 else charts.WF_DOWN
                                                          for _, v, _ in items])
        got = [r["col"] for r in rows]
        sp = (APP / "app_pages" / "single_point.py").read_text(encoding="utf-8")
        self.assertIn("charts.waterfall(base,", sp)
        self.assertNotIn("charts.why_bars(", sp)
        self.assertIn('class="sp-in-dot" aria-hidden="true" style="background:{charts.why_color(c)}"', sp)
        from ui import single_style
        self.assertIn(".sp-in-dot", single_style.CSS)
        ev("UT-65", f"example at 693 m: waterfall {base:.2f} + {len(items)} steps = {res['prediction']:.2f} m/h, "
                    f"colours {got}; form dots = charts.why_color")


if __name__ == "__main__":
    unittest.main(verbosity=2)
