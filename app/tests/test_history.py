"""Unit tests of the ROP prediction app, history: the database, privacy, local time, error bars, the history view, the
History page and what is (not) saved (UT-17, UT-18, UT-33, UT-34, UT-43, UT-77, UT-78, UT-79, UT-80, UT-84, UT-87).

Shared set-up (temporary history database, the package, ev) in helpers.py, imported first.
Run from the project folder:  python -B -m unittest discover -s app/tests -v"""
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

import helpers  # first: temporary history database and sys.path, before any app module is imported
from helpers import APP, ev, hv_not_recorded, html_escape, ui_common_src
from core import charts, history, loading, pipeline, texts, validation

PKG = None


def setUpModule():
    global PKG
    PKG = helpers.module_setup()


def tearDownModule():
    helpers.module_teardown(__name__)


def common_typical(c):
    from ui import common
    return common.typical_text(c, PKG.ranges)


class CoreTests(helpers.Helpers, unittest.TestCase):
    # ---------------------------------------------------------------- history
    def test_ut17_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            conn = history.connect(Path(tmp) / "h.db")
            s1, s2 = history.new_session_id(), history.new_session_id()
            base = dict(timestamp_utc=history.now_utc(), rows_total=957, rows_rejected=0, rows_predicted=957,
                        model_md5=PKG.md5s["final_model.joblib"], config_md5=PKG.md5s["adaptation_config.json"],
                        ranges_md5=PKG.md5s["training_ranges_v3.json"], app_version="core-0.1", adaptation_used=1,
                        pct_rows_inside=37.5, pct_rows_filled=1.4)
            for m in ("csv", "demo_f4", "replay"):
                history.write_run(conn, dict(base, session_id=s1, input_mode=m, binned=0))
            pid = history.write_run(conn, dict(base, session_id=s1, input_mode="manual", zero_shot_single=35.26),
                                    point=dict(depth_m=1870.0, wob=5.48, hook_load=None, filled_inputs='["hook_load"]'))
            history.write_run(conn, dict(base, session_id=s2, input_mode="csv"))
            mine = history.read_runs(conn, s1)
            self.assertEqual([r["input_mode"] for r in mine], ["csv", "demo_f4", "replay", "manual"])
            self.assertEqual(mine[3]["zero_shot_single"], 35.26)
            self.assertEqual(history.read_point(conn, pid)["filled_inputs"], '["hook_load"]')
            self.assertEqual(len(history.read_runs(conn)), 5)
            self.assertEqual(history.delete_session(conn, s1), 4)
            self.assertEqual(len(history.read_runs(conn)), 1)
            conn.close()
        ev("UT-17", "4 modes written and read back equal; session filter returns 4 of 5; delete my session -> 1 left")

    def test_ut18_history_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            conn = history.connect(Path(tmp) / "h.db")
            cols = history.columns(conn)
            pcols = history.columns(conn, "single_points")
            conn.close()
        self.assertEqual(cols, ["id"] + history.RUN_COLUMNS)
        for bad in ("name", "user", "ip", "host", "email", "account"):
            self.assertFalse(any(bad == c or c.startswith(bad + "_") for c in cols + pcols), bad)
        self.assertIn("binned", cols)
        ev("UT-18", f"runs columns = APP_SPEC s.11 ({len(cols)} incl. binned, rows_before_binning); no personal columns")

    def test_ut43_history_view(self):
        """History: run types and counts, the reproducibility check (same file + model fingerprint
        + choices -> identical errors), the best series, search, the headline sentence equal to Predict well's
        headline for the same values, and the page CSS without "<" (st.html would drop it)."""
        import ast
        import types
        from core import history_view as hv
        from ui import history_style
        base = dict(session_id="s", file_md5="m1", model_md5="M", config_md5="C", ranges_md5="R", unit_choices=None,
                    binned=0, adaptation_used=1, mae_zero_shot=41.66861290576624, mae_adapted=37.764081532471145,
                    mae_early_mean=32.644282406423834, pct_rows_inside=37.5, pct_rows_filled=1.4, file_name="f4_demo.csv")
        rows = [dict(base, id=1, input_mode="demo_f4", timestamp_utc="2026-11-05T09:00:00Z"),
                dict(base, id=2, input_mode="replay", timestamp_utc="2026-11-05T09:01:00Z"),
                dict(base, id=3, input_mode="csv", timestamp_utc="2026-11-05T09:02:00Z", unit_choices="{}"),
                dict(base, id=4, input_mode="manual", timestamp_utc="2026-11-05T09:03:00Z", file_md5=None,
                     file_name=None, mae_zero_shot=None, mae_adapted=None, mae_early_mean=None, adaptation_used=0,
                     pct_rows_inside=100.0, pct_rows_filled=0.0)]
        self.assertEqual(hv.type_counts(rows), {"predict": 2, "single": 1, "replay": 1})
        self.assertEqual([r["id"] for r in hv.newest_first(rows)], [4, 3, 2, 1])
        rep = hv.reproducibility(rows)  # runs 1 and 2: same file and fingerprint; run 3 has other unit choices
        self.assertEqual((rep["groups"], rep["runs"], rep["ok"], rep["differ"]), (1, 2, True, []))
        self.assertEqual({k: f"{v:.2f}" for k, v in rep["example"]["errors"].items()},
                         {"zero_shot": "41.67", "adapted": "37.76", "early_mean": "32.64"})
        bad = rows + [dict(base, id=5, input_mode="demo_f4", timestamp_utc="2026-11-05T09:04:00Z", mae_zero_shot=40.0)]
        self.assertEqual(hv.reproducibility(bad)["differ"], [[1, 2, 5]])
        self.assertFalse(hv.reproducibility(bad)["ok"])
        self.assertEqual(hv.reproducibility(rows[2:])["groups"], 0)
        self.assertEqual(hv.best_series(rows[0]), "early_mean")
        self.assertIsNone(hv.best_series(rows[3]))
        # a single point is "inside the typical range" as History's own badge decides it (sp_badge)
        hsrc = (APP / "app_pages" / "history.py").read_text(encoding="utf-8")
        badge = next(n for n in ast.parse(hsrc).body if isinstance(n, ast.FunctionDef) and n.name == "sp_badge")
        ns = dict(hv=hv, pkg=PKG, point_of=lambda i: {"inputs": {}})
        exec(compile(ast.Module([badge], []), "history.py", "exec"), ns)
        self.assertEqual(ns["sp_badge"](rows[3], short=True), ("ok", "✓ Inside typical range"))
        self.assertEqual(ns["sp_badge"](dict(rows[3], pct_rows_filled=11.1), short=True)[0], "grey")
        self.assertTrue(hv.matches(rows[0], "f4") and hv.matches(rows[1], "#2") and hv.matches(rows[2], "run 3"))
        self.assertFalse(hv.matches(rows[0], "rejected") or hv.matches(rows[0], "2"))
        # headline: the Predict well page's own function, run on the same values
        src = (APP / "app_pages" / "predict_well.py").read_text(encoding="utf-8")
        fn = next(n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "headline")
        cases = [(41.67, 37.76, 32.64, True, True, 37.5), (20.0, 25.0, None, True, True, 99.97),
                 (20.0, 20.02, 30.0, True, True, 100.0), (20.0, None, 25.0, False, True, 60.0),
                 (None, None, None, False, False, 100.0), (None, None, None, False, True, 100.0),
                 (30.0, 20.0, 25.0, True, True, 40.0)]
        # + The rolling recalibration and the trailing mean (F-4: rolling is best; near-ties go to the earlier
        # prediction; the trailing mean best)
        cases = [c + (None, None) for c in cases] + [
            (41.67, 37.76, 32.64, True, True, 37.5, 22.21, 23.36), (20.0, 25.0, 19.98, True, True, 99.0, 19.96, None),
            (30.0, 20.0, 25.0, True, True, 40.0, 21.0, 12.0), (30.0, None, None, False, True, 100.0, 29.0, 29.5)]
        for zs, ad, em, used, has_actual, pin, rl, tm in cases:
            ns = dict(mae={k: v for k, v in (("zero_shot", zs), ("adapted", ad), ("early_mean", em), ("rolling", rl),
                                             ("trailing_mean", tm)) if v is not None},
                      a=types.SimpleNamespace(used=used, has_actual=has_actual), k={"pct_inside": pin}, K=PKG.K,
                      history_view=hv)  # Predict well calls history_view.headline
            exec(compile(ast.Module([fn], []), "predict_well.py", "exec"), ns)
            self.assertEqual(hv.headline(zs, ad, em, used, has_actual, pin, PKG.K, rl=rl, tm=tm), ns["headline"]())
        self.assertIn("B · Rolling was most accurate",
                      hv.headline(41.67, 37.76, 32.64, True, True, 37.5, PKG.K, rl=22.21, tm=23.36))
        inner = history_style.CSS[len("<style>"):-len("</style>")]
        self.assertTrue(history_style.CSS.startswith("<style>") and history_style.CSS.endswith("</style>"))
        self.assertEqual(inner.count("<"), 0)
        self.assertEqual(inner.count("{"), inner.count("}"))
        ev("UT-43", f"types 2 / 1 / 1; reproducible group of runs 1, 2 (41.67 / 37.76 / 32.64), a changed error -> "
                    f"runs [1, 2, 5] differ; headline = Predict well headline() in {len(cases)} cases; CSS without '<'")

    def test_ut33_history_local_time(self):
        """History shows the viewer's local time; the stored timestamp stays UTC."""
        ts = "2026-10-26T01:42:00Z"
        self.assertEqual(history.local_time(ts, "Asia/Kuala_Lumpur"), "26 Oct 2026, 09:42")
        self.assertEqual(history.local_time(ts, None, -480), "26 Oct 2026, 09:42")   # getTimezoneOffset UTC+8
        self.assertEqual(history.local_time(ts, "Europe/London"), "26 Oct 2026, 01:42")  # GMT after the DST end
        self.assertEqual(history.local_time(ts, "Not/AZone", 60), "26 Oct 2026, 00:42")  # bad name -> offset
        self.assertRegex(history.now_utc(), r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$")
        ev("UT-33", f"{ts} -> Asia/Kuala_Lumpur '26 Oct 2026, 09:42', offset -480 the same, Europe/London "
                    "'01:42', unknown zone falls back to the offset; stored format stays UTC")

    def test_ut34_history_error_bars(self):
        """The error bars of a run as History's details panel draws them (the CSS bars pwerr_h0..4 that Predict
        well's pwerr_0..4 share): solid fills in the track view's series colours, each bar's length from the stored
        error, the values printed; an error that was not made (no calibration) is left out - no bar, "–"."""
        from ui import predict_style
        db = self._history_db()
        rec, _k = self._f4_record()
        conn = history.connect(db)
        try:
            full = history.write_run(conn, rec)
            part = history.write_run(conn, dict(rec, adaptation_used=0))  # calibration not made
        finally:
            conn.close()
        css = predict_style.CSS
        fills = []
        for i in range(5):  # one solid fill per series, shared by Predict well (pwerr_i) and History (pwerr_hi)
            rule = next(l for l in css.splitlines() if f'st-key-pwerr_h{i}"]' in l and "background" in l)
            self.assertIn(f'[class*="st-key-pwerr_{i}"]', rule)
            fills.append(re.search(r"background: (#[0-9A-Fa-f]{6})", rule).group(1))
        self.assertEqual(fills[:3], ["#D08000", "#0072B2", "#767676"])
        self.assertEqual(fills, [charts.ERROR_BAR[k]["fill"] for k in pipeline.BEST_ORDER])

        def bars(at):
            """[(key name, --w %)] from the page's style rules and [(label, value)] of its error metrics."""
            rules = re.findall(r"\.st-key-(pwerr_h\d(?:_best|_na)?) \{ --w: ([\d.]+)%; \}",
                               " ".join(str(h.proto.body) for h in at.get("html")))
            labels = [common_labels[k] for k in ("zs", "ad", "em", "rl", "tm")]
            vals = [(m.label, m.value) for m in at.metric if m.label in labels]
            return rules, vals[-5:]
        from ui import readouts
        common_labels = readouts.KPI_LABEL
        rules, vals = bars(self._history_page(pick=full))
        self.assertEqual([v for _, v in vals], ["41.67", "37.76", "32.64", "22.21", "23.36"])
        widths = [float(w) for _, w in rules]
        self.assertEqual(max(widths), 100.0)  # the largest error fills the track
        self.assertAlmostEqual(widths[1] / widths[0], rec["mae_adapted"] / rec["mae_zero_shot"], places=2)
        self.assertEqual([n for n, _ in rules], ["pwerr_h0", "pwerr_h1", "pwerr_h2", "pwerr_h3_best", "pwerr_h4"])
        rules_p, vals_p = bars(self._history_page(pick=part))
        self.assertEqual(rules_p[1], ("pwerr_h1_na", "0.0"))  # the missing error: no bar
        self.assertEqual(vals_p[1][1], "–")
        self.assertEqual([v for _, v in vals_p][::2], ["41.67", "32.64", "23.36"])
        ev("UT-34", "History details bars (CSS pwerr_h, shared with Predict well): solid fills #D08000 / #0072B2 / "
                    "#767676, values 41.67 / 37.76 / 32.64 printed, length from the error; a missing error is left "
                    "out (no bar, '–')")

    # ---------------------------------------------------------------- History update
    def _history_db(self):
        """A temporary history database for this test (the shipped app/data/history.db is never used)."""
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        db = Path(tmp) / "history_test.db"
        saved = history.DB_PATH
        history.DB_PATH = db
        self.addCleanup(setattr, history, "DB_PATH", saved)
        return db

    def _f4_record(self, mode="demo_f4", session="s-test"):
        run = pipeline.run_well(pd.read_csv(loading.DEMO_CSV, dtype=str), PKG)
        k = pipeline.kpis(run)
        import hashlib
        md5 = hashlib.md5(loading.DEMO_CSV.read_bytes()).hexdigest()
        return pipeline.history_record(run, PKG, session, mode, file_name="f4_demo.csv", file_md5=md5, k=k), k

    def _history_page(self, pick=None, **state):
        """History through AppTest, every session listed, run `pick` in the details panel; state: other widget
        values set before the run (X-4: hist_sort, hist_rank, hist_limit)."""
        import streamlit
        from streamlit.testing.v1 import AppTest
        self._fresh_ui("common", "replay_player")
        saved = streamlit.page_link
        streamlit.page_link = lambda *a, **kw: None
        try:
            at = AppTest.from_file(str(APP / "app_pages" / "history.py"), default_timeout=600)
            at.session_state["hist_scope"] = "All sessions"  # UAT C-36: the scope switch
            if pick is not None:
                at.session_state["hist_pick"] = pick
            for k_, v_ in state.items():
                at.session_state[k_] = v_
            at.run()
        finally:
            streamlit.page_link = saved
        self.assertEqual([e.message for e in at.exception], [])
        return at

    def test_ut77_history_saves_rolling(self):
        """A Predict well run (and a Replay run) saves the rolling recalibration and the trailing mean of the
        measured ROP (MAE, RMSE, R2) and the rolling window next to model, calibrated and baseline, and they are read
        back equal to the page values; F-4: 41.67 / 37.76 / 32.64 / 22.21 / 23.36 m/h, window 30 m. A new database
        has the new columns; the shipped app/data/history.db is a valid database with the same schema and no rows."""
        db = self._history_db()
        rec, k = self._f4_record()
        for key in pipeline.BEST_ORDER:
            for m, mk in (("mae", "MAE"), ("rmse", "RMSE"), ("r2", "R2")):
                self.assertEqual(rec[f"{m}_{key}"], k[key][mk], (m, key))
        self.assertEqual(rec["rolling_window_m"], 30.0)
        conn = history.connect(db)
        try:
            self.assertEqual(history.columns(conn), ["id"] + history.RUN_COLUMNS)
            rid = history.write_run(conn, rec)
            history.write_run(conn, dict(rec, input_mode="replay"))
            back = {r["id"]: r for r in history.read_runs(conn)}
        finally:
            conn.close()
        for r in back.values():
            for key in pipeline.BEST_ORDER:
                for m in ("mae", "rmse", "r2"):
                    self.assertEqual(r[f"{m}_{key}"], rec[f"{m}_{key}"])
            self.assertEqual(r["rolling_window_m"], 30.0)
            self.assertFalse(hv_not_recorded(r))
        got = [f"{back[rid][f'mae_{key}']:.2f}" for key in pipeline.BEST_ORDER]
        self.assertEqual(got, ["41.67", "37.76", "32.64", "22.21", "23.36"])
        # the shipped database: valid, the app's schema, 0 rows (read only)
        import sqlite3
        shipped = APP / "data" / "history.db"
        con = sqlite3.connect(f"file:{shipped}?mode=ro&immutable=1", uri=True)
        try:
            self.assertEqual(con.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            cols = [r[1] for r in con.execute("PRAGMA table_info(runs)")]
            n = [con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("runs", "single_points")]
        finally:
            con.close()
        self.assertEqual(cols, ["id"] + history.RUN_COLUMNS)
        self.assertEqual(n, [0, 0])
        ev("UT-77", f"history row = page values for all five ({', '.join(got)} m/h), RMSE and R² too, window 30 m, "
                    "Predict well and Replay; shipped history.db: integrity ok, new schema, 0 rows")

    def test_ut78_history_old_schema(self):
        """A database made by the earlier app (no rolling / trailing-mean columns) still opens: connect() adds the
        columns (NULL for the old runs) without changing a value, and History shows "not recorded" for those runs,
        never a number: the rolling and trailing-mean tiles, the two metrics rows and the window chip; the Best mark
        and the headline use the recorded values only."""
        import sqlite3
        db = self._history_db()
        old_schema = re.sub(r",\s*mae_rolling.*?rolling_window_m\s+REAL", "", history.SCHEMA, flags=re.S)
        self.assertNotIn("rolling", old_schema)
        rec, _ = self._f4_record()
        old = {c: v for c, v in rec.items() if c in history.RUN_COLUMNS[:history.RUN_COLUMNS.index("zero_shot_single") + 1]}
        con = sqlite3.connect(db)
        con.executescript(old_schema)
        cols = list(old)
        con.execute(f"INSERT INTO runs ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", [old[c] for c in cols])
        con.commit()
        con.close()
        conn = history.connect(db)  # the migration
        try:
            self.assertEqual(history.columns(conn), ["id"] + history.RUN_COLUMNS)
            self.assertEqual(history.migrate(conn), [])  # a second time: nothing to add
            r = history.read_runs(conn)[0]
        finally:
            conn.close()
        for c in history.ADDED_COLUMNS:
            self.assertIsNone(r[c], c)
        for c in old:
            self.assertEqual(r[c], old[c], c)
        from core import history_view as hv
        self.assertTrue(hv.not_recorded(r, "rolling") and hv.not_recorded(r, "trailing_mean"))
        self.assertFalse(hv.not_recorded(r, "early_mean"))
        self.assertEqual(hv.best_series(r), "early_mean")
        at = self._history_page(pick=int(r["id"]))
        tiles = {m.label: m.value for m in at.metric}
        self.assertEqual(tiles["B · Rolling"], "not recorded")
        self.assertEqual(tiles["Trailing mean (last 30 m, no model)"], "not recorded")
        self.assertEqual(tiles[texts.NAME_ZS], "41.67")
        md = " ".join(m.value for m in at.markdown)
        self.assertIn('<tr><td>Rolling (last 30 m)</td><td class="na" colspan="3">not recorded</td></tr>', md)
        self.assertIn('<tr><td>Trailing mean (last 30 m)</td><td class="na" colspan="3">not recorded</td></tr>', md)
        self.assertIn("rolling window: not recorded", md)
        card = next(m.value for m in at.markdown if 'class="hs-errw"' in m.value)  # the run card: neither shown
        self.assertNotIn("Rolling", card)
        self.assertNotIn("Trailing mean", card)
        self.assertNotIn("not recorded", card)
        self.assertNotIn("22.21", md)
        self.assertNotIn("23.36", md)
        self.assertIn("the baseline (mean of first 150 m) was most accurate", md)
        ev("UT-78", "old-schema database opens; 7 columns added, NULL for the old run, other values unchanged; "
                    "History: rolling / trailing tiles, metrics rows and window chip 'not recorded', no number")

    def test_ut79_history_details_five(self):
        """The details panel of the F-4 Predict well run: the headline names the real best method (the rolling
        recalibration, as Predict well), with the honest caveat on the trailing mean; five tiles in Predict well's
        order and colours with "✓ Best" on the lowest of the five; the Metrics table has five rows (Rolling and
        Trailing mean (last 30 m)) with the best of each column marked; the data chips show the rolling window; the
        run card shows the rolling value; the Reproducible card lists all five values of the repeated runs."""
        db = self._history_db()
        rec, k = self._f4_record()
        conn = history.connect(db)
        try:
            pid = history.write_run(conn, rec)
            history.write_run(conn, dict(rec, input_mode="replay", timestamp_utc="2099-01-01T00:00:00Z"))
        finally:
            conn.close()
        at = self._history_page(pick=pid)
        md = " ".join(m.value for m in at.markdown)
        self.assertIn('<p class="pw-headline">On this well, B · Rolling was most accurate. Calibration '
                      'helped, but most depths had inputs outside typical range.</p>', md)
        self.assertNotIn("the baseline (mean of first 150 m) was most accurate", md)
        self.assertIn(html_escape(texts.ROLLING_HONEST), md)
        from ui import common
        names = [common.KPI_LABEL[x] for x in ("zs", "ad", "em", "rl", "tm")]
        tiles = [(m.label, m.value) for m in at.metric if m.label in names]
        self.assertEqual(tiles, [(texts.NAME_ZS, "41.67"), ("A · Calibrated", "37.76"),
                                 ("Baseline (mean of first 150 m)", "32.64"), ("B · Rolling", "22.21"),
                                 ("Trailing mean (last 30 m, no model)", "23.36")])  # C-7 names
        from core import history_view as hv
        self.assertEqual(hv.best_series(dict(rec, id=pid)), "rolling")
        table = re.search(r'<p class="hs-sec">Metrics</p><table class="hs-mt">.*?</table>', md).group(0)
        rows = re.findall(r"<tr><td>(.*?)</td>(.*?)</tr>", table)
        self.assertEqual([n for n, _ in rows], ["LightGBM", "A · Calib.", "Baseline", "Rolling (last 30 m)",
                                                "Trailing mean (last 30 m)"])
        best = {n: re.findall(r'<td class="best">(.*?)</td>', cells) for n, cells in rows}
        self.assertEqual(best["Rolling (last 30 m)"], ["22.21"])  # lowest MAE
        self.assertEqual(sum(len(v) for v in best.values()), 3)  # one best per column
        self.assertIn('<span class="pw-chip">rolling window 30 m</span>', md)
        # C-39: the best of five boxes green with ✓; C-40: the reproducible card with the new names
        self.assertIn('<span class="hs-box best" title="B · Rolling"><span class="n">B · Rolling</span><b>22.21 ✓</b></span>', md)
        self.assertIn('<span class="hs-repv">Average error (m/h): LightGBM <b>41.67</b> · A <b>37.76</b> · Baseline '
                      '<b>32.64</b> · B <b>22.21</b> · Trailing mean <b>23.36</b></span>', md)
        self.assertRegex(md, r"\d+ runs of f4_demo\.csv gave identical results\.")
        # X-4: Sort by (Newest first / Lowest error + the prediction / File name) and Show 10 / 25 / All, on the
        # runs in scope; stored values only. Here: the two F-4 runs (pid, replay 2099), an uncalibrated copy
        # (adaptation_used 0, so no A error; 2098) and a single point (no error; 2100, the newest)
        conn = history.connect(db)
        try:
            cid = history.write_run(conn, dict(rec, input_mode="csv", file_name="zz.csv", adaptation_used=0,
                                               timestamp_utc="2098-01-01T00:00:00Z"))
            sid_ = history.write_run(conn, dict(rec, input_mode="manual", file_name=None, file_md5=None,
                                                timestamp_utc="2100-01-01T00:00:00Z", zero_shot_single=45.27,
                                                **{f"mae_{x}": None for x in hv.SERIES_KEYS}))
        finally:
            conn.close()
        rid = pid + 1  # the replay copy

        def order(**st_):
            at_ = self._history_page(**st_)
            cards = [m.value for m in at_.markdown if m.value.startswith('<div class="hs-top">')]
            return [int(re.match(r'<div class="hs-top"><span class="hs-num">Run (\d+)<', c).group(1)) for c in cards], at_
        self.assertEqual(order()[0], [sid_, rid, cid, pid])  # default: newest first
        self.assertEqual(order(hist_sort="error")[0], [rid, cid, pid, sid_])  # LightGBM 41.67 each: ties newest first
        o, at2 = order(hist_sort="error", hist_rank="adapted")
        self.assertEqual(o, [rid, pid, sid_, cid])  # no A error on cid: after the ranked runs, newest first
        self.assertEqual([s.label for s in at2.selectbox], ["Sort by", "Rank by"])
        self.assertEqual(order(hist_sort="file")[0], [rid, pid, cid, sid_])  # f4_demo.csv, zz.csv, then no file name
        self.assertEqual([s.label for s in order()[1].selectbox], ["Sort by"])  # Rank by only for Lowest error
        conn = history.connect(db)
        try:
            for j in range(9):
                history.write_run(conn, dict(rec, timestamp_utc=f"2097-01-{j + 1:02d}T00:00:00Z"))
        finally:
            conn.close()
        o10, at10 = order()
        self.assertEqual(len(o10), 10)
        self.assertIn("Showing 10 of 13 runs", " ".join(m.value for m in at10.markdown))
        self.assertEqual(len(order(hist_limit="25")[0]), 13)
        self.assertEqual(len(order(hist_limit="All")[0]), 13)
        self.assertEqual(at10.segmented_control(key="hist_limit").value, "10")
        ev("UT-79", "F-4 details: headline 'the rolling recalibration was most accurate' + trailing-mean caveat; tiles "
                    "41.67 / 37.76 / 32.64 / 22.21 / 23.36 with Best on rolling; 5 metrics rows, best per column; chip "
                    "'rolling window 30 m'; run card Rolling 22.21 ✓ Best; Reproducible lists all five")

    # ---------------------------------------------------------------- 
    def test_ut80_history_cards_rolling_and_trailing(self):  # noqa: C901
        """History run cards: the rolling recalibration and the trailing mean are always shown together (both or
        neither), next to model, calibrated and baseline, with "✓ Best" on the lowest of all five; a run saved
        before they were stored shows neither (no badge), and so does a run with only one of the two."""
        db = self._history_db()
        rec, _ = self._f4_record()
        late = {c: None for c in history.ADDED_COLUMNS}
        rows = [("new.csv", rec), ("trail_best.csv", dict(rec, mae_trailing_mean=20.0)),
                ("old.csv", dict(rec, **late)), ("one.csv", dict(rec, mae_trailing_mean=None, rmse_trailing_mean=None,
                                                                 r2_trailing_mean=None))]
        conn = history.connect(db)
        try:
            for i, (name, r) in enumerate(rows):
                history.write_run(conn, dict(r, file_name=name, timestamp_utc=f"2026-12-03T0{i}:00:00Z",
                                             file_md5=f"m{i}"))
        finally:
            conn.close()
        at = self._history_page()
        cards = {}
        for m in at.markdown:
            got = re.search(r'<p class="hs-file">(.*?)</p>', m.value)
            if got and 'class="hs-errw"' in m.value:  # C-39: <span class="hs-box[ best]" ...><span class="n">name</span><b>v[ ✓]</b>
                cards[got.group(1)] = [(n, v, "✓" if b else "") for b, n, v in re.findall(
                    r'<span class="hs-box( best)?" title="[^"]*"><span class="n">([^<>]+?)</span><b>([\d.]+)(?: ✓)?</b></span>',
                    m.value)]
        self.assertEqual(sorted(cards), ["new.csv", "old.csv", "one.csv", "trail_best.csv"])
        self.assertEqual(cards["new.csv"], [("LightGBM", "41.67", ""), ("A · Calib.", "37.76", ""), ("Baseline", "32.64", ""),
                                            ("B · Rolling", "22.21", "✓"),
                                            ("Trailing", "23.36", "")])
        self.assertEqual([(n, b != "") for n, _, b in cards["trail_best.csv"]],
                         [("LightGBM", False), ("A · Calib.", False), ("Baseline", False), ("B · Rolling", False),
                          ("Trailing", True)])
        for name in ("old.csv", "one.csv"):  # neither shown; the Best mark among the three shown
            self.assertEqual([n for n, _, _ in cards[name]], ["LightGBM", "A · Calib.", "Baseline"], name)
        self.assertEqual([n for n, _, b in cards["old.csv"] if b], ["Baseline"])
        # UAT C-37 / C-38 / C-39: a single point with Weight on bit above its typical range
        from core import features as ft
        pt = {c: PKG.medians[c] for c in ft.MEASURED}
        pt.update(depth_m=693.0, wob=20.0)
        conn = history.connect(db)
        try:
            sp_id = history.write_run(conn, dict(session_id="s", timestamp_utc="2026-12-03T09:00:00Z", input_mode="manual",
                                                 rows_total=1, rows_rejected=0, rows_predicted=1, d0_m=693.0, n_early=0,
                                                 n_eval=0, model_md5="m", config_md5="c", ranges_md5="r",
                                                 app_version="v", adaptation_used=0, pct_rows_inside=0.0,
                                                 pct_rows_filled=0.0, zero_shot_single=45.27),
                                      dict(pt, filled_inputs="[]"))
        finally:
            conn.close()
        at = self._history_page(pick=sp_id)
        md = " ".join(m.value for m in at.markdown)
        self.assertIn('45.27 <small>m/h at 693 m</small>', md)
        self.assertIn("▲ Outside typical range · Weight on bit", md)
        from core import history_view as hv2
        typed, derived = hv2.sp_outside(pt, PKG.ranges)
        self.assertEqual(typed, ["wob"])
        self.assertIn("▲ Outside typical range: Weight on bit" + (" (and values derived from it)" if derived else "")
                      + ". Trust this prediction less.", md)
        self.assertEqual(hv2.outside_badge(["wob"], True), "Outside typical range: Weight on bit (and values derived "
                                                           "from it). Trust this prediction less.")
        self.assertNotIn("Unusual inputs", md)
        row = re.search(r'<tr class="out"><td>▲ Weight on bit</td><td class="r">([^<]+)</td><td>([^<]+)</td></tr>', md)
        self.assertEqual(row.group(1), "20.00 t")
        self.assertEqual(row.group(2), common_typical("wob"))
        self.assertIn('<td class="r">693 m MD</td>', md)  # rounded, with its unit
        ev("UT-80", "cards: Model / Calibrated / Baseline / Rolling / Trailing mean, Best on rolling (F-4) or on the "
                    "trailing mean when lowest; old run and a run with only one of the two: neither shown")

    # ---------------------------------------------------------------- sidebar icons, plurals
    def test_ut84_count_labels_singular_plural(self):
        """Every count label says "1 run", "1 entry", "1 depth" ... for exactly 1 and the plural otherwise
        (texts.count); History shows "1 run saved" with one run and "2 runs saved" with two (each card names its
        scope, UAT C-36; no table view, C-41). No page builds a count label with a fixed plural noun."""
        cases = {(0, "run"): "0 runs", (1, "run"): "1 run", (2, "run"): "2 runs", (1, "entry", "entries"): "1 entry",
                 (3, "entry", "entries"): "3 entries", (1, "depth"): "1 depth", (824, "depth"): "824 depths",
                 (1, "row"): "1 row", (1, "value"): "1 value", (1, "bin"): "1 bin", (1, "file"): "1 file"}
        for args, want in cases.items():
            self.assertEqual(texts.count(*args), want)
        self.assertEqual(texts.bin_done(1, 1), "Binned: 1 row → 1 bin")
        self.assertEqual(texts.bin_done(1300, 957), "Binned: 1300 rows → 957 bins")
        self.assertFalse(hasattr(texts, "BIN_DONE"))
        rec, _ = self._f4_record()
        for n_runs in (1, 2):
            self._history_db()
            conn = history.connect(history.DB_PATH)
            try:
                for i in range(n_runs):
                    history.write_run(conn, dict(rec, file_name=f"w{i}.csv", timestamp_utc=f"2026-12-03T0{i}:00:00Z",
                                                 file_md5=f"m{i}"))
            finally:
                conn.close()
            at = self._history_page()
            md = " ".join(m.value for m in at.markdown)
            word = "run" if n_runs == 1 else "runs"
            self.assertIn(f'<span class="v">{n_runs} <small>{word} saved</small></span>', md)
            self.assertIn("Runs saved · all sessions", md)  # C-36: each card names its scope
            self.assertFalse([e for e in at.expander if e.label.startswith("Table view")])  # C-41
            if n_runs == 1:
                self.assertNotIn("1 runs", md)
        # the label sources: no number followed by a fixed plural noun of the counted things
        bad = re.compile(r"\{[^{}]+\}(?: |<small>)+(runs|entries|depths|rows|values|bins|files)\b")
        for page in ("history.py", "predict_well.py", "home.py", "single_point.py", "replay.py"):
            src = (APP / "app_pages" / page).read_text(encoding="utf-8")
            self.assertEqual(bad.findall(src), [], page)
        self.assertEqual(bad.findall(ui_common_src()), [])
        ev("UT-84", f"texts.count: {len(cases)} cases, bin_done singular/plural; History with 1 run: '1 run saved', "
                    "'Runs saved · all sessions'; with 2: '2 runs saved'; no fixed plural after a count in the "
                    "pages")

    def test_ut87_toggles_do_not_write_history(self):
        """Toggle speed: on the real Predict well page (Streamlit AppTest, with a temporary history
        database) the F-4 prediction saves one history row, and clicking each of the three toggles 5 times adds no
        row (AppTest reruns the whole page on every click, a stricter case than the fragment rerun in the browser).
        TreeSHAP is computed only once the SHAP toggle is switched on; the toggle states are kept; each toggle state
        keeps its own track view (no view is built twice). In the page source the history write is outside the
        chart section (fragment)."""
        import ast
        import sqlite3

        from streamlit.testing.v1 import AppTest
        db = self._history_db()
        self._fresh_ui("common")

        def rows():
            if not db.exists():
                return 0
            con = sqlite3.connect(db)
            try:
                return con.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
            finally:
                con.close()
        at = AppTest.from_file(str(APP / "app_pages" / "predict_well.py"), default_timeout=600)
        at.run()
        self.assertEqual(rows(), 0)
        at.radio[0].set_value(f"Try the demo well F{texts.NBH}4").run()
        self.assertEqual([e.message for e in at.exception], [])
        self.assertEqual(rows(), 1)  # the prediction: one row
        md = " ".join(m.value for m in at.markdown)
        for v in ("41.67", "37.76", "32.64"):
            self.assertIn(v, " ".join(str(m.value) for m in at.metric) + md)
        common = sys.modules["ui.common"]  # the page's own (fresh) module
        md5 = loading.md5(loading.DEMO_CSV)
        key = (md5, tuple(sorted({c: c for c in validation.TEMPLATE_COLUMNS}.items())))
        units_t = tuple(sorted(validation.DEFAULT_UNITS.items()))
        # F-4 (957 rows <= SHAP_WITH_RUN) gets its TreeSHAP values with the prediction
        self.assertTrue(common.contrib_ready(key, units_t, False))
        toggles = ["pw_inputs", "pw_rolling", "pw_shap"]
        for t in toggles:
            for _ in range(5):
                at.toggle(key=t).set_value(not at.toggle(key=t).value).run()
                self.assertEqual([e.message for e in at.exception], [])
            self.assertEqual(rows(), 1, t)  # no row added by the toggle
        self.assertTrue(all(at.toggle(key=t).value for t in toggles))  # 5 clicks each: all on, none reset
        # the browser switches the views (a click never reaches the server there); a server-side value change does
        # not build another view: only the first one, all toggles off
        shown = at.session_state["pw_views"]["built"]
        self.assertEqual(shown, ["000"])
        # source: the history write is in the page body, never in the chart section's fragment
        src = (APP / "app_pages" / "predict_well.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        frag = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("explore", "_explore",
                                                                                     "why_panel", "_why_depth")]
        self.assertEqual(len(frag), 4)
        for n in frag:
            self.assertNotIn("write_history", ast.get_source_segment(src, n), n.name)
        self.assertEqual(src.count("common.write_history("), 1)
        ev("UT-87", f"F-4 run: 1 history row, TreeSHAP with the prediction; 5 clicks on each of {toggles}: still 1 "
                    f"row; toggles kept; {len(shown)} view built by the server, the others only when the browser "
                    f"asks")


if __name__ == "__main__":
    unittest.main(verbosity=2)
