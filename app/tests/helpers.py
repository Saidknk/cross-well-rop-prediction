"""Shared set-up and helpers of the unit tests in app/tests. Imported first by every test file: it points the app's history at a temporary database
BEFORE any app module is imported (core/history.py reads ROP_APP_HISTORY_DB once at import), puts app/ on sys.path,
and holds the evidence printer ev, the F-4 helpers and the methods several test files share (class Helpers).
Each test file calls module_setup / module_teardown from its setUpModule / tearDownModule.

Run from the project folder:  python -B -m unittest discover -s app/tests -v"""
import math
import os  # SUBMISSION COPY (test isolation): for ROP_APP_HISTORY_DB below
import re
import shutil
import sys
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

APP = Path(__file__).resolve().parents[1]
REAL_DB = APP / "data" / "history.db"


def _db_state(path):
    """(exists, MD5, modified time in ns) of a file; read only."""
    import hashlib
    if not path.exists():
        return (False, None, None)
    return (True, hashlib.md5(path.read_bytes()).hexdigest(), path.stat().st_mtime_ns)


# UT-27: state of the real history database before this test run, taken before any app module is imported
REAL_DB_BEFORE = _db_state(REAL_DB)
# SUBMISSION COPY (test isolation): every test, including the AppTest page runs of UT-47 / UT-48, writes its
# history to a temporary database, never to app/data/history.db. Set before any app module is imported, because
# core/history.py reads ROP_APP_HISTORY_DB once at import. tearDownModule removes it and checks the real database.
_ENV_HISTORY_BEFORE = os.environ.get("ROP_APP_HISTORY_DB")
_TMP_HISTORY_DIR = tempfile.mkdtemp(prefix="rop_test_history_")
os.environ["ROP_APP_HISTORY_DB"] = str(Path(_TMP_HISTORY_DIR) / "history.db")
sys.path.insert(0, str(APP))
warnings.filterwarnings("ignore", message="Automatically deduplicated selection parameter")

from core import adaptation, charts, explain, features, history, loading, reliability, validation  # noqa: E402

PROJECT = APP.parent
F4_PRED = PROJECT / "results_v3" / "modelling" / "f4_predictions_v3.csv"
DATASET = PROJECT / "data_v3" / "volve_17_5_rop_v3.csv"
CLEAN_V3 = PROJECT / "data_v3" / "clean" / "volve_17_5_clean_v3.csv"
CONVERTED_F10 = PROJECT / "data_v3" / "converted" / "15_9-F-10.csv"
EVIDENCE = {}
PKG = None
COMMON_PARTS = ("state", "styles", "widgets", "readouts")  # the modules ui/common.py re-exports


def ev(test_id, text):
    EVIDENCE.setdefault(test_id, []).append(text)
    print(f"EVIDENCE|{test_id}|{text}", flush=True)


def ui_common_src():
    """The source text of ui/common.py and of the modules it re-exports, read where a test read ui/common.py
    (the same checks, over the same code in its new files)."""
    return "\n".join((APP / "ui" / f"{m}.py").read_text(encoding="utf-8") for m in ("common", *COMMON_PARTS))


def module_setup():
    """setUpModule of every test file: the temporary history database (again: module_teardown of the file before
    removed it; same path, so core/history.py still points at it) and the package, loaded once per run."""
    global PKG
    Path(_TMP_HISTORY_DIR).mkdir(parents=True, exist_ok=True)
    os.environ["ROP_APP_HISTORY_DB"] = str(Path(_TMP_HISTORY_DIR) / "history.db")
    if PKG is None:
        PKG = loading.load_package()
    return PKG


def module_teardown(module):
    """SUBMISSION COPY (test isolation): runs after the tests of each test file (not once after all
    tests). Removes the temporary history and fails the run if app/data/history.db was created, removed or changed
    (MD5 or modified time)."""
    if _ENV_HISTORY_BEFORE is None:
        os.environ.pop("ROP_APP_HISTORY_DB", None)
    else:
        os.environ["ROP_APP_HISTORY_DB"] = _ENV_HISTORY_BEFORE
    shutil.rmtree(_TMP_HISTORY_DIR, ignore_errors=True)
    after = _db_state(REAL_DB)
    if after != REAL_DB_BEFORE:
        raise AssertionError(f"the test run changed app/data/history.db: before {REAL_DB_BEFORE}, after {after}")
    print(f"EVIDENCE|UT-27|after the tests of {module}: app/data/history.db unchanged (exists, MD5, mtime) = {after}",
          flush=True)


def f4_core():
    """The F-4 demo through the core prediction path: features -> model -> adaptation (all 957 rows)."""
    d = pd.read_csv(loading.DEMO_CSV)
    X = features.build_model_frame(d, PKG.features)
    p = features.predict(PKG.model, X, PKG.features)
    r = adaptation.run(d["depth_m"], d["rop"], p, PKG.method, PKG.K)
    return d, X, p, r


def template_frame(rows):
    return pd.DataFrame(rows, columns=validation.TEMPLATE_COLUMNS)


VALID = dict(depth_m="1000", wob="5", rpm="140", torque="12", flow="4400", spp="26000", mud_density="1.4",
             hook_load="1250", inclination="21", rop="30")



def _vega_eval(expr, row, bit):
    """The few Vega expressions of the track view, evaluated in Python: "datum['f']" and "COND ? X : null"
    (X an expression in parentheses or "datum['f']"); COND uses datum.depth_m, bit, comparisons and &&."""
    m = re.fullmatch(r"(.+?) \? \((.*)\) : null", expr) or re.fullmatch(r"(.+?) \? (datum\['\w+'\]) : null", expr)
    if m:
        cond = m.group(1).replace("datum.depth_m", "d").replace("&&", " and ")
        return _vega_eval(m.group(2), row, bit) if eval(cond, {}, {"d": row["depth_m"], "bit": bit}) else None
    f = re.fullmatch(r"datum\['(\w+)'\]", expr).group(1)
    return row.get(f)


def _replay_series(spec, bit):
    """Per-depth values drawn by the ROP-track layers of a track-view spec at a bit depth (None = no bit):
    actual / model / calibrated (union over the layers of one colour), the opacity masks of the model layers,
    and the baseline rule (data and whether its bit filter passes)."""
    t = charts.TOKENS["light"]
    colors = {t["actual"]: "actual", t["zeroshot"]: "model", t["adapted"]: "calibrated"}
    rows = spec["datasets"]["well"]
    out = {k: np.full(len(rows), np.nan) for k in colors.values()}
    out["opacity"] = {"model": [np.zeros(len(rows), bool), np.zeros(len(rows), bool)]}
    out["baseline"], out["baseline_on"] = None, False
    def color(layer):
        m = layer.get("mark", {})
        return m.get("color") if isinstance(m, dict) else None
    rop_track = next(v for v in spec["vconcat"][1]["hconcat"]
                     if any(color(x) == t["zeroshot"] for x in v.get("layer", [])))  # the view with the model line
    for layer in rop_track["layer"]:
        mark = layer.get("mark", {})
        mark = mark if isinstance(mark, dict) else {"type": mark}
        calc = [x["calculate"] for x in layer.get("transform", []) if x.get("as") == "x"]
        if mark.get("type") == "line" and calc and mark.get("color") in colors:
            name = colors[mark["color"]]
            for i, r in enumerate(rows):
                v = _vega_eval(calc[0], r, bit)
                if v is not None and not (isinstance(v, float) and math.isnan(v)):
                    out[name][i] = v
                    if name == "model":
                        out["opacity"]["model"][0 if mark.get("strokeOpacity", 1.0) == 1.0 else 1][i] = True
        if mark.get("type") == "rule" and mark.get("strokeDash") == charts.DASH_EM:
            data = layer["data"]
            out["baseline"] = data.get("values") or spec["datasets"][data["name"]]
            filt = [x["filter"] for x in layer.get("transform", []) if "filter" in x]
            out["baseline_on"] = all(eval(f.replace("&&", " and "), {}, {"bit": bit}) for f in filt) \
                if bit is not None else True
    return out


def _de2000(h1, h2):
    """CIEDE2000 colour difference of two sRGB hex colours (D65; Sharma, Wu & Dalal 2005) - UT-91."""
    import math

    def lab(h):
        c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
        xyz = ((0.4124 * c[0] + 0.3576 * c[1] + 0.1805 * c[2]) / 0.95047,
               0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2],
               (0.0193 * c[0] + 0.1192 * c[1] + 0.9505 * c[2]) / 1.08883)
        fx, fy, fz = (t ** (1 / 3) if t > 216 / 24389 else (24389 / 27 * t + 16) / 116 for t in xyz)
        return 116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)
    (L1, a1, b1), (L2, a2, b2) = lab(h1), lab(h2)
    cb = (math.hypot(a1, b1) + math.hypot(a2, b2)) / 2
    g = 0.5 * (1 - math.sqrt(cb ** 7 / (cb ** 7 + 25 ** 7)))
    a1, a2 = (1 + g) * a1, (1 + g) * a2
    c1, c2 = math.hypot(a1, b1), math.hypot(a2, b2)
    h1p, h2p = math.degrees(math.atan2(b1, a1)) % 360, math.degrees(math.atan2(b2, a2)) % 360
    dh = 0 if c1 * c2 == 0 else (h2p - h1p) - 360 * ((h2p - h1p) > 180) + 360 * ((h2p - h1p) < -180)
    dH = 2 * math.sqrt(c1 * c2) * math.sin(math.radians(dh / 2))
    lb, cbp = (L1 + L2) / 2, (c1 + c2) / 2
    if c1 * c2 == 0:
        hb = h1p + h2p
    elif abs(h1p - h2p) <= 180:
        hb = (h1p + h2p) / 2
    else:
        hb = (h1p + h2p + 360) / 2 if h1p + h2p < 360 else (h1p + h2p - 360) / 2
    t = (1 - 0.17 * math.cos(math.radians(hb - 30)) + 0.24 * math.cos(math.radians(2 * hb))
         + 0.32 * math.cos(math.radians(3 * hb + 6)) - 0.20 * math.cos(math.radians(4 * hb - 63)))
    rc = 2 * math.sqrt(cbp ** 7 / (cbp ** 7 + 25 ** 7))
    sl = 1 + 0.015 * (lb - 50) ** 2 / math.sqrt(20 + (lb - 50) ** 2)
    sc, sh = 1 + 0.045 * cbp, 1 + 0.015 * cbp * t
    rt = -math.sin(math.radians(60 * math.exp(-(((hb - 275) / 25) ** 2)))) * rc
    return math.sqrt(((L2 - L1) / sl) ** 2 + ((c2 - c1) / sc) ** 2 + (dH / sh) ** 2 + rt * ((c2 - c1) / sc) * (dH / sh))


def hv_not_recorded(row):
    from core import history_view as hv
    return hv.not_recorded(row, "rolling") or hv.not_recorded(row, "trailing_mean")


def html_escape(s):
    import html
    return html.escape(s)


class Helpers:
    """Methods of the former CoreTests class used by more than one test file (mixed into each CoreTests)."""

    # ---------------------------------------------------------------- exports
    def _result_frame(self):
        d, X, p, r = f4_core()
        fl = reliability.flags(X, PKG.ranges, features.filled_columns(d))
        res = pd.concat([d.assign(zero_shot=p, adapted=r.adapted, is_early=r.early, is_eval=r.eval), fl], axis=1)
        c = explain.contributions(PKG.model, X, PKG.features)
        top = explain.top_features_overall(c)
        for f in top:
            res[f"c_{f}"] = c[f]
        return res, r, top, fl

    def _ctx(self, r, fl):
        s = reliability.summary(fl)
        return dict(timestamp_utc=history.now_utc(), input_mode="demo_f4", file_name="f4_demo.csv",
                    file_md5=loading.md5(loading.DEMO_CSV), is_demo=True,
                    counts={"Rows": 957, "Early rows": r.n_early, "Evaluation rows": r.n_eval},
                    md5s=PKG.md5s, versions=PKG.config["versions"],
                    metrics={"zero-shot": r.metrics["zero_shot"], "adapted": r.metrics["adapted"],
                             "early-mean": r.metrics["early_mean"]},
                    adaptation={"Rule": r.status_text(), "Clipped": r.clipped_text() or "no"},
                    reliability={"Rows inside (%)": f"{s['pct_inside']:.1f}", "Rows filled (%)": f"{s['pct_filled']:.1f}"})

    def _fresh_ui(self, *names):
        """AppTest runs a page in its own runtime: the ui modules that register components are imported afresh
        there (as UT-47 / UT-48) and put back afterwards."""
        import ui
        names = [m for n in names for m in ((n, *COMMON_PARTS) if n == "common" else (n,))]
        for name in names:
            old = sys.modules.pop(f"ui.{name}", None)
            if hasattr(ui, name):
                delattr(ui, name)

            def restore(old=old, name=name):
                if old is not None:
                    sys.modules[f"ui.{name}"] = old
                    setattr(ui, name, old)
            self.addCleanup(restore)

    # ---------------------------------------------------------------- page illustrations
    def _run_page(self, page):
        """Run one page through AppTest; st.page_link (unresolvable without st.navigation) is recorded instead. The ui
        modules that register components are imported afresh in the AppTest runtime (as UT-48)."""
        import streamlit
        from streamlit.testing.v1 import AppTest
        self._fresh_ui("common", "replay_player")
        links, saved = [], streamlit.page_link
        streamlit.page_link = lambda p, label=None, **kw: links.append((p, label))
        try:
            at = AppTest.from_file(str(APP / "app_pages" / page), default_timeout=600)
            at.run()
        finally:
            streamlit.page_link = saved
        return at
