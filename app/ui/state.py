"""Caches, session and warm-up of the shared Streamlit layer (the pages and tests import it through
ui.common): the model package, the
run, contribution, chart-spec and export caches, the history calls, the F-4 warm-up and the views ready for the
browser."""
import sys

sys.dont_write_bytecode = True  # never write bytecode next to scripts_v3

import hashlib  # noqa: E402
import io  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from core import charts, history, loading, pipeline, timing, validation  # noqa: E402


# ------------------------------------------------------------------ package and session
@st.cache_resource(show_spinner=False)
def _load_package():
    """MD5, version and constant checks + model load, once per server process."""
    try:
        with timing.step("compute: load model package"):
            pkg = loading.load_package()
        loading.verify_demo()
        pkg.snapshot = loading.verify_snapshot()  # checked at startup like the package files
        return pkg, None
    except (loading.PackageError, loading.VersionError, FileNotFoundError) as e:
        return None, e


def package():
    return _load_package()[0]


def package_error():
    return _load_package()[1]


def session_id():
    if "session_id" not in st.session_state:
        st.session_state["session_id"] = history.new_session_id()
    return st.session_state["session_id"]


def file_md5(data: bytes):
    return hashlib.md5(data).hexdigest()


# ------------------------------------------------------------------ cached runs (keyed by file MD5 + choices)
@st.cache_data(show_spinner=False, max_entries=16)
def cached_run(key, units_t, bin_1m, _frame):
    """key = (file MD5, mapping tuple). The frame is not hashed; the key identifies it."""
    return pipeline.run_well(_frame, package(), units=dict(units_t) if units_t else None, bin_1m=bin_1m)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_contrib(key, units_t, bin_1m, _run):
    return pipeline.contributions(_run, package())


# TreeSHAP results per file (key = file MD5 + column mapping, units, binning). computed only the first time "Show input
# effects (SHAP)" is switched on for an input (no background computation ahead of time), then reused by every
# later run of the page.
_CONTRIB = {}
_CONTRIB_KEEP = 16


def _store_contrib(k, value):
    _CONTRIB[k] = value
    while len(_CONTRIB) > _CONTRIB_KEEP:
        _CONTRIB.pop(next(iter(_CONTRIB)))


_AVG_BARS = {}


def avg_bars(k, run, contrib, top):
    """"Average effect size in this well (m/h)" - mean |TreeSHAP value| of each top input over the
    scored depths (all depths when there are none), built once per file key k (page or background job)."""
    if k not in _AVG_BARS:
        ev = run.adapt.eval
        mask = ev if ev.any() else np.ones(len(contrib), bool)
        _AVG_BARS[k] = charts.why_avg_bars([(f, float(contrib[f].abs()[mask].mean()), charts.why_color(f, top))
                                            for f in top])
        while len(_AVG_BARS) > _CONTRIB_KEEP:
            _AVG_BARS.pop(next(iter(_AVG_BARS)))
    import copy  # Streamlit writes into the spec it draws: a copy each time

    return copy.deepcopy(_AVG_BARS[k])


def contrib_for(key, units_t, bin_1m, run):
    k = (key, units_t, bin_1m)
    if k not in _CONTRIB:
        _store_contrib(k, cached_contrib(key, units_t, bin_1m, run))
    return _CONTRIB[k]


def contrib_ready(key, units_t, bin_1m):
    """True when the TreeSHAP values of this input are already computed (the page then shows no
    spinner)."""
    return (key, units_t, bin_1m) in _CONTRIB


@st.cache_data(show_spinner=False, max_entries=32)
def cached_spec(key, units_t, bin_1m, preset, with_contrib, replay_start, _run, _contrib=None, _top=None, fit=None,
                inputs=True, why=None, rolling=False):
    """fit: page column width in px when the Standard preset does not fit it, else None. inputs: draw the
    8 input tracks (Predict well hides them by default). why: (show, smooth) of the Why track."""
    return pipeline.chart_spec(_run, package(), preset=preset,
                               contrib=_contrib if with_contrib else None, top=_top if with_contrib else None,
                               bit_depth=replay_start, fit_width=fit, inputs=inputs, why=why, rolling=rolling,
                               legend=replay_start is not None)  # Predict well ROP: HTML key + guide (C-10)


@st.cache_data(show_spinner=False, max_entries=8)
def cached_exports(key, units_t, bin_1m, with_contrib, _run, _ctx, _contrib=None, _top=None):
    return pipeline.exports(_run, package(), _ctx, _contrib if with_contrib else None, _top if with_contrib else None)


# One download builds only its own file (the CSV needs no chart); the export chart (Wide, all tracks) is built once per
# run and Why state and shared by the SVG, the PNG and the HTML report
@st.cache_data(show_spinner=False, max_entries=8)
def cached_export_chart(key, units_t, bin_1m, with_contrib, _run, _contrib=None, _top=None, rolling=False):
    return pipeline.export_chart(_run, package(), _contrib if with_contrib else None, _top if with_contrib else None,
                                 rolling=rolling)


@st.cache_data(show_spinner=False, max_entries=32)
def cached_export(kind, key, units_t, bin_1m, with_contrib, _run, _ctx, _contrib=None, _top=None, rolling=False):
    """rolling: the chart files show the rolling recalibration and trailing mean, as the page."""
    chart = None if kind == "csv" else cached_export_chart(key, units_t, bin_1m, with_contrib, _run, _contrib, _top,
                                                           rolling)
    return pipeline.export_one(kind, _run, package(), _ctx, _contrib if with_contrib else None,
                               _top if with_contrib else None, chart=chart)


@st.cache_data(show_spinner=False, max_entries=16)
def cached_read(md5, _data):
    """The uploaded CSV read once per file content (MD5); later reruns reuse it."""
    with timing.step("compute: read CSV file"):
        return read_csv_bytes(_data)


@st.cache_data(show_spinner=False, max_entries=256)
def cached_col_status(md5, file_col, col, unit, _raw, _g5, _ranges):
    """X-2: validation.column_status of one mapped column, once per file content, file column, input and unit."""
    return validation.column_status(_raw[file_col], col, unit, _g5, _ranges)


@st.cache_data(show_spinner=False)
def demo_bytes():
    return loading.DEMO_CSV.read_bytes()


@st.cache_data(show_spinner=False)
def template_bytes():
    return loading.TEMPLATE_CSV.read_bytes()


def read_csv_bytes(data: bytes):
    """Read an uploaded CSV as text (validation converts and reports every value)."""
    return pd.read_csv(io.BytesIO(data), dtype=str, keep_default_na=False)


# ------------------------------------------------------------------ history
def write_history(record, point=None):
    conn = history.connect()
    try:
        return history.write_run(conn, record, point)
    finally:
        conn.close()


def read_history(session=None):
    conn = history.connect()
    try:
        return history.read_runs(conn, session)
    finally:
        conn.close()


def delete_history(session):
    conn = history.connect()
    try:
        return history.delete_session(conn, session)
    finally:
        conn.close()


# ------------------------------------------------------------------ cache warm-up
def _demo_run():
    """The F-4 demo run under the exact cache key Predict well uses (from the cache once warmed)."""
    data = demo_bytes()
    mapping = {c: c for c in validation.TEMPLATE_COLUMNS}
    key = (file_md5(data), tuple(sorted(mapping.items())))
    units_t = tuple(sorted(validation.DEFAULT_UNITS.items()))
    return key, units_t, cached_run(key, units_t, False, pipeline.apply_mapping(read_csv_bytes(data), mapping))


def _warm_demo(done, demo, rendered, drawn):
    """Fill the caches for the F-4 demo with exactly the keys the pages use (Predict well: Standard, Why off;
    Replay: Standard). Runs once per server process in a background thread; no model or setting changes - the
    first user request then reads the cache instead of computing. demo is set once the demo run is cached, done at
    the end; both also on failure. drawn / rendered (set by app.py) hold the work back until the first page is
    drawn, so it never delays that page."""
    import time

    try:
        try:
            # Start after the first page has been drawn (+ 1 s for its messages), so the page is not held up
            drawn.wait(timeout=20)
            time.sleep(1.0)
            key, units_t, run = _demo_run()
        finally:
            demo.set()  # also on failure, so app.py still releases the next step
        # The track-view specs (seconds of pure Python that hold the interpreter) wait until a page has been drawn with
        # the demo run in the cache, plus 1.5 s so that page's messages reach the browser first; measured: built at
        # once, they delayed the delivery of the first Home page by about 7 s on a cold start
        rendered.wait(timeout=20)
        time.sleep(1.5)
        depths = run.result["depth_m"]
        # Predict well default view: Standard, Why off, input tracks hidden
        cached_spec(key, units_t, False, "standard", False, None, run, None, None, None, False)
        start = float(depths.min())
        cached_spec(key, units_t, False, "standard", False, start, run)
        # The demo's TreeSHAP values too (Predict well computes them with the prediction)
        contrib_for(key, units_t, False, run)
        # The demo's "Show all drilling inputs" view is not built here: building it at the end of the warm-up competed
        # with the first page clicks after a cold start. Predict well builds each view only when it is first shown (no
        # background build), then keeps it (view_spec).
    except Exception:  # noqa: BLE001 - warm-up is an optimisation; any failure is logged and ignored
        import logging
        import traceback

        logging.getLogger("rop_app").warning("cache warm-up skipped: %s", traceback.format_exc())
    finally:
        done.set()


@st.cache_resource(show_spinner=False)
def warm_flag():
    """Set once the warm-up has finished (one per server process)."""
    import threading

    return threading.Event()


@st.cache_resource(show_spinner=False)
def demo_flag():
    """Set once the F-4 demo run is in the cache (before the track-view specs)."""
    import threading

    return threading.Event()


@st.cache_resource(show_spinner=False)
def drawn_flag():
    """Set by app.py after the first full page run of the server process."""
    import threading

    return threading.Event()


@st.cache_resource(show_spinner=False)
def rendered_flag():
    """Set by app.py after a full page run made while the demo run was cached."""
    import threading

    return threading.Event()


@st.cache_resource(show_spinner=False)
def start_warmup():
    import multiprocessing
    import threading

    if multiprocessing.parent_process() is not None:  # never inside a child process
        return False

    threading.Thread(target=_warm_demo, args=(warm_flag(), demo_flag(), rendered_flag(), drawn_flag()),
                     name="rop-cache-warmup",
                     daemon=True).start()
    return True


# ------------------------------------------------------------------ track view spec ids
def _spec_id(key, units_t, bin_1m, preset, with_contrib, replay_start, fit, inputs=True, why=None, rolling=False):
    return (key, units_t, bin_1m, preset, with_contrib, replay_start, fit, inputs, why, rolling)


# ------------------------------------------------------------------ mounted track views (toggle speed)
# The toggles of Predict well (Show all drilling inputs, Show rolling and trailing mean, Show input effects (SHAP))
# switch between views of the same chart. Before, each click rebuilt or re-read the view's Vega-Lite spec, sent it again
# and the browser compiled and drew the whole chart again (0.7-1.5 s per click on F-4, even from the cache). Now every
# view opened for a file and track width stays in the page, hidden by CSS while another view is shown; switching back
# only changes the CSS, the browser keeps the drawn chart. the toggles are switched in the browser (view_switch), so the
# chart section runs only to build a new view (or for the track width, a zoom reset or a picked depth). Each view is
# still sent on every run of the chart section (Streamlit removes what a run does not send), so sending must be cheap:
# the view's named datasets are converted to Arrow IPC bytes ONCE, by Streamlit's own converter (the same bytes
# Streamlit made on every send before; st.vega_lite_chart passes bytes through unchanged). Measured on F-4: about 50 ms
# per send before, a few ms after. Nothing in the spec or its values changes.
_READY = {}  # spec id (_spec_id) -> spec whose datasets are Arrow IPC bytes
_READY_KEEP = 24


def arrow_datasets(spec):
    """A shallow copy of spec with every named dataset as Arrow IPC bytes (streamlit dataframe_util, as
    st.vega_lite_chart converts it on each send). The spec itself is not changed."""
    from streamlit import dataframe_util

    out = dict(spec)
    out["datasets"] = {name: (v if isinstance(v, bytes) else dataframe_util.convert_anything_to_arrow_bytes(v))
                       for name, v in spec.get("datasets", {}).items()}
    return out


def _send_copy(ready):
    """A copy to send (Streamlit writes into the spec it draws and removes its datasets); the bytes are shared."""
    import pickle

    rest = {k: v for k, v in ready.items() if k != "datasets"}
    out = pickle.loads(pickle.dumps(rest, protocol=pickle.HIGHEST_PROTOCOL))
    out["datasets"] = dict(ready["datasets"])
    return out


def ready_view(key, units_t, bin_1m, preset, with_contrib, replay_start, fit, inputs=True, why=None, rolling=False):
    """The spec of a track view already built (a copy ready to send), or None. The page draws a ready view straight
    into its container, without a placeholder: a placeholder sent before the chart on every run could make the
    browser remove and draw the chart again."""
    ready = _READY.get(_spec_id(key, units_t, bin_1m, preset, with_contrib, replay_start, fit, inputs, why, rolling))
    return None if ready is None else _send_copy(ready)


def view_spec(key, units_t, bin_1m, preset, with_contrib, replay_start, run, contrib=None, top=None, fit=None,
              inputs=True, why=None, rolling=False):
    """The spec of one track view, ready to send: built the first time (cached_spec; the page shows the drilling
    spinner meanwhile), then read from _READY. The key is the full spec id: the file (MD5 + column mapping), units,
    binning, track width, fitted width and the three toggles."""
    sid = _spec_id(key, units_t, bin_1m, preset, with_contrib, replay_start, fit, inputs, why, rolling)
    ready = _READY.get(sid)
    if ready is None:
        ready = arrow_datasets(cached_spec(key, units_t, bin_1m, preset, with_contrib, replay_start, run, contrib,
                                           top, fit, inputs, why, rolling))
        _READY[sid] = ready
        while len(_READY) > _READY_KEEP:
            _READY.pop(next(iter(_READY)))
    return _send_copy(ready)
