"""Cross-well ROP prediction app - entry point.

Run from the project folder:  streamlit run app\\app.py   (served on http://localhost:8501 only)
Startup: package MD5 / version / constant checks once per server process; on failure a full-page error and
Nothing else. Navigation: the 6 pages of in the sidebar, grouped.
On a cold start a skeleton of the Home page with a step list is drawn before the heavy
imports (ui.skeleton uses the standard library only) and removed as soon as loading finishes."""
import sys
import time

sys.dont_write_bytecode = True  # no bytecode next to the frozen scripts_v3 modules
_T0 = time.time()

from pathlib import Path  # noqa: E402

import streamlit as st  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
st.set_page_config(page_title="Cross-well ROP prediction", layout="wide", initial_sidebar_state="expanded")

from ui import skeleton  # noqa: E402  (standard library only)

_cold = "ui.common" not in sys.modules  # first run of this server process: the libraries are not imported yet
if _cold:
    st.html(skeleton.CSS)  # style only (no layout); inject_css carries the same rules on every later run
_loading = st.empty()
_times = []
if _cold:
    _loading.html(skeleton.loading_screen(0, _T0))
# A local favicon, so no page icon is ever fetched from outside for the browser tab. Set after the skeleton is drawn:
# loading the PNG costs about 0.35 s on a cold start (set_page_config may be called again)
st.set_page_config(page_icon=str(STATIC / "rop_mark.png"))
from core import texts  # noqa: E402
from ui import common  # noqa: E402  (imports numpy / pandas / scikit-learn / LightGBM / Altair: the cold start)

if _cold:
    _times.append(time.time() - _T0)
    _loading.html(skeleton.loading_screen(1, _T0, _times))
_t = time.time()
pkg, err = common._load_package()
if err is None:
    common.start_warmup()  # once per server process: F-4 demo run + chart specs into the cache
if _cold:
    _times.append(time.time() - _t)
    if err is None:
        _loading.html(skeleton.loading_screen(2, _T0, _times))
# No wait for the demo well here - the page renders now; the warm-up prepares the F-4 run in the background after the
# first page has been drawn
_loading.empty()  # never leave skeleton blocks behind

common.inject_css()
common.new_run()  # card keys are numbered per full run
common.session_id()
st.logo(str(STATIC / "rop_logo.svg"), size="large", icon_image=str(STATIC / "rop_mark.svg"))
if err is not None:
    common.package_error_page(err)
    common.sidebar_status(ok=False)
    st.stop()

# Page icons from Streamlit's bundled Material Symbols font; with the local page_icon above the browser tab does not
# fetches a page's icon from fonts.gstatic.com (the step-6 problem, checked by E2E-14).
# The icons are ui.common.PAGE_ICONS, also used where a card links to the page.
icon = common.page_material
home = st.Page("app_pages/home.py", title="Home", icon=icon("home"), default=True)
PAGES = {
    "": [home],
    "Predict": [st.Page("app_pages/predict_well.py", title=texts.PAGE_PREDICT, icon=icon("predict_well")),
                st.Page("app_pages/single_point.py", title="Single point", icon=icon("single_point")),
                st.Page("app_pages/replay.py", title="Replay", icon=icon("replay"))],
    "Review": [st.Page("app_pages/history.py", title="History", icon=icon("history")),
               st.Page("app_pages/model_limitations.py", title="Model & limitations", icon=icon("model_limitations"))],
}
nav = st.navigation(PAGES, position="sidebar")
# Whether this run redraws the page of the previous run (its elements are still on screen)
st.session_state["_page_same"] = st.session_state.get("_page_last") == nav.url_path
st.session_state["_page_last"] = nav.url_path
common.sidebar_status(ok=True)
try:
    nav.run()
except Exception:  # noqa: BLE001 - app-level errors: our error style, traceback only in the server log
    import logging
    import traceback

    logging.getLogger("rop_app").error("Unhandled error on page %s: %s", nav.title, traceback.format_exc())
    st.error("Error: this page could not be completed. The details are in the server log. Reload the page or "
             "go back to Home.", icon=":material/error:")
finally:  # also after st.stop / st.rerun / st.switch_page, which leave nav.run by an exception
    # The warm-up starts the demo run after the first drawn page, and builds the track-view specs after a page drawn
    # with the demo run in the cache
    common.drawn_flag().set()
    if common.demo_flag().is_set():
        common.rendered_flag().set()
