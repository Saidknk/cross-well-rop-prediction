"""Home = the "About" page (UAT changes report C-55, with C-2 and C-3): what the tool does and where to start.

Top to bottom: hero (what it predicts, two buttons "Predict well ROP →" (opens it at step 1, nothing loaded) and "Download CSV template", a
small "research tool" line, the rig drawing unchanged) -> "What to expect" (three cards: LightGBM's average error on
the held-out well groups, the higher error outside the typical range on F-4, where it applies) -> "How it works"
(Upload → Predict → Check, then the two optional corrections A and B in separate boxes, each with its honest caveat)
-> "What you can do" (the four pages) -> "Your recent runs". The key findings, the "How the model was tested"
diagram and the "Good to know" box are no longer on Home: each fact appears once, on Model & limitations.
Styling: ui/home_style.py (Home only). Illustration (original drawing, inlined): app/static/images/hero_rig.svg.

Where the numbers come from (none is typed in this file; every one is LightGBM's, the model this app uses):
- app/static/validation_snapshot.json (pkg.snapshot, MD5-checked at startup), read through ui/findings.numbers:
  per_type LightGBM (the deployed model, 8 held-out well groups) and Dummy (= the training mean); "lightgbm" (the
  deployed LightGBM before / after the calibration on the first K m, groups helped); "f4" (error inside / outside the
  typical range on the test well F-4)
- results_v3/modelling/rolling/rolling_summary.json (read only, via ui/findings.numbers): B · Rolling vs the trailing
  mean (macro MAE over the 8 folds)
- the windows: pkg.K (adaptation_config.json) and pkg.rolling["window_m"] (rolling_config.json); the number of model
  inputs: pkg.features
- recent runs: the SQLite history log (core/history.py, read through common.read_history)"""
import html
import re
from pathlib import Path

import streamlit as st

from core import history, texts
from ui import common, findings, home_style, page_art

APP_DIR = Path(__file__).resolve().parents[1]
HERO_SVG = APP_DIR / "static" / "images" / "hero_rig.svg"

pkg = common.package()
snap = pkg.snapshot
K, W = pkg.K, pkg.rolling["window_m"]
f2 = common.f2
ACC = home_style.ACCENT  # the steps use the UI navy only
NBH = "‑"  # no-break hyphen (F-4 stays on one line)
N = findings.numbers(snap)
LGB, DUMMY = N["per_type"]["LightGBM"], N["per_type"]["Dummy"]
N_GROUPS = N["helped"]["of"]
N_INPUTS = len(pkg.features)


@st.cache_data(show_spinner=False)
def inline_svg(path):
    """An illustration as inline SVG markup: comments dropped, whitespace between tags removed (a blank or indented
    line would end the HTML block in Markdown) and a width of 100 % of its box set on the element itself."""
    s = Path(path).read_text(encoding="utf-8")
    s = re.sub(r"<!--.*?-->", "", s, flags=re.S)
    s = re.sub(r"\s*\n\s*", " ", re.sub(r">\s+<", "><", s)).strip()
    return s.replace(' role="img"', ' role="img" style="display:block;width:100%;height:auto;max-width:100%"', 1)


def hero_svg():
    return inline_svg(str(HERO_SVG))


st.html(home_style.CSS)  # sent on its own: st.html drops a <style> mixed with markup
st.html(page_art.CSS)  # the logbook drawing of the empty recent-runs card

icon = findings.icon  # the icons of Home (ui/findings.py)


def open_predict():
    """X-6: the hero button and the empty-state button, both "Predict well ROP →": Predict well ROP opens at step 1
    with no well loaded and nothing run - the upload source chosen, no earlier upload or run kept, the demo well F-4
    neither chosen nor run."""
    st.session_state["pw_source"] = "upload"
    for key in ("pw_upload", "pw_run_key", "pw_scroll"):
        st.session_state.pop(key, None)


# ------------------------------------------------------------------ 1. hero (what it does, two buttons, illustration)
with st.container(key="hm_hero"):  # one card: a grid of two cells (home_style), the art below on narrow screens
    with st.container(key="hm_text"):
        st.title(texts.APP_NAME)
        st.markdown(f'<p class="hm-lead">Predicts the <b>rate of penetration (ROP)</b> at every depth of a new well from '
                    f'{N_INPUTS} drilling inputs, using a <b>{texts.MODEL_NAME}</b> model trained only on other wells '
                    'of the Volve field, and shows where to trust it less.</p>', unsafe_allow_html=True)
        with st.container(key="hm_cta", horizontal=True, gap="small", width="content"):
            # X-1 / X-6: the page name on the button; it opens Predict well ROP at step 1, nothing loaded or run
            if st.button(f"{texts.PAGE_PREDICT} →", type="primary", key="hm_predict", on_click=open_predict,
                         help=f"Opens {texts.PAGE_PREDICT} at step 1: upload a well or choose the demo well there."):
                st.switch_page("app_pages/predict_well.py")
            st.download_button("Download CSV template", common.template_bytes(), file_name="rop_input_template.csv",
                               mime="text/csv", icon=":material/download:", key="hm_template", on_click="ignore",
                               help="An empty CSV with the expected column names and units.")
        st.markdown('<p class="hm-small">A research tool for a final year project. Predictions only, not drilling '
                    'recommendations.</p>', unsafe_allow_html=True)
    with st.container(key="hm_art"):
        st.markdown(f'<div class="hm-art">{hero_svg()}</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ 2. what to expect (three cards, LightGBM numbers)
with st.container(key="hm_expect_head", horizontal=True, vertical_alignment="bottom"):
    st.markdown('<h2 class="hm-h2">What to expect</h2>', unsafe_allow_html=True)
    with st.container(key="hm_full", width="content"):
        st.page_link("app_pages/model_limitations.py", label="Full results in Model & limitations →")
f4 = N["f4"]
EXPECT = [
    (home_style.GREEN, "#E3F1EA", f"{texts.MODEL_NAME} · the model this app uses", f2(LGB), "m/h", "average error",
     f"On {N_GROUPS} {texts.GROUPS} the model never saw in training. Better than predicting the training mean "
     f"({f2(DUMMY)} m/h)."),
    (home_style.OUTSIDE, "#FBEBDD", texts.NAME_OUTSIDE, f"{N['ratio']:.1f}×", "higher error",
     f"on the test well F{NBH}4",
     "Where an input is outside the range seen in training. The app flags these depths, so trust them less."),
    ("#52627A", "#ECEFF3", "Where it applies", "17½-in", "section", "Volve field, North Sea",
     "Trained on one hole section of one field, and works offline on recorded data. Other fields or sections need "
     "new testing."),
]
st.markdown('<div class="hm-expect" role="list">' + "".join(
    f'<div class="hm-exp" role="listitem" style="--c:{c};--t:{t}"><span class="hm-chip">{html.escape(chip)}</span>'
    f'<p class="hm-exp-n">{num}<span class="hm-find-u"> {unit}</span></p><p class="hm-exp-k">{html.escape(cap)}</p>'
    f'<p class="hm-exp-s">{html.escape(text)}</p></div>'
    for c, t, chip, num, unit, cap, text in EXPECT) + "</div>", unsafe_allow_html=True)

# ------------------------------------------------------------------ 3. how it works (C-2): 3 steps, then A and B
STEPS = [("upload", "Upload", f"A CSV with one row per metre while on bottom, or the demo well F{NBH}4."),
         ("predict", "Predict", f"{texts.MODEL_NAME}, trained only on other wells, estimates ROP at every metre."),
         ("flag", "Check", f"Depths with inputs {texts.NAME_OUTSIDE.lower()} are flagged, so you know where to trust "
                           "it less.")]
arrow = f'<li class="hm-arrow" aria-hidden="true">{icon("arrow", 22)}</li>'
lgb = N["lgb"]
roll = N["roll"]
helped = N["helped"]
A_CAVEAT = (f"<b>On average it did not help:</b> {f2(lgb['zero_shot'])} → {f2(lgb['adapted'])} m/h, better in "
            f"{helped['n']} of {helped['of']} groups.")
B_LINE = (f"Shifts the model by its error over the {W:g} m just drilled" +
          (f": {f2(roll['rolling'])} m/h." if roll else "."))
B_CAVEAT = ("<b>The gain comes from the measured ROP:</b> a trailing mean of it does as well" +
            (f" ({f2(roll['trailing'])} m/h)." if roll else "."))
st.markdown('<h2 class="hm-h2">How it works</h2>', unsafe_allow_html=True)
st.markdown(
    '<div class="hm-how"><ol class="hm-flow">' + arrow.join(
        f'<li class="hm-step" style="--c:{ACC}"><span class="hm-ico">{icon(ic, 24)}</span>'
        f'<p class="hm-step-n">STEP {i}</p><p class="hm-step-t">{t}</p><p class="hm-step-d">{d}</p></li>'
        for i, (ic, t, d) in enumerate(STEPS, 1)) + "</ol>"
    '<p class="hm-divider"><span>Optional · correct the model with ROP already measured in this well</span></p>'
    '<div class="hm-ab">'
    f'<div class="hm-abox a"><p class="hm-abox-t"><span class="hm-badge">A</span>Calibrate once</p>'
    f'<p class="hm-chips"><span class="hm-chip">uses the first {K:g} m</span><span class="hm-chip plain">fitted one '
    f'time</span></p><p class="hm-abox-d">Fits one correction on the first {K:g} m and applies it below.</p>'
    f'<p class="hm-abox-c bad">{A_CAVEAT}</p></div>'
    f'<div class="hm-abox b"><p class="hm-abox-t"><span class="hm-badge">B</span>Track while drilling'
    f'<span class="hm-later">Added later</span></p>'
    f'<p class="hm-chips"><span class="hm-chip">uses the last {W:g} m</span><span class="hm-chip plain">updated every '
    f'metre</span></p><p class="hm-abox-d">{html.escape(B_LINE)}</p><p class="hm-abox-c">{B_CAVEAT}</p></div>'
    '</div>'
    f'<p class="hm-ab-note">A and B are <b>two separate methods</b>: B does not use the {K:g} m correction from A.</p>'
    '</div>', unsafe_allow_html=True)

# ------------------------------------------------------------------ 4. what you can do
# Each card shows its page's sidebar icon (ui.common.PAGE_ICONS)
NAV = [("predict_well", texts.PAGE_PREDICT, "Predict a full well, depth by depth, with reliability flags.",
        "app_pages/predict_well.py"),
       ("single_point", "Single point", "Test one set of drilling settings and see why the model predicts it.",
        "app_pages/single_point.py"),
       ("replay", "Replay", "Watch a recorded well drill, metre by metre, with A or B.", "app_pages/replay.py"),
       ("model_limitations", "Model & limitations", "How it was built and tested, and where it is weaker.",
        "app_pages/model_limitations.py")]
st.markdown('<h2 class="hm-h2">What you can do</h2>', unsafe_allow_html=True)
with st.container(key="hm_nav"):
    for i, (col, (ic, title, text, target)) in enumerate(zip(st.columns(len(NAV), gap="medium"), NAV)):
        with col:
            with st.container(key=f"hm_nav_{i}"):
                st.markdown(f'<span class="hm-nav-ico">{common.page_icon(ic, 24)}</span><p class="hm-nav-t">{title}</p>'
                            f'<p class="hm-nav-d">{text}</p>', unsafe_allow_html=True)
                st.page_link(target, label="Open →", help=f"Open {title}")

# ------------------------------------------------------------------ 5. recent runs (SQLite log, all sessions)
try:  # no database file yet = no runs; do not create one just by opening Home
    runs = common.read_history() if Path(history.DB_PATH).exists() else []
except Exception:  # noqa: BLE001 - an unreadable history database must not break Home
    runs = None
if runs is None:
    runs_text = "The history could not be read just now."
elif not runs:
    runs_text = None  # the empty state below
else:
    last = max(r["timestamp_utc"] for r in runs)
    when = history.local_time(last, getattr(st.context, "timezone", None),
                              getattr(st.context, "timezone_offset", None))
    runs_text = (f'<b>{len(runs)}</b> saved run{"s" if len(runs) != 1 else ""} · last run <b>{when}</b>')
with st.container(key="hm_runs"):
    c1, c2 = st.columns([4, 1.3], vertical_alignment="center")
    if runs == []:  # empty state (no saved runs), with the logbook drawing and the demo button
        head, rest = page_art.EMPTY_RUNS.split(". ", 1)
        c1.markdown(f'<div class="hm-runs hm-runs-empty">{page_art.logbook("pa-logbook-s")}<div>'
                    f'<p class="hm-runs-t">{head}</p><p class="hm-runs-d">{rest}</p></div></div>',
                    unsafe_allow_html=True)
        with c2:
            with st.container(key="hm_empty_go"):
                if st.button(f"{texts.PAGE_PREDICT} →", type="primary", key="hm_empty_predict",  # X-6
                             width="stretch", on_click=open_predict,
                             help=f"Opens {texts.PAGE_PREDICT} at step 1: upload a well or choose the demo well there."):
                    st.switch_page("app_pages/predict_well.py")
    else:
        c1.markdown(f'<div class="hm-runs"><span class="hm-ico">{common.page_icon("history", 24)}</span><div>'
                    f'<p class="hm-runs-t">Your recent runs</p><p class="hm-runs-d">{runs_text}</p></div></div>',
                    unsafe_allow_html=True)
        with c2:
            with st.container(key="hm_runs_go"):
                if st.button("Open History →", key="hm_history", width="stretch"):
                    st.switch_page("app_pages/history.py")
