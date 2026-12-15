"""Predict well. Guided layout
: 1 Data (source cards, mapping and units for an upload, the accepted / rejected / filled
pills) -> 2 Results (summary, "Which prediction was closest?", "How reliable is this well?") -> 3 Explore the well
(one toolbar, the track view, "How to read this chart") -> 4 Explain one depth (input effects at one depth, then the
one calibration card) -> 5 Download (3 export cards).
All computation through ui.common caches -> core.pipeline.

Hero with a step indicator; the source radio drawn as two
cards; check-data chips; a headline sentence over the summary; the three error tiles drawn as a bar comparison, the
reliability and calibration tiles as cards; the input tracks behind a toggle; long texts in expanders. Every number
comes from the run / package / snapshot values; nothing is typed in."""
import functools
import html
import time
from collections import Counter

import numpy as np
import pandas as pd
import streamlit as st

from core import charts, features, history_view, pipeline, texts, timing, validation
from core.constants import K_M, SHOWN_PCT, WINDOW_M
from ui import chart_guide, common, page_art, predict_style as ps

_T_PAGE = time.perf_counter()  # console timing of a full page run (core.timing)
with timing.step("page: model package (cache)"):
    pkg = common.package()
NBH = texts.NBH
f2, f3 = common.f2, common.f3
snap = pkg.snapshot
st.html(ps.CSS)  # sent on its own: st.html drops a <style> mixed with markup
st.html(page_art.CSS)  # the page illustration in the header

STEPS = ["Data", "Results", "Explore", "Explain", "Download"]
SHAP_LABEL = "Show input effects (SHAP)"  # section 3 toggle
with st.container(key="pw_hero"):  # header card: text | illustration (ui/page_art.py)
    with st.container(key="pa_text"):
        st.title(texts.PAGE_PREDICT)  # C-1
        st.markdown(f'<p class="pw-lead">Load one well and see the predicted ROP at every depth from the '
                    f'{texts.MODEL_NAME} model, with reliability flags.</p>', unsafe_allow_html=True)
        _steps_slot = st.empty()
    with st.container(key="pa_art"):
        page_art.hero_art("predict_well")  # calibration (first 150 m, once) vs rolling (last 30 m, every metre)


def show_steps(cur):
    """Step indicator in the hero: steps before cur are done, cur is highlighted. each
    arrow is inside the item of the step it leads to (never alone at the end of a line); ui/predict_style.py keeps
    the five on one line at 1366 px and hides the arrows where the steps must wrap."""
    items = []
    for i, name in enumerate(STEPS, 1):
        cls = "done" if i < cur else ("cur" if i == cur else "todo")
        mark = "✓" if i < cur else str(i)
        cur_attr = ' aria-current="step"' if i == cur else ""
        arrow = '<span class="arr" aria-hidden="true">→</span>' if i > 1 else ""
        items.append(f'<li>{arrow}<span class="chip {cls}"{cur_attr}><span class="n">{mark}</span>{name}</span></li>')
    _steps_slot.markdown('<ol class="pw-steps" aria-label="Steps">' + "".join(items) + "</ol>", unsafe_allow_html=True)


def info_line(text):
    st.markdown(f'<p class="pw-info">{ps.icon("info", 18)}<span>{html.escape(text)}</span></p>',
                unsafe_allow_html=True)


show_steps(1)

def template_line():
    """The template download and the input contract, as one line at the end of section 1."""
    with st.container(key="pw_tplrow", horizontal=True, vertical_alignment="center", gap="medium"):
        with st.container(key="pw_tpl", width="content"):
            st.download_button("Download template", common.template_bytes(),
                               help="Downloads an empty CSV with the expected column names and units.",
                               file_name="rop_input_template.csv", mime="text/csv", icon=":material/download:")
        info_line(texts.INPUT_CONTRACT)


# ---------------------------------------------------------------- 1  data: choose, map, check
common.section(1, "Data", "Pick the demo well or upload one well's drilling log (CSV); the check below shows which "
               "rows were accepted.")
SRC_UPLOAD, SRC_DEMO = "Upload a CSV", f"Try the demo well F{NBH}4"
_src = st.session_state.pop("pw_source", None)  # set by other pages that open a source directly
if _src == "demo":
    st.session_state["pw_src_radio"] = SRC_DEMO
elif _src == "upload":
    st.session_state["pw_src_radio"] = SRC_UPLOAD
with st.container(key="pw_src"):
    source = st.radio("Source", [SRC_UPLOAD, SRC_DEMO], key="pw_src_radio",
                      captions=["One well's drilling log, one row per depth.",
                                f"Held{NBH}out test well, unseen by the model"])
is_demo = source == SRC_DEMO
data_bytes, file_name = None, None
if is_demo:
    data_bytes, file_name = common.demo_bytes(), "f4_demo.csv"
else:
    with common.card():
        st.markdown(f'<p class="pw-card-t">{ps.icon("upload", 20)} Upload a CSV</p>', unsafe_allow_html=True)
        up = st.file_uploader("Well depth log (CSV)", type=["csv"], key="pw_upload",
                              help="One file = one wellbore. Template: rop_input_template.csv")
        if up is not None:
            data_bytes, file_name = up.getvalue(), up.name

if data_bytes is None:  # empty state
    with common.card():
        st.markdown("**No file yet.** Upload one well's CSV above, download the template, or choose "
                    f"\"{SRC_DEMO}\". The results appear here once a file is loaded.")
    template_line()
    st.stop()

md5 = common.file_md5(data_bytes)
_read_slot = st.empty()  # the skeleton of the column matching while a large file is read
try:
    with (common.skeleton("card", _read_slot, label="Reading the file…", height=1232, lines=9),
          timing.step("page: read file (cache)")):
        raw = common.cached_read(md5, data_bytes)  # read once per file content
except Exception as e:  # noqa: BLE001 - any parse error is shown to the user, never a traceback
    st.error(f"Error: the file could not be read as CSV ({type(e).__name__}). Use the template "
             "rop_input_template.csv.", icon=":material/error:")
    st.stop()

# mapping and units (upload only; the demo file already uses the template columns), still section 1
cols = list(raw.columns)
# C-5: small grey text under the input name on the left (not above the range text of the Status column)
REQ_TEXT = {c: "required" for c in features.REQUIRED_COLUMNS}
REQ_TEXT["torque"] = "required, filled when empty"
for c in features.OPTIONAL:
    REQ_TEXT[c] = "optional, filled when empty"
REQ_TEXT["rop"] = "optional, needed for calibration and errors"
G5 = validation.valid_ranges(pkg.app_features)

mapping, units = {}, {}
if is_demo:
    mapping = {c: c for c in validation.TEMPLATE_COLUMNS}
    units = dict(validation.DEFAULT_UNITS)
else:
    st.markdown('<p class="pw-sub">Match your file\'s columns to the model inputs and choose the units</p>',
                unsafe_allow_html=True)
    summary_slot = st.empty()  # X-2: one line above the table, filled once every row's status is known
    statuses = {}
    left, right = st.columns([3, 1])
    with left:
        with common.card():
            h = st.columns([3, 3, 2, 3])
            for col_, txt in zip(h, ["Model input", "File column", "Source unit", "Status"]):
                col_.markdown(f"**{txt}**")
            for c in validation.TEMPLATE_COLUMNS:
                r = st.columns([3, 3, 2, 3], vertical_alignment="center")
                r[0].markdown(f'{html.escape(texts.LABELS[c])} ({html.escape(texts.UNITS[c])})'
                              f'<span class="pw-req">{REQ_TEXT[c]}</span>', unsafe_allow_html=True)  # C-5
                opts = [common.NOT_MAPPED] + cols
                default = opts.index(c) if c in cols else 0
                sel = r[1].selectbox(f"File column for {texts.LABELS[c]}", opts, index=default,
                                     key=f"pw_map_{c}_{md5}", label_visibility="collapsed")
                uopts = list(validation.UNIT_OPTIONS[c])
                u = r[2].selectbox(f"Unit for {texts.LABELS[c]}", uopts, key=f"pw_unit_{c}_{md5}",
                                   label_visibility="collapsed", disabled=len(uopts) == 1)
                mapping[c] = None if sel == common.NOT_MAPPED else sel
                units[c] = u
                with r[3]:  # an unmapped required column is marked in red
                    if c in features.REQUIRED_COLUMNS and mapping[c] is None:
                        common.msg("err", "✕ Required column not mapped")
                    elif mapping[c] is not None:  # X-2: row check of the file, in the chosen unit
                        statuses[c] = common.cached_col_status(md5, mapping[c], c, u, raw, G5, pkg.ranges)
                        st.markdown(common.map_status(statuses[c]), unsafe_allow_html=True)
                    rh = common.range_hint(c, G5, pkg.ranges)  # Valid / Typical, in the model's units
                    if rh:  # X-2: a smaller line under the row status
                        st.markdown(f'<p class="pw-mrange">{html.escape(rh)}</p>', unsafe_allow_html=True)
    summary_slot.markdown(common.map_summary({c: s for c, s in statuses.items() if c in pkg.ranges}),
                          unsafe_allow_html=True, help=texts.TERM_HELP["out"])
    missing = [c for c in features.REQUIRED_COLUMNS if mapping.get(c) is None]
    common.field_styles({f"pw_map_{c}_{md5}": "err" for c in missing})
    with right:
        with common.card():
            st.markdown("**Units**")
            st.caption("Only the conversions listed in each select box are offered (e.g. psi → kPa, "
                       "ppg → g/cm3, kN → t). Convert other units before uploading.")
            st.markdown("**Ranges**", help=texts.RANGE_VALID_HELP + " " + texts.RANGE_TYPICAL_HELP)
            st.caption("Valid = physically possible; a row outside it is rejected (red). Typical = seen in training; "
                       "outside it the row is kept but less reliable. Shown in the model's units, after conversion.")
            st.caption("Required columns must be mapped before the run is enabled.")
        run_clicked = st.button("Run prediction", type="primary", icon=":material/play_arrow:", width="stretch",
                                disabled=bool(missing), key="pw_run",
                                help="Checks every row and runs the model on all accepted rows, using the "
                                     "column mapping and units on the left.")
        if missing:
            common.msg("err", "✕ Map the required columns first: <b>"
                       + html.escape(", ".join(texts.LABELS[c] for c in missing)) + "</b>")
    if run_clicked:
        st.session_state["pw_run_key"] = (md5, tuple(sorted(mapping.items())), tuple(sorted(units.items())))
        st.session_state["pw_scroll"] = True  # C-6: scroll to the results once they are drawn
    if st.session_state.get("pw_run_key", (None,))[0] != md5 or st.session_state["pw_run_key"][1:] != (
            tuple(sorted(mapping.items())), tuple(sorted(units.items()))):
        st.info("Map the columns and press Run prediction.", icon=":material/info:")
        template_line()
        st.stop()

frame = pipeline.apply_mapping(raw, mapping)
map_t = tuple(sorted(mapping.items()))
units_t = tuple(sorted((k, v) for k, v in units.items() if mapping.get(k)))

# binning offer: only when spacing < 1 m or repeated depths
depth_num = pd.to_numeric(frame["depth_m"], errors="coerce").dropna() if "depth_m" in frame else pd.Series([])
sp = validation.median_spacing(depth_num) if len(depth_num) > 1 else None
needs_bin = (sp is not None and sp < 1.0) or depth_num.duplicated().any()
bin_key = f"pw_bin_{md5}"
if needs_bin:
    b1, b2 = st.columns([3, 2], vertical_alignment="center")
    b1.info("Depth spacing below 1 m or repeated depths detected.", icon=":material/info:")
    if b2.button(texts.BIN_BUTTON, key=f"pw_binbtn_{md5}", help=texts.BIN_HELP):
        st.session_state[bin_key] = True
    st.caption(texts.BIN_INCLINATION_NOTE)
bin_1m = bool(st.session_state.get(bin_key, False))
key = (md5, map_t)

# With the prediction, the TreeSHAP values of a well of up to SHAP_WITH_RUN rows (F-4, 957 rows: about 0.6 s, once per
# file, then cached), so "Show input effects (SHAP)" only shows them in the browser; a longer well gets them the first
# time the toggle is switched on (_explore)
SHAP_WITH_RUN = 2000
# While a prediction runs (more than 0.25 s), the skeleton of everything it draws below, in place: the checks, section 2
# and the chart card with its first track view (all toggles off; ui/skeleton.py RESULTS)
_preset = (st.session_state.get("pw_preset") or "Standard").lower()
_geo = common.track_geometry(None, _preset, common.fit_for("pw_width", _preset, False), inputs=False)
# C-6 loading state: the app's skeleton loader (no st.spinner, UT-89) with the report's text "Running prediction…"
with (common.skeleton("results", st.empty(), label=f"Running prediction… ({texts.count(len(frame), 'row')})",
                      demo=is_demo, **_geo),
      timing.step("page: prediction + calibration + flags (cache)")):
    run = common.cached_run(key, units_t, bin_1m, frame)
    if run.ok and len(run.result) <= SHAP_WITH_RUN:
        common.contrib_for(key, units_t, bin_1m, run)
v = run.validation
if not is_demo and run.ok:  # offered on Replay (a validated well from this session)
    st.session_state["pw_last"] = dict(key=key, units_t=units_t, bin_1m=bin_1m, frame=frame, file_name=file_name)

# validation summary / rejected rows
for m in v.blocking:
    st.error(f"Error: {m}", icon=":material/error:")
n_rej = len({r.row for r in v.rejected})
def _rej_view(df):
    """Rejected rows with a red ✕ and the reason in red (the CSV download stays plain).
    A short "Problem" (reason + valid range) instead of the full message, and fixed widths, so the table
    fits at 1366 px; the full message is in the CSV."""
    view = df[["row", "depth", "column", "value", "problem"]].copy()
    view.insert(0, " ", "✕")
    return view.style.map(lambda _: f"color: {common.UI['error']}", subset=[" ", "problem"])


REJ_CFG = {" ": st.column_config.TextColumn(" ", width=32),
           "row": st.column_config.NumberColumn("Row", width=56, format="%d"),
           "depth": st.column_config.TextColumn("Depth (m)", width=80),
           "column": st.column_config.TextColumn("Column", width=150),
           "value": st.column_config.TextColumn("Value", width=96),
           "problem": st.column_config.TextColumn("Problem", width=420,
                                                  help="Why the row was rejected; the full message is in the CSV")}


def _rej_csv(rej):  # the plain CSV keeps the full message, not the short "Problem"
    return rej.drop(columns="problem").to_csv(index=False).encode("utf-8")


def _problem(r):
    if r.reason == texts.REASON_RANGE and r.column in G5:
        return f"{r.reason} ({common.valid_text(r.column, G5)})"
    return r.reason


if v.rejected:
    rej = pd.DataFrame([dict(row=r.row, depth=r.depth, column=texts.LABELS.get(r.column, r.column), value=r.value,
                             message=r.message, problem=_problem(r)) for r in v.rejected])
if not run.ok:
    if v.rejected:
        with st.expander(f"Rejected rows ({n_rej})", expanded=True):
            st.dataframe(_rej_view(rej), hide_index=True, column_config=REJ_CFG)
            st.download_button("Download rejected rows", _rej_csv(rej),
                               file_name="rejected_rows.csv", icon=":material/download:",
                               help="Saves the rejected rows with the reason for each as a CSV file.")
    if v.offer_binning and not needs_bin:
        st.button(texts.BIN_BUTTON, key="pw_binbtn_dup", help=texts.BIN_HELP,
                  on_click=lambda: st.session_state.update({bin_key: True}))
    st.stop()

show_steps(2)
filled_cols = [c for c, n in run.n_filled_by_col.items() if n]
n_filled_vals = sum(run.n_filled_by_col[c] for c in filled_cols)
n_ok = len(run.result)
chips = [("ok", f"✓ {texts.count(n_ok, 'row')} accepted" if n_ok == v.rows_total
          else f"✓ {n_ok} of {texts.count(v.rows_total, 'row')} accepted"),
         ("err" if n_rej else "", f"✕ {n_rej} rejected" if n_rej else "0 rejected")]
if n_filled_vals:
    detail = (texts.feature_name(filled_cols[0]).lower() if len(filled_cols) == 1 else
              ", ".join(f"{run.n_filled_by_col[c]} {texts.feature_name(c).lower()}" for c in filled_cols))
    chips.append(("fill", f"{texts.count(n_filled_vals, 'value')} filled ({detail})"))  # neutral grey (a fact, not a warning)
if v.binned:
    chips.append(("", f"Binned to 1 m: {texts.count(v.rows_before_binning, 'row')} → {texts.count(n_ok, 'bin')}"))
with st.container(key="pwc_check"):
    st.markdown('<div class="pw-chips" role="status">' + "".join(
        f'<span class="pw-chip {c}">{html.escape(t)}</span>' for c, t in chips) + "</div>", unsafe_allow_html=True)
    for n in v.notices:
        st.caption(n)
    for w in v.warnings:
        st.warning(f"Warning: {w}", icon=":material/warning:")
    if v.rejected:
        with st.expander(f"Show rejected rows ({n_rej})"):
            st.dataframe(_rej_view(rej), hide_index=True, column_config=REJ_CFG)
            st.download_button("Download rejected rows", _rej_csv(rej),
                               file_name="rejected_rows.csv", icon=":material/download:",
                               help="Saves the rejected rows with the reason for each as a CSV file.")
# C-9: no "Details for test well F-4" here; the same facts are on Model & limitations
template_line()

a = run.adapt
K = pkg.K

# ---------------------------------------------------------------- 2  results
common.anchor("results")  # C-6: the Run button scrolls here once
if st.session_state.pop("pw_scroll", False):
    common.scroll_to("results", key=f"pw_scroll_{md5}")
    st.toast("Prediction ready", icon=":material/check_circle:")
common.section(2, "Results", f"How far each prediction was from the actual ROP below the first {K:g} m, and how "
               "much of the well lies outside the typical range.")
k = pipeline.kpis(run)
mae = {s: k[s]["MAE"] for s in pipeline.BEST_ORDER if s in k}
n_rej, n_acc = pipeline.n_rejected(run), len(run.result)  # X-5: rows rejected as Not valid; accepted depths


def headline(accepted=None, rejected=0):
    """The bold summary sentence: core.history_view.headline on this run's errors, so Predict well and History use
    one rule (X-5: with the accepted depths and the rejected rows when rows were rejected)."""
    return history_view.headline(mae.get("zero_shot"), mae.get("adapted"), mae.get("early_mean"), a.used,
                                 a.has_actual, k["pct_inside"], K, rl=mae.get("rolling"), tm=mae.get("trailing_mean"),
                                 accepted=accepted, rejected=rejected)


with st.container(key="pwc_head"):
    st.markdown(f'<p class="pw-eyebrow">Summary</p><p class="pw-headline">{common.headline_html(headline(n_acc, n_rej), n_rej)}</p>'
                f'<p class="pw-summary">{common.headline_html(" ".join(pipeline.run_summary(run, k, K)), n_rej)}</p>',
                unsafe_allow_html=True)

errors, quality = common.well_kpis(run, k)
r1, r2 = st.columns([3, 2], gap="medium")
with r1:
    with st.container(key="pwc_err"):
        if not a.has_actual:  # one info card instead of three empty "–" rows
            st.markdown(f'<p class="pw-card-t">{ps.icon("info", 20, ps.NAVY)} No accuracy check for this file</p>'
                        '<p class="pw-note">Add an actual ROP column to compare the model, calibration and '
                        'baseline.</p>', unsafe_allow_html=True)
        else:
            st.markdown(f'<p class="pw-eyebrow">Model: {texts.MODEL_NAME}</p>'  # C-7
                        '<p class="pw-card-t">Which prediction was closest?</p>', unsafe_allow_html=True)
            vals = {i: mae.get(s) for i, s in enumerate(pipeline.BEST_ORDER[:len(errors)])}
            if not a.used:
                vals[1] = None
            known = {i: x for i, x in vals.items() if x is not None and errors[i][1] != "–"}
            best = min(known, key=known.get) if len(known) > 1 else None
            vmax = max(known.values()) if known else 1.0
            rules = []
            for i, (label, value, _caption, helptext) in enumerate(errors):
                suffix = "_best" if i == best else ("_na" if i not in known else "")
                kname = f"pwerr_{i}{suffix}"
                rules.append(f".st-key-{kname} {{ --w: {100 * known.get(i, 0) / vmax:.1f}%; }}")
                with st.container(key=kname):
                    st.metric(label, value, help=helptext)
            st.html("<style>" + "\n".join(rules) + "</style>")
            if known:
                note = f"Average error below the first {K:g} m, {texts.count(k['n_eval'], 'depth')}. Lower is better."
            else:
                note = errors[0][2][:1].upper() + errors[0][2][1:] + "."
            missing_cal = [errors[i][2] for i in range(3) if i not in known and errors[i][1] == "–" and known]
            if missing_cal:
                note += f" Calibrated: {missing_cal[0]}."
            st.markdown(f'<p class="pw-note">{html.escape(note)}</p>', unsafe_allow_html=True)
            if "rolling" in mae and "trailing_mean" in mae:  # both tiles shown -> the honest caveat
                st.markdown(f'<p class="pw-note pw-caveat">{html.escape(texts.ROLLING_HONEST)}</p>',
                            unsafe_allow_html=True)
with r2:
    with st.container(key="pwc_rel"):
        st.markdown('<p class="pw-card-t">How reliable is this well?</p>', unsafe_allow_html=True)
        pin = float(k["pct_inside"])
        with st.container(key="pw_inside"):
            st.metric(quality[0][0], quality[0][1], help=quality[0][3])
        # X-5: what the percentage is of, and the rows that were not predicted at all
        st.markdown(f'<p class="pw-relof">{html.escape(texts.accepted_depths(n_acc))}</p>', unsafe_allow_html=True)
        out_pct = 100.0 - pin
        st.markdown(
            f'<div class="pw-rel" role="img" aria-label="{common.f1(pin)} % of depths inside the typical range, '
            f'{common.f1(out_pct)} % outside"><span class="in" style="width:{pin:.2f}%"></span>'
            f'<span class="out" style="width:{out_pct:.2f}%"></span></div>'
            f'<p class="pw-rel-leg"><span><span class="sw in"></span>{common.f1(pin)} % inside the typical range'
            f'</span><span><span class="sw out"></span>{common.f1(out_pct)} % outside</span></p>',
            unsafe_allow_html=True)
        if n_rej:
            st.markdown(common.rejected_box(n_rej), unsafe_allow_html=True)
        if out_pct >= SHOWN_PCT:
            st.markdown('<p class="pw-note" style="color:#17233D">Treat predictions on hatched (outside) depths with caution.'
                        '</p>', unsafe_allow_html=True)
        with st.container(key="pw_filled"):
            st.metric(quality[1][0], quality[1][1], help=quality[1][3])

# history: one row per successful run (FR-6)
hist_key = ("pw", md5, map_t, units_t, bin_1m)
written = st.session_state.setdefault("history_written", set())
if hist_key not in written:
    rec = pipeline.history_record(run, pkg, common.session_id(), "demo_f4" if is_demo else "csv",
                                  file_name=file_name, file_md5=md5, units=None if is_demo else dict(units_t), k=k)
    common.write_history(rec)
    written.add(hist_key)

# ---------------------------------------------------------------- 4 + 5  explore the well, why this prediction
# Sections 4 and 5 are one fragment, so the chart controls (track width, inputs, why, reset zoom) and a click on the
# chart rerun only these two sections, not the page (no re-read, re-check or re-run of the well; sections 1-3 and 6 stay
# as they are). The per-depth panel of section 5 is a fragment inside it, so typing a depth reruns only that panel (the
# chart is not sent again). The download buttons of section 6 build their file only when clicked.
# The three toggles of section 3 never reach the server (common.view_switch). Each track view asked for (one per toggle
# state, built once) stays in the page and the browser shows one by CSS (ui/predict_style.py SWITCH_CSS), with the parts
# that go with it: the input effects in sections 3 and 4, the rolling caveat and the download buttons of that state.
# This fragment runs only to build a new view, for the track width, a zoom reset or a picked depth; the run,
# calibration, rolling / trailing mean and history are not touched by it. rl_ok: the well has the rolling recalibration
# and trailing mean to show (else that toggle is disabled)
rl_ok = bool(run.adapt.has_actual and "rolling" in run.result and run.result["rolling"].notna().any()
             and "trailing_mean" in run.result and run.result["trailing_mean"].notna().any())


@st.fragment
def why_panel(pick_key):
    """Section 4 "Explain one depth" (UAT C-13, C-14): works on its own, with no switch - the TreeSHAP values of this
    well are computed when first needed (common.contrib_for, cached per file). The depth comes from the box, a click
    on the chart, or the quick buttons "Largest error" / "First Out depth"; then a sentence built from the numbers,
    the waterfall (model average -> one step per input -> the LightGBM prediction -> + calibration -> actual ROP) and
    three cards (LightGBM, A · Calibrated with its formula, Actual)."""
    contrib, _top = common.contrib_for(key, units_t, bin_1m, run)
    with common.card("pw_why"):
        _why_depth(pick_key, contrib)


def _jump(pick_key, depth):
    st.session_state[pick_key] = depth


def _why_depth(pick_key, contrib):
    depths = run.result["depth_m"].to_numpy(float)
    y = run.result["rop"].to_numpy(float)
    zs = run.zero_shot
    picked = st.session_state.get(pick_key)
    default = picked if picked is not None else float(depths[a.eval][0] if a.eval.any() else depths[0])
    scored = a.eval & ~np.isnan(y)
    big = float(depths[np.flatnonzero(scored)[np.argmax(np.abs(y - zs)[scored])]]) if scored.any() else None
    out_i = np.flatnonzero(~run.flags["inside_training_range"].to_numpy(bool))
    first_out = float(depths[out_i[0]]) if len(out_i) else None
    with st.container(key="pw_why_pick", horizontal=True, vertical_alignment="bottom", gap="small"):
        with st.container(width=140):
            # text input, not st.number_input: number inputs format digits with the browser locale
            txt = st.text_input("Depth (m)", value=f"{default:.0f}", key=f"pw_why_depth_{md5}_{picked}",
                                autocomplete="off", help="Type a depth in m, or click a depth on the chart.")
        st.markdown('<p class="pw-jump">or jump to:</p>', unsafe_allow_html=True)
        if big is not None:
            st.button("Largest error", key="pw_jump_err", on_click=_jump, args=(pick_key, big),
                      help=f"The scored depth where the {texts.NAME_ZS} prediction was furthest from the actual ROP.")
        if first_out is not None:  # hidden when no depth is outside the typical range
            st.button("First \u201cOut\u201d depth", key="pw_jump_out", on_click=_jump, args=(pick_key, first_out),
                      help="The first depth with an input outside the typical range. " + texts.TERM_HELP["out"])
        st.markdown('<p class="pw-jump">or click a depth on the chart</p>', unsafe_allow_html=True)
    try:
        d = float(txt.strip().replace(",", "."))
    except ValueError:
        d = default
        st.markdown(f"**✕ \"{html.escape(txt)}\" is not a number.** Showing {default:.0f} m.")
    if not (depths.min() <= d <= depths.max()):
        st.caption(f"Outside this well ({depths.min():.0f}–{depths.max():.0f} m); nearest depth shown.")
    i = int(np.argmin(np.abs(depths - d)))
    filled = run.flags["filled_inputs"].iloc[i]
    items, base = common.why_items(contrib.iloc[i], filled)
    row = run.result.iloc[i]
    model = float(row["zero_shot"])
    cal = float(row["adapted"]) if a.used and pd.notna(row.get("adapted")) else None
    act = None if pd.isna(y[i]) else float(y[i])
    # the sentence, built from the numbers shown below (C-14)
    named = [(it[2], it[1]) for it in items if it[2] is not None]
    down = min(named, key=lambda x: x[1]) if named and min(v for _, v in named) < 0 else None
    up = max(named, key=lambda x: x[1]) if named and max(v for _, v in named) > 0 else None
    span = lambda f, v, c: (f'<b style="color:{c}">{html.escape(texts.feature_name(f))}</b> '  # noqa: E731
                            f'{"pulled it down" if v < 0 else "pushed it up"} the most ({f"{v:+.2f}".replace("-", "−")})')
    s = f"At <b>{depths[i]:.0f} m</b> the model predicted <b>{f2(model)} m/h</b>."
    parts = ([span(*down, charts.WF_DOWN)] if down else []) + ([span(*up, charts.WF_UP)] if up else [])
    if parts:
        s += " " + " and ".join(parts) + "."
    if cal is not None:
        s += (f" Calibration {'lowered' if cal < model else 'raised' if cal > model else 'kept'} it "
              f"{'at' if cal == model else 'to'} <b>{f2(cal)} m/h</b>.")
    if act is not None:
        s += f" The actual ROP was <b>{f2(act)} m/h</b>."
    st.markdown(f'<p class="pw-why-s">{s}</p>', unsafe_allow_html=True)
    st.markdown(f'<div class="pw-wf-head"><p class="pw-card-t">From the average to this prediction</p>'
                f'<p class="pw-wf-key"><span><i style="background:{charts.WF_UP}"></i>+ pushes ROP up</span>'
                f'<span><i style="background:{charts.WF_DOWN}"></i>− pulls ROP down</span>'
                f'<span><i class="tick"></i>a result</span></p></div>', unsafe_allow_html=True)
    st.vega_lite_chart(charts.waterfall(base, [(it[0], it[1]) for it in items], model, cal, act,
                                        model_label=texts.NAME_ZS, cal_label="+ calibration"),
                       theme=None, width="stretch")
    off = (lambda v: f"off by {f2(abs(v - act))} m/h") if act is not None else (lambda v: "no actual ROP to compare")
    cards = [(texts.NAME_ZS, f2(model), off(model), "")]
    if cal is not None:
        better = "" if act is None else (" · closer" if abs(cal - act) < abs(model - act) else
                                         " · further" if abs(cal - act) > abs(model - act) else "")
        cards.append((f"{texts.NAME_CAL} ({f2(a.a)} + {f2(a.b)} × prediction)", f2(cal), off(cal) + better,
                      " sel" if better == " · closer" else ""))
    else:
        cards.append((texts.NAME_CAL, "–", a.status_text().split(": ", 1)[-1], ""))
    cards.append(("Actual ROP", f2(act) if act is not None else "–",
                  "measured on the rig" if act is not None else "not in the file", ""))
    st.markdown('<div class="pw-wf-cards">' + "".join(
        f'<div class="pw-wf-card{c}"><p class="k">{html.escape(k)}</p><p class="v">{v}'
        f'{"<small> m/h</small>" if v != "–" else ""}</p><p class="s">{html.escape(sub)}</p></div>'
        for k, v, sub, c in cards) + "</div>", unsafe_allow_html=True)
    st.caption("The bars explain the model, not drilling physics. Start = the model average (expected value).")


def _err_bars(rows):
    """This well's average errors as small bars: rows [(name, series key, MAE or None, bold)] (lower is better)."""
    vals = [v for _, _, v, _ in rows if v is not None]
    vmax = max(vals) if vals else 1.0
    out = []
    for name, s, v, bold in rows:
        w = 0 if v is None else 100 * v / vmax
        out.append(f'<div class="pw-ab-row{" b" if bold else ""}"><span class="n">{html.escape(name)}</span>'
                   f'<span class="bar"><i style="width:{w:.1f}%;background:{charts.ERROR_BAR[s]["fill"]}"></i></span>'
                   f'<span class="v">{"–" if v is None else f2(v)}</span></div>')
    return ('<p class="pw-ab-k">This well · average error (lower is better)</p><div class="pw-ab-bars">'
            + "".join(out) + "</div>")


def adjust_cards():
    """UAT C-15: "How the prediction is adjusted" - two cards side by side, A · Calibrate once and B · Track while
    drilling, each with: when it runs (badge), the formula in plain words, this well's error bars, one honest caveat
    in amber and a closed "Details for reviewers". a and b are shown once (in the formula). C-16: no fixed F-4
    numbers here (they are on Model & limitations). C-17: the inclination / mud density note is on the Limitations
    tab."""
    lo, hi = pkg.config["adaptation"]["b_clip"]
    c = pipeline.rolling_card(run, k, pkg)
    st.markdown('<p class="pw-sub">How the prediction is adjusted</p><p class="pw-sub-d">Two ways to correct the model '
                'with ROP already measured in this well.</p>', unsafe_allow_html=True)
    left, right = st.columns(2, gap="medium")
    with left, common.card("pw_calib"):
        st.markdown(f'<div class="pw-ab-top"><p class="pw-card-t">{texts.METHOD_A}</p><span class="pw-ab-badge a">Once, '
                    f'after the first {K:g} m</span></div>', unsafe_allow_html=True)
        if a.used:
            st.markdown(f'<div class="pw-ab-f"><p class="f">Calibrated = <b>{f2(a.a)}</b> + <b>{f2(a.b)}</b> × '
                        f'{texts.MODEL_NAME}</p><p class="d">The two numbers are fitted by comparing the model with the '
                        f'actual ROP of the first {K:g} m, then used for every deeper depth.</p></div>',
                        unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="pw-ab-f"><p class="f">Not calibrated</p><p class="d">'
                        f'{html.escape(a.status_text())}.</p></div>', unsafe_allow_html=True)
        if a.has_actual and k["n_eval"]:
            st.markdown(_err_bars([("LightGBM", "zero_shot", mae.get("zero_shot"), False),
                                   ("Calibrated", "adapted", mae.get("adapted"), True),
                                   ("Baseline", "early_mean", mae.get("early_mean"), False)]), unsafe_allow_html=True)
        st.markdown(f'<p class="pw-ab-cav"><span>{html.escape(texts.calibration_headline(snap, K))}'
                    '</span></p>', unsafe_allow_html=True)
        with st.expander("Details for reviewers", key="pw_calib_more"):
            if a.used:
                note = (f"Fitted on the first {K:g} m: {texts.count(a.n_early, 'depth')} with actual ROP, from "
                        f"{a.d0:.0f} m.")
                if a.rule == "linear":
                    note += f" b is limited to {lo:g}–{hi:g}" + (f" (fitted value {f3(a.b_unclipped)})." if a.b_clipped
                                                                 else ".")
                else:
                    st_ = a.status_text().split(": ", 1)[-1]
                    note += " " + st_[:1].upper() + st_[1:] + "."
                st.caption(note)
            else:
                st.caption(f"A calibration needs at least 5 early depths with actual ROP in the first {K_M:g} m (10 "
                           "for a slope).")
            st.caption(texts.CALIB_HELP)
    with right, common.card("pw_rolling"):
        w = WINDOW_M if c is None else c["window"]
        st.markdown(f'<div class="pw-ab-top"><p class="pw-card-t">{texts.METHOD_B}</p><span class="pw-ab-badge b">Every '
                    'metre while drilling</span></div>'
                    f'<div class="pw-ab-f"><p class="f">Rolling = {texts.MODEL_NAME} + its error over the last <b>{w:g} m'
                    f'</b></p><p class="d">At each depth the model is shifted by its average error over the {w:g} m '
                    'already drilled above. Nothing below the bit is used.</p></div>', unsafe_allow_html=True)
        if c is None:
            st.markdown('<p class="pw-note">Needs actual ROP in the file.</p>', unsafe_allow_html=True)
        else:
            if c["rolling"] is not None and c["trailing"] is not None:
                st.markdown(_err_bars([("LightGBM", "zero_shot", c["model"]["MAE"], False),
                                       ("Rolling", "rolling", c["rolling"]["MAE"], True),
                                       ("Trailing mean", "trailing_mean", c["trailing"]["MAE"], False)]),
                            unsafe_allow_html=True)
            else:
                st.markdown(f'<p class="pw-note">{html.escape(texts.ADAPT_STATUS["no_eval"])}.</p>',
                            unsafe_allow_html=True)
        st.markdown(f'<p class="pw-ab-cav"><span>{html.escape(texts.ROLLING_HONEST)}'
                    '</span></p>', unsafe_allow_html=True)
        with st.expander("Details for reviewers", key="pw_roll_more"):
            st.caption(f"Rolling(d) = max(Model(d) + mean(actual − Model), 0) over the drilled depths with actual "
                       f"ROP in [d − {w:g} m, d); trailing mean(d) = mean(actual) over the same depths, without the "
                       "model. Only depths above d are used, so there is no look-ahead.")
            if c is not None:
                if c["rolling"] is not None and c["trailing"] is not None:
                    st.caption(f"This well: rolling R² {c['rolling']['R2']:.2f}, trailing mean R² "
                               f"{c['trailing']['R2']:.2f}, on the same {c['n_eval']} scored depths.")
                st.caption(f"Where fewer than {c['min_rows']} drilled depths lie in the window, both fall back to the "
                           f"model prediction (this well: {c['n_fallback']} of {c['n_eval']} scored depths).")
                lowo = " / ".join(f"{float(x):.2f}" for x in c["lowo"].values())
                st.caption(f"The window was chosen from {', '.join(c['lowo'].keys())} m in the inner loop of each "
                           f"outer fold of the nested validation; all 8 folds chose {w:g} m (macro MAE of the final "
                           f"leave-one-well-group-out run: {lowo} m/h). Source: results_v3/modelling/rolling/.")
            st.caption(f"{texts.ADDED_LATER}: the main results do not use it.")
    if a.has_actual and k["n_eval"]:
        st.caption(f"Errors on the same {texts.count(k['n_eval'], 'scored depth')}.")


def shap_effects(contrib, top):
    """With the SHAP views only (CSS): the input effect track's title and notes and the average effect size per top
    input (mean |TreeSHAP value| over the scored depths; all depths when the well has none), under the chart. The
    old "How to read this chart" expander is replaced by the guide above the chart (UAT C-10, ui/chart_guide.py)."""
    if contrib is None:  # kept once TreeSHAP is computed; shown with the SHAP views (CSS)
        return
    with st.container(key="pw_why_head"):
        h1, h2 = st.columns([3, 2], gap="medium")
        with h1:
            st.markdown(f'<p class="pw-why-title">{html.escape(charts.WHY_TITLE)}</p>', unsafe_allow_html=True)
            st.caption(charts.WHY_CAPTION)
            st.caption("Use **Show** and **Smooth (10 m average)** in the toolbar to change the input effect "
                       "track; the hover box always gives the value at the depth and the 10 m average.")
            st.caption(texts.WHY_TRACK_NOTE)
        with h2:
            st.markdown('<p class="pw-why-sub">Average effect size in this well (m/h)</p>', unsafe_allow_html=True)
            st.vega_lite_chart(common.avg_bars((key, units_t, bin_1m), run, contrib, top), theme=None,
                               width="stretch")  # built once per file
            st.caption("Mean size of each input's effect over the scored depths" if a.eval.any() else
                       "Mean size of each input's effect over all depths (this well has no scored depths)")


def out_finder(where, pick_key):
    """UAT C-56 (T3): one line above the chart, computed from this run - "N of M depths are outside the typical
    range" (its "?" names the inputs most often outside) - and a "Show them" button: each click opens the chart
    zoomed to the next span of Out depths (a Follow-the-bit window, charts.FOLLOW_SPAN_M) and picks its first depth
    for section 4; "Show whole well" goes back. Returns the zoom window, or None."""
    fl = run.flags
    inside = fl["inside_training_range"].to_numpy(bool)
    depth = run.result["depth_m"].to_numpy(float)
    n_out, n_all = int((~inside).sum()), len(inside)
    spans = charts.out_spans(inside, depth)
    i_key = f"pw_out_i_{md5}"
    i = st.session_state.get(i_key)
    with where, st.container(key="pw_outrow", horizontal=True, vertical_alignment="center", gap="small"):
        if not n_out:
            st.markdown(f'<p class="pw-outline">{ps.icon("info", 18, ps.NAVY)}<span>All {texts.count(n_all, "depth")} '
                        'are inside the typical range.</span></p>', unsafe_allow_html=True)
            return None
        most = Counter(f for fs in fl["outside_features"] for f in fs).most_common(3)
        tipt = html.escape("Most often outside: " + ", ".join(f"{texts.feature_name(f)} ({texts.count(c, 'depth')})"
                                                               for f, c in most) + ". " + texts.TERM_HELP["out"])
        now = ""
        if i is not None:
            lo_d, hi_d = spans[i]
            now = (f' <span class="pw-outnow">Showing span {i + 1} of {len(spans)}: '
                   f'{lo_d:.0f}{"–" + format(hi_d, ".0f") if hi_d > lo_d else ""} m</span>')
        st.markdown(f'<p class="pw-outline">{chart_guide.hatch_svg()}<span><b>{n_out} of {n_all}</b> depths are '
                    f'{texts.NAME_OUTSIDE.lower()}<span class="cg-q" tabindex="0" role="note" title="{tipt}" '
                    f'aria-label="{tipt}">?</span>{now}</span></p>', unsafe_allow_html=True)
        def step():  # before the rerun, so the line and the label show the new span at once
            j = 0 if st.session_state.get(i_key) is None else (st.session_state[i_key] + 1) % len(spans)
            st.session_state[i_key] = j
            st.session_state[pick_key] = spans[j][0]
        st.button("Show them" if i is None else "Next →", key="pw_out_next", type="secondary", on_click=step,
                  help=f"Opens the chart zoomed to {charts.FOLLOW_SPAN_M} m around the next span of depths outside "
                       "the typical range, and explains its first depth in section 4.")
        if i is not None:
            st.button("Show whole well", key="pw_out_all", type="tertiary",
                      on_click=lambda: st.session_state.pop(i_key, None))
    if i is None:
        return None
    return charts.follow_window(spans[i][0], float(depth.min()), float(depth.max()))


def _on_pick(chart_key, pick_key):
    """A click on a track view picks the depth for section 4 (stored once, so it is kept when a toggle
    shows another view)."""
    try:
        sel = st.session_state[chart_key]["selection"].get("pick")
        st.session_state[pick_key] = float(sel[0]["depth_m"]) if sel else None
    except Exception:  # noqa: BLE001 - selection payload is optional
        st.session_state[pick_key] = None


@st.fragment
def explore():
    with timing.step("page: section 4+5 (fragment run)"), st.container(key="pw_explore"):
        _explore()


def _explore():
    common.section(3, "Explore the well", "Hover for the values, drag up or down in the Overview strip to zoom in, "
                   "click the ROP track to pick a depth for section 4.")
    # One compact toolbar directly above the chart - Track width | Show all drilling inputs | Show input effects (SHAP)
    # | Reset zoom, and (once SHAP is on) the chart's own Show / Smooth controls as its second line; the toolbar and the
    # chart share one card (pwc_explore)
    explore_card = st.container(key="pwc_explore")
    with explore_card, st.container(key="pw_controls", horizontal=True, vertical_alignment="center", gap="medium"):
        with st.container(key="pw_tw", horizontal=True, vertical_alignment="center", gap="small", width="content"):
            st.markdown('<p class="pw-tb-l">Track width</p>', unsafe_allow_html=True)
            preset = st.segmented_control("Track width", ["Standard", "Wide"], default="Standard", key="pw_preset",
                                      label_visibility="collapsed",
                                      help="Track width. Standard: the usual track widths and height. Wide: wider "
                                           "and taller tracks where the page has room. Both always fit the page "
                                           "width (the tracks narrow on smaller screens).") or "Standard"
        # The three toggles are switched in the browser (common.view_switch): a click never reaches the server, so their
        # values here stay at the default; the page draws each state asked for, the browser shows one
        st.toggle("Show all drilling inputs", key="pw_inputs",
                  help="Adds the 8 input tracks (WOB, RPM, torque, flow, SPP, mud density, hook load, "
                       "inclination). Their values are always in the hover box.")
        # Rolling recalibration and trailing mean on the ROP track, both together, off by default
        with st.container(key="pw_rl_box", gap=None, width="content"):  # C-12: the switch and its caption
            st.toggle(texts.ROLLING_TOGGLE, key="pw_rolling", disabled=not rl_ok,
                      help=f"Adds two lines to the ROP track on the scored depths: {texts.NAME_ROLL} and the trailing "
                           f"mean of the measured ROP (both over the last {WINDOW_M:g} m drilled). They are always "
                           "shown together: the trailing mean shows how much of the rolling gain comes from the "
                           "measured ROP alone. " + texts.ROLLING_HONEST + " Needs actual ROP.")
            st.caption(texts.ROLLING_TOGGLE_CAPTION)
        st.toggle(SHAP_LABEL, key="pw_shap",  # off again for each file shown (common._SWITCH_JS)
                  help=texts.TERM_HELP["shap"] + " Adds the input effect track: the inputs that moved the "
                       f"{texts.MODEL_NAME} prediction most along the well.")  # C-4
        if st.button("Reset zoom", icon=":material/restart_alt:", type="tertiary",
                     help="Shows the whole well again after zooming."):
            st.session_state["pw_chart_n"] = st.session_state.get("pw_chart_n", 0) + 1
            st.session_state.pop(f"pw_pick_{md5}", None)  # a new chart has no picked depth
            st.session_state.pop(f"pw_out_i_{md5}", None)  # and is not stepping through the Out depths (C-56)
    with explore_card:  # the sensor sits inside the chart card, so it measures the width inside its padding
        common.column_fit("pw_width", preset.lower(), True)  # the track views fitted to the card (fit_for)
    # the toggle states ("irw": inputs, rolling, SHAP) whose view is in the page, for this file, units, binning, track
    # width, measured column width and zoom reset, in the order first asked for (a stable order, so a view already
    # in the browser is never drawn again). A new base draws the state last asked for (SHAP off for a new file) only
    # when that view is ready already: the browser may be showing another state (it does not tell the server about
    # a state it has drawn before), so a view is built only when the browser asks for it (common.view_switch)
    gen = st.session_state.get("pw_chart_n", 0)
    base = (key, units_t, bin_1m, preset.lower(), st.session_state.get("_pw_width_fit", -1), gen)
    views = st.session_state.get("pw_views")
    if not views or views["base"] != base:
        last = (views or {}).get("last", "000")
        if views and views["base"][0] != key:
            last = last[:2] + "0"  # the SHAP toggle starts off for each file
        ready = common.ready_view(key, units_t, bin_1m, preset.lower(), last[2] == "1", None,
                                  common.fit_for("pw_width", preset.lower(), last[2] == "1"),
                                  inputs=last[0] == "1", rolling=last[1] == "1") is not None
        # the first view of a session: the browser starts with the three toggles off ("000", the guess)
        views = st.session_state["pw_views"] = {"base": base, "built": [last] if ready or not views else [],
                                                "last": last}
    with explore_card:
        need = common.view_switch(md5, rl_ok, views["built"], common.file_md5(repr(base).encode())[:12])
    if need is not None:
        views["last"] = need
        if need not in views["built"]:
            views["built"].append(need)
    contrib, top = (common.contrib_for(key, units_t, bin_1m, run) if common.contrib_ready(key, units_t, bin_1m)
                    else (None, None))
    pick_key = f"pw_pick_{md5}"
    window = out_finder(explore_card, pick_key)  # C-56: the zoom window of "Show them", or None (whole well)
    with explore_card:  # C-10: one key row + the closed guide, then the chart straight after it
        st.html(chart_guide.CSS)
        st.markdown(chart_guide.guide_html(K, a.d0 + K if a.eval.any() else None, rl_ok), unsafe_allow_html=True)
    with explore_card, st.container(key="track_view"):  # scrolls sideways when the chart cannot fit
        for c in views["built"]:
            v_inputs, v_rolling, v_why = (ch == "1" for ch in c)
            v_fit = common.fit_for("pw_width", preset.lower(), v_why)
            box = st.container(key=f"pw_view_{c}")  # shown or hidden by the browser (ui/predict_style.py)
            # The view's skeleton first (same tracks and height), hidden once its chart is drawn
            geo = common.track_geometry(run, preset.lower(), v_fit, v_inputs, v_rolling and rl_ok, v_why, top)
            with (common.skeleton("tracks", box, now=True, label="Building the chart…", **geo),
                  timing.step("page: chart spec (ready, cache or build)")):
                spec = common.ready_view(key, units_t, bin_1m, preset.lower(), v_why, None, v_fit,
                                         inputs=v_inputs, rolling=v_rolling)
                if spec is None:  # the first time
                    if v_why and contrib is None:  # a long well: TreeSHAP when first asked
                        with timing.step("page: SHAP (computed)"):
                            contrib, top = common.contrib_for(key, units_t, bin_1m, run)
                    spec = common.view_spec(key, units_t, bin_1m, preset.lower(), v_why, None, run,
                                            contrib if v_why else None, top if v_why else None, v_fit,
                                            inputs=v_inputs, rolling=v_rolling)
            if window is not None:
                spec = charts.zoomed(spec, window)
            chart_key = f"pw_chart_{md5}_{gen}_{c}"
            with timing.step("page: send chart to browser"):
                box.vega_lite_chart(spec, theme=None, selection_mode=["pick"], key=chart_key,
                                    on_select=functools.partial(_on_pick, chart_key, pick_key))
    common.tooltip_colors(top, scope='html[data-pw-v$="1"]')  # only while a SHAP view is on screen
    if rl_ok:  # the two lines on the chart -> the honest caveat under it, shown with them
        with explore_card, st.container(key="pw_cav"):
            st.markdown(f'<p class="pw-note pw-caveat">{html.escape(texts.ROLLING_HONEST)}</p>',
                        unsafe_allow_html=True)
    with timing.step("page: input effects (+ average bars)"):
        shap_effects(contrib, top)

    # ------------------------------------------------------------ 4  explain one depth: input effects, calibration
    common.section(4, "Explain one depth", "Why the model gave this ROP at one depth, and how calibration changed it. "
                   "Works on its own, no switch needed.")  # C-13
    with st.container(key="why_row"):  # one column: the depth panel, the calibration card, the rolling card
        why_panel(pick_key)
        adjust_cards()  # C-15: A and B side by side



explore()

# ---------------------------------------------------------------- 5  download: three export cards
common.section(5, "Download", "Save the predictions, the chart or a one-page report of this run.")
ctx = pipeline.report_context(run, pkg, "demo_f4" if is_demo else "csv", file_name=file_name, file_md5=md5,
                              units=None if is_demo else dict(units_t), is_demo=is_demo)
stamp = ctx["timestamp_utc"].replace(":", "").replace("-", "")


def _ex(kind, why=False, rolling=False):
    """The file is built when its button is clicked, and only that file (the CSV needs no chart). the
    chart files have one button per state of the rolling and SHAP toggles; the browser shows the buttons of the
    view on screen (ui/predict_style.py), so the file follows the toggles without a rerun."""
    def make():
        c, t = common.contrib_for(key, units_t, bin_1m, run) if why else (None, None)
        return common.cached_export(kind, key, units_t, bin_1m, why, run, ctx, c, t, rolling=rolling)
    return make


# UAT C-20: one "Chart" card with two buttons (PNG for reports, SVG for print); C-18: no results table (the Predictions
# CSV has the same data and more); C-19: the exports note is one line
DL = [("table", "Predictions", "CSV", "Every depth: inputs, actual ROP, the predictions, reliability flags.",
       [("Predictions CSV", "csv", f"rop_predictions_{stamp}.csv", "text/csv",
         "One row per depth: inputs, actual ROP, the predictions and the reliability flags.")]),
      ("image", "Chart", "PNG · SVG", "The track view: PNG for reports, SVG for print.",
       [("PNG", "png", f"rop_tracks_{stamp}.png", "image/png",
         "The track view as a picture (Wide width, all input tracks, 2x resolution) for reports."),
        ("SVG", "svg", f"rop_tracks_{stamp}.svg", "image/svg+xml",
         "The track view as a scalable vector file for print (Wide width, all input tracks).")]),
      ("report", "Run report", "HTML", "A one-page summary of this run, laid out for paper.",
       [("Run report (HTML)", "html", f"rop_run_report_{stamp}.html", "text/html",
         "A one-page report: summary, errors, calibration, reliability, chart and limitations.")])]
# The 3 cards are one CSS grid (ui/predict_style.py): equal height, one row; the format badge never wraps
with st.container(key="pw_dl"):
    for i, (ic, title, fmt, line, buttons) in enumerate(DL):
        with common.card(f"pw_dl_{i}"):
            st.markdown(f'<span class="pw-dl-ico">{ps.icon(ic, 24)}</span><p class="pw-dl-t"><span class="t">{title}'
                        f'</span><span class="b">{fmt}</span></p><p class="pw-dl-d">{line}</p>', unsafe_allow_html=True)
            with st.container(key=f"pw_dl_btns_{i}", horizontal=len(buttons) > 1, gap="small"):
                for label, kind, fname, mime, helptext in buttons:
                    if kind == "csv":
                        st.download_button(label, _ex(kind), file_name=fname, mime=mime, icon=":material/download:",
                                           width="stretch", on_click="ignore", help=helptext)
                        continue
                    for rl in (False, True) if rl_ok else (False,):
                        for why in (False, True):
                            st.download_button(label, _ex(kind, why, rl), file_name=fname, mime=mime,
                                               icon=":material/download:", width="stretch", on_click="ignore",
                                               help=helptext, key=f"pw_dlv_{int(rl)}{int(why)}_{kind}")
st.caption("To print this run, use the Run report.")
timing.mark("page: whole page (full rerun)", (time.perf_counter() - _T_PAGE) * 1000)
