"""Single point: zero-shot ROP for one depth from typed
values, reliability badges, contributions. Required values: depth, WOB, RPM, flow; the others may be empty
(filled with the training median and flagged). No adaptation (one row is no early segment).

hero card, "Load
example" (the F-4 demo row at EXAMPLE_DEPTH, read from the demo file) and "Clear", Required / Optional groups with
a short "Typical ..." line over each range bar, an orange Predict button, a result card with the number, one status
chip and the outside inputs as chips (no repeated summary box), the Why card as on Predict well, and the calibration
callout with a link. Validation, ranges, filling, prediction and contributions are unchanged."""
import html
import io
import json

import pandas as pd
import streamlit as st

from core import charts, features, pipeline, reliability, texts, validation
from core.constants import WINDOW_M
from ui import common, page_art, predict_style as ps, single_style as ss

pkg = common.package()
NBH = texts.NBH
G5 = validation.valid_ranges(pkg.app_features)
f2 = common.f2
st.html(ps.CSS)  # hero, cards and chips shared with Predict well
st.html(ss.CSS)  # sent on their own: st.html drops a <style> mixed with markup
st.html(page_art.CSS)  # the page illustration in the header

ORDER = ["depth_m", "wob", "rpm", "flow", "torque", "spp", "mud_density", "hook_load", "inclination"]
REQ = set(features.REQUIRED_VALUES)
_num = common.rnum  # range texts shared with Predict well (ui.common)
EXAMPLE_DEPTH = 693  # depth of the example row taken from the F-4 demo file (its values are read from the file)

with st.container(key="pw_hero"):  # header card: text | illustration (ui/page_art.py)
    with st.container(key="pa_text"):
        st.title("Single point")
        st.markdown('<p class="sp-lead">Type the drilling settings for one depth and see the model\'s ROP estimate. '
                    'Use it for what-if planning.</p>', unsafe_allow_html=True)
    with st.container(key="pa_art"):
        page_art.hero_art("single_point")  # one depth: WOB, RPM and flow at the bit


def example_values():
    """{field: (shown text, exact text)} of the demo well at EXAMPLE_DEPTH: the exact text as in the file, the shown
    text rounded with texts.display_value (one rule per unit)."""
    demo = pd.read_csv(io.BytesIO(common.demo_bytes()), dtype=str, keep_default_na=False)
    row = demo[pd.to_numeric(demo["depth_m"], errors="coerce") == EXAMPLE_DEPTH].iloc[0]
    return {c: (texts.display_value(row[c], c), str(row[c]).strip()) for c in ORDER}


def _load_example():
    """Fill the 9 fields with the recorded values of the demo well at EXAMPLE_DEPTH. the fields show the
    values rounded for display; the model receives the exact values of the file (sp_exact) as long as a field still
    shows the loaded text, so the example prediction is unchanged (50.45 m/h)."""
    ex = example_values()
    for c in ORDER:
        st.session_state[f"sp_{c}"] = ex[c][0]
    st.session_state["sp_exact"] = ex


def exact_value(c, shown, exact=None):
    """The number the model receives for a field: the exact loaded value while the field still shows the rounded text
    of the example, else the typed text."""
    ex = (exact or {}).get(c)
    return float(ex[1]) if ex and shown == ex[0] else float(shown)


def _clear():
    for c in ORDER:
        st.session_state[f"sp_{c}"] = ""
    st.session_state["sp_exact"] = {}
    st.session_state["sp_tried"] = False
    st.session_state["sp_result"] = None


def field(c, slots, raw):
    """Label with the (?) ranges, the text input with its unit, and a slot for the Typical line, bar and status."""
    tag = "required" if c in REQ else "optional"
    tip = common.range_hint(c, G5, pkg.ranges) + ". " + texts.RANGE_FIELD_HELP
    if c not in REQ:
        tip += f" Optional – leave empty to use the typical value ({_num(pkg.medians[c], c)} {texts.UNITS[c]})."
    # A dot in the input's one colour (charts.why_color), as its bar in "Why this prediction"
    dot = f'<span class="sp-in-dot" aria-hidden="true" style="background:{charts.why_color(c)}"></span>'
    st.markdown(dot + (f"**{texts.LABELS[c]}**" if c in REQ else f"{texts.LABELS[c]} ({tag})"), help=tip,
                unsafe_allow_html=True)
    cc = st.columns([2, 1], vertical_alignment="center")  # "rev/min" on one line
    # st.text_input, not st.number_input: number inputs format digits with the browser locale;
    # Autocomplete="off" - no browser autofill preview in empty fields
    raw[c] = cc[0].text_input(f"{texts.LABELS[c]} ({texts.UNITS[c]})", key=f"sp_{c}", label_visibility="collapsed",
                              autocomplete="off", placeholder="optional" if c not in REQ else "").strip()
    cc[1].markdown(texts.UNITS[c])
    slots[c] = st.container()


# Form and result side by side; below 1280 px the result goes under the form (CSS in ui.common)
left, right = st.container(key="sp_layout").columns([3, 2], gap="medium")
_sp_slot = right.empty()  # the skeleton of the result cards while a prediction runs (more than 0.25 s)
raw, slots = {}, {}
with left:
    with common.card():
        st.markdown('<p class="pw-card-t">Drilling settings at one depth</p>', unsafe_allow_html=True)
        with st.container(key="sp_tools"):
            t1, t2, _ = st.columns([3, 1, 1.2], vertical_alignment="center")
            t1.button(f"Load example (F{NBH}4, {EXAMPLE_DEPTH} m)", key="sp_example", on_click=_load_example,
                      icon=":material/download_done:", width="stretch",
                      help=f"Fills all 9 fields with the values recorded in the demo well F{NBH}4 at "
                           f"{EXAMPLE_DEPTH} m (read from the demo file).")
            t2.button("Clear", key="sp_clear", on_click=_clear, help="Empties all fields and the result.")
        # What red and amber mean, with the two range definitions in the help
        st.markdown(f'<p class="sp-legend"><span><span class="dot" style="background:{ss.DOT["err"]}"></span>Red = '
                    f'not valid, must fix</span><span><span class="dot" style="background:{ss.DOT["warn"]}"></span>'
                    'Amber = valid, outside the typical range (less reliable)</span></p>', unsafe_allow_html=True,
                    help=texts.RANGE_VALID_HELP + " " + texts.RANGE_TYPICAL_HELP)
        st.markdown('<p class="sp-group">Required</p>', unsafe_allow_html=True)
        req = [c for c in ORDER if c in REQ]
        for pair in [req[i:i + 2] for i in range(0, len(req), 2)]:
            for col, c in zip(st.columns(2), pair):
                with col:
                    field(c, slots, raw)
        with st.container(key="sp_optional"):
            with st.expander("Optional – leave empty to use the typical value", expanded=True):
                opt = [c for c in ORDER if c not in REQ]
                for pair in [opt[i:i + 2] for i in range(0, len(opt), 2)]:
                    for col, c in zip(st.columns(2), pair):
                        with col:
                            field(c, slots, raw)
        # V-1 / V-2 with the same core validation as a CSV row. One short status per field - red = must fix (not a
        # number / outside the valid range), amber = valid but outside the typical range, accent "Required" for an
        # empty required field (red once Predict was pressed). The full sentences are in the error summary above
        # Predict.
        frame = pd.DataFrame([{c: raw[c] for c in ORDER}])
        checked = validation.validate(frame, pkg.app_features)
        tried = st.session_state.get("sp_tried", False)
        state, summary, not_numbers = {}, [], set()
        for r in checked.rejected:
            if r.reason == texts.REASON_MISSING:
                continue
            c = r.column
            if r.reason == texts.REASON_NOT_NUMERIC:
                not_numbers.add(c)
                state[c] = ("err", "✕ Not a number")
                summary.append((f"sp_{c}", f"{texts.LABELS[c]} (“{raw[c]}” is not a number)"))
            else:
                state[c] = ("err", f"✕ Not valid: {common.valid_text(c, G5)}")
                summary.append((f"sp_{c}", f"{texts.LABELS[c]} ({raw[c]} {texts.UNITS[c]}, valid range "
                                           f"{common.valid_text(c, G5, unit=False)})"))
        missing = [c for c in ORDER if c in REQ and not raw[c]]
        for c in missing:
            state[c] = ("err", "✕ Required") if tried else ("req", "Required")
            if tried:
                summary.append((f"sp_{c}", f"{texts.LABELS[c]} (required, empty)"))
        errors = [c for c, (s, _) in state.items() if s == "err" and c not in missing]
        exact = st.session_state.get("sp_exact") or {}
        values = {c: (exact_value(c, raw[c], exact) if raw[c] and c not in errors else None) for c in ORDER}
        # Pre-check as the user types, with the reliability rule - typed inputs outside their typical range (amber
        # status) and unusual combinations (derived features outside while inputs are typical)
        pre = reliability.precheck(values, pkg.ranges)
        for c in pre["fields_outside"]:
            state[c] = ("warn", "▲ Outside the typical range")
        outline = {f"sp_{c}": "combo" for k in pre["combinations"] for c in k["inputs"]}
        common.field_styles(outline | {f"sp_{c}": s for c, (s, _) in state.items()})
        if summary:
            common.error_summary(summary, key="sp_errsum")
        n_out = len(pre["fields_outside"])
        if n_out:  # UAT C-24: the orange values too - accepted, but the prediction is less reliable
            st.markdown(f'<p class="sp-warnsum">▲ {texts.count(n_out, "value")} {"is" if n_out == 1 else "are"} '
                        f'outside the typical range, so the prediction will be less reliable.</p>',
                        unsafe_allow_html=True, help=texts.TERM_HELP["out"])
        common.combo_box(pre["combinations"])  # amber, not blocking: Predict stays enabled
        disabled = bool(errors)  # invalid values block; an empty required field is reported when Predict is pressed
        with st.container(key="sp_predict"):
            go = st.button("Predict", type="primary", icon=":material/play_arrow:", disabled=disabled,
                           width="stretch", help="Runs the model on the values above and explains the result.")
        if disabled:
            common.msg("err", "Predict is disabled until the values marked in red are fixed.")

if go and missing:  # show the empty required fields in red and list them, no prediction
    st.session_state["sp_tried"] = True
    st.rerun()
if go:
    st.session_state["sp_tried"] = False
    st.session_state["sp_scroll"] = True  # UAT C-23: scroll to the result once it is drawn
    with common.skeleton("point", _sp_slot, label="Predicting…"):
        res = pipeline.single_point(values, pkg)
    if res["errors"] or res["blocking"]:
        st.session_state["sp_result"] = None
        for r in res["errors"]:
            st.error(f"Error: {r.message}", icon=":material/error:")
    else:
        res["raw"] = dict(raw)  # the values this result belongs to (stale check)
        st.session_state["sp_result"] = res
        fl = res["flags"]
        rec = dict(session_id=common.session_id(), timestamp_utc=common.history.now_utc(), input_mode="manual",
                   rows_total=1, rows_rejected=0, rows_predicted=1, d0_m=values["depth_m"], n_early=0, n_eval=0,
                   model_md5=pkg.md5s["final_model.joblib"], config_md5=pkg.md5s["adaptation_config.json"],
                   ranges_md5=pkg.md5s["training_ranges_v3.json"], app_version=pipeline.APP_VERSION,
                   adaptation_used=0, adaptation_rule="none (single point)",
                   pct_rows_inside=100.0 if fl["inside_training_range"] else 0.0,
                   pct_rows_filled=100.0 if fl["filled_inputs"] else 0.0, zero_shot_single=res["prediction"])
        point = {c: values[c] for c in features.MEASURED}
        point["filled_inputs"] = json.dumps(list(fl["filled_inputs"]))
        common.write_history(rec, point)

res = st.session_state.get("sp_result")
# A result whose values were changed since is shown greyed with a label, never as current
stale = res is not None and res.get("raw") != raw
# Typical line, range bar and status line of every field, drawn into the slots reserved above once the result of this
# run is known. an empty optional field that the current result filled says so.
filled_now = set(res["flags"]["filled_inputs"]) if res is not None and not stale else set()
for c in ORDER:
    with slots[c]:
        s = state.get(c, ("ok", ""))[0]
        v = float(raw[c]) if raw[c] and c not in not_numbers else None
        if c in pkg.ranges:
            st.markdown(f'<p class="sp-typ{" warn" if s == "warn" else ""}">Typical '
                        f'{html.escape(common.typical_text(c, pkg.ranges))}</p>', unsafe_allow_html=True)
        st.markdown(common.range_bar(c, G5, pkg.ranges, v, "ok" if s == "req" else s), unsafe_allow_html=True)
        if c in state:
            common.msg(*state[c])
        elif c in filled_now and not raw[c]:
            common.msg("note", f"Empty – used the typical value {_num(pkg.medians[c], c)} {texts.UNITS[c]}")
        else:  # UAT C-22: the check runs when the value is sent (Enter or leaving the box); st_keyup was tried and
            # not used - its isolated input cannot take the red / amber outlines nor be set by Load example / Clear
            common.msg("note", "Press Enter to check the value")

with right:
    common.anchor("sp_result")
    if st.session_state.pop("sp_scroll", False) and st.session_state.get("sp_result") is not None:
        common.scroll_to("sp_result", key="sp_scroll_js")
    if stale:
        st.markdown('<p class="rop-stale-label"><b>Result for the previous values</b> – press Predict to '
                    'update it.</p>', unsafe_allow_html=True)
    with st.container(key="sp_stale" if stale else "sp_current"):
        with common.card():
            st.markdown(f'<p class="pw-card-t">{texts.NAME_ZS} prediction</p>', unsafe_allow_html=True,
                        help=texts.SERIES_HELP["zero_shot"])
            with st.container(key="kpi_zs_sp_0"):
                st.metric(f"{texts.NAME_ZS} prediction (m/h)",
                          "–" if res is None else f"{res['prediction']:.2f} m/h", label_visibility="collapsed")
            if res is None:
                st.caption("Enter the required values and press Predict, or load the example.")
            else:
                # Only the inputs the user typed are named; derived features (WOB × RPM, rotary and hydraulic power)
                # are mentioned once; unusual combinations by name
                fl = res["flags"]
                typed = [c for c in ORDER if res.get("raw", {}).get(c)]
                out_typed = [f for f in fl["outside_features"] if f in typed]
                out_derived = [f for f in fl["outside_features"] if f not in features.MEASURED]
                combos = reliability.precheck({c: res["data"].get(c) for c in ORDER}, pkg.ranges)["combinations"]
                combos = [k for k in combos if k["feature"] in fl["unusual_combinations"]]
                combo_fs = [k["feature"] for k in combos]
                outside = bool(fl["outside_features"])
                plain = [n for n in fl["outside_features"] if n not in combo_fs]
                tip = (("Outside the typical range (typical range = training range [p1, p99]): "
                        + ", ".join(texts.feature_label(n) for n in plain) + ". ") if plain else "")
                tip += "".join(f"{texts.COMBO_PREFIX}: {k['text']}. " for k in combos)
                status = ('<span class="pw-chip warn">▲ Outside the typical range – less reliable</span>' if outside
                          else '<span class="pw-chip ok">✓ Inside the typical range</span>')
                st.markdown(f'<p class="sp-status">{status}</p>', unsafe_allow_html=True,
                            help=(tip + texts.RELIABILITY_HELP) if outside else None)
                chips = [texts.feature_name(f) for f in out_typed]
                if [f for f in out_derived if f not in combo_fs]:
                    chips.append("values derived from them" if out_typed else "values derived from your inputs")
                chips += [f"{texts.COMBO_PREFIX.lower()}: {common.combo_names([f])}" for f in combo_fs]
                if chips:
                    st.markdown('<p class="sp-out">Outside: ' + "".join(
                        f'<span class="pw-chip warn">{html.escape(x)}</span>' for x in chips) + "</p>",
                        unsafe_allow_html=True)
                if fl["filled_inputs"]:
                    st.markdown('<p class="sp-out">Filled: ' + "".join(
                        f'<span class="pw-chip">{html.escape(texts.feature_name(c))} (typical '
                        f'{_num(pkg.medians[c], c)} {html.escape(texts.UNITS[c])})</span>'
                        for c in fl["filled_inputs"]) + "</p>", unsafe_allow_html=True,
                        help="An empty input was filled with the training median, so the prediction is less "
                             "reliable. " + texts.RELIABILITY_HELP)
        if res is not None:
            with common.card():
                items, base = common.why_items(res["contrib"], res["flags"]["filled_inputs"])
                # UAT C-26: the waterfall of Predict well (charts.waterfall, one function), stopping at the model
                # prediction - a single point has no measured ROP, so no calibration or actual ROP rows
                named = [(it[2], it[1]) for it in items if it[2] is not None]
                up = max(named, key=lambda x: x[1]) if named and max(v for _, v in named) > 0 else None
                down = min(named, key=lambda x: x[1]) if named and min(v for _, v in named) < 0 else None
                part = lambda f, v, c: (f'<b style="color:{c}">{html.escape(texts.feature_name(f))}</b> '  # noqa: E731
                                        f'{"pushed the prediction up" if v > 0 else "pulled it down"} the most '
                                        f'({f"{v:+.2f}".replace("-", "−")})')
                parts = ([part(*up, charts.WF_UP)] if up else []) + ([part(*down, charts.WF_DOWN)] if down else [])
                sent = (" and ".join(parts) + ".") if parts else ""
                st.markdown(f'<p class="pw-card-t">Why this prediction</p><p class="pw-why-s">{sent}</p>'
                            f'<div class="pw-wf-head"><p class="pw-card-t"></p><p class="pw-wf-key"><span><i '
                            f'style="background:{charts.WF_UP}"></i>+ pushes ROP up</span><span><i style="background:'
                            f'{charts.WF_DOWN}"></i>− pulls ROP down</span><span><i class="tick"></i>a result</span>'
                            '</p></div>', unsafe_allow_html=True, help=texts.TERM_HELP["shap"])  # C-4
                st.vega_lite_chart(charts.waterfall(base, [(it[0], it[1]) for it in items], res["prediction"],
                                                    model_label=texts.NAME_ZS), theme=None, width="stretch")
                st.caption("The bars explain the model, not drilling physics. Start = the model average (expected "
                           "value).")
    with st.container(key="sp_calib"):
        w_roll = float((pkg.rolling or {}).get("window_m", WINDOW_M))
        st.markdown(f'<div class="sp-note">{ps.icon("info", 20)}<span>'
                    f'{html.escape(texts.SINGLE_POINT_INFO.format(K=pkg.K, w=w_roll))}</span></div>',
                    unsafe_allow_html=True)
        st.page_link("app_pages/predict_well.py", label="Go to Predict well ROP →")
        st.page_link("app_pages/replay.py", label="Go to Replay →")
