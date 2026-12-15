"""History: runs from SQLite, this session or every
session on request, CSV download, delete my session's entries with a confirmation. No personal data.

Layout (Home / Predict well style): hero with the two actions, an overview strip, a filter bar, the runs as cards
with a details panel beside them (no table view: UAT C-41). Every value is read from
the database (common.read_history / history.read_point); core.history_view only groups and words them.
All five predictions of Predict well (model, calibrated, baseline, rolling
recalibration, trailing mean) in the run cards, the details panel and the reproducibility card; runs saved before
the rolling values were stored show "not recorded". List and details share the width (stacked on narrow screens)."""
import html
import json

import pandas as pd
import streamlit as st

from core import export, features, history, pipeline, texts
from core import history_view as hv
from core.constants import K_M, UNUSUAL_PCT
from ui import common, history_style as hs, page_art, predict_style as ps

pkg = common.package()
NBH = texts.NBH
K = pkg.K
f1, f2, f3 = common.f1, common.f2, common.f3
st.html(ps.CSS)  # Predict well's page look (hero, cards, error bars), reused as it is
st.html(hs.CSS)
st.html(page_art.CSS)  # the page illustration and the empty state

sid = common.session_id()
TZ, TZ_OFF = getattr(st.context, "timezone", None), getattr(st.context, "timezone_offset", None)


def when(ts):  # the viewer's timezone; the stored and exported time stays UTC
    return history.local_time(ts, TZ, TZ_OFF)


SHORT = texts.SERIES_SHORT  # Model, Calibrated, Baseline, Rolling, Trailing mean
LAB = dict(zip(hv.SERIES_KEYS, ("zs", "ad", "em", "rl", "tm")))  # common.KPI_LABEL / KPI_HELP keys
WINDOW = float(pkg.rolling["window_m"]) if pkg.rolling else 30.0


try:
    every = common.read_history(None)
except Exception as e:  # noqa: BLE001 - a locked or unreadable database must not break the app
    st.error(f"Error: the history database could not be read ({type(e).__name__}). The rest of the app works.",
             icon=":material/error:")
    st.stop()
every = hv.newest_first(every)
# UAT C-36: one scope for every number on the page ("Show: This session | All sessions", drawn under the header)
SCOPES = ["This session", "All sessions"]
show_all = st.session_state.get("hist_scope") == SCOPES[1]
scope_txt = "all sessions" if show_all else "this session"
rows = every if show_all else [r for r in every if r["session_id"] == sid]  # the runs in scope (table, CSV)
mine = sum(1 for r in every if r["session_id"] == sid)
df = pd.DataFrame(rows)

if msg := st.session_state.pop("hist_toast", None):
    st.toast(msg)


@st.dialog("Delete my entries")
def confirm_delete(n):
    st.markdown(f"**Confirm delete.** Delete the {texts.count(n, 'entry', 'entries')} of this session? Entries of earlier sessions are kept.")
    d1, d2 = st.columns(2)
    if d1.button("Cancel", width="stretch"):
        st.rerun()
    if d2.button("Delete", type="primary", width="stretch"):
        deleted = common.delete_history(sid)
        st.session_state["history_written"] = set()
        st.session_state["hist_toast"] = f"{texts.count(deleted, 'entry', 'entries')} deleted."
        st.rerun()


# ---------------------------------------------------------------- hero
# The header card of the other pages - title, description and (here) the two actions in one row under them | the
# illustration
with st.container(key="pw_hero"):
    with st.container(key="pa_text"):
        st.title("History")
        st.markdown('<p class="pw-lead">Every run is saved locally in SQLite, with no personal data, so results can be '
                    'traced and reproduced.</p>', unsafe_allow_html=True)
        with st.container(key="hs_actions", horizontal=True):
            with st.container(key="hs_dl", width="content"):
                st.download_button("Download CSV", export.history_csv(df),  # X-7: current names in the header
                                   file_name="rop_history.csv", mime="text/csv", icon=":material/download:",
                                   disabled=not len(df), width="content",
                                   help="All columns of the runs in the chosen scope (this session or all sessions), "
                                        "a, b, b limited and filled % included; times in UTC.")
            with st.container(key="hs_del", width="content"):
                if st.button("Delete my entries", icon=":material/delete:", disabled=mine == 0, width="content",
                             help="Nothing to delete in this session." if mine == 0 else
                             "Delete my session's entries (entries of earlier sessions are kept)"):
                    confirm_delete(mine)
    with st.container(key="pa_art"):
        page_art.hero_art("history")  # a drilling logbook


def point_of(i):
    """The saved inputs of a single point (history.read_point)."""
    conn = history.connect()
    try:
        return history.read_point(conn, i)
    finally:
        conn.close()


def sp_badge(r, short):
    """UAT C-38: one badge for a single point - "✓ Inside typical range" or "▲ Outside typical range" naming the
    inputs; a filled value is named on its own."""
    p = point_of(int(r["id"]))
    typed, derived = hv.sp_outside(p, pkg.ranges) if p else ([], False)
    if r["pct_rows_inside"] < 100 and (typed or derived or not p):
        return "warn", "▲ " + hv.outside_badge(typed, derived or not typed, short=short)
    if r["pct_rows_filled"]:
        return "grey", "A value was filled with its typical value. Trust this prediction less."
    return "ok", "✓ Inside typical range"


BOX = {"zero_shot": "LightGBM", "adapted": "A · Calib.", "early_mean": "Baseline", "rolling": "B · Rolling",
       "trailing_mean": "Trailing"}  # C-39: the five boxes of a well run card


def type_chip(t):
    return f'<span class="hs-type {t}">{hv.TYPE_LABEL[t]}</span>'


# ---------------------------------------------------------------- empty database
if not every:  # the empty state with the logbook drawing and one button
    head, rest = page_art.EMPTY_RUNS.split(". ", 1)
    with st.container(key="pwc_hs_empty"):
        st.markdown(page_art.logbook() + f'<p class="pa-empty-t">{head}.</p><p class="pa-empty-d">{rest}</p>',
                    unsafe_allow_html=True)
        with st.container(key="hs_empty_go", width="content"):
            if st.button("Predict a well →", type="primary", key="hs_empty_predict"):
                st.switch_page("app_pages/predict_well.py")
    st.stop()

# ---------------------------------------------------------------- scope switch + overview strip (C-36)
with st.container(key="hs_scope", horizontal=True, vertical_alignment="center"):
    st.segmented_control("Show", SCOPES, default=SCOPES[0], key="hist_scope", required=True)
    st.markdown('<p class="hs-scope-note">Every number on this page follows this choice.</p>', unsafe_allow_html=True)

if not rows:
    with st.container(key="pwc_hs_empty"):
        st.markdown('<p class="hs-empty-t">No runs in this session yet</p><p class="pw-note">Choose “All sessions” '
                    f'to see the {texts.count(len(every), "run")} saved on this computer, or make a new run.</p>',
                    unsafe_allow_html=True)
        with st.container(key="hs_empty_links", horizontal=True):
            st.page_link("app_pages/predict_well.py", label="Predict a well →")
            st.page_link("app_pages/single_point.py", label="Try a single point →")
    st.stop()

counts = hv.type_counts(rows)
last = rows[0]
rep = hv.reproducibility(rows)
REP_NAME = {"zero_shot": "LightGBM", "adapted": "A", "early_mean": "Baseline", "rolling": "B",
            "trailing_mean": "Trailing mean"}  # C-40: the new names, short
if rep["groups"] == 0:
    rep_html = ('<div class="hs-stat"><div class="k">Reproducible</div><span class="s" style="margin-top:8px">Nothing '
                'to compare yet: no file has been run twice with the same model.</span></div>')
elif rep["ok"]:
    ex = rep["example"]  # every error repeated in the runs, rolling and trailing mean included
    errs = " · ".join(f'{REP_NAME[k]} <b>{f2(v)}</b>' for k, v in ex["errors"].items())
    rep_html = (f'<div class="hs-stat ok"><div class="k">Reproducible</div><span class="hs-ok" style="display:block">✓ '
                f'Same well → same result</span><span class="s">{texts.count(ex["n"], "run")} of '
                f'{html.escape(ex["file"] or "")} gave identical results.</span>'
                + (f'<span class="hs-repv">Average error (m/h): {errs}</span>' if errs else '') + '</div>')
else:
    lst = "; ".join("runs " + ", ".join(str(i) for i in g) for g in rep["differ"])
    rep_html = (f'<div class="hs-stat warn"><div class="k">Reproducible</div><span class="hs-warn" style="display:block">'
                f'▲ Results differ for the same file</span><span class="s">{html.escape(lst)}</span></div>')
st.markdown(
    '<div class="hs-stats">'
    f'<div class="hs-stat"><div class="k">Runs saved · {scope_txt}</div><span class="v">{len(rows)} <small>'
    f'{"run" if len(rows) == 1 else "runs"} saved</small></span></div>'
    f'<div class="hs-stat"><div class="k">By type · {scope_txt}</div><div class="row">'
    + "".join(f'<span class="hs-type {t}">{hv.TYPE_LABEL[t]} · {counts[t]}</span>' for t in hv.TYPES) + '</div></div>'
    f'<div class="hs-stat"><div class="k">Last run · {scope_txt}</div><span class="v t">'
    f'{html.escape(when(last["timestamp_utc"]))}</span><div class="row">{type_chip(hv.run_type(last))}'
    f'<span class="hs-sess">Run {int(last["id"])}</span></div></div>'
    + rep_html + '</div>', unsafe_allow_html=True)

# ---------------------------------------------------------------- filter bar
scope_counts = hv.type_counts(rows)
FILTERS = ["all"] + hv.TYPES
with st.container(key="hs_filters"):  # pills | search, then the toggle (stacked on narrow screens)
    f_1, f_3 = st.columns([2.2, 1], vertical_alignment="center")
    with f_1:
        with st.container(key="hs_filter"):
            kind = st.pills("Run type", FILTERS, default="all", key="hist_type", label_visibility="collapsed",
                            format_func=lambda t: f"All · {len(rows)}" if t == "all" else
                            f"{hv.TYPE_LABEL[t]} · {scope_counts[t]}") or "all"
    with f_3:
        with st.container(key="hs_search"):
            query = st.text_input("Search", key="hist_q", placeholder="File name or run number", autocomplete="off",
                                  label_visibility="collapsed", icon=":material/search:")
# X-4: "Sort by" (+ the prediction to rank by) and "Show: 10 / 25 / All", drawn above the list; they apply to the runs
# in scope (This session / All sessions) after the type filter and the search
SORT_LABEL = {"newest": "Newest first", "error": "Lowest error", "file": "File name"}
RANK_LABEL = {"zero_shot": texts.NAME_ZS.split(" (")[0], "adapted": texts.NAME_CAL,
              "early_mean": texts.NAME_BASE.split(" (")[0], "rolling": texts.NAME_ROLL,
              "trailing_mean": texts.NAME_TM.split(" (")[0]}
LIMIT_LABEL = {"10": 10, "25": 25, "All": None}
sort_by = st.session_state.get("hist_sort") or "newest"
rank_key = st.session_state.get("hist_rank") or "zero_shot"
limit = LIMIT_LABEL[st.session_state.get("hist_limit") or "10"]
shown = hv.sort_runs([r for r in rows if (kind == "all" or hv.run_type(r) == kind) and hv.matches(r, query)],
                     sort_by, rank_key)
visible = shown if limit is None else shown[:limit]

# selection: the card whose "View details" was clicked; the first run of the list by default
ids = [int(r["id"]) for r in visible]
pick = st.session_state.get("hist_pick")
if pick not in ids:
    pick = ids[0] if ids else None


def _select(i):
    st.session_state["hist_pick"] = i


# ---------------------------------------------------------------- runs list + details panel
# List and details share the width (details wider than before); stacked, details first, below 1100 px
with st.container(key="hs_split"):
    list_col, detail_col = st.columns([1.1, 1], gap="medium")
with list_col:
    with st.container(key="hs_sort", horizontal=True, vertical_alignment="bottom", gap="small"):
        st.selectbox("Sort by", list(SORT_LABEL), format_func=SORT_LABEL.get, key="hist_sort", width=170,
                     help="Newest first: by date. Lowest error: by the stored average error of the chosen prediction; "
                          "runs without one (single points, runs without actual ROP) come after, newest first. "
                          "File name: A–Z; single points after, newest first.")
        if sort_by == "error":
            st.selectbox("Rank by", list(RANK_LABEL), format_func=RANK_LABEL.get, key="hist_rank", width=170)
        st.segmented_control("Show", list(LIMIT_LABEL), default="10", key="hist_limit", required=True)
    if not shown:
        with st.container(key="pwc_hs_none"):
            st.markdown('<p class="pw-note" style="margin:0">No runs match this filter.</p>', unsafe_allow_html=True)
    for r in visible:
        i, t = int(r["id"]), hv.run_type(r)
        with st.container(key=f"hsrun_{i}" + ("_sel" if i == pick else "")):
            # One header line (run, type, time, session) above the values, so nothing overlaps
            c_m, c_r = st.columns([4.6, 1], vertical_alignment="center", gap="small")
            top = (f'<div class="hs-top"><span class="hs-num">Run {i}</span>{type_chip(t)}'
                   f'<span class="hs-when">{html.escape(when(r["timestamp_utc"]))}</span>'
                   f'<span class="hs-sess">{"This session" if r["session_id"] == sid else "Earlier session"}</span>'
                   '</div>')
            if t == "single":  # C-39: the depth with the result; C-38: one badge naming the inputs
                cls, badge = sp_badge(r, short=True)
                at_d = f" at {r['d0_m']:.0f} m" if r["d0_m"] is not None else ""
                c_m.markdown(top + f'<span class="hs-big">{f2(r["zero_shot_single"])} <small>m/h{at_d}</small></span>'
                             f'<div class="hs-pillrow"><span class="hs-pill {cls}">{html.escape(badge)}</span></div>',
                             unsafe_allow_html=True)
            else:
                best = hv.best_series(r)  # among all five predictions
                errs = hv.errors(r)
                # All recorded predictions; the rolling recalibration and the trailing mean always together (both or
                # neither); a run saved before they were stored shows neither
                if not all(k in errs for k in hv.LATE_KEYS):  # only one of the two: show neither
                    errs = {k: v for k, v in errs.items() if k not in hv.LATE_KEYS}
                # C-39: five small boxes with the new names, the best one green with ✓
                boxes = "".join(f'<span class="hs-box{" best" if k == best else ""}" title="{BOX[k]}"><span class="n">'
                                f'{BOX[k]}</span><b>{f2(errs[k])}{" ✓" if k == best else ""}</b></span>'
                                for k in hv.SERIES_KEYS if k in errs)
                if errs:
                    e_html = ('<div class="hs-errw"><p class="hs-errh">Average error (m/h), lower is better</p>'
                              f'<div class="hs-boxes">{boxes}</div></div>')
                else:
                    e_html = '<p class="hs-errs"><span class="na">Not scored</span></p>'
                pin = r["pct_rows_inside"]
                ok_in = pin >= 100 - UNUSUAL_PCT
                c_m.markdown(top + f'<p class="hs-file">{html.escape(r["file_name"] or "–")}</p>{e_html}'
                             f'<div class="hs-pillrow"><span class="hs-pill {"ok" if ok_in else "warn"}">'
                             f'{"✓" if ok_in else "▲"} {f1(pin)} % {html.escape(texts.accepted_depths(r["rows_predicted"]))}'
                             ' inside typical range</span>'
                             + (f'<span class="hs-pill rej">{html.escape(texts.rejected_box(r["rows_rejected"]))}</span>'
                                if r["rows_rejected"] else "") + '</div>',
                             unsafe_allow_html=True)
            with c_r:
                with st.container(key=f"hsview_{i}"):
                    st.button("View details →", key=f"hs_view_{i}", type="tertiary", on_click=_select, args=(i,),
                              help=f"Show the details of run {i}")
    if len(visible) < len(shown):  # X-4: replaces "Show more"; the Show choice above lists them all
        st.markdown(f'<p class="pw-note hs-shown">Showing {len(visible)} of {texts.count(len(shown), "run")} · '
                    'choose <b>All</b> above to see every run.</p>', unsafe_allow_html=True)

RULE = {"linear": "a + b fit", "shift": "shift only", "shift_var0": "shift only", "none": "not calibrated",
        "no_actual": "not calibrated", "short_well": "not calibrated", "none (single point)": "none"}

with detail_col:
    r = next((x for x in shown if int(x["id"]) == pick), None)
    if r is not None:
        t = hv.run_type(r)
        with st.container(key="pwc_hs_detail"):
            st.markdown(f'<p class="pw-eyebrow">Run details</p><div class="hs-dhead"><span class="hs-num">Run {pick}</span>'
                        f'{type_chip(t)}</div><p class="hs-dsub">{html.escape(when(r["timestamp_utc"]))}'
                        + (f' · {html.escape(r["file_name"])}' if r["file_name"] else "")
                        + f' · {"this session" if r["session_id"] == sid else "earlier session"}</p>',
                        unsafe_allow_html=True)
            if t == "single":
                with st.container(key="kpi_zs_hist_sp"):
                    st.metric(f"{texts.NAME_ZS.replace('LightGBM', 'LightGBM prediction')} at {r['d0_m']:.0f} m"
                              if r["d0_m"] is not None else texts.NAME_ZS, f"{f2(r['zero_shot_single'])} m/h")
                cls, badge = sp_badge(r, short=False)  # C-38: one badge that names the inputs
                st.markdown(f'<p class="hs-badge {cls}">{html.escape(badge)}</p>', unsafe_allow_html=True,
                            help=texts.RELIABILITY_HELP)
                p = point_of(pick)
                if p:  # C-37: rounded values with units, the typical range, the outside rows in orange with ▲
                    filled = json.loads(p["filled_inputs"]) if p.get("filled_inputs") else []
                    trs = []
                    for c in features.MEASURED:
                        v = p.get(c)
                        rng = pkg.ranges.get(c)
                        out = v is not None and rng is not None and not (rng["p1"] <= float(v) <= rng["p99"])
                        val = "–" if v is None else f"{texts.display_value(v, c)} {texts.UNITS[c]}"
                        if c in filled:
                            val += ' <span class="hs-pill grey">filled</span>'
                        trs.append(f'<tr class="{"out" if out else ""}"><td>{"▲ " if out else ""}'
                                   f'{html.escape(texts.feature_name(c))}</td><td class="r">{val}</td>'
                                   f'<td>{html.escape(common.typical_text(c, pkg.ranges)) if rng else "–"}</td></tr>')
                    st.markdown('<table class="hs-mt hs-in"><thead><tr><th>Input</th><th class="r">Value</th>'
                                f'<th>Typical range</th></tr></thead><tbody>{"".join(trs)}</tbody></table>',
                                unsafe_allow_html=True)
            else:
                has_actual = r["mae_zero_shot"] is not None or (r["n_early"] or 0) > 0
                used = bool(r["adaptation_used"])
                rl, tm = r.get("mae_rolling"), r.get("mae_trailing_mean")
                # The same headline and summary as Predict well, all five predictions competing
                n_rej = int(r["rows_rejected"] or 0)  # X-5: saved with every run (rows_rejected)
                st.markdown('<p class="pw-headline">' + common.headline_html(hv.headline(
                    r["mae_zero_shot"], r["mae_adapted"], r["mae_early_mean"], used, has_actual,
                    r["pct_rows_inside"], K, rl=rl, tm=tm, accepted=r["rows_predicted"], rejected=n_rej), n_rej)
                    + "</p>", unsafe_allow_html=True)
                sentences = pipeline.summary_sentences(
                    r["mae_zero_shot"], r["mae_adapted"], r["mae_early_mean"], used,
                    RULE.get(r["adaptation_rule"], "not calibrated"), r["pct_rows_inside"], r["pct_rows_filled"],
                    has_actual, scope=f"Below {r['d0_m'] + K:.0f} m" if r["d0_m"] is not None else "On the scored depths",
                    no_eval_text=f"No depths could be scored (the well ends less than {K_M:g} m below its first "
                                 "depth).",
                    rl=rl, tm=tm, rl_r2=r.get("r2_rolling"), tm_r2=r.get("r2_trailing_mean"),
                    accepted=r["rows_predicted"], rejected=n_rej)
                with st.expander("Summary"):
                    st.markdown(f'<p class="pw-summary">{common.headline_html(" ".join(sentences), n_rej)}</p>',
                                unsafe_allow_html=True)
                # "Which prediction was closest?": Predict well's bars (ui/predict_style.py), from the stored errors
                st.markdown('<p class="hs-sec">Which prediction was closest?</p>', unsafe_allow_html=True)
                known = hv.errors(r)  # all five, colours and "✓ Best" as the tiles of Predict well
                best = hv.best_series(r)
                vmax = max(known.values()) if known else 1.0
                css = []
                for i, key in enumerate(hv.SERIES_KEYS):
                    suffix = "_best" if key == best else ("_na" if key not in known else "")
                    kname = f"pwerr_h{i}{suffix}"
                    css.append(f".st-key-{kname} {{ --w: {100 * known.get(key, 0) / vmax:.1f}%; }}")
                    shown_v = f2(known[key]) if key in known else (hv.NOT_RECORDED if hv.not_recorded(r, key) else "–")
                    with st.container(key=kname):
                        st.metric(common.KPI_LABEL[LAB[key]], shown_v, help=common.KPI_HELP[LAB[key]])
                st.html("<style>" + "\n".join(css) + "</style>")
                st.markdown(f'<p class="pw-note">Average error below the first {K:g} m, {texts.count(r["n_eval"] or 0, "depth")}. '
                            'Lower is better.</p>' if known else
                            '<p class="pw-note">No average errors: no depths could be scored.</p>',
                            unsafe_allow_html=True)
                if "rolling" in known and "trailing_mean" in known:  # the honest caveat, as on Predict well
                    st.markdown(f'<p class="pw-note pw-caveat">{html.escape(texts.ROLLING_HONEST)}</p>',
                                unsafe_allow_html=True)
                elif hv.not_recorded(r, "rolling"):
                    st.markdown('<p class="pw-note">Rolling and trailing mean: not recorded (this run was saved before '
                                'they were stored).</p>', unsafe_allow_html=True)
                if known:  # metrics table: the best value of each column in bold on a gray cell (lowest error, highest R²)
                    w = r.get("rolling_window_m") or WINDOW
                    label = dict(SHORT, rolling=f"Rolling (last {w:g} m)", trailing_mean=f"Trailing mean (last {w:g} m)")
                    names = [(label[k], k) for k in hv.SERIES_KEYS if k in known or hv.not_recorded(r, k)]
                    cols = [("MAE (m/h)", "mae", min), ("RMSE (m/h)", "rmse", min), ("R²", "r2", max)]
                    bestv = {}
                    for _, p_, fn in cols:
                        v = [r[f"{p_}_{k}"] for _, k in names if k in known and r.get(f"{p_}_{k}") is not None]
                        bestv[p_] = fn(v) if len(v) > 1 else None

                    def row_html(n, k):
                        if k not in known:  # saved before the rolling values were stored
                            return f'<tr><td>{n}</td><td class="na" colspan="3">{hv.NOT_RECORDED}</td></tr>'
                        return f'<tr><td>{n}</td>' + "".join(
                            f'<td class="{"best" if r[f"{p_}_{k}"] is not None and r[f"{p_}_{k}"] == bestv[p_] else ""}">'
                            f'{f2(r[f"{p_}_{k}"])}</td>' for _, p_, _fn in cols) + "</tr>"
                    body = "".join(row_html(n, k) for n, k in names)
                    st.markdown('<p class="hs-sec">Metrics</p><table class="hs-mt"><thead><tr><th>Prediction</th>'
                                + "".join(f"<th>{c}</th>" for c, _, _ in cols) + f"</tr></thead><tbody>{body}</tbody>"
                                "</table>", unsafe_allow_html=True)
                facts = [texts.count(r['rows_predicted'], "depth"), f"{r['rows_rejected']} rejected"]
                if r["binned"]:
                    facts.append(f"binned to 1 m ({texts.count(r['rows_before_binning'], 'row')})")
                if r["d0_m"] is not None:
                    facts.append(f"first depth {f1(r['d0_m'])} m")
                facts += [f"{r['n_early'] or 0} calibration depths", f"{r['n_eval'] or 0} scored depths"]
                if used and r["a"] is not None:
                    facts += [f"a = {f2(r['a'])}", f"b = {f2(r['b'])}" + (" (limited)" if r["b_clipped"] == 1 else "")]
                else:
                    facts.append(f"calibration: {RULE.get(r['adaptation_rule'], r['adaptation_rule'] or '–')}")
                facts.append(f"{f1(r['pct_rows_filled'])}% filled")
                if r.get("rolling_window_m") is not None:
                    facts.append(f"rolling window {r['rolling_window_m']:g} m")
                elif hv.not_recorded(r, "rolling"):
                    facts.append(f"rolling window: {hv.NOT_RECORDED}")
                st.markdown('<p class="hs-sec">Data</p><div class="pw-chips hs-data">' + "".join(
                    f'<span class="pw-chip">{html.escape(x)}</span>' for x in facts) + "</div>", unsafe_allow_html=True)
            with st.expander("Technical record (file and model checks)"):
                # C-41: a, b, b limited and filled % are here and in Download CSV (the table view is gone)
                ab = (f"a {f3(r['a'])} · b {f3(r['b'])} · b limited "
                      f"{'yes' if r['b_clipped'] == 1 else 'no' if r['b_clipped'] == 0 else '–'} · b fitted "
                      f"{f3(r['b_unclipped'])}") if r["a"] is not None else "a, b: –"
                st.caption(f"Time {r['timestamp_utc']} (UTC) · session {r['session_id']} · "
                           f"file MD5 {r['file_md5'] or '–'} · model MD5 {r['model_md5']} · config MD5 "
                           f"{r['config_md5']} · ranges MD5 {r['ranges_md5']} · app version {r['app_version']} · units "
                           f"{r['unit_choices'] or 'template units'} · {ab} · filled {f1(r['pct_rows_filled'])} %")
# UAT C-41: no "Table view" - its columns are in the cards, Run details (Technical record) and Download CSV
