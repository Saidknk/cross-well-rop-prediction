"""Numbers and readouts of the shared Streamlit layer (the pages and tests import it through
ui.common): number formats, the KPI strip and
its texts, the calibration text, the input ranges (texts and range bar), the reliability badges and the Why items."""
import sys

sys.dont_write_bytecode = True  # never write bytecode next to scripts_v3

import html  # noqa: E402

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from core import charts, texts  # noqa: E402
from core.constants import K_M  # noqa: E402
from ui.widgets import card, msg  # noqa: E402


NBH = texts.NBH


# ------------------------------------------------------------------ formatting
def f2(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.2f}"


def f1(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.1f}"


def f3(v):
    return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.3f}"


def thousands(n):
    """A large count in running text, grouped by a no-break space ("8 979"; the trained-row count on Model &
    limitations). Tables and CSVs keep the rule (no separator)."""
    return f"{int(n):,}".replace(",", " ")


def words(names):
    return ", ".join(n.replace("_", " ") for n in names)


# ------------------------------------------------------------------ KPI strip
def kpi_strip(cells, kinds, name):
    """cells: list of (label, value text, caption, help[, is_text]). A text value (e.g. "Linear fit") is set in
    IBM Plex Sans semibold, not the Mono number style. kinds gives each tile's series
    identity for its 4 px left border ("zs", "ad", "em" or "data"); name makes the keys unique on the page."""
    with card(f"kpi_{name}"):
        cols = st.columns(len(cells))
        for i, (col, cell, kind) in enumerate(zip(cols, cells, kinds)):
            label, value, caption, helptext = cell[:4]
            is_text = len(cell) > 4 and cell[4]
            with col:
                with st.container(key=f"kpi_{kind}_{name}_{i}" + ("_txt" if is_text else "")):
                    st.metric(label, value, help=helptext)
                    if caption:
                        st.caption(caption)


KPI_HELP = {  # plain help first, the thesis term in brackets
    "zs": f"{texts.TERM_HELP['zero_shot']} Average error (MAE): " + texts.MAE_HELP,  # C-4
    "ad": f"{texts.TERM_HELP['calibrated']} Average error (MAE): " + texts.MAE_HELP,
    "em": f"{texts.NAME_BASE}: {texts.SERIES_HELP['early_mean']} Average error (MAE): " + texts.MAE_HELP,
    "rl": f"{texts.TERM_HELP['rolling']} Average error (MAE): " + texts.MAE_HELP,
    "tm": f"{texts.TERM_HELP['trailing_mean']} Average error (MAE): " + texts.MAE_HELP,
    "in": "Share of depths where all 12 model inputs lie inside the typical range (between the 1st and 99th "
          "percentile of the training rows). " + texts.RELIABILITY_HELP,
    "fi": "Share of depths where at least one input was missing and was filled with the typical (median) "
          "training value (Fill). " + texts.TERM_HELP["fill"],
    "ap": texts.CALIB_HELP,
}
# Shorter labels (they wrap rather than truncate at narrow widths)
# C-7: the rows of "Which prediction was closest?" use the section-2 names (the values carry "m/h")
KPI_LABEL = {"zs": texts.NAME_ZS, "ad": texts.NAME_CAL, "em": texts.NAME_BASE, "rl": texts.NAME_ROLL,
             "tm": f"Trailing mean (last {texts.WINDOW_M:g} m, no model)", "in": "Inside typical range (%)",
             "fi": "Values filled (%)", "ap": "A · Calibration (a, b)"}


def calibration_text(a):
    """Two lines: 'a = 11.501' / 'b = 1.500 (limited; fitted 1.551)', and the caption."""
    if not a.used:
        return "Not calibrated", a.status_text().split(": ", 1)[-1]
    b = f"b = {f3(a.b)}" + (f" (limited; fitted {f3(a.b_unclipped)})" if a.b_clipped else "")
    cap = {"linear": f"fitted on the first {K_M:g} m", "shift": "shift only (b = 1)",
           "shift_var0": "shift only (b = 1)"}[a.rule]
    return f"a = {f3(a.a)}\n{b}", cap


def well_kpis(run, k, scope=texts.SCORED):
    """Two tile rows: the three average errors, then data quality and calibration."""
    a = run.adapt
    na = "needs actual ROP" if not a.has_actual else f"no scored depths (below the first {K_M:g} m)"
    zs = (f2(k["zero_shot"]["MAE"]), f"{texts.SERIES['zero_shot']} · {k['n_eval']} {scope}") if "zero_shot" in k \
        else ("–", na)
    ad = (f2(k["adapted"]["MAE"]), f"{texts.SERIES['adapted']} · same {texts.count(k['n_eval'], 'depth')}") if "adapted" in k \
        else ("–", na if not a.has_actual else calibration_text(a)[1])
    em = (f2(k["early_mean"]["MAE"]), f"{texts.SERIES['early_mean']} · average ROP of the first {K_M:g} m") \
        if "early_mean" in k else ("–", na)
    filled_cols = [c for c, n in run.n_filled_by_col.items() if n]
    fcap = "of depths" + (f" ({', '.join(f'{run.n_filled_by_col[c]} {texts.feature_name(c).lower()}' for c in filled_cols)})"
                          if filled_cols else "")
    ap_val, ap_cap = calibration_text(a)
    errors = [(KPI_LABEL["zs"], zs[0], zs[1], KPI_HELP["zs"]), (KPI_LABEL["ad"], ad[0], ad[1], KPI_HELP["ad"]),
              (KPI_LABEL["em"], em[0], em[1], KPI_HELP["em"])]
    if "rolling" in k:
        errors.append((KPI_LABEL["rl"], f2(k["rolling"]["MAE"]),
                       f"{texts.SERIES['rolling']} · R\u00b2 {k['rolling']['R2']:.2f}", KPI_HELP["rl"]))
    if "trailing_mean" in k:  # the model-free reference of the rolling recalibration
        errors.append((KPI_LABEL["tm"], f2(k["trailing_mean"]["MAE"]),
                       f"{texts.SERIES['trailing_mean']} · R\u00b2 {k['trailing_mean']['R2']:.2f}", KPI_HELP["tm"]))
    quality = [(KPI_LABEL["in"], f1(k["pct_inside"]), "of depths, all 12 inputs", KPI_HELP["in"]),
               (KPI_LABEL["fi"], f1(k["pct_filled"]), fcap, KPI_HELP["fi"]),
               (KPI_LABEL["ap"], ap_val, ap_cap, KPI_HELP["ap"], True)]
    return errors, quality


# ------------------------------------------------------------------ ranges
# decimals per quantity, never scientific notation one table, in core.texts
RANGE_DEC = texts.RANGE_DEC


def rnum(v, c):
    return f"{v:.{RANGE_DEC.get(c, 2)}f}"


def _bounds_text(c, lo, hi, unit):
    """Bounds rounded inward (lower up, upper down) at the decimals of."""
    a, b = texts.range_bounds(c, lo, hi)
    rng = f"\u2265 {a}" if b is None else f"{a} \u2013 {b}"
    return rng + (f" {texts.UNITS[c]}" if unit else "")


def valid_text(c, g5, unit=True):
    """'0 \u2013 7000 L/min' or '\u2265 0 m MD'."""
    return _bounds_text(c, *g5[c], unit)


def typical_text(c, ranges, unit=True):
    """'0.21 \u2013 19.36 t' for p1 0.203, p99 19.362: every value shown inside is inside [p1, p99]."""
    return _bounds_text(c, ranges[c]["p1"], ranges[c]["p99"], unit)


def range_hint(c, g5, ranges):
    """'Valid 0.00 \u2013 50.00 t \u00b7 Typical 0.21 \u2013 19.36 t' (typical only for model inputs)."""
    out = [f"Valid {valid_text(c, g5)}"] if c in g5 else []
    if c in ranges:
        out.append(f"Typical {typical_text(c, ranges)}")
    return " \u00b7 ".join(out)


def headline_html(text: str, rejected: int = 0) -> str:
    """X-5: the summary headline as HTML: escaped, with the rejected-rows clause (texts.rejected_clause) in red."""
    out = html.escape(text)
    if rejected:
        c = html.escape(texts.rejected_clause(rejected))
        out = out.replace(c, f'<span class="pw-rej">{c}</span>')
    return out


def rejected_box(rejected: int) -> str:
    """X-5: the red line in a light-red box under a reliability bar; empty when nothing was rejected."""
    return (f'<p class="pw-rejbox">{html.escape(texts.rejected_box(rejected))}</p>' if rejected else "")


def map_status(s: dict) -> str:
    """X-2: the Status cell of one mapped column on Predict well's mapping step (HTML, numbers only), from
    validation.column_status: red = rows Not valid, orange = rows Outside typical range, as on Single point."""
    n, bad, empty, out = s["rows"], s["invalid"], s["empty"], s["outside"]
    parts = []
    if bad:
        parts.append(f'<span class="rop-msg-err">\u2715 {texts.count(bad, "row")} {texts.NAME_NOT_VALID.lower()}'
                     f'</span>')
    elif empty == n:
        parts.append(f'<span class="rop-msg-note">All {texts.count(n, 'row')} empty{" (filled)" if s["filled"] else ""}</span>')
    elif empty:
        parts.append(f'<span class="rop-msg-ok">\u2713 {n - empty} of {texts.count(n, 'row')} valid</span>'
                     f'<span class="rop-msg-note">{empty} empty{" (filled)" if s["filled"] else ""}</span>')
    else:
        parts.append(f'<span class="rop-msg-ok">\u2713 All {texts.count(n, 'row')} valid</span>')
    if out:
        parts.append(f'<span class="rop-msg-warn">\u25b2 {texts.count(out, "row")} {texts.NAME_OUTSIDE.lower()}'
                     f'</span>')
    return '<p class="rop-msg pw-mstat">' + "".join(parts) + "</p>"  # one part per line (narrow column)


def map_summary(statuses: dict) -> str:
    """X-2: the one line above the mapping table: how many mapped model inputs have rows outside the typical
    range (orange), or none (accent)."""
    k = sum(1 for s in statuses.values() if s["outside"])
    if not k:
        return '<p class="rop-msg rop-msg-ok pw-msum">\u2713 No input has rows outside the typical range</p>'
    verb = "has" if k == 1 else "have"
    return f'<p class="rop-msg rop-msg-warn pw-msum">\u25b2 {texts.count(k, "input")} {verb} ' + \
        'rows outside the typical range</p>'


def range_bar(c, g5, ranges, value, state, median=None, ends=False, labels=True):
    """Range bar (HTML): line = valid range, shaded segment = typical range, marker = the value. state: "ok"
    (accent dot), "warn" (amber triangle) or "err" (red cross); value None: no marker. The marker shape and the text
    message carry the state too, never colour alone. An open-ended valid range (depth) ends in an arrow.
    The typical segment is a light tint of the input's identity colour
    (charts.input_tint) on every page, and the median dot its full colour (charts.why_color), both from the one
    input palette (charts.INPUT_COLORS). median = a dot for the typical
    (median) value, labelled above; ends = the valid min / max labelled below
    (bounds rounded inward). Without them the bar is the Single point bar, unchanged.
    labels=False (the Model & limitations ranges table, whose columns give the numbers): the median dot
    and the valid ends are drawn without their number labels."""
    lo, hi = g5[c]
    r = ranges[c]
    open_end = hi == float("inf")
    hi_d = r["p99"] + (r["p99"] - lo) * 0.3 if open_end else hi
    span = (hi_d - lo) or 1.0

    def pos(v):
        return max(0.0, min(1.0, (v - lo) / span)) * 100

    t1, t2 = pos(r["p1"]), pos(r["p99"])
    tint = charts.input_tint(c)
    parts = ['<span class="rop-rbar-track"></span>',
             f'<span class="rop-rbar-typ" style="left:{t1:.1f}%;width:{max(t2 - t1, 1.0):.1f}%;background:{tint}"></span>']
    extra = ""
    if median is not None:
        m = pos(median)
        # the label is centred on the dot, but kept inside the bar near either end
        anchor = "left:0" if m < 12 else ("right:0" if m > 88 else f"left:{m:.1f}%;transform:translateX(-50%)")
        parts.append(f'<span class="rop-rbar-med" style="left:{m:.1f}%;background:{charts.why_color(c)}"></span>')
        if labels:
            parts.append(f'<span class="rop-rbar-medlab" style="{anchor}">{html.escape(rnum(median, c))}</span>')
        extra += f" Typical value (median) {rnum(median, c)} {texts.UNITS.get(c, '')}."
    if ends and labels:
        a, b = texts.range_bounds(c, lo, hi)
        parts.append(f'<span class="rop-rbar-end" style="left:0">{html.escape(a)}</span>')
        if b is not None:
            parts.append(f'<span class="rop-rbar-end" style="right:0">{html.escape(b)}</span>')
    if open_end:
        parts.append('<span class="rop-rbar-open">\u25b8</span>')
    where = "no value"
    if value is not None:
        glyph = {"ok": "", "warn": "\u25b2", "err": "\u2715"}[state]
        parts.append(f'<span class="rop-rbar-mk rop-rbar-{state}" style="left:{pos(value):.1f}%">{glyph}</span>')
        where = {"ok": "inside the typical range", "warn": "valid, outside the typical range",
                 "err": "outside the valid range"}[state]
    state_txt = "" if value is None and (median is not None or ends) else f" {where}."  # no value on Model & lim.
    label = (f"{texts.LABELS.get(c, c)}:{state_txt} Valid {valid_text(c, g5)}, typical {typical_text(c, ranges)}."
             + extra)
    cls = "rop-rbar rop-rbar-lab" if labels and (median is not None or ends) else "rop-rbar"
    return f'<div class="{cls}" role="img" aria-label="{html.escape(label)}">{"".join(parts)}</div>'


# ------------------------------------------------------------------ badges
def combo_box(combos):
    """One amber, non-blocking box listing each unusual combination (derived feature
    outside its typical range while its inputs are typical), from core.reliability.precheck."""
    if not combos:
        return
    lines = "".join(f"<p>▲ <strong>{texts.COMBO_PREFIX}:</strong> {html.escape(c['text'])}.</p>"
                    for c in combos)
    close = texts.COMBO_CLOSE.format(this="this combination" if len(combos) == 1 else "these combinations")
    st.markdown(f'<div class="rop-combo" role="note">{lines}<p>{html.escape(close)}</p></div>',
                unsafe_allow_html=True)


def combo_names(fs):
    return ", ".join(texts.feature_name(f) for f in fs)


def flag_badges(flag_row, data_row, pkg, out_typed=None, out_derived=None, combos=()):
    """Reliability badges. with out_typed / out_derived (Single point) the outside badge
    names only the inputs the user typed and mentions derived features once; when nothing is outside, a calm accent
    line "All inputs inside the typical range" replaces the gray badge."""
    names = flag_row["outside_features"]
    if out_typed is None:
        out_typed, out_derived = list(names), []
    if not names:
        msg("ok", "\u2713 All inputs inside the typical range")
    else:
        short = ", ".join(texts.feature_name(n) for n in out_typed[:3]) + (
            f" +{len(out_typed) - 3} more" if len(out_typed) > 3 else "")
        # Unusual combinations are named with formula, value and range; typed inputs come first
        combo_fs = [c["feature"] for c in combos]
        other_derived = [f for f in out_derived if f not in combo_fs]
        if short and other_derived:
            short += " (and the values derived from them)"
        if short and combo_fs:
            label = f"Outside the typical range: {short} and the combination {combo_names(combo_fs)}"
        elif combo_fs:
            label = f"{texts.COMBO_PREFIX}: {combo_names(combo_fs)}"
        else:
            label = f"Outside the typical range: {short or 'values derived from your inputs'}"
        plain = [n for n in names if n not in combo_fs]
        tip = ("Outside the typical range (typical range = training range [p1, p99]): "
               + ", ".join(texts.feature_label(n) for n in plain) + ". ") if plain else ""
        tip += "".join(f"{texts.COMBO_PREFIX}: {c['text']}. " for c in combos)
        st.badge(label, icon=":material/warning:", color="orange", help=tip + texts.RELIABILITY_HELP)
    for c in flag_row["filled_inputs"]:
        med = pkg.medians.get(c)
        st.badge(f"Value filled: {texts.feature_name(c)} (typical training value {med:.1f} {texts.UNITS[c]})",
                 icon=":material/edit_note:", color="gray",
                 help="The input was empty, so the model used the training median. " + texts.RELIABILITY_HELP)


# ------------------------------------------------------------------ why panel
def why_items(contrib_row, filled_names, k=5):
    """Top inputs in plain words with units; '(filled)' marks an input filled with the median."""
    from core import explain
    top, others, base = explain.top_contributions(contrib_row, k=k)
    items = [(texts.feature_label(f) + (" " + texts.CONTRIB_FILLED if f in filled_names else ""), v, f)
             for f, v in top] + [("All other inputs", others, None)]
    return items, base
