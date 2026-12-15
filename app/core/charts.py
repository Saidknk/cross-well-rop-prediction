"""Altair well-log track view (tokens, presets, marks).

build_track_view returns a Vega-Lite spec dict; pages render it with theme=None. One shared depth axis increasing
downward, linked hover crosshair, click-to-pick depth (Why panel), brush zoom from the overview strip,
adaptation-window band, early-mean reference rule, reliability strip, contributions track.

Replay: the bit depth is a Vega parameter named "bit". All reveal rules (inputs and actual
ROP above the bit; the model prediction at every depth; the calibrated prediction at the scored depths once the
bit has passed d0 + K) are Vega expressions on that parameter, so a page builds the spec once and
only changes the parameter value per step (no rebuild per step)."""
from __future__ import annotations

import json
import math

import altair as alt
import numpy as np
import pandas as pd

from . import texts
from .constants import K_M

# One meaning per colour (UAT changes report, section 2): red = "Not valid" (impossible value, must be fixed); orange =
# "Outside typical range" (accepted, less reliable); green = inside the typical range, or the error went down. The
# Outside orange is the Okabe-Ito vermilion (3.9:1 on white), apart in hue from the LightGBM line orange #D08000.
OUTSIDE_COLOR = "#D55E00"
NOT_VALID_COLOR = "#C62828"
# Colour tokens
TOKENS = {
    "light": dict(bg_plot="#FFFFFF", text="#1A1A1A", text2="#4D4D4D", border="#767676", rule="#D9D9D9",
                  actual="#1A1A1A", zeroshot="#D08000", halo=None, adapted="#0072B2", earlymean="#767676",
                  input_line="#767676", input_range="#767676", band_color="#000000", band_opacity=0.06,
                  evalstart="#767676", crosshair="#4D4D4D", brush_fill="#767676", brush_opacity=0.15,
                  brush_stroke="#767676", bitline="#1A1A1A", alarm="#D55E00", filled="#4D4D4D", out_hatch=OUTSIDE_COLOR,
                  contrib=("#1A1A1A", "#4D4D4D", "#767676")),
}  # light theme only
# The Out marks of the reliability strip are dark grey hatching (out_hatch), not the vermilion alarm colour, so nothing
# near the model-prediction orange is drawn outside the ROP track
# One meaning = one colour on Predict well, Replay, the run report and the PNG / SVG exports. Actual ROP black; model
# prediction orange (#D08000: 3.1:1 on white, so no dark halo is needed - black means "actual"); calibrated blue; simple
# baseline grey dotted.
# Reliability "option B" - inside the typical range = solid green, outside = orange hatching (TOKENS out_hatch lines on
# white, 1 px outline) in the reliability card AND the chart's Out strip; filled values = a small dark dot (TOKENS
# filled)
RELI_INSIDE = "#4E9A6B"
# Each input track has its own colour (Paul Tol "muted", colour-blind safe), used for its line (INPUT_LINE_WIDTH),
# title, light typical-range band (a tint of the same colour), hover text and - when it is one of the top 3 - its line
# in the Input effect track. (line, text): the text shade is the same hue darkened to >= 4.5:1 on white where the line
# colour is lighter (rpm, flow, mud density, inclination). Checked with CIEDE2000 (normal, deutan, protan, tritan): hook
# load darkened #999933 -> #747426 and mud density moved #B8A040 -> #A8A458 (further from the model orange under
# deuteranopia: 5.4 -> 8.6).
# INPUT_COLORS is the one input palette of the app - the identity colour of every model input (line / bar / dot, and its
# text shade). Every page and the run report read it through VAR_COLORS (the 8 inputs with a track), why_color /
# why_text_color and input_tint; no other file types an input colour. Depth is an earthy brown #795548 and the 3 derived
# inputs share one grey #4A4A4A, dashed where they are lines. Both chosen by CIEDE2000: Depth >= 18 from every input,
# result series and the UI navy; the grey >= 15 from the actual-ROP black, the baseline grey, Depth and every input and
# result; both >= 3:1 on white (6.6:1 and 8.9:1).
INPUT_COLORS = {"wob": ("#332288", "#332288"), "rpm": ("#44AA99", "#338073"), "torque": ("#882255", "#882255"),
                "flow": ("#3E9FD0", "#287CA6"), "spp": ("#AA4499", "#AA4499"),
                "mud_density": ("#A8A458", "#79763F"), "hook_load": ("#747426", "#747426"),
                "inclination": ("#CC6677", "#C34B5F"), "depth_m": ("#795548", "#795548"),
                "wob_x_rpm": ("#4A4A4A", "#4A4A4A"), "rotary_power_kW": ("#4A4A4A", "#4A4A4A"),
                "hydraulic_power_kW": ("#4A4A4A", "#4A4A4A")}
VAR_COLORS = {k: INPUT_COLORS[k] for k in ("wob", "rpm", "torque", "flow", "spp", "mud_density", "hook_load",
                                           "inclination")}  # the input tracks (same order as INPUT_TRACKS)
INPUT_TINT_ALPHA = 0.40  # the light tint of an input colour (typical-range band of the HTML range bars)
RANGE_KEY_FILL, RANGE_KEY_BORDER = "#E4E7EC", "#D0D5DD"  # the "Typical range band" legend swatch
INPUT_LINE_WIDTH = 1.6
A_BAND_OPACITY = 0.10  # X-3b: A's calibration band, a light tint of A's blue (Predict well and Replay alike)
A_BAND_TICK_PX = 14    # a 100 m depth label closer than this to a band tick is left out
A_BAND_CHAR_PX = 5.3   # mean width of a character of the band label (600 11px sans; 198 px for the 38 of F-4), for the fit test
RANGE_BAND_OPACITY = 0.10  # p1-p99 training range as a band in the track's own colour
# Track presets (px)
PRESETS = {
    "standard": dict(brush=32, axis=48, input=56, rop=216, rel=24, contrib=126, height=600),
    "wide": dict(brush=40, axis=48, input=96, rop=360, rel=32, contrib=204, height=760),
}
SPACING = 8
# Px a rendered chart needs beyond its track widths (padding, y-axis labels and title), measured with vl-convert; used
# to fit the Standard preset to the page column
CHART_OVERHEAD = 64  # re-measured with the new header (browser renders ~6 px wider than vl-convert)
MIN_STANDARD = dict(brush=32, input=40, rop=140, contrib=96)  # narrowest fitted widths; below them the chart scrolls
# 3-line track titles (name, name, unit) whenever an input track is narrower than 72 px, so no title runs into the next
# one ("Mud density" is 67 px wide at 12 px)
NARROW_TITLE = 72
TITLE_WORDS = {"mud_density": ["Mud", "density"], "hook_load": ["Hook", "load"],
               "inclination": ["Incli-", "nation"]}
FONT_SANS = "IBM Plex Sans, Segoe UI, system-ui, Arial, sans-serif"
FONT_MONO = "IBM Plex Mono, Consolas, ui-monospace, Courier New, monospace"
INPUT_TRACKS = [("wob", "WOB", "t"), ("rpm", "RPM", "rev/min"), ("torque", "Torque", "kN.m"),
                ("flow", "Flow", "L/min"), ("spp", "SPP", "kPa"), ("mud_density", "Mud density", "g/cm3"),
                ("hook_load", "Hook load", "kN"), ("inclination", "Inclination", "deg")]
DASH_ZS, DASH_EM, DASH_RANGE, DASH_EVAL = [6, 4], [2, 4], [2, 4], [4, 4]
ZS_WIDTH = 2.5  # the model line without the dark halo, a little thicker
# Rolling recalibration and trailing mean of the measured ROP on the ROP track (Predict well toggle "Show rolling and
# trailing mean"): the colours of their error tiles (ERROR_BAR), the trailing mean dotted like its tile
ROLLING_LINE = dict(color="#009E73", strokeWidth=2)
# UAT C-11: the trailing-mean dots were too thin and disappeared under the green line: larger round dots
# (3.5 px, a dot every 6 px); the guide (ui/chart_guide.py) and Replay draw them from this same spec
DASH_TM = [0.1, 6]
TRAILING_LINE = dict(color="#5E3C99", strokeWidth=3.5, strokeDash=DASH_TM, strokeCap="round")
BELOW_BIT_OPACITY = 0.70  # Replay predictions below the bit (not drilled yet) are
# lighter; 0.70 is the lowest value in the requested 60-70 % that keeps the blue line >= 3:1 on white (3.04)
# Tick format per input track, so two labels never touch in a 56 px track (1366) or 96 px (1920)
TICK_FORMAT = {"wob": ".0f", "rpm": ".0f", "torque": ".0f", "flow": "~s", "spp": "~s", "mud_density": ".1f",
               "hook_load": "~s", "inclination": ".0f"}
HATCH_PX = 8
FOLLOW_SPAN_M = 300  # the depth window of a zoomed view: Replay's "Follow the bit" (ui/replay_player.py) and the
# "Show them" steps of Predict well ROP (UAT C-56)


def out_spans(inside, depth):
    """The depth spans outside the typical range, in depth order: [(first depth, last depth)] of each run of
    consecutive depths whose inputs are not all inside (inside: bool array, depth: the depths, same order)."""
    import numpy as _np
    idx = _np.flatnonzero(~_np.asarray(inside, bool))
    if not len(idx):
        return []
    cuts = _np.flatnonzero(_np.diff(idx) > 1)
    starts, ends = _np.r_[idx[0], idx[cuts + 1]], _np.r_[idx[cuts], idx[-1]]
    return [(float(depth[s]), float(depth[e])) for s, e in zip(starts, ends)]


def follow_window(d, dmin, dmax, span=FOLLOW_SPAN_M):
    """A window of `span` m centred on depth d, kept inside [dmin, dmax] (as Replay's Follow the bit)."""
    span = min(span, dmax - dmin)
    lo = min(max(d - span / 2, dmin), dmax - span)
    return [lo, lo + span]


def zoomed(spec, window):
    """A track-view spec opened zoomed to the depth window: the initial value of the Overview brush (the tracks'
    y domains follow it). Only the root params are copied, so the cached spec is not changed."""
    spec = dict(spec)
    spec["params"] = [dict(p, value={"y": list(window)}) if p.get("name") == "brush" else p for p in spec["params"]]
    return spec
AXIS_FORMAT = ".6~r"  # no thousands separators
# The Why track sits right of the ROP track (it explains the model line), the Out/Fill strip after it
# The page shows the long title, caption, selector, smoothing switch, legend and average-effect bars above the chart
# (app_pages/predict_well.py); the track keeps a short title. One input: filled area from 0 in its own colour (solid up,
# tint down). All top 3: thick lines, each in its own colour
# yellow).
WHY_TITLE = "Input effects (SHAP): effect of each input on the predicted ROP (m/h)"  # no second "Why this prediction"
WHY_CAPTION = "Right of 0 = pushes ROP up, left = pushes it down."
WHY_TRACK_TITLE = ["", "Input effect", "m/h"]
WHY_ALL = "all"  # why_show value for "All top 3"
# Blue and orange are kept for the two predictions in the ROP track only. Each input has one colour everywhere (input
# track, Why line, legend, hover text, bar labels): its VAR_COLORS colour. Inputs with no input track: depth brown, the
# 3 derived inputs one grey, dashed so two of them stay apart. One "pushes up / pushes down" pair for the whole page
# (Why fill view, section 5 bars): teal / dark red from ColorBrewer (BrBG / RdYlBu ends), apart in hue and lightness,
# and away from the prediction blue and orange also under simulated deutan / protan / tritan vision (CIELAB difference
# >= 44 to the orange, >= 17 to the blue).
WHY_NEUTRAL = INPUT_COLORS["wob_x_rpm"][0]  # the derived inputs (no input track), dashed (#4A4A4A)
WHY_DEPTH = INPUT_COLORS["depth_m"][0]  # depth brown (#795548)
WHY_NEUTRAL_DASH = {"wob_x_rpm": [6, 3], "rotary_power_kW": [2, 3], "hydraulic_power_kW": [8, 3, 2, 3]}
WHY_LINE_WIDTH = 2.5
# No up / down colour pair (teal and rose are input colours). One input shown: its area in its own colour,
# solid where it pushes ROP up (right of 0), a light tint where it pushes it down (left of 0). "Explain one depth":
# every bar in the app navy (WHY_BAR); the side of 0 and the signed value give the direction.
WHY_UP_OPACITY, WHY_DOWN_OPACITY = 0.85, 0.28
WHY_AREA_OPACITY = WHY_UP_OPACITY
WHY_BAR = "#1F3A5F"
WHY_ZERO = "#1A1A1A"
WHY_SMOOTH_M = 10.0
WHY_SLOWER, WHY_FASTER = "← slower", "faster →"
# The Why selector and smoothing switch are Vega parameters bound to inputs drawn with the chart, so a change redraws in
# the browser only (no Streamlit rerun, no new spec).
WHY_SHOW_P, WHY_SMOOTH_P = "why_show", "why_smooth"
WHY_SHOW_LABEL, WHY_SMOOTH_LABEL, WHY_ALL_LABEL = "Show", "Smooth (10 m average)", "All top 3"
OUT_TIP = "Out: at least one input is outside the typical training range at this depth (hatched = yes)"
FILL_TIP = "Fill: an input was empty in the file and was filled with its typical training value (dot = yes)"


def tooltip_expr(tooltip: list) -> str:
    """A list of alt.Tooltip (field with optional format, title) as one Vega object expression, in the same order:
    {"Depth (m)": format(datum['depth_m'], '.0f'), "Weight on bit (t)": datum['tt_wob'], ...}. The hover marks use
    "nearest", so the tooltip is read from a Voronoi cell whose datum wraps the row (datum.datum)."""
    parts = []
    row = "(datum.datum || datum)"
    for tip in tooltip:
        d = tip.to_dict()
        field = d["field"].split(":")[0]
        val = f"format({row}['{field}'], '{d['format']}')" if d.get("format") else f"{row}['{field}']"
        parts.append(f"{json.dumps(d.get('title', field), ensure_ascii=False)}: {val}")
    return "{" + ", ".join(parts) + "}"


def why_palette(top: list[str] | None) -> dict[str, str]:
    """{input: line colour} for the top 3 inputs: an input's own track colour (VAR_COLORS), depth brown, a derived
    input (no input track) the derived grey."""
    return {f: why_color(f, top) for f in list(top or [])[:3]}


def why_color(f: str | None, top: list[str] | None = None) -> str:
    """The one line / fill colour of input f (INPUT_COLORS): its input-track colour; depth brown; derived inputs
    the derived grey."""
    return INPUT_COLORS[f][0] if f in INPUT_COLORS else WHY_NEUTRAL


def why_text_color(f: str | None, top: list[str] | None = None) -> str:
    """The text colour of input f (legend name, hover text): its track's text shade (>= 4.5:1 on white)."""
    return INPUT_COLORS[f][1] if f in INPUT_COLORS else WHY_NEUTRAL


def input_tint(f: str, alpha: float = INPUT_TINT_ALPHA) -> str:
    """A light tint of input f's identity colour (why_color at alpha over white), as a hex colour - the
    typical-range band of the HTML range bars (Single point, Model & limitations)."""
    c = why_color(f)
    return "#" + "".join(f"{round(255 - (255 - int(c[i:i + 2], 16)) * alpha):02X}" for i in (1, 3, 5))


def why_dash(f: str) -> list[int] | None:
    """Line dash of input f in the Why track: solid for the measured inputs and depth, dashed for derived ones."""
    return None if f in VAR_COLORS or f == "depth_m" else WHY_NEUTRAL_DASH.get(f, [6, 3])


def why_shown(feats: list[str], show: str) -> list[str]:
    """The features drawn in the Why track: all top 3, or the one selected (when it is one of them)."""
    top = list(feats or [])[:3]
    return [show] if show in top else top


def rolling_depth_mean(depth: np.ndarray, v: np.ndarray, width: float = WHY_SMOOTH_M) -> np.ndarray:
    """Centred depth-window mean: at depth d, the mean of the values with d - width/2 <= depth < d + width/2
    (10 one-metre bins for width 10). Works on unsorted depths and gaps; NaN values are left out."""
    depth = np.asarray(depth, dtype=float)
    v = np.asarray(v, dtype=float)
    order = np.argsort(depth, kind="stable")
    d, x = depth[order], v[order]
    ok = ~np.isnan(x)
    cs = np.concatenate([[0.0], np.cumsum(np.where(ok, x, 0.0))])
    cn = np.concatenate([[0], np.cumsum(ok)])
    lo = np.searchsorted(d, d - width / 2, side="left")
    hi = np.searchsorted(d, d + width / 2, side="left")
    n = cn[hi] - cn[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(n > 0, (cs[hi] - cs[lo]) / np.maximum(n, 1), np.nan)
    out = np.empty_like(m)
    out[order] = m
    return out
# the track titles' lines (12 px, baseline top): the first of the 3 lines starts TITLE_TOP px above the plot
TITLE_TOP, TITLE_LINE = 44, 40 / 3  # measured with vl-convert (title offset 4 px, 3 lines in 40 px)


def _title(lines, t, color=None):
    # Frame "group" anchors the title at the track's own plot, not at the depth-axis labels beside it
    return alt.TitleParams(text=lines, font=FONT_SANS, fontSize=12, fontWeight=400, color=color or t["text2"],
                           anchor="start", frame="group", offset=4)


def a_band(d0: float, K: float, dmax: float) -> dict:
    """X-3b: A's calibration band, ONE definition for the Predict well chart (Altair) and the Replay player
    (canvas): the depths d0 .. d0 + K that adaptation.run fits A on (depth < d0 + K, so exactly K m), cut at the
    end of the well; the label with those depths (and a short form for a narrow track); the two depth-axis ticks;
    the tint. The dashed line at the end is the evaluation start (d0 + K) both pages already draw."""
    end = min(d0 + K, dmax)
    short = f"A fitted here ({d0:g}\u2013{end:g} m)"
    label = f"A fitted here ({d0:g}\u2013{end:g} m, first {K:g} m)" if end == d0 + K else short
    return dict(start=float(d0), end=float(end), label=label, short=short, ticks=[float(d0), float(end)],
                opacity=A_BAND_OPACITY, tick_px=A_BAND_TICK_PX)


def a_band_label(band: dict, width_px: float) -> str:
    """The band label that fits a track of width_px (right-aligned 6 px from its edge), else the short form."""
    return band["label"] if len(band["label"]) * A_BAND_CHAR_PX <= width_px - 12 else band["short"]


def depth_labels(grid: list, band: dict, px_per_m: float) -> list:
    """The 100 m depth labels without those that would overlap a band tick (closer than A_BAND_TICK_PX)."""
    return [g for g in grid if all(abs(g - v) * px_per_m >= A_BAND_TICK_PX for v in band["ticks"])]


def _y(depth_axis=False, depth_grid=None):
    """depth_axis=True: the depth numbers, on the right of the narrow depth view (the depth axis is its
    own view between Overview and WOB, so its title "Depth / (m)" is an ordinary track title over the numbers)."""
    axis = alt.Axis(title=None, labels=depth_axis, ticks=False, domain=False, grid=not depth_axis, labelPadding=4,
                    values=depth_grid, labelFont=FONT_MONO, **(dict(orient="right") if depth_axis else {}))
    return alt.Y("depth_m:Q", scale=alt.Scale(reverse=True, zero=False, nice=False,
                                              domain={"param": "brush", "encoding": "y"}), axis=axis)


def _merge_spans(depths, mask):
    spans, start, prev = [], None, None
    for d, m in zip(depths, mask):
        if m and start is None:
            start = prev = d
        elif m and d - prev <= 1.0 + 1e-9:
            prev = d
        elif m:
            spans.append((start, prev + 1.0))
            start = prev = d
        elif start is not None:
            spans.append((start, prev + 1.0))
            start = None
    if start is not None:
        spans.append((start, prev + 1.0))
    return spans


def prepare(result: pd.DataFrame) -> pd.DataFrame:
    """result: DataFrame with depth_m, the 9 inputs (NaN = filled), rop (NaN = unknown), zero_shot, adapted,
    is_eval, outside_features, filled_inputs and optional contribution columns c_<feature>.
    Applies: adapted is drawn only on evaluation rows."""
    df = result.copy()
    if "adapted" in df and df["adapted"].notna().any():
        df["adapted_plot"] = np.where(df["is_eval"], df["adapted"], np.nan)
    else:
        df["adapted_plot"] = np.nan
    if "rop" not in df:
        df["rop"] = np.nan
    if "reliability_flag" not in df:
        df["reliability_flag"] = ""
    return df


CHAR_PX = 7.5  # IBM Plex Mono 12 px advance width (approx.), used to keep tick labels apart


def _tick_text(v, fmt):
    if fmt == "~s":
        return f"{v / 1000:g}k" if abs(v) >= 1000 else f"{v:g}"
    return format(v, fmt)


def _ticks(dom, width, fmt):
    """Tick values for a narrow track. Steps are tried from coarse to fine (5, 2.5, 2, 1 x 10^k); the
    first step that gives two values whose labels do not touch at this pixel width wins (widest pair). If no
    step works, one round tick nearest the centre."""
    lo, hi = dom
    span = hi - lo
    if span <= 0:
        return [lo]

    def px(v):
        return (v - lo) / span * width

    def lab(v):
        return CHAR_PX * len(_tick_text(v, fmt))

    e = int(np.floor(np.log10(span)))
    single = None
    for k in (e, e - 1):
        for m in (5, 2.5, 2, 1):
            step = m * 10.0 ** k
            first = np.ceil(lo / step) * step
            vals = [round(float(first + i * step), 10) for i in range(int((hi - first) / step + 1e-9) + 1)]
            vals = [v for v in vals if lo <= v <= hi]
            if single is None and vals:
                mid = (lo + hi) / 2
                single = min(vals, key=lambda v: abs(v - mid))
            best = None
            for i, x1 in enumerate(vals):
                for x2 in vals[i + 1:]:
                    fits = (px(x2) - px(x1) >= (lab(x1) + lab(x2)) / 2 + 6 and px(x1) >= lab(x1) / 2 - 2
                            and width - px(x2) >= lab(x2) / 2 - 2)
                    if fits and (best is None or px(x2) - px(x1) > px(best[1]) - px(best[0])):
                        best = (x1, x2)
            if best:
                return list(best)
    return [single if single is not None else (lo + hi) / 2]


def _domain(*arrays, zero=False, pad=0.0):
    """Fixed x domain over the given values. pad = share of the span added on each side, so a value at the
    edge of the domain (e.g. a constant mud density at p1) is drawn inside the track, not on its border."""
    v = np.concatenate([np.asarray(a, dtype=float).ravel() for a in arrays])
    v = v[~np.isnan(v)]
    if len(v) == 0:
        return [0.0, 1.0]
    lo, hi = (0.0 if zero else float(v.min())), float(v.max())
    if hi <= lo:
        hi = lo + (abs(lo) * 0.05 or 1.0)
        lo = lo - (abs(lo) * 0.05 or 0.0)
    if pad:
        d = (hi - lo) * pad
        lo, hi = (lo if zero else lo - d), hi + d
    return [lo, hi]


def total_width(P: dict, with_contrib: bool = False) -> int:
    """Rendered width of a track view in px (tracks, spacing and CHART_OVERHEAD)."""
    return sum(_widths(P, with_contrib)) + CHART_OVERHEAD


def fit_preset(preset: str, avail: float | None = None, with_contrib: bool = False) -> dict:
    """Track widths for a page column avail px wide: the zoom, input and Why tracks shrink
    proportionally first (down to MIN_STANDARD), the ROP track only after them. Wide is fitted too
    (it keeps its wider tracks where they fit, e.g. without the input tracks), so neither preset needs a
    horizontal scrollbar; only a column narrower than the MIN_STANDARD widths still scrolls."""
    P = dict(PRESETS[preset])
    if not avail or total_width(P, with_contrib) <= avail:
        return P
    flex = {"brush": 1, "input": 8, **({"contrib": 1} if with_contrib else {})}
    room = sum((P[k] - MIN_STANDARD[k]) * n for k, n in flex.items())
    f = min(1.0, (total_width(P, with_contrib) - avail) / room)
    for k in flex:
        P[k] = int(math.floor(P[k] - (P[k] - MIN_STANDARD[k]) * f))
    over = total_width(P, with_contrib) - avail
    if over > 0:
        P["rop"] = max(MIN_STANDARD["rop"], P["rop"] - over)
    return P


def build_track_view(result: pd.DataFrame, d0: float, K: float, ranges: dict, medians: dict, preset: str = "standard",
                     early_mean_value: float | None = None,
                     contrib_features: list[str] | None = None, bit_depth: float | None = None,
                     title: str = "ROP prediction vs depth", interactive: bool = True,
                     fit_width: float | None = None, inputs: bool = True, why_show: str = WHY_ALL,
                     why_smooth: bool = True, rolling: bool = False, legend: bool = True) -> dict:
    """bit_depth: None for a full well; a number for Replay (adds the Vega parameter "bit").
    legend: False on the Predict well ROP page (UAT C-10): the key row and the guide are HTML above the chart, so the
    chart keeps only its input-effect key (with SHAP); the file exports keep the full legend.
    why_show: WHY_ALL (the top 3 contributions as lines) or one of contrib_features (a filled area);
    why_smooth: the Why track draws the 10 m centred mean of each effect (display only; the tooltip gives both).
    interactive=False leaves out the hover / pick layers (tooltips, crosshair) for file exports.
    fit_width: width of the page column in px when it is narrower than the preset.
    inputs=False (Predict well default view): no input tracks; the ROP track takes their width, so the
    chart keeps the same total width. The tooltip still lists every input.
    rolling=True (Predict well toggle and its exports; never Replay): the rolling recalibration and the
    trailing mean of the measured ROP on the ROP track, both or neither, on the scored depths only, each with a
    legend entry and a hover row."""
    t = TOKENS["light"]
    P = fit_preset(preset, fit_width, bool(contrib_features))
    narrow = P["input"] < NARROW_TITLE
    if not inputs:
        P = dict(P, rop=P["rop"] + 8 * (P["input"] + SPACING), input=0)

    def ttl(*lines):  # every track has 3 title lines (bottom line = unit row), so the plots stay aligned
        return list(lines) + [""] * (3 - len(lines))
    H = P["height"]
    replay = bit_depth is not None
    df = prepare(result)
    # Both series or none (the trailing mean is the reference of the rolling recalibration)
    show_rl = bool(rolling and not replay and "is_eval" in df
                   and all(c in df and df[c].notna().any() for c in ("rolling", "trailing_mean"))
                   and df["is_eval"].astype(bool).any())
    if show_rl:
        scored = df["is_eval"].astype(bool).to_numpy()
        df["rolling_plot"] = np.where(scored, df["rolling"], np.nan)
        df["trailing_plot"] = np.where(scored, df["trailing_mean"], np.nan)
    # Every Why view is in the spec; the Vega parameters why_show / why_smooth pick one in the browser (no Python
    # rerun). The data carry the 10 m mean (s_) and the input value (x_) of all top 3 inputs.
    feats = list(contrib_features or [])[:3]
    if feats and why_show not in [WHY_ALL] + feats:
        why_show = WHY_ALL
    for f in feats:  # the 10 m mean drawn when smoothing is on (display only)
        df[f"s_{f}"] = rolling_depth_mean(df["depth_m"], df[f"c_{f}"])
    keep = ["depth_m"] + [c for c, _, _ in INPUT_TRACKS] + ["rop", "zero_shot", "adapted_plot", "reliability_flag"]
    keep += ["rolling_plot", "trailing_plot"] if show_rl else []
    keep += [c for c in df.columns if c.startswith("c_")]
    keep += [f"{p}_{f}" for f in feats for p in ("s", "x") if f"{p}_{f}" in df.columns]
    main = df[[c for c in keep if c in df.columns]]  # one copy of the well data, attached at the top level
    dmin, dmax = float(df["depth_m"].min()), float(df["depth_m"].max() + 1)
    grid = list(range(int(math.ceil(dmin / 100) * 100), int(dmax) + 1, 100))
    hover = alt.selection_point(name="hover", nearest=True, on="pointerover", fields=["depth_m"], empty=False,
                                clear="pointerout")
    has_actual = bool(df["rop"].notna().any())
    adapt_on = f"bit >= {d0 + K}"

    def above(field):  # Replay: known only above the bit
        return f"datum.depth_m < bit ? datum['{field}'] : null" if replay else f"datum['{field}']"

    def pred(field, extra=None):
        """Replay, : predictions are drawn above AND below the bit, so above the bit they
        can be compared with the actual ROP (drawn below the bit only, they would vanish at the end
        of the well). extra: a condition on the bit (the calibrated prediction needs bit >= d0 + K)."""
        if not (replay and extra):
            return f"datum['{field}']"
        return f"{extra} ? datum['{field}'] : null"

    ab = a_band(d0, K, dmax)  # X-3b: the band as on Replay (one shared definition)
    band = pd.DataFrame({"y": [ab["start"]], "y2": [ab["end"]]})
    # every track carries the full depth extent, so all default y domains are identical (no brush = whole well)
    extent = alt.Chart(pd.DataFrame({"y": [dmin, dmax]})).mark_point(opacity=0).encode(y="y:Q", x=alt.value(0))
    evalstart = pd.DataFrame({"y": [d0 + K]})
    one = pd.DataFrame({"k": [0]})

    def band_layer(width):
        return alt.Chart(band).mark_rect(color=t["adapted"], opacity=ab["opacity"]).encode(
            y="y:Q", y2="y2:Q", x=alt.value(0), x2=alt.value(width))

    def band_text(width):  # X-3b: right side, just above the dashed line, on a white halo (as on Replay)
        lab = pd.DataFrame({"y": [ab["end"]], "label": [a_band_label(ab, width)]})
        kw = dict(align="right", baseline="bottom", dx=-6, dy=-4, font=FONT_SANS, fontSize=11, fontWeight=600)
        enc = dict(x=alt.value(width), y="y:Q", text="label:N")
        return [alt.Chart(lab).mark_text(color="#FFFFFF", stroke="#FFFFFF", strokeWidth=3, strokeJoin="round",
                                         **kw).encode(**enc),
                alt.Chart(lab).mark_text(color=t["adapted"], **kw).encode(**enc)]

    def eval_layer(width):
        return alt.Chart(evalstart).mark_rule(color=t["evalstart"], strokeWidth=1, strokeDash=DASH_EVAL).encode(
            y="y:Q", x=alt.value(0), x2=alt.value(width))

    def cross_layer(width):
        if not interactive:
            return None
        return alt.Chart().mark_rule(color=t["crosshair"], strokeWidth=1).encode(
            y="depth_m:Q", x=alt.value(0), x2=alt.value(width)).transform_filter(hover)

    def bit_layer(width):
        if not replay:
            return None
        return alt.Chart(one).transform_calculate(y="bit").mark_rule(color=t["bitline"], strokeWidth=2).encode(
            y="y:Q", x=alt.value(0), x2=alt.value(width))

    # A missing calibrated value says why (the first 150 m are the calibration window)
    ad_val = pred("adapted_plot", adapt_on if replay else None)
    no_ad = (f"'\u2013 (calibration applies below the first {K_M:g} m)'" if has_actual else
             "'\u2013 (needs actual ROP)'")
    tt_calc = {}

    def tt_text(name, expr, missing="'\u2013'"):  # a hidden or missing value prints "\u2013", never "null"
        tt_calc[f"{name}_v"] = expr
        tt_calc[name] = f"isValid(datum.{name}_v) ? format(datum.{name}_v, '.2f') : {missing}"

    for c, _, _ in INPUT_TRACKS:
        tt_text(f"tt_{c}", above(c))
    tt_text("tt_rop", above("rop"))
    tt_text("tt_zs", pred("zero_shot"))
    tt_text("tt_ad", ad_val, f"(datum.depth_m < {d0 + K} || !{str(has_actual).lower()} ? {no_ad} : '\u2013')")
    if show_rl:
        tt_text("tt_rl", "datum['rolling_plot']")
        tt_text("tt_tm", "datum['trailing_plot']")
    # X-7: the Baseline row, where the baseline line is drawn (from d0 + K down; in Replay once A is on)
    tt_em = has_actual and early_mean_value is not None
    if tt_em:
        em_on = f"datum.depth_m >= {d0 + K}" + (f" && {adapt_on}" if replay else "")
        tt_text("tt_em", f"{em_on} ? {float(early_mean_value)!r} : null")
    tooltip = [alt.Tooltip("depth_m:Q", title="Depth (m)", format=".0f")]
    tooltip += [alt.Tooltip(f"tt_{c}:N", title=f"{texts.LABELS[c]} ({u})") for c, _, u in INPUT_TRACKS]
    tooltip += [alt.Tooltip("tt_rop:N", title="Actual ROP (m/h)"),
                alt.Tooltip("tt_zs:N", title=f"{texts.NAME_ZS} (m/h)"),  # X-7: the names of the legend and tiles
                alt.Tooltip("tt_ad:N", title=f"{texts.NAME_CAL} (m/h)"),
                alt.Tooltip("reliability_flag:N", title="Reliability")]
    if tt_em:  # above the Reliability row
        tooltip[-1:-1] = [alt.Tooltip("tt_em:N", title=f"{texts.SERIES_SHORT['early_mean']} (m/h)")]  # fits the tip
    if show_rl:
        tooltip[-1:-1] = [alt.Tooltip("tt_rl:N", title=f"{texts.NAME_ROLL} (m/h)"),
                          alt.Tooltip("tt_tm:N", title=f"{texts.NAME_TM.split(' (')[0]} (m/h)")]
    # The Why track's features, in plain words, also in the hover tooltip. one row per shown input, "<value> <unit> →
    # <effect> m/h" (e.g. "95 rev/min → −4.8 m/h"), plus the 10 m mean when smoothed.
    # A row of an input that is not shown is undefined (datum.__none__), and the tooltip leaves it out.
    for f in feats:
        unit = texts.FEATURE_UNITS.get(f, "")
        val = (f"(isValid(datum['x_{f}']) ? format(datum['x_{f}'], '.4~r') + ' {unit}' : 'filled')"
               if f"x_{f}" in df.columns else "''")
        eff = f"format(datum['c_{f}'], '+.1f') + ' m/h'"
        avg = f"(why_smooth ? ' (10 m avg ' + format(datum['s_{f}'], '+.1f') + ')' : '')"
        tt_calc[f"tt_why_{f}"] = (f"({WHY_SHOW_P} == '{WHY_ALL}' || {WHY_SHOW_P} == '{f}') ? "
                                  f"{val} + ' → ' + {eff} + {avg} : datum.__none__")
        tooltip.append(alt.Tooltip(f"tt_why_{f}:N", title=texts.feature_name(f)))
    tt_expr = tooltip_expr(tooltip)

    hover_views, pick_views = [], []

    def hover_layer(x, with_pick=False):
        if not interactive:
            return None
        name = f"hover_{len(hover_views)}"
        hover_views.append(name)
        if with_pick:
            pick_views.append(name)
        # The tooltip is one Vega object expression (same rows, titles and texts as the encoding list): a Why row whose
        # input is not shown is undefined there, and the tooltip leaves it out (an encoded tooltip field would print
        # "undefined")
        return alt.Chart().transform_calculate(**tt_calc).mark_point(
            opacity=0, size=40, tooltip={"expr": tt_expr}).encode(y="depth_m:Q", x=x).properties(name=name)

    def finish(layers, width, ttl, color=None):
        layers = [extent] + [l for l in layers if l is not None]
        return alt.layer(*layers).encode(y=_y(False, grid)).properties(width=width, height=H,
                                                                       title=_title(ttl, t, color))

    views = []
    # overview / brush strip (always the whole well: zero-shot, or actual when known)
    ov = alt.Chart().transform_calculate(ov=("datum.rop" if has_actual and not replay else "datum.zero_shot"))
    overview = ov.mark_line(color=t["actual"] if has_actual and not replay else t["zeroshot"], strokeWidth=1).encode(
        x=alt.X("ov:Q", axis=None),
        y=alt.Y("depth_m:Q", scale=alt.Scale(reverse=True, zero=False, nice=False), axis=None),
        order="depth_m:Q").properties(name="overview", width=P["brush"], height=H, title=_title(["Overview"] + (["actual", "ROP"] if has_actual and not replay else ["model", "ROP"]), t))
    views.append(overview)
    # depth axis: a 1 px view whose right-hand axis carries the depth numbers, titled like a track
    # X-3b: blue ticks at the band's start and end (as on Replay); a 100 m label that would overlap one is left out.
    # clip=False: the marks sit right of the 1 px view (where the axis labels are), and a brush-bound view clips
    tick_df = pd.DataFrame({"depth_m": ab["ticks"], "label": [f"{v:g}" for v in ab["ticks"]]})
    tick_chart = alt.Chart(tick_df).transform_filter({"param": "brush", "empty": True})  # inside the zoom window
    tick_layers = [tick_chart.mark_text(align="left", baseline="middle", dx=4, font=FONT_MONO, fontSize=12,
                                                fontWeight=600, color=t["adapted"], clip=False).encode(x=alt.value(1),
                                                                                           text="label:N"),
                   tick_chart.mark_rule(color=t["adapted"], strokeWidth=1, clip=False).encode(x=alt.value(-5),
                                                                                         x2=alt.value(0))]
    views.append(alt.layer(extent, *tick_layers).encode(
        y=_y(True, depth_labels(grid, ab, H / (dmax - dmin)))).properties(
        width=1, height=H, title=_title(["", "Depth", "(m)"], t)))
    # input tracks
    for col, name, unit in (INPUT_TRACKS if inputs else []):
        w = P["input"]
        rng = ranges[col]
        dom = _domain(df[col], [rng["p1"], rng["p99"]], pad=0.05)
        xs = alt.X("v:Q", title=None, scale=alt.Scale(domain=dom, zero=False, nice=False),
                   axis=alt.Axis(values=_ticks(dom, w, TICK_FORMAT[col]), labelOverlap="greedy", grid=True,
                                 labelFont=FONT_MONO, format=TICK_FORMAT[col]))
        c_line, c_text = VAR_COLORS[col]
        # Training range p1-p99 as a light band in the track's colour
        rules = alt.Chart(pd.DataFrame({"v": [rng["p1"]], "v2": [rng["p99"]], "y": [dmin], "y2": [dmax]})
                          ).mark_rect(color=c_line, opacity=RANGE_BAND_OPACITY).encode(
            x=xs, x2="v2:Q", y="y:Q", y2="y2:Q")
        line = alt.Chart().transform_calculate(v=above(col)).mark_line(
            color=c_line, strokeWidth=INPUT_LINE_WIDTH).encode(x=xs, order="depth_m:Q")
        miss = result[col].isna().to_numpy() if col in result else np.ones(len(result), bool)
        filled = result[["depth_m"]].assign(v=np.where(miss, medians.get(col, np.nan), np.nan)).dropna()
        fl = None
        if len(filled):
            fl = alt.Chart(filled).mark_point(filled=False, color=c_line, size=16).encode(x=xs)
            if replay:
                fl = fl.transform_filter("datum.depth_m < bit")
        views.append(finish([rules, band_layer(w), line, fl, eval_layer(w), cross_layer(w), bit_layer(w),
                             hover_layer(alt.X(f"{col}:Q", scale=alt.Scale(domain=dom)))],
                            w, (TITLE_WORDS.get(col, ["", name]) if narrow else ["", name]) + [unit],
                            color=c_text))
    # ROP track
    w = P["rop"]
    rop_dom = _domain(df["rop"], df["zero_shot"], df["adapted_plot"],
                      [early_mean_value if early_mean_value is not None else np.nan],
                      *([df["rolling_plot"], df["trailing_plot"]] if show_rl else []), zero=True)
    xr = alt.X("x:Q", title="ROP (m/h)", scale=alt.Scale(domain=rop_dom, nice=True),
               axis=alt.Axis(tickCount=4, grid=True, labelFont=FONT_MONO))
    # X-3b: the band label is drawn before the lines (as on Replay), so it never covers a line
    rop_layers = [band_layer(w), *(band_text(w) if not replay else []), eval_layer(w)]
    if has_actual:
        rop_layers.append(alt.Chart().transform_calculate(x=above("rop")).mark_line(
            color=t["actual"], strokeWidth=1).encode(x=xr, order="depth_m:Q"))
    # In Replay each prediction is drawn twice - full opacity above the bit, BELOW_BIT_OPACITY below it (not drilled
    # yet). Both parts include the bit row, so the line has no gap at the bit.
    parts = [("datum.depth_m <= bit", 1.0), ("datum.depth_m >= bit", BELOW_BIT_OPACITY)] if replay else [(None, 1.0)]

    def split(expr, cond):
        return expr if cond is None else f"{cond} ? ({expr}) : null"
    zs = pred("zero_shot")
    for cond, op in parts:
        if t["halo"]:
            rop_layers.append(alt.Chart().transform_calculate(x=split(zs, cond)).mark_line(
                color=t["halo"], strokeWidth=4, strokeDash=DASH_ZS, strokeCap="butt", strokeOpacity=op).encode(
                x=xr, order="depth_m:Q"))
        rop_layers.append(alt.Chart().transform_calculate(x=split(zs, cond)).mark_line(
            color=t["zeroshot"], strokeWidth=ZS_WIDTH, strokeDash=DASH_ZS, strokeCap="butt", strokeOpacity=op).encode(
            x=xr, order="depth_m:Q"))
    if df["adapted_plot"].notna().any():
        for cond, op in parts:
            rop_layers.append(alt.Chart().transform_calculate(x=split(ad_val, cond)).mark_line(
                color=t["adapted"], strokeWidth=2, strokeOpacity=op).encode(x=xr, order="depth_m:Q"))
    if show_rl:  # the dotted trailing mean on top of the solid rolling line: the two often overlap, and
        # the green line then shows between the purple dots
        for col, mk in (("rolling_plot", ROLLING_LINE), ("trailing_plot", TRAILING_LINE)):
            rop_layers.append(alt.Chart().transform_calculate(x=f"datum['{col}']").mark_line(**mk).encode(
                x=xr, order="depth_m:Q"))
    show_em = has_actual and early_mean_value is not None
    if show_em:
        em = alt.Chart(pd.DataFrame({"x": [early_mean_value], "y": [d0 + K], "y2": [dmax]})).mark_rule(
            color=t["earlymean"], strokeWidth=1.5, strokeDash=DASH_EM).encode(
            x=xr, y="y:Q", y2="y2:Q",
            tooltip=[alt.Tooltip("x:Q", title=texts.SERIES["early_mean"] + " (m/h)", format=".2f")])
        rop_layers.append(em.transform_filter(adapt_on) if replay else em)
    # the adaptation-window and evaluation-start labels sit in the legend, not on the curves
    rop_layers += [cross_layer(w), bit_layer(w)]
    if replay:
        rop_layers.append(alt.Chart(one).transform_calculate(y="bit", label="'Bit ' + format(bit, '.0f') + ' m'")
                          .mark_text(align="right", baseline="bottom", dx=-4, dy=-2, font=FONT_SANS, fontSize=12,
                                     fontWeight=600, color=t["text"]).encode(x=alt.value(w), y="y:Q",
                                                                             text="label:N"))
    rop_layers.append(hover_layer(alt.X("zero_shot:Q", scale=alt.Scale(domain=rop_dom)), with_pick=True))
    views.append(finish(rop_layers, w, ["", "ROP", "m/h"]))
    why_params = []
    if feats:  # ... | ROP | Why | Out/Fill
        scales = why_scales(df, feats)
        views.append(_contrib_track(df, feats, P, t, H, grid, extent, dmin, dmax, cross_layer, hover_layer))
        why_params = why_param_defs(feats, scales, why_show, why_smooth, interactive)
    views.append(_reliability_strip(df, P, t, H, dmin, dmax, grid, extent, ["", "Out", "Fill"], interactive))
    # The Why legend is the last row of the top legend (larger text), one item set per view, shown by the why_show
    # parameter (page and file export alike)
    legend = _legend(t, show_em, sum(_widths(P, contrib_features)), d0, K, replay=replay, why_feats=feats,
                     rolling=show_rl, groups_on=legend) if (legend or feats) else None
    # Assemble as a plain dict: Altair's compound-chart composition deep-copies every parameter into every
    # subchart (several seconds for ~50 layers). Parameters are declared once at the root with their views.
    datasets = {}

    def strip_empty(node):  # Altair marks data-less charts with {"name": "empty"}; they must inherit "well"
        if isinstance(node, dict):
            if node.get("data") == {"name": "empty"}:
                del node["data"]
            for v in node.values():
                strip_empty(v)
        elif isinstance(node, list):
            for v in node:
                strip_empty(v)

    def sub(chart):
        d = chart.to_dict(validate=False)
        ds = d.pop("datasets", {})
        ds.pop("empty", None)
        datasets.update(ds)
        for k in ("$schema", "config"):
            d.pop(k, None)
        strip_empty(d)
        return d

    main_name = "well"
    datasets[main_name] = alt.utils.data.to_values(main)["values"]
    params = [{"name": "brush", "select": {"type": "interval", "encodings": ["y"]}, "views": ["overview"]}]
    params += why_params
    if interactive:
        params.append({"name": "hover", "select": {"type": "point", "fields": ["depth_m"], "nearest": True,
                                                    "on": "pointerover", "clear": "pointerout"},
                       "views": hover_views})
        params.append({"name": "pick", "select": {"type": "point", "fields": ["depth_m"], "nearest": True,
                                                   "on": "click"}, "views": pick_views})
    if replay:
        params.append({"name": "bit", "value": float(bit_depth)})
    spec = {"$schema": alt.SCHEMA_URL, "data": {"name": main_name}, "params": params,
            "title": {"text": title, "font": FONT_SANS, "fontSize": 14, "fontWeight": 600, "color": t["text"],
                      "anchor": "start", "offset": 8},
            "vconcat": ([sub(legend)] if legend is not None else []) + [
                {"hconcat": [sub(v) for v in views], "spacing": SPACING, "resolve": {"scale": {"x": "independent"}}}],
            "spacing": SPACING, "config": config_dict(t), "background": t["bg_plot"],
            # object padding: Streamlit 1.65 writes padding.bottom into the spec; a number makes it throw
            "padding": {"left": 8, "right": 8, "top": 8, "bottom": 8},
            "datasets": datasets,
            # canvas renderer (Vega-Embed reads usermeta.embedOptions): the SVG default of Streamlit's embed needs
            # several seconds for the ~10k marks of a 957-row well
            "usermeta": {"embedOptions": {"renderer": "canvas"}}}
    return spec


def _widths(P, contrib_features):
    w = [P["brush"], P["axis"]] + [P["input"]] * (8 if P["input"] else 0) + [P["rop"]]
    if contrib_features:
        w.append(P["contrib"])
    w.append(P["rel"])
    return w + [SPACING] * (len(w) - 1)  # P["axis"] = the depth view with its numbers


def _reliability_strip(df, P, t, H, dmin, dmax, grid, extent, title, interactive=False):
    w = P["rel"]
    depths = df["depth_m"].to_numpy(float)
    out_mask = df["outside_features"].map(len).to_numpy() > 0 if "outside_features" in df else np.zeros(len(df), bool)
    fill_mask = df["filled_inputs"].map(len).to_numpy() > 0 if "filled_inputs" in df else np.zeros(len(df), bool)
    step = HATCH_PX * (dmax - dmin) / H
    spans, hatch, dots = [], [], []
    for s, e in _merge_spans(depths, out_mask):
        spans.append(dict(x=0.0, x2=1.0, y=s, y2=e))
        y = s
        while y < e:
            hatch.append(dict(x=0.0, x2=1.0, y=y, y2=min(y + step, e)))
            y += step
    for s, e in _merge_spans(depths, fill_mask):
        y = s + step / 2
        while y < e:
            dots.append(dict(x=1.5, y=y))
            y += step
        if not dots or dots[-1]["y"] < s:  # a span shorter than one step still gets one dot
            dots.append(dict(x=1.5, y=(s + e) / 2))
    xs = alt.X("x:Q", scale=alt.Scale(domain=[0, 2]), axis=None)
    layers = [extent]
    if spans:
        layers.append(alt.Chart(pd.DataFrame(spans)).mark_rect(fill=None, stroke=t["out_hatch"], strokeWidth=1).encode(
            x=xs, x2="x2:Q", y="y:Q", y2="y2:Q"))
        layers.append(alt.Chart(pd.DataFrame(hatch)).mark_rule(color=t["out_hatch"], strokeWidth=1).encode(
            x=xs, x2="x2:Q", y="y:Q", y2="y2:Q"))
    if dots:
        layers.append(alt.Chart(pd.DataFrame(dots)).mark_point(filled=True, color=t["filled"], size=9).encode(
            x=xs, y="y:Q"))
    if interactive:  # what the two columns mean, on hover anywhere over them
        tips = pd.DataFrame({"x": [0.0, 1.0], "x2": [1.0, 2.0], "y": [dmin, dmin], "y2": [dmax, dmax],
                             "tip": [OUT_TIP, FILL_TIP]})
        layers.append(alt.Chart(tips).mark_rect(color="#FFFFFF", opacity=0.001).encode(
            x=xs, x2="x2:Q", y="y:Q", y2="y2:Q", tooltip=[alt.Tooltip("tip:N", title="Reliability strip")]))
    return alt.layer(*layers).encode(y=_y(False, grid)).properties(width=w, height=H,
                                                                    title=_title(title, t))


def _nice_below(m):
    """The largest 1 / 2 / 5 x 10^k not above m (symmetric tick of the Why track)."""
    if not m > 0:
        return 1.0
    e = 10.0 ** math.floor(math.log10(m))
    return next(s * e for s in (5, 2, 1) if s * e <= m + 1e-12)


def why_scales(df: pd.DataFrame, feats: list[str]) -> dict:
    """{(show, smooth): (m, r)} for every Why view: the symmetric x domain [-m, m] of the shown series (5 % head
    room) and its tick r, exactly as each view had when it was built on its own."""
    out = {}
    for show in [WHY_ALL] + list(feats):
        for smooth in (True, False):
            src = "s" if smooth else "c"
            m = max([float(np.nanmax(np.abs(df[f"{src}_{f}"].to_numpy(float)))) for f in why_shown(feats, show)]
                    + [0.0])
            m = m * 1.05 if m > 0 else 1.0
            out[(show, smooth)] = (m, _nice_below(m))
    return out


def _pick_expr(table, k):
    """Vega expression: table[(why_show, why_smooth)][k] as nested conditionals (repr keeps every digit)."""
    shows = list(dict.fromkeys(s for s, _ in table))
    expr = repr(float(table[(shows[-1], True)][k]))
    for s in reversed(shows):
        v = f"({WHY_SMOOTH_P} ? {table[(s, True)][k]!r} : {table[(s, False)][k]!r})"
        expr = v if s == shows[-1] else f"({WHY_SHOW_P} == '{s}' ? {v} : {expr})"
    return expr


def why_param_defs(feats: list[str], scales: dict, show: str, smooth: bool, interactive: bool) -> list[dict]:
    """The two Why parameters (bound to a radio and a checkbox on the page; fixed values in a file export) and the
    derived why_m / why_r (domain half-width and tick) of the selected view."""
    show_p = {"name": WHY_SHOW_P, "value": show}
    smooth_p = {"name": WHY_SMOOTH_P, "value": bool(smooth)}
    if interactive:
        show_p["bind"] = {"input": "radio", "options": [WHY_ALL] + list(feats), "name": WHY_SHOW_LABEL + " ",
                          "labels": [WHY_ALL_LABEL] + [texts.feature_name(f) for f in feats]}
        smooth_p["bind"] = {"input": "checkbox", "name": WHY_SMOOTH_LABEL + " "}
    return [show_p, smooth_p, {"name": "why_m", "expr": _pick_expr(scales, 0)},
            {"name": "why_r", "expr": _pick_expr(scales, 1)}]


def _why_value(f):
    return f"({WHY_SMOOTH_P} ? datum['s_{f}'] : datum['c_{f}'])"


def _contrib_track(df, feats, P, t, H, grid, extent, dmin, dmax, cross_layer=None, hover_layer=None):
    """Symmetric x domain around 0 (left = slower, right = faster), a dark 0 line on top, "← slower" /
    "faster →" under the axis ends. One input: filled area from 0 in the input's own colour,
    solid where it pushes ROP up, a light tint where it pushes it down, outlined in the same colour. Several: thick lines in each input's colour (why_color). Smoothing: the 10 m mean (s_<f>) is drawn,
    else the raw effect (c_<f>). every view is in the spec, each layer filtered by the why_show /
    why_smooth parameters; the x domain and ticks follow the selected view (why_m / why_r)."""
    w = P["contrib"]
    xs = alt.X("v:Q", title=None, scale=alt.Scale(domain=[{"expr": "-why_m"}, {"expr": "why_m"}], nice=False,
                                                  zero=False),
               axis=alt.Axis(values={"expr": "why_r < why_m ? [-why_r, 0, why_r] : [0]"}, labelFlush=True,
                             format="~r", labelFont=FONT_MONO, grid=True))
    layers = []
    all_on = f"{WHY_SHOW_P} == '{WHY_ALL}'"
    for f in feats:  # All top 3: one line per input, in the input's own colour
        dash = {"strokeDash": why_dash(f)} if why_dash(f) else {}
        layers.append(alt.Chart().transform_filter(all_on).transform_calculate(v=_why_value(f)).mark_line(
            color=why_color(f, feats), strokeWidth=WHY_LINE_WIDTH, **dash).encode(x=xs, order="depth_m:Q"))
    step = float(np.nanmedian(np.diff(np.sort(df["depth_m"].to_numpy(float))))) if len(df) > 1 else 1.0
    for f in feats:  # one input: one rect per depth bin, from 0 to the effect (solid up, tint down), its outline
        one_on = f"{WHY_SHOW_P} == '{f}'"
        c = why_color(f, feats)
        for op, cond in ((WHY_UP_OPACITY, ">"), (WHY_DOWN_OPACITY, "<")):
            layers.append(alt.Chart().transform_filter(one_on).transform_calculate(
                v=_why_value(f), v0="0", d2=f"datum.depth_m + {step or 1.0}").transform_filter(
                f"datum.v {cond} 0").mark_rect(color=c, opacity=op, strokeWidth=0).encode(x=xs, x2="v0:Q",
                                                                                         y2="d2:Q"))
        layers.append(alt.Chart().transform_filter(one_on).transform_calculate(v=_why_value(f)).mark_line(
            color=c, strokeWidth=1).encode(x=xs, order="depth_m:Q"))
    layers.append(alt.Chart(pd.DataFrame({"v": [0.0], "y": [dmin], "y2": [dmax]})).mark_rule(
        color=WHY_ZERO, strokeWidth=1.5).encode(x=xs, y="y:Q", y2="y2:Q"))
    one = pd.DataFrame({"k": [0]})
    for label, align, x in ((WHY_SLOWER, "left", 0), (WHY_FASTER, "right", w)):
        # clip=False: Vega-Lite clips the marks of a view whose scale is bound to the brush
        layers.append(alt.Chart(one).mark_text(align=align, baseline="top", font=FONT_SANS, fontSize=12,
                                               color=t["text"], clip=False).encode(
            x=alt.value(x), y=alt.value(H + 24), text=alt.value(label)))
    if cross_layer is not None:
        layers.append(cross_layer(w))
    if hover_layer is not None and feats:  # hover points mid-track: "nearest" picks by depth, whatever is shown
        layers.append(hover_layer(alt.value(w / 2)))
    layers = [extent] + [l for l in layers if l is not None]
    return alt.layer(*layers).encode(y=_y(False, grid)).properties(width=w, height=H,
                                                                    title=_title(WHY_TRACK_TITLE, t))


_NARROW = set("iljtfr.,;:()[]|!' -/1")


def _text_px(s):
    """Width of a 12 px IBM Plex Sans label, estimated by character class (within ~6 % of the font's own metrics for the legend labels, plus a 6 % margin), so legend items neither overlap nor leave wide gaps."""
    return 1.06 * sum(3.6 if c in _NARROW else 8.0 if c in "mwMW" else 7.6 if c.isupper() else 6.6 for c in s)


# The chart legend in groups - a small heading in a column of its own, the entries in aligned columns, 13 px text (the
# body text size), the same line samples as the series. legend_groups is the one definition, used by this Vega legend
# (Predict well and its SVG / PNG / HTML exports) and by the Replay player's HTML legend (core.replay), so the page, the
# exports and Replay say the same thing.
LEGEND_FONT = 13
LEGEND_HEAD_FONT = 12
LEGEND_ROW_PX = 24
LEGEND_SWATCH = 24
LEGEND_GAP = 24
LEGEND_SHAP_HEAD = "Input effects (SHAP, m/h)"
LEGEND_HEADS = {"pred": "Predictions", "rolling": "While drilling", "areas": "Chart areas", "replay": "Replay"}


def _legend_px(s, size=LEGEND_FONT, bold=False):
    """Width of a legend text at `size` px (the 12 px estimate _text_px scaled; semibold a little wider)."""
    return _text_px(s) * size / 12 * (1.06 if bold else 1.0)


def legend_groups(t: dict, with_early_mean: bool, d0: float, K: float, replay: bool = False,
                  rolling: bool = False) -> list[tuple]:
    """The chart legend as data: [(group key, heading, [(kind, label, marks)])], in display order.
    kind: line (marks = the series' own line specs), band (calibration window), rangeband (typical range band),
    out / filled (Replay's Out / Fill strip). Groups: Predictions; While drilling (only with rolling: the rolling
    recalibration and the trailing mean, always together); Chart areas; Replay (only with replay)."""
    zs = [dict(color=t["zeroshot"], strokeWidth=ZS_WIDTH, strokeDash=DASH_ZS, strokeCap="butt")]
    if t["halo"]:
        zs.insert(0, dict(color=t["halo"], strokeWidth=4, strokeDash=DASH_ZS, strokeCap="butt"))
    L = texts.LEGEND
    pred = [("line", L["actual"], [dict(color=t["actual"], strokeWidth=1)]),
            ("line", L["zero_shot"], zs),
            ("line", L["adapted"], [dict(color=t["adapted"], strokeWidth=2)])]
    if with_early_mean:
        pred.append(("line", L["early_mean"], [dict(color=t["earlymean"], strokeWidth=1.5, strokeDash=DASH_EM)]))
    groups = [("pred", LEGEND_HEADS["pred"], pred)]
    if rolling:
        groups.append(("rolling", LEGEND_HEADS["rolling"],
                       [("line", texts.TRACK_SERIES["rolling"], [dict(ROLLING_LINE)]),
                        ("line", texts.TRACK_SERIES["trailing_mean"], [dict(TRAILING_LINE)])]))
    groups.append(("areas", LEGEND_HEADS["areas"],
                   [("band", L["window"].format(K=K), None),
                    ("line", L["scoring"].format(d=d0 + K),
                     [dict(color=t["evalstart"], strokeWidth=1, strokeDash=DASH_EVAL)]),
                    ("rangeband", L["range"], None)]))
    if replay:
        groups.append(("replay", LEGEND_HEADS["replay"],
                       [("line", L["below_bit"], [dict(color=t["zeroshot"], strokeWidth=ZS_WIDTH, strokeDash=DASH_ZS,
                                                       strokeCap="butt", strokeOpacity=BELOW_BIT_OPACITY)]),
                        ("out", L["out"], None), ("filled", L["fill"], None)]))
    return groups


def _legend_wrap(label, width, size=LEGEND_FONT):
    """Word-wrap a legend label into lines no wider than width px (one line when it fits)."""
    lines, cur = [], ""
    for w in label.split():
        nxt = f"{cur} {w}".strip()
        if cur and _legend_px(nxt, size) > width:
            lines.append(cur)
            cur = w
        else:
            cur = nxt
    return lines + [cur]


def _legend(t, with_early_mean, total_width, d0, K, replay=False, why_feats=None, rolling=False, groups_on=True):
    """The grouped legend above the track view (legend_groups), drawn with the same mark specs as the series.
    Each group starts a new line: its heading in the left column, its entries in columns of one width for all
    groups, so the entries line up; an entry wider than a column takes the whole line (and wraps if needed).
    why_feats (the top 3 inputs, only when the input effects are shown) adds the input-effect colour key as the
    last group with its own heading; its items follow the Show selector (why_show) in the browser."""
    groups = legend_groups(t, with_early_mean, d0, K, replay=replay, rolling=rolling) if groups_on else []
    heads = [h for _, h, _ in groups] + ([LEGEND_SHAP_HEAD] if why_feats else [])
    head_w = int(max(_legend_px(h, LEGEND_HEAD_FONT, True) for h in heads)) + 16
    avail = max(int(total_width) - head_w, 160)

    def item_w(kind, label):
        return int(_legend_px(label)) + (4 if kind == "label" else LEGEND_SWATCH + 6)

    def mk(f):
        m = dict(color=why_color(f, why_feats), strokeWidth=WHY_LINE_WIDTH)
        if why_dash(f):
            m["strokeDash"] = why_dash(f)
        return m
    why_views = []
    if why_feats:
        why_views = [(WHY_ALL, [("line", texts.feature_name(f), [mk(f)], t["text"]) for f in why_feats])]
        why_views += [(f, [("label", texts.feature_name(f) + ":", None, why_text_color(f, why_feats)),
                           ("fill", "right of 0 = pushes ROP up",
                            [dict(color=why_color(f, why_feats), opacity=WHY_UP_OPACITY)], t["text"]),
                           ("fill", "left = pushes it down",
                            [dict(color=why_color(f, why_feats), opacity=WHY_DOWN_OPACITY)], t["text"])])
                      for f in why_feats]
    widths = [item_w(k, lab) for _, _, its in groups for k, lab, _ in its]
    widths += [item_w(k, lab) for _, its in why_views for k, lab, _, _ in its]
    short = [w for w in widths if w + LEGEND_GAP <= avail / 2]
    U = (max(short) if short else avail) + LEGEND_GAP
    ncol = max(1, int((avail + LEGEND_GAP) // U))
    placed = []  # (line, x, kind, label, marks, text colour, Vega filter or None, font size)

    def place(items, line, when=None):
        """Items [(kind, label, marks, text colour)] from `line` on; returns the last line used."""
        col = 0
        for kind, label, marks, tcol in items:
            w = item_w(kind, label)
            span = 1 if w + LEGEND_GAP <= U else ncol
            if col and col + span > ncol:
                line, col = line + 1, 0
            x = head_w + col * U
            parts = _legend_wrap(label, avail - (w - int(_legend_px(label)))) if span == ncol else [label]
            placed.append((line, x, kind, parts[0], marks, tcol, when, LEGEND_FONT))
            for extra in parts[1:]:  # a wrapped long entry: the next lines under its text
                line += 1
                placed.append((line, x + (0 if kind == "label" else LEGEND_SWATCH + 6), "cont", extra, None, tcol,
                               when, LEGEND_FONT))
            col += span
            if col >= ncol and span == ncol:
                line, col = line + 1, 0
        return line - (1 if col == 0 and items else 0)

    line = -1
    for _, head, items in groups:
        line += 1
        placed.append((line, 0, "head", head, None, t["text2"], None, LEGEND_HEAD_FONT))
        line = place([(k, lab, m, t["text"]) for k, lab, m in items], line)
    if why_views:
        line += 1
        placed.append((line, 0, "head", LEGEND_SHAP_HEAD, None, t["text2"], None, LEGEND_HEAD_FONT))
        last = line
        for show, items in why_views:
            last = max(last, place(items, line, f"{WHY_SHOW_P} == '{show}'"))
        line = last
    n = line + 1
    layers = []
    scale = alt.Scale(domain=[0, total_width], range=[0, total_width])
    yscale = alt.Scale(domain=[0, n])

    def X():
        return alt.X("x:Q", scale=scale, axis=None)

    def Y():
        return alt.Y("y:Q", scale=yscale, axis=None)

    for r, x, kind, label, marks, tcol, when, fsize in placed:
        yc = n - 0.5 - r
        start = len(layers)
        if kind in ("head", "label", "cont"):  # text only: a group heading, an input's name, a wrapped line
            extra = dict(fontWeight=600) if kind in ("head", "label") else {}
            layers.append(alt.Chart(pd.DataFrame({"x": [x], "y": [yc], "label": [label]})).mark_text(
                align="left", baseline="middle", font=FONT_SANS, fontSize=fsize, color=tcol, **extra).encode(
                x=X(), y=Y(), text="label:N"))
            if when:
                layers[start] = layers[start].transform_filter(when)
            continue
        if kind == "band":
            sw = pd.DataFrame({"x": [x], "x2": [x + LEGEND_SWATCH], "y": [yc - 0.3], "y2": [yc + 0.3]})
            layers.append(alt.Chart(sw).mark_rect(color=t["adapted"], opacity=max(A_BAND_OPACITY, 0.12),
                                                  stroke=t["border"], strokeWidth=0.5).encode(
                x=X(), x2="x2:Q", y=Y(), y2="y2:Q"))
        elif kind == "rangeband":  # a light neutral band (not the baseline grey); in the tracks the
            # band is a tint of each input's own colour, so the key shows no input colour
            sw = pd.DataFrame({"x": [x + 2], "x2": [x + 22], "y": [yc - 0.35], "y2": [yc + 0.35]})
            layers.append(alt.Chart(sw).mark_rect(fill=RANGE_KEY_FILL, stroke=RANGE_KEY_BORDER, strokeWidth=1).encode(
                x=X(), x2="x2:Q", y=Y(), y2="y2:Q"))
        elif kind == "out":  # the Out strip: orange hatching (Outside typical range) with a 1 px outline
            sw = pd.DataFrame({"x": [x + 6], "x2": [x + 18], "y": [yc - 0.3], "y2": [yc + 0.3]})
            layers.append(alt.Chart(sw).mark_rect(fill="#FFFFFF", stroke=t["out_hatch"], strokeWidth=1).encode(
                x=X(), x2="x2:Q", y=Y(), y2="y2:Q"))
            seg = pd.DataFrame({"x": [x + 6, x + 18], "y": [yc - 0.3, yc + 0.3]})
            layers.append(alt.Chart(seg).mark_line(color=t["out_hatch"], strokeWidth=1).encode(x=X(), y=Y()))
        elif kind == "filled":  # the Fill strip: a small dark dot
            layers.append(alt.Chart(pd.DataFrame({"x": [x + 12], "y": [yc]})).mark_point(
                filled=True, color=t["filled"], size=14, opacity=1).encode(x=X(), y=Y()))
        elif kind == "fill":  # one input shown: its area colour, solid (up) or tint (down)
            sw = pd.DataFrame({"x": [x], "x2": [x + LEGEND_SWATCH], "y": [yc - 0.3], "y2": [yc + 0.3]})
            layers.append(alt.Chart(sw).mark_rect(color=marks[0]["color"],
                                                  opacity=marks[0].get("opacity", WHY_AREA_OPACITY)).encode(
                x=X(), x2="x2:Q", y=Y(), y2="y2:Q"))
        else:
            seg = pd.DataFrame({"x": [x, x + LEGEND_SWATCH], "y": [yc, yc]})
            for m in marks:
                layers.append(alt.Chart(seg).mark_line(**m).encode(x=X(), y=Y()))
        layers.append(alt.Chart(pd.DataFrame({"x": [x + LEGEND_SWATCH + 6], "y": [yc], "label": [label]})).mark_text(
            align="left", baseline="middle", font=FONT_SANS, fontSize=fsize, color=tcol).encode(
            x=X(), y=Y(), text="label:N"))
        if when:  # the input-effect key follows the Show selector (one-row data, filtered by the parameter)
            layers[start:] = [l.transform_filter(when) for l in layers[start:]]
    return alt.layer(*layers).properties(width=total_width, height=LEGEND_ROW_PX * n)


def config_dict(t: dict) -> dict:
    """Chart config as a dict, taken from Altair once on an empty chart (cheap)."""
    c = (alt.Chart().configure(font=FONT_SANS)
         .configure_axis(labelFont=FONT_MONO, labelFontSize=12, labelColor=t["text2"], titleFont=FONT_SANS,
                         titleFontSize=12, titleFontWeight=400, titleColor=t["text2"], domainColor=t["border"],
                         tickColor=t["border"], gridColor=t["rule"], tickSize=4)
         .configure_axisQuantitative(format=AXIS_FORMAT)  # numbers only: nominal axes keep their text
         .configure_view(stroke=None, fill=t["bg_plot"])
         .configure_concat(spacing=SPACING))
    cfg = c.to_dict(validate=False)["config"]
    # Streamlit's chart theme sets mark.tooltip = true, which gives every mark a default tooltip with raw field names
    # and unformatted numbers ("xpos 5.24592890793"). Our config replaces it: only the explicit, formatted tooltip
    # encodings show.
    cfg["mark"] = {"tooltip": False}
    return cfg


# Bar charts fit their card at any width and in print. Bar labels wrap (no truncation).
LABEL_CHARS = 22   # a bar label wraps at about this many characters (12 px IBM Plex Sans)
CHAR_PX_SANS = 7   # px per character at 12 px, for the label column width


def wrap_label(text: str, n: int = LABEL_CHARS) -> str:
    """'Inside the typical range (359 depths)' -> 'Inside the typical range\n(359 depths)' (word wrap)."""
    lines, cur = [], ""
    for w in str(text).split():
        if cur and len(cur) + 1 + len(w) > n:
            lines.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    lines.append(cur)
    return "\n".join(lines)


def _label_axis(labels, measure=False, **kw):
    """y axis for wrapped labels: each line drawn on its own (labelExpr split), limit = the longest line.
    measure=True: the limit is also at least the estimated width of the widest line
    (_text_px, by character class), and the labels keep 8 px from the bars, so no label end is hidden by a bar."""
    lines = [line for t in labels for line in t.split("\n")]
    limit = CHAR_PX_SANS * max(len(line) for line in lines)
    if measure:
        limit = max(limit, int(math.ceil(max(_text_px(line) for line in lines))))
        kw.setdefault("labelPadding", 8)
    return alt.Axis(labelFont=FONT_SANS, labelFontSize=12, domain=False, ticks=False,
                    labelExpr="split(datum.label, '\\n')", labelLimit=limit + 8, **kw)


def _lum(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c]
    return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]


def contrast(a: str, b: str) -> float:
    la, lb = _lum(a), _lum(b)
    return (max(la, lb) + 0.05) / (min(la, lb) + 0.05)


WHY_OTHERS = "#BDBDBD"  # "All other inputs" bar in "Explain one depth" (light grey)


def why_bars(items: list[tuple], sign_colors: tuple[str, str] | None = None, input_colors: bool = False) -> dict:
    """Why-panel bar list: one row per (label, value m/h[, feature]); bars from a zero line, sign
    in the text. input names are plain text (#1A1A1A); colour comes only from
    the bars. sign_colors=(up, down): bar colour for a positive / negative value (Predict well and Single point
    pass (WHY_BAR, WHY_BAR): all navy, the side of 0 and the signed value give the direction); without it the bars are
    neutral grey. input_colors=True ("Explain one depth"): each bar in its input's track colour
    (why_color: INPUT_COLORS, depth brown, derived inputs one grey) and its name in that input's text shade
    (why_text_color, >= 4.5:1); "All other inputs" light grey (WHY_OTHERS) with a plain name. The side of 0 and the
    signed value give the direction. The value text keeps its + / - sign. Returns a Vega-Lite spec."""
    t = TOKENS["light"]
    rows = []
    for it in items:
        k, v = it[0], it[1]
        f = it[2] if len(it) > 2 else None  # an input's one colour
        line, text = t["text2"], t["text"]
        if input_colors:
            line, text = (why_color(f), why_text_color(f)) if f else (WHY_OTHERS, t["text"])
        elif sign_colors:  # the bar shows the sign; the label stays plain text
            line = sign_colors[0] if v >= 0 else sign_colors[1]
        rows.append({"label": wrap_label(k), "name": k, "v": float(v), "txt": f"{v:+.2f}", "col": line,
                     "tcol": text})
    df = pd.DataFrame(rows)
    label_color = " : ".join(f"datum.value === {json.dumps(r['label'])} ? '{r['tcol']}'" for r in rows) \
        + f" : '{t['text']}'"
    lim = float(max(1e-9, df["v"].abs().max())) * 1.35
    # Labels wrap; the label column fits the longest line, so no label is cut
    base = alt.Chart(df).encode(y=alt.Y("label:N", sort=None, title=None,
                                        axis=_label_axis(df["label"], labelColor={"expr": label_color})))
    tip = [alt.Tooltip("name:N", title="Input"), alt.Tooltip("txt:N", title="Effect on the prediction (m/h)")]
    bars = base.mark_bar(height=8).encode(tooltip=tip, color=alt.Color("col:N", scale=None, legend=None),
        x=alt.X("v:Q", title="Effect on the prediction (m/h)", scale=alt.Scale(domain=[-lim, lim]),
                axis=alt.Axis(tickCount=3, labelFont=FONT_MONO, grid=False)))
    zero = alt.Chart(pd.DataFrame({"v": [0.0]})).mark_rule(color=t["border"]).encode(x="v:Q")
    txt = base.transform_calculate(xpos="datum.v >= 0 ? datum.v : 0").mark_text(
        font=FONT_MONO, fontSize=12, color=t["text"], dx=4, align="left").encode(x="xpos:Q", text="txt:N",
                                                                                 tooltip=tip)
    ch = alt.layer(bars, zero, txt).properties(height=alt.Step(32))
    spec = ch.to_dict(validate=False)
    # The width of the column it sits in, not a fixed 220 px plot
    spec["width"] = "container"
    spec["autosize"] = {"type": "fit-x", "contains": "padding"}
    spec["padding"] = {"left": 4, "right": 48, "top": 4, "bottom": 4}  # room for the value text ("+13.43")
    spec["config"] = config_dict(t)
    spec["config"]["view"]["fill"] = "transparent"  # the chart sits on its card
    spec["background"] = "transparent"
    return spec


# UAT C-14 / C-26: the explanation of one prediction as a waterfall - from the model average, one step per input,
# to the LightGBM prediction, then the calibration step and the actual ROP. Two colours: blue pushes ROP up,
# orange-brown pulls it down (signed values in the labels); results (model average, prediction, actual) are dark ticks.
WF_UP, WF_DOWN, WF_RESULT, WF_CAL = "#2B6CB0", "#A84A1B", "#17233D", "#B9C7DA"  # up / down >= 4.5:1 on white


def _nice_step(raw):
    """1, 2 or 5 times a power of ten, at least raw (axis tick spacing)."""
    p = 10 ** math.floor(math.log10(max(raw, 1e-9)))
    return next(m * p for m in (1, 2, 5, 10) if m * p >= raw)


def waterfall(base: float, items: list[tuple], model: float, calibrated: float | None = None,
              actual: float | None = None, model_label: str = "", cal_label: str = "+ calibration") -> dict:
    """items: [(label, effect m/h[, feature])] in display order (the top inputs, then "All other inputs"); base: the
    model average (expected value); model = base + sum of the effects. Rows: Start (model average) -> each input
    (a bar from the running total) -> the prediction (tick) -> + calibration (a light bar to the calibrated value,
    tick) -> Actual ROP (tick). Every value shown is one of the inputs given (no new calculation). Returns a
    Vega-Lite spec that fills the width of its column."""
    t = TOKENS["light"]
    rows, run = [], float(base)
    rows.append(dict(label="Start (model average)", x=run, x2=run, kind="result", txt=f"{base:.2f}", bold=False))
    for it in items:
        lab, v = it[0], float(it[1])
        rows.append(dict(label=lab, x=run, x2=run + v, kind="up" if v >= 0 else "down",
                         txt=f"{v:+.2f}".replace("-", "−"), bold=False))
        run += v
    rows.append(dict(label=model_label or texts.NAME_ZS, x=float(model), x2=float(model), kind="result",
                     txt=f"{model:.2f}", bold=True))
    if calibrated is not None:
        rows.append(dict(label=cal_label, x=float(model), x2=float(calibrated), kind="cal", txt=f"{calibrated:.2f}",
                         bold=True))
    if actual is not None:
        rows.append(dict(label="Actual ROP", x=float(actual), x2=float(actual), kind="actual", txt=f"{actual:.2f}",
                         bold=True))
    df = pd.DataFrame(rows)
    df["label"] = [wrap_label(x) for x in df["label"]]
    lo, hi = float(min(df["x"].min(), df["x2"].min())), float(max(df["x"].max(), df["x2"].max()))
    pad = max((hi - lo) * 0.08, 0.5)
    lo = max(0.0, lo - pad) if lo >= 0 else lo - pad
    hi = hi + pad
    right = hi + (hi - lo) * 0.18  # the value column at the right edge of the plot (no bar reaches it)
    dom = [lo, right]
    step = _nice_step((hi - lo) / 5)
    ticks_at = [round(v, 6) for v in np.arange(math.ceil(lo / step) * step, hi + 1e-9, step)]
    colors = {"up": WF_UP, "down": WF_DOWN, "result": WF_RESULT, "cal": WF_CAL, "actual": WF_RESULT}
    df["col"] = df["kind"].map(colors)
    df["tcol"] = df["kind"].map({"up": WF_UP, "down": WF_DOWN}).fillna(t["text"])
    df["xv"] = right
    bold = [r for r, b in zip(df["label"], df["bold"]) if b]
    weight = {"expr": f"indexof({json.dumps(bold)}, datum.value) >= 0 ? 600 : 400"}
    # the row order is fixed (each layer filters its rows, so the shared axis would otherwise follow the layers)
    y = alt.Y("label:N", sort=list(df["label"]), title=None,
              axis=_label_axis(df["label"], measure=True, labelFontWeight=weight))
    sc = alt.Scale(domain=dom, nice=False, zero=False)
    x = alt.X("x:Q", title="ROP (m/h)", scale=sc,
              axis=alt.Axis(values=ticks_at, labelFont=FONT_MONO, grid=True, gridColor="#EEF1F5"))
    tip = [alt.Tooltip("label:N", title="Step"), alt.Tooltip("txt:N", title="Value (m/h)")]
    base_ch = alt.Chart(df).encode(y=y)
    bars = base_ch.transform_filter("datum.kind !== 'result' && datum.kind !== 'actual'").mark_bar(height=12).encode(
        x=x, x2="x2:Q", color=alt.Color("col:N", scale=None, legend=None), tooltip=tip)
    ticks = base_ch.transform_filter("datum.kind !== 'up' && datum.kind !== 'down'").mark_tick(
        thickness=3, size=18, color=WF_RESULT).encode(x=alt.X("x2:Q", scale=sc), tooltip=tip)
    vals = base_ch.mark_text(font=FONT_MONO, fontSize=12, align="right").encode(
        x=alt.X("xv:Q", scale=sc), text="txt:N", color=alt.Color("tcol:N", scale=None, legend=None))
    spec = alt.layer(bars, ticks, vals).properties(height=alt.Step(26)).to_dict(validate=False)
    spec["width"] = "container"
    spec["autosize"] = {"type": "fit-x", "contains": "padding"}
    spec["padding"] = {"left": 4, "right": 8, "top": 4, "bottom": 4}
    spec["config"] = config_dict(t)
    spec["config"]["view"]["fill"] = "transparent"
    spec["config"]["view"]["stroke"] = None
    spec["background"] = "transparent"
    return spec


def why_avg_bars(items: list[tuple]) -> dict:
    """"Average effect size in this well (m/h)" - items [(feature, mean |effect| m/h, colour)], drawn
    largest first as horizontal bars with the value after each bar. Display only (the mean of the TreeSHAP values
    already computed). Returns a Vega-Lite spec dict."""
    t = TOKENS["light"]
    rows = sorted(({"label": wrap_label(texts.feature_name(f)), "name": texts.feature_name(f), "v": float(v),
                    "txt": f"{v:.1f}", "col": c} for f, v, c in items), key=lambda r: -r["v"])
    df = pd.DataFrame(rows)
    lim = float(max(1e-9, df["v"].max())) * 1.3
    base = alt.Chart(df).encode(y=alt.Y("label:N", sort=None, title=None, axis=_label_axis(df["label"], measure=True)))
    tip = [alt.Tooltip("name:N", title="Input"), alt.Tooltip("txt:N", title="Average effect size (m/h)")]
    bars = base.mark_bar(height=10).encode(
        tooltip=tip, color=alt.Color("col:N", scale=None, legend=None),
        x=alt.X("v:Q", title=None, scale=alt.Scale(domain=[0, lim]), axis=None))
    txt = base.mark_text(font=FONT_MONO, fontSize=12, color=t["text"], dx=4, align="left").encode(
        x="v:Q", text="txt:N", tooltip=tip)
    spec = alt.layer(bars, txt).properties(height=alt.Step(24)).to_dict(validate=False)
    spec["width"] = "container"
    spec["autosize"] = {"type": "fit-x", "contains": "padding"}
    spec["padding"] = {"left": 4, "right": 40, "top": 2, "bottom": 2}
    spec["config"] = config_dict(t)
    spec["config"]["view"]["fill"] = "transparent"
    spec["background"] = "transparent"
    return spec


# History run details, the three average errors as horizontal bars. Fill = the series colour of the track view
# (baseline: neutral gray); the outline repeats its line style (model dashed with the dark halo colour, baseline dotted,
# calibrated solid). Value text inside the bar end, in a colour that reads on the fill, or just outside when the bar is
# too short.
# The baseline fill is the track's baseline colour (TOKENS earlymean), so each prediction has
# exactly one colour everywhere in the app (track, legend, all error bars). Used also by the CSS bars of Predict well /
# History (ui/predict_style.py) and Replay (ui/replay_player.py).
# Fills = TOKENS zeroshot / adapted / earlymean; the outline is the fill colour (black means "actual ROP" now, so no
# dark outline), its dash kept for the family chart in gray print
ERROR_BAR = {"zero_shot": dict(fill="#D08000", stroke="#D08000", text="#1A1A1A"),
             "adapted": dict(fill="#0072B2", stroke="#0072B2", text="#FFFFFF"),
             "early_mean": dict(fill="#767676", stroke="#767676", text="#FFFFFF"),
             "rolling": dict(fill="#009E73", stroke="#009E73", text="#FFFFFF"),
             "trailing_mean": dict(fill="#5E3C99", stroke="#5E3C99", text="#FFFFFF")}


def error_bar_border(key: str) -> str:
    """CSS border of an HTML error bar: a solid outline in the bar's own colour (every bar in the app is solid)."""
    return f"1.5px solid {ERROR_BAR[key]['stroke']}"


def _card_chart(spec, right=12):
    """Common finish of the small card charts: container width, our config, transparent."""
    t = TOKENS["light"]
    spec["width"] = "container"
    spec["autosize"] = {"type": "fit-x", "contains": "padding"}
    spec["padding"] = {"left": 4, "right": right, "top": 4, "bottom": 4}
    spec["config"] = config_dict(t)
    spec["config"]["view"]["fill"] = "transparent"
    spec["background"] = "transparent"
    return spec


# Model & limitations evidence charts. Series colours and outlines as ERROR_BAR (the track view's line styles); values
# formatted for display, never raw floats.
# The per-group chart (calibration_dots) marks the families where calibration helped by a bold axis label.
HELPED_WEIGHT = 700


def helped_families(families: list[dict]) -> list[str]:
    """The families whose calibrated error is lower than the model error (validation_snapshot.json; never typed in
    the code), in texts.FAMILY_ORDER."""
    return texts.family_order(f["family"] for f in families if float(f["adapted"]) < float(f["zero_shot"]))


# UAT C-46: "Did calibration help? One row per well group" - a dot chart instead of 24 bars. Green line = the error
# went down, red = it went up (the app's one red, for "did not help"); a change below the app's tolerance
# (constants.BETTER_TOL, the same 0.05 m/h that decides "best" elsewhere) is "about the same".
DOT_DOWN, DOT_UP, DOT_SAME = RELI_INSIDE, NOT_VALID_COLOR, "#98A2B3"


def calibration_verdict(zs: float, ad: float) -> tuple[str, str]:
    """("helped −0.9" | "worse +6.2" | "about the same", colour) for one well group, from its two errors."""
    from .constants import BETTER_TOL
    d = float(ad) - float(zs)
    if abs(d) < BETTER_TOL:
        return "about the same", DOT_SAME
    return (f"helped {d:+.1f}".replace("-", "−"), DOT_DOWN) if d < 0 else (f"worse {d:+.1f}", DOT_UP)


def calibration_dots(families: list[dict]) -> dict:
    """families: [{family, n_eval, zero_shot, adapted, early_mean}] (validation_snapshot.json "lightgbm"). One row per
    well group in texts.FAMILY_ORDER under its group heading ("MOTOR, SHALLOW", "RSS, DEEP": axis labels with no
    marks): an orange dot for LightGBM, a blue dot for A · Calibrated, a grey tick for the baseline, a line between the
    two dots in the verdict colour, and the verdict text at the right. Helped groups have a bold label."""
    t = TOKENS["light"]
    by = {f["family"]: f for f in families}
    order = texts.family_order(by)
    helped = helped_families(families)
    labels, heads = [], []
    for g, fs in texts.FAMILY_GROUPS:
        fs = [f for f in order if f in fs]
        if fs:
            heads.append(g.upper())
            labels += [g.upper()] + fs
    rows = []
    for fam in order:
        f = by[fam]
        verdict, col = calibration_verdict(f["zero_shot"], f["adapted"])
        rows.append(dict(family=fam, zs=float(f["zero_shot"]), ad=float(f["adapted"]), em=float(f["early_mean"]),
                         zs_t=f"{f['zero_shot']:.2f}", ad_t=f"{f['adapted']:.2f}", em_t=f"{f['early_mean']:.2f}",
                         verdict=verdict, col=col, n=int(f["n_eval"])))
    df = pd.DataFrame(rows)
    vmax = float(df[["zs", "ad", "em"]].max().max())
    step = 5 if vmax <= 30 else 10
    top = math.ceil(vmax * 1.05 / step) * step
    dom = top * 1.32  # room for the verdict text at the right
    y = alt.Y("family:N", sort=labels, scale=alt.Scale(domain=labels), title=None,
              axis=alt.Axis(labelFont=FONT_SANS, labelFontSize=13, domain=False, ticks=False, labelPadding=10,
                            labelLimit=160, grid=False))
    xs = alt.Scale(domain=[0, dom], nice=False)
    x_axis = alt.Axis(values=list(range(0, int(top) + 1, step)), labelFont=FONT_MONO, grid=True,
                      title="Average error (m/h), lower is better")
    tip = [alt.Tooltip("family:N", title="Well group"), alt.Tooltip("zs_t:N", title=texts.NAME_ZS + " (m/h)"),
           alt.Tooltip("ad_t:N", title=texts.NAME_CAL + " (m/h)"), alt.Tooltip("em_t:N", title="Baseline (m/h)"),
           alt.Tooltip("verdict:N", title="Calibration"), alt.Tooltip("n:Q", title="Scored depths", format=".0f")]
    base = alt.Chart(df)
    layers = [
        base.mark_rule(strokeWidth=3, opacity=0.75).encode(y=y, x=alt.X("zs:Q", scale=xs, axis=x_axis), x2="ad:Q",
                                                            color=alt.Color("col:N", scale=None), tooltip=tip),
        base.mark_tick(orient="vertical", thickness=2, size=16, color=ERROR_BAR["early_mean"]["fill"]).encode(
            y=y, x=alt.X("em:Q", scale=xs), tooltip=tip),
        base.mark_circle(size=120, opacity=1, color=ERROR_BAR["zero_shot"]["fill"], stroke="#FFFFFF",
                         strokeWidth=1).encode(y=y, x=alt.X("zs:Q", scale=xs), tooltip=tip),
        base.mark_circle(size=120, opacity=1, color=ERROR_BAR["adapted"]["fill"], stroke="#FFFFFF",
                         strokeWidth=1).encode(y=y, x=alt.X("ad:Q", scale=xs), tooltip=tip),
        base.mark_text(align="left", fontSize=12.5, fontWeight=600, dx=0).encode(
            y=y, x=alt.datum(top * 1.06, scale=xs), text="verdict:N", color=alt.Color("col:N", scale=None)),
    ]
    spec = alt.layer(*layers).properties(height=alt.Step(30)).to_dict(validate=False)
    ax = spec["layer"][0]["encoding"]["y"]["axis"]
    ax["labelFontWeight"] = {"condition": {"test": f"indexof({json.dumps(helped)}, datum.value) >= 0",
                                           "value": HELPED_WEIGHT}, "value": 400}
    ax["labelColor"] = {"condition": {"test": f"indexof({json.dumps(heads)}, datum.value) >= 0",
                                      "value": t["text2"]}, "value": t["text"]}
    ax["labelFontSize"] = {"condition": {"test": f"indexof({json.dumps(heads)}, datum.value) >= 0", "value": 10.5},
                           "value": 13}
    return _card_chart(spec)


def calibration_legend_html() -> str:
    """The legend above calibration_dots (HTML, so it wraps)."""
    sw = lambda c: f'<span class="ml-dot" style="background:{c}"></span>'  # noqa: E731
    ln = lambda c: f'<span class="ml-dl" style="background:{c}"></span>'  # noqa: E731
    return ('<div class="ml-dlegend">'
            f'<span>{sw(ERROR_BAR["zero_shot"]["fill"])}{texts.NAME_ZS}</span>'
            f'<span>{sw(ERROR_BAR["adapted"]["fill"])}{texts.NAME_CAL}</span>'
            f'<span><span class="ml-tk" style="background:{ERROR_BAR["early_mean"]["fill"]}"></span>{texts.NAME_BASE}</span>'
            f'<span>{ln(DOT_DOWN)}error went down</span><span>{ln(DOT_UP)}error went up</span></div>')
