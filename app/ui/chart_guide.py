"""The chart key and the "How to read this chart" guide of Predict well ROP (UAT C-10, with the C-4 tooltips).

One key row above the chart with four items (Actual ROP, LightGBM (zero-shot), A · Calibrated, Less reliable) and a
"How to read this chart" button; the guide under it is closed by default and has four numbered boxes: 1 Lines,
2 Shaded areas, 3 Side strips (Out, Fill, Overview) with a caution line, 4 Extra layers (rolling + trailing mean, SHAP)
with ON / OFF badges. The guide never changes its layout when a switch is turned on: only the badges change, by CSS
on the <html> attributes data-pw-r / data-pw-w that ui.common.view_switch sets (no rerun). A native <details>
element opens and closes it in the browser, also without a rerun.

Every swatch is drawn from the chart's own mark specs (core.charts), so the guide and the chart always match (C-11).
Texts: the section-2 names of core.texts. Styling: CSS below (Predict well ROP only)."""
import html

from core import charts, texts

T = charts.TOKENS["light"]
_E = html.escape


def _dash(d):
    return f' stroke-dasharray="{" ".join(str(x) for x in d)}"' if d else ""


def line_svg(color, width=2.0, dash=None, cap="butt", w=26, opacity=1.0):
    """A short horizontal line sample, as the series is drawn in the chart."""
    op = f' stroke-opacity="{opacity:g}"' if opacity < 1 else ""
    return (f'<svg class="cg-sw" width="{w}" height="12" viewBox="0 0 {w} 12" aria-hidden="true">'
            f'<line x1="1" y1="6" x2="{w - 1}" y2="6" stroke="{color}" stroke-width="{width}" '
            f'stroke-linecap="{cap}"{_dash(dash)}{op}/></svg>')


def _mark(m, w=26):
    return line_svg(m["color"], m.get("strokeWidth", 2), m.get("strokeDash"), m.get("strokeCap", "butt"), w,
                    m.get("strokeOpacity", 1.0))


def hatch_svg(w=18):
    """The Out strip: orange hatching (Outside typical range) with an outline, as in the reliability strip."""
    c = charts.OUTSIDE_COLOR
    return (f'<svg class="cg-sw" width="{w}" height="14" viewBox="0 0 {w} 14" aria-hidden="true">'
            f'<defs><pattern id="cg-h" width="4" height="4" patternUnits="userSpaceOnUse" '
            f'patternTransform="rotate(45)"><line x1="0" y1="0" x2="0" y2="4" stroke="{c}" stroke-width="1.6"/>'
            f'</pattern></defs><rect x="1" y="1" width="{w - 2}" height="12" fill="url(#cg-h)" stroke="{c}" '
            'stroke-width="1"/></svg>')


def dot_svg():
    return (f'<svg class="cg-sw" width="18" height="12" viewBox="0 0 18 12" aria-hidden="true">'
            f'<circle cx="9" cy="6" r="2.6" fill="{T["filled"]}"/></svg>')


def box_svg(fill, stroke, opacity=1.0, w=26):
    return (f'<svg class="cg-sw" width="{w}" height="12" viewBox="0 0 {w} 12" aria-hidden="true">'
            f'<rect x="1" y="2" width="{w - 2}" height="8" fill="{fill}" fill-opacity="{opacity}" stroke="{stroke}" '
            'stroke-width="0.8"/></svg>')


def overview_svg():
    return (f'<svg class="cg-sw" width="18" height="14" viewBox="0 0 18 14" aria-hidden="true">'
            f'<rect x="4" y="1" width="10" height="12" rx="2" fill="none" stroke="{T["text2"]}" stroke-width="1.2"/>'
            '</svg>')


def tip(term):
    """A "?" with the plain-words help of a term (C-4); keyboard focusable, the text also read by screen readers."""
    t = _E(texts.TERM_HELP[term])
    return f'<span class="cg-q" tabindex="0" role="note" title="{t}" aria-label="{t}">?</span>'


def _zs_mark():
    return dict(color=T["zeroshot"], strokeWidth=charts.ZS_WIDTH, strokeDash=charts.DASH_ZS)


def _row(sw, name, text, extra=""):
    return (f'<li><span class="cg-swc">{sw}</span><span><b>{_E(name)}</b>{extra}: {_E(text)}</span></li>')


def key_spans(series, K=None):
    """The key row entries for the given series, in this order: actual, zs, ad, em, rl, tm, out (Less reliable).
    Replay (UAT C-32) shows only the lines of the chosen method."""
    spans = dict(
        actual=f'<span class="cg-k">{_mark(dict(color=T["actual"], strokeWidth=1.5))}Actual ROP</span>',
        zs=f'<span class="cg-k">{_mark(_zs_mark())}{_E(texts.NAME_ZS)}{tip("zero_shot")}</span>',
        ad=f'<span class="cg-k">{_mark(dict(color=T["adapted"], strokeWidth=2))}{_E(texts.NAME_CAL)}'
           f'{tip("calibrated")}</span>',
        em=f'<span class="cg-k">{_mark(dict(color=T["earlymean"], strokeWidth=1.5, strokeDash=charts.DASH_EM))}'
           f'{_E(texts.NAME_BASE)}</span>',
        rl=f'<span class="cg-k">{_mark(charts.ROLLING_LINE)}{_E(texts.NAME_ROLL)}{tip("rolling")}</span>',
        tm=f'<span class="cg-k">{_mark(charts.TRAILING_LINE)}{_E(texts.NAME_TM)}{tip("trailing_mean")}</span>',
        out=f'<span class="cg-k">{hatch_svg()}Less reliable{tip("out")}</span>')
    return "".join(spans[s] for s in ("actual", "zs", "ad", "em", "rl", "tm", "out") if s in series)


def guide_html(K, scoring_m, rl_ok, replay=False):
    """The key row and the closed guide (one <details>). K: the calibration window (m); scoring_m: the depth where
    the scored depths start (d0 + K), or None; rl_ok: the well has the rolling recalibration and the trailing mean
    (else box 4 says the switch needs actual ROP). replay=True (Replay page): box 4 names the method buttons instead
    of the switches (Replay has no input effects), and the overview strip shows the window of "Follow the bit"."""
    key = key_spans(("actual", "zs", "ad", "out"))
    box1 = ('<div class="cg-box"><p class="cg-h"><span class="cg-n">1</span>Lines: what was predicted</p><ul>'
            + _row(_mark(dict(color=T["actual"], strokeWidth=1.5)), "Actual ROP", "what was really drilled")
            + _row(_mark(_zs_mark()), texts.NAME_ZS, "trained on other wells only")
            + _row(_mark(dict(color=T["adapted"], strokeWidth=2)), texts.NAME_CAL,
                   f"{texts.MODEL_NAME} adjusted with the first {K:g} m of this well")
            + _row(_mark(dict(color=T["earlymean"], strokeWidth=1.5, strokeDash=charts.DASH_EM)), texts.NAME_BASE,
                   f"the mean ROP of the first {K:g} m, used for every deeper depth")
            + "</ul></div>")
    scoring = (f"errors are counted below this depth ({scoring_m:.0f} m)" if scoring_m is not None
               else "errors are counted below this depth")
    box2 = ('<div class="cg-box"><p class="cg-h"><span class="cg-n">2</span>Shaded areas: where to look</p><ul>'
            + _row(box_svg(T["band_color"], T["border"], max(T["band_opacity"], 0.12)), "Calibration window",
                   f"first {K:g} m, used to fit the calibration")
            + _row(_mark(dict(color=T["evalstart"], strokeWidth=1, strokeDash=charts.DASH_EVAL)), "Scoring starts",
                   scoring)
            + _row(box_svg(charts.RANGE_KEY_FILL, charts.RANGE_KEY_BORDER), "Typical range band",
                   "1st–99th percentile of the training data; a line outside the band is outside the typical range")
            + "</ul></div>")
    box3 = ('<div class="cg-box"><p class="cg-h"><span class="cg-n">3</span>Side strips: reliability and zoom</p><ul>'
            + _row(hatch_svg(), "Out", "an input, or a mix of inputs, is outside the training range",
                   " (right strip)" + tip("out"))
            + _row(dot_svg(), "Fill", "a missing value was filled with its typical value", " (dot)" + tip("fill"))
            + _row(overview_svg(), "Overview", "the whole well; with Follow the bit, the part shown" if replay
                   else "drag up or down to zoom into a depth range", " (left strip)")
            + '</ul><p class="cg-warn" role="note"><span aria-hidden="true">▲</span> Trust the prediction less at '
              'depths marked <b>Out</b> or <b>Fill</b>. Hover a depth to see the values.</p></div>')
    roll_rows = (_row(_mark(charts.ROLLING_LINE), texts.NAME_ROLL,
                      "keeps updating the correction as more of the well is drilled", tip("rolling"))
                 + _row(_mark(charts.TRAILING_LINE), texts.NAME_TM, "average of the actual ROP just above the bit",
                        tip("trailing_mean")))
    needs = "" if rl_ok else '<p class="cg-small">Needs actual ROP in the file.</p>'
    box4 = ('<div class="cg-box"><p class="cg-h"><span class="cg-n">4</span>Extra layers (switch on above)</p>'
            f'<div class="cg-layer rl"><p class="cg-lh">{_E(texts.ROLLING_TOGGLE.removeprefix("Show ").capitalize())}'
            '<span class="cg-badge"><span class="off">OFF</span><span class="on">ON</span></span></p>'
            f'<ul>{roll_rows}</ul>{needs}</div>'
            f'<div class="cg-layer why"><p class="cg-lh">Input effects (SHAP){tip("shap")}'
            '<span class="cg-badge"><span class="off">OFF</span><span class="on">ON</span></span></p>'
            '<p class="cg-small">Shows the 3 inputs that moved the prediction most. <b>Right of 0</b> pushes ROP up, '
            '<b>left of 0</b> pushes it down.</p></div></div>')
    if replay:
        box4 = ('<div class="cg-box"><p class="cg-h"><span class="cg-n">4</span>While drilling (B)</p>'
                f'<ul>{roll_rows}</ul><p class="cg-small">Shown with “{_E(texts.METHOD_B)}” or “Compare A and B” '
                'above, on the drilled depths only (they need measured ROP).</p>' + needs + '</div>')
    replay = (f'<p class="cg-replay"><b>Replay page only:</b> {_mark(dict(_zs_mark(), strokeOpacity=charts.BELOW_BIT_OPACITY))} a lighter line '
              'below the bit means that depth is not drilled yet.</p>')
    # the entries sit in a display:contents wrapper, so Replay can swap them for the chosen method (C-32)
    return ('<details class="cg" id="pw-guide"><summary><span class="cg-keyl">Key</span><span class="cg-keys" '
            'style="display:contents">' + key + '</span>'
            + '<span class="cg-btn"><span class="closed">How to read this chart</span><span class="open">Hide guide'
              '</span></span></summary>'
            '<div class="cg-body"><p class="cg-lead"><b>How to read this chart</b><span>Depth runs down. ROP (m/h) '
            'runs across. Each box below always stays in the same place.</span></p>'
            f'<div class="cg-grid">{box1}{box2}{box3}{box4}</div>{replay}</div></details>')


ACCENT = "#1F3A5F"
CSS = f"""<style>
/* UAT C-10: the chart key row and the "How to read this chart" guide (ui/chart_guide.py) */
details.cg {{ background: #F5F7FA; border: 1px solid #E4E7EC; border-radius: 10px; margin: 4px 0 8px; }}
details.cg > summary {{ list-style: none; display: flex; flex-wrap: wrap; align-items: center; gap: 6px 18px;
  padding: 8px 12px; cursor: pointer; font-size: 13px; line-height: 18px; color: #17233D; }}
details.cg > summary::-webkit-details-marker {{ display: none; }}
details.cg > summary:focus-visible {{ outline: 2px solid {ACCENT}; outline-offset: 2px; border-radius: 10px; }}
.cg-keyl {{ font-size: 11px; font-weight: 600; letter-spacing: .06em; text-transform: uppercase; color: #525B6B; }}
.cg-k {{ display: inline-flex; align-items: center; gap: 6px; }}
.cg-sw {{ display: inline-block; flex: none; vertical-align: middle; }}
.cg-btn {{ margin-left: auto; border: 1px solid #D0D5DD; background: #FFFFFF; border-radius: 8px; padding: 4px 12px;
  font-weight: 600; color: {ACCENT}; }}
details.cg > summary:hover .cg-btn {{ border-color: {ACCENT}; }}
.cg-btn .open, details.cg[open] .cg-btn .closed {{ display: none; }}
details.cg[open] .cg-btn .open {{ display: inline; }}
.cg-q {{ display: inline-flex; align-items: center; justify-content: center; width: 15px; height: 15px; margin-left: 4px;
  border: 1px solid #8695A8; border-radius: 50%; font-size: 10px; line-height: 1; color: #525B6B; cursor: help;
  font-weight: 600; }}
.cg-q:focus-visible {{ outline: 2px solid {ACCENT}; outline-offset: 1px; }}
.cg-body {{ padding: 4px 12px 12px; }}
.cg-lead {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 4px 16px; margin: 4px 0 10px;
  font-size: 14px; }}
.cg-lead span {{ font-size: 12px; color: #525B6B; }}
.cg-grid {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 12px; }}
.cg-box {{ background: #FFFFFF; border: 1px solid #E4E7EC; border-radius: 8px; padding: 10px 12px; }}
.cg-h {{ display: flex; align-items: center; gap: 8px; margin: 0 0 6px; font-size: 13px; font-weight: 600;
  color: #17233D; }}
.cg-n {{ display: inline-flex; align-items: center; justify-content: center; width: 20px; height: 20px;
  border-radius: 50%; background: {ACCENT}; color: #FFFFFF; font-size: 12px; }}
.cg-box ul {{ list-style: none; margin: 0; padding: 0; }}
.cg-box li {{ display: flex; gap: 8px; align-items: flex-start; margin: 0 0 4px; font-size: 12.5px; line-height: 17px;
  color: #344054; }}
.cg-swc {{ flex: none; width: 28px; padding-top: 2px; }}
.cg-warn {{ margin: 8px 0 0; padding: 6px 8px; border-radius: 6px; background: #FBEBDD; color: #8A3B00;
  font-size: 12.5px; line-height: 17px; }}
.cg-layer {{ border: 1px solid #E4E7EC; border-radius: 6px; padding: 6px 8px; margin: 0 0 8px; }}
.cg-layer:last-child {{ margin-bottom: 0; }}
.cg-lh {{ display: flex; align-items: center; margin: 0 0 4px; font-size: 12.5px; font-weight: 600; color: #17233D; }}
.cg-badge {{ margin-left: auto; font-size: 10.5px; font-weight: 700; letter-spacing: .04em; border-radius: 999px;
  padding: 1px 8px; background: #ECEEF1; color: #525B6B; }}
.cg-badge .on {{ display: none; }}
html[data-pw-r="1"] .cg-layer.rl .cg-badge, html[data-pw-w="1"] .cg-layer.why .cg-badge {{ background: #E3F1EA;
  color: #1E6B4A; }}
html[data-pw-r="1"] .cg-layer.rl .cg-badge .off, html[data-pw-w="1"] .cg-layer.why .cg-badge .off {{ display: none; }}
html[data-pw-r="1"] .cg-layer.rl .cg-badge .on, html[data-pw-w="1"] .cg-layer.why .cg-badge .on {{ display: inline; }}
.cg-small {{ margin: 0; font-size: 12px; line-height: 17px; color: #525B6B; }}
.cg-replay {{ margin: 10px 0 0; font-size: 12px; color: #525B6B; display: flex; align-items: center; gap: 6px;
  flex-wrap: wrap; }}
/* Streamlit's Markdown sets p / li sizes: the guide keeps its own */
details.cg p, details.cg li {{ font-size: 12.5px !important; line-height: 17px !important; }}
details.cg p.cg-h, details.cg p.cg-lead {{ font-size: 13.5px !important; margin-bottom: 6px !important; }}
details.cg p.cg-lead span {{ font-size: 12px !important; }}
details.cg p.cg-lh {{ font-size: 12.5px !important; margin-bottom: 4px !important; }}
details.cg .cg-small, details.cg .cg-replay {{ color: #525B6B !important; }}
@media screen and (max-width: 900px) {{ .cg-grid {{ grid-template-columns: minmax(0, 1fr); }} .cg-btn {{ margin-left: 0; }} }}
@media print {{ details.cg {{ break-inside: avoid; }} }}
</style>"""
