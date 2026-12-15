"""Predict well page styling only. Injected by app_pages/predict_well.py, so the rules exist
only while that page is on screen. Palette and card look are the Home page's (ui/home_style.py). Class names use
the "pw-" prefix and new container keys "pw_"; the shared cards (st-key-card_*) and section titles are restyled
here for this page only."""
from urllib.parse import quote

from core.charts import ERROR_BAR, RELI_INSIDE, TOKENS, error_bar_border
from ui.home_style import CARD, GREEN, GREY, NAVY, ACCENT, PAGE

# Reliability bar: "inside the typical range" solid green, "outside" solid red (the colour of the chart's Out strip)
OUT_HATCH = TOKENS["light"]["out_hatch"]
INSIDE = RELI_INSIDE

SHADOW = "0 0 0 1px #E4E7EC, 0 1px 2px rgba(16, 24, 40, .05)"

_SVG = ('<svg xmlns="http://www.w3.org/2000/svg" width="{s}" height="{s}" viewBox="0 0 24 24" fill="none" '
        'stroke="{c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true" '
        'focusable="false">{p}</svg>')
ICONS = {
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="M17 8l-5-5-5 5"/><path d="M12 3v12"/>',
    "play": '<circle cx="12" cy="12" r="9"/><path d="M10 8.5v7l6-3.5z"/>',
    "info": '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/>',
    "table": '<rect x="3" y="4" width="18" height="16" rx="2"/><path d="M3 10h18M9 4v16"/>',
    "image": '<rect x="3" y="4" width="18" height="16" rx="2"/><circle cx="9" cy="10" r="2"/>'
             '<path d="m21 17-5-5-9 8"/>',
    "vector": '<path d="M4 20 20 4"/><circle cx="4" cy="20" r="2"/><circle cx="20" cy="4" r="2"/>'
              '<path d="M4 8V4h4M20 16v4h-4"/>',
    "report": '<path d="M14 3H7a2 2 0 0 0-2 2v14a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V8z"/><path d="M14 3v5h5"/>'
              '<path d="M9 13h6M9 17h6"/>',
}


def _err_bar_css():
    """The "Which prediction was closest?" bars of Predict well (pwerr_0..2) and History (pwerr_h0..2): fill and
    outline of each prediction from charts.ERROR_BAR, so they match the ROP track legend."""
    out = []
    for i, k in enumerate(("zero_shot", "adapted", "early_mean", "rolling", "trailing_mean")):
        sel = (f'[class*="st-key-pwerr_{i}"] [data-testid="stMetricValue"]::before, '
               f'[class*="st-key-pwerr_h{i}"] [data-testid="stMetricValue"]::before')
        out.append(f"{sel} {{ background: {ERROR_BAR[k]['fill']}; border: {error_bar_border(k)}; }}")
    return "\n".join(out)


def icon(name, size=22, color="currentColor"):
    return _SVG.format(s=size, c=color, p=ICONS[name])


def _url(name, color):
    return f'url("data:image/svg+xml,{quote(icon(name, 28, color))}")'


CSS = f"""<style>
[data-testid="stApp"] {{ background: {PAGE} !important; }}
[data-testid="stMain"] .block-container {{ max-width: 1240px; }}
[data-testid="stMain"] [data-testid="stMarkdownContainer"] p, [data-testid="stMain"] li {{ font-size: 15px; line-height: 23px; }}
[data-testid="stMain"] [data-testid="stCaptionContainer"], [data-testid="stMain"] [data-testid="stCaptionContainer"] p {{
  font-size: 15px !important; line-height: 22px !important; }}
[data-testid="stMain"] [data-testid="stCaptionContainer"] * {{ color: {GREY} !important; }}

/* ---------- cards: the Home look for every card on this page */
[data-testid="stMain"] [class*="st-key-card_"], [data-testid="stMain"] [class*="st-key-pwc_"] {{
  background: {CARD} !important; border: none !important; border-radius: 14px !important; box-shadow: {SHADOW};
  padding: 20px 22px !important; }}
[data-testid="stMain"] [data-testid="stExpander"] details {{ background: {CARD}; border: none; border-radius: 12px;
  box-shadow: {SHADOW}; }}
[data-testid="stMain"] [data-testid="stExpander"] summary p {{ font-weight: 600; color: {NAVY}; }}
.pw-card-t {{ font-size: 18px !important; line-height: 26px !important; font-weight: 600; color: {NAVY}; margin: 0 0 4px !important; }}
.pw-card-t svg {{ vertical-align: -4px; margin-right: 4px; }}
.pw-note {{ font-size: 15px !important; line-height: 22px !important; color: {GREY}; margin: 8px 0 0 !important; }}

/* ---------- hero + step indicator */
.st-key-pw_hero {{ background: linear-gradient(135deg, #FFFFFF 0%, #F0F4F8 100%); border-radius: 16px;
  padding: 28px 32px 22px !important; box-shadow: {SHADOW}; }}
.st-key-pw_hero h1 {{ font-size: 36px !important; line-height: 44px !important; color: {NAVY} !important; padding-bottom: 0 !important; }}
.st-key-pw_hero h1::after {{ background: {ACCENT} !important; width: 56px !important; }}
.st-key-pw_hero h1 [data-testid="stHeaderActionElements"] {{ display: none !important; }}
.pw-lead {{ font-size: 19px !important; line-height: 28px !important; color: {NAVY}; margin: 4px 0 16px !important; }}
/* Compact chips, so the five steps fit on one line beside the illustration at
   1366 px; where they must wrap (narrower screens) the arrows are hidden, so no line ends with an arrow */
.pw-steps {{ display: flex; flex-wrap: wrap; align-items: center; gap: 6px 0; list-style: none; margin: 0 !important; padding: 0 !important; }}
.pw-steps li {{ display: inline-flex; align-items: center; gap: 3px; margin: 0 !important; padding: 0; white-space: nowrap; }}
.pw-steps .chip {{ display: inline-flex; align-items: center; gap: 5px; padding: 4px 9px 4px 4px;
  border-radius: 999px; font-size: 14px; line-height: 20px; color: {GREY}; background: rgba(255, 255, 255, .7); white-space: nowrap; }}
.pw-steps .chip .n {{ display: inline-flex; align-items: center; justify-content: center; width: 20px; height: 20px;
  border-radius: 50%; font-size: 12px; font-weight: 600; background: #E4E7EC; color: {NAVY}; }}
.pw-steps .chip.done {{ color: {NAVY}; }}
.pw-steps .chip.done .n {{ background: #EAF0F7; color: {ACCENT}; }}
.pw-steps .chip.cur {{ background: {ACCENT}; color: #FFFFFF; font-weight: 600; box-shadow: 0 2px 8px rgba(31, 58, 95, .28); }}
.pw-steps .chip.cur .n {{ background: #FFFFFF; color: {ACCENT}; }}
.pw-steps .arr {{ padding: 0 3px 0 0; color: #8A93A3; font-size: 13px; }}
@media screen and (max-width: 1320px) {{ .pw-steps {{ gap: 6px; }} .pw-steps .arr {{ display: none; }} }}

/* ---------- numbered section titles: Home heading style, accent number */
[data-testid="stMain"] h3.rop-section {{ font-size: 22px !important; line-height: 30px !important; color: {NAVY} !important;
  margin: 24px 0 2px !important; }}
[data-testid="stMain"] h3.rop-section .rop-num {{ background: {ACCENT} !important; color: #FFFFFF !important; }}

/* ---------- the source radio as two large selectable cards */
.st-key-pw_src [data-testid="stElementContainer"], .st-key-pw_src [data-testid="stRadio"] {{ width: 100% !important; }}
.st-key-pw_src [role="radiogroup"] {{ display: grid !important; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 16px; width: 100%; }}
.st-key-pw_src [role="radiogroup"] > div {{ position: relative; display: flex !important; flex-direction: column; align-items: flex-start; margin: 0 !important;
  padding: 20px 22px 20px 78px !important; min-height: 92px; background: {CARD}; border-radius: 14px; box-shadow: {SHADOW};
  border: 2px solid transparent; cursor: pointer; transition: border-color .15s ease, transform .15s ease, box-shadow .15s ease; }}
.st-key-pw_src [role="radiogroup"] > div:hover {{ transform: translateY(-2px);
  box-shadow: 0 0 0 1px #E4E7EC, 0 4px 10px rgba(23, 35, 61, .10), 0 12px 28px rgba(23, 35, 61, .08); }}
.st-key-pw_src [role="radiogroup"] > div:has(input:checked) {{ border-color: {ACCENT}; background: #F5F8FC; }}
.st-key-pw_src [role="radiogroup"] > div::before {{ content: ""; position: absolute; left: 20px; top: 20px; width: 44px;
  height: 44px; border-radius: 12px; background: #EAF0F7 center / 26px 26px no-repeat; }}
.st-key-pw_src [role="radiogroup"] > div:nth-of-type(1)::before {{ background-image: {_url("upload", ACCENT)}; }}
.st-key-pw_src [role="radiogroup"] > div:nth-of-type(2)::before {{ background-image: {_url("play", ACCENT)}; }}
.st-key-pw_src [role="radiogroup"] > div label [data-testid="stMarkdownContainer"] p {{ font-size: 18px !important;
  line-height: 26px !important; font-weight: 600; color: {NAVY}; }}
.st-key-pw_src [role="radiogroup"] > div [data-testid="stCaptionContainer"] p {{ font-size: 15px !important; }}
.st-key-pw_src [role="radiogroup"] > div label[data-testid="stRadioOption"]::after {{ content: ""; position: absolute; inset: 0; border-radius: 14px; }}
.st-key-pw_src [role="radiogroup"] > div [data-testid="stRadioCaption"] {{ padding-left: 0 !important; margin-left: 28px; }}
.st-key-pw_src [data-testid="stWidgetLabel"] {{ position: absolute !important; width: 1px; height: 1px; overflow: hidden;
  clip: rect(0 0 0 0); white-space: nowrap; }}
.st-key-pw_tpl button {{ border-radius: 10px !important; border: 1.5px solid {NAVY} !important; color: {NAVY} !important;
  background: #FFFFFF !important; min-height: 38px; }}
.st-key-pw_tpl button p {{ font-size: 15px !important; font-weight: 600 !important; }}
.st-key-pw_tpl button:hover {{ background: {NAVY} !important; }}
.st-key-pw_tpl button:hover p, .st-key-pw_tpl button:hover [data-testid="stIconMaterial"] {{ color: #FFFFFF !important; }}
.pw-info {{ display: flex; gap: 8px; align-items: flex-start; margin: 10px 0 0 !important; color: {GREY}; }}
.pw-info svg {{ flex: none; margin-top: 2px; color: {NAVY}; }}
.pw-info span {{ font-size: 15px; line-height: 22px; }}

/* ---------- chips - always in normal flow below the column-mapping table*/
.st-key-pwc_check {{ position: relative !important; top: auto !important; z-index: auto !important; clear: both;
  margin-top: 16px !important; transform: none !important; }}
.pw-chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 0 !important; }}
.pw-chip {{ display: inline-flex; align-items: center; padding: 6px 14px; border-radius: 999px; font-size: 15px;
  line-height: 20px; font-weight: 600; background: #ECEEF1; color: {NAVY}; }}
.pw-chip.ok {{ background: #E3EFE8; color: {GREEN}; }}
.pw-chip.warn {{ background: #FBF0DC; color: #8A5A0B; }}
.pw-chip.fill {{ background: #ECEEF1; color: #3B4558; }}
.pw-chip.err {{ background: #FDECEA; color: #8E1B1B; }}

/* ---------- headline */
.st-key-pwc_head {{ border-left: 5px solid {ACCENT} !important; }}
.pw-eyebrow {{ font-size: 13px !important; line-height: 18px !important; font-weight: 600; letter-spacing: .06em;
  text-transform: uppercase; color: {GREY}; margin: 0 0 6px !important; }}
.pw-headline {{ font-size: 21px !important; line-height: 30px !important; font-weight: 600; color: {NAVY}; margin: 0 0 8px !important; }}
.pw-summary {{ font-size: 15px !important; line-height: 23px !important; color: #3B4558; margin: 0 !important; }}

/* ---------- error comparison - each st.metric becomes one bar row (label | bar + value) */
[class*="st-key-pwerr_"] [data-testid="stMetric"] > div {{ display: grid !important; grid-template-columns: 220px minmax(0, 1fr);
  align-items: center; column-gap: 16px; padding: 6px 0; }}
[class*="st-key-pwerr_"] [data-testid="stMetricLabel"] {{ margin: 0 !important; }}
[class*="st-key-pwerr_"] [data-testid="stMetricLabel"] p {{ font-size: 15px !important; color: {NAVY} !important; font-weight: 600; }}
[class*="st-key-pwerr_"] [data-testid="stMetricValue"] {{ display: flex !important; align-items: center; gap: 10px;
  font-size: 18px !important; line-height: 26px !important; font-weight: 600; color: {NAVY}; }}
[class*="st-key-pwerr_"] [data-testid="stMetricValue"] > div {{ flex: none; white-space: nowrap; }}
[class*="st-key-pwerr_"] [data-testid="stMetricValue"]::before {{ content: ""; flex: none; height: 22px; border-radius: 6px;
  width: calc(var(--w, 0%) * 0.62); background: #B8C2D0; box-sizing: border-box; }}
/* One meaning = one colour on the whole page: each bar is solid in its prediction's ROP track colour
   (charts.ERROR_BAR = the track legend). The lowest error gets only the "✓ Best" label, never a different fill. */
{_err_bar_css()}
[class*="st-key-pwerr_"][class*="_na"] [data-testid="stMetricValue"]::before {{ border: 0; }}
[class*="st-key-pwerr_"] [data-testid="stMetricValue"] p {{ font-size: 18px !important; line-height: 26px !important; white-space: nowrap; }}
[class*="st-key-pwerr_"] [data-testid="stMetricValue"] p::after {{ white-space: pre; content: " m/h"; font-size: 14px; font-weight: 400; color: {GREY}; }}
[class*="st-key-pwerr_"][class*="_best"] [data-testid="stMetricValue"] p::after {{ content: " m/h  ✓ Best"; color: {NAVY}; font-weight: 600; }}
[class*="st-key-pwerr_"][class*="_na"] [data-testid="stMetricValue"] p::after {{ content: ""; }}

/* ---------- reliability */
.st-key-pw_inside [data-testid="stMetricValue"] {{ flex-direction: row !important; align-items: baseline; gap: 4px; font-size: 34px !important; line-height: 40px !important; color: {NAVY}; }}
.st-key-pw_inside [data-testid="stMetricValue"] p {{ font-size: 34px !important; line-height: 40px !important; color: {NAVY} !important; }}
.st-key-pw_inside [data-testid="stMetricValue"] p::after {{ content: " %"; font-size: 18px; color: {NAVY}; }}
.st-key-pw_inside [data-testid="stMetricLabel"] p {{ font-size: 15px !important; color: {NAVY} !important; font-weight: 600; }}
.pw-rel {{ display: flex; height: 18px; border-radius: 4px; overflow: hidden; margin: 8px 0 6px; background: #ECEEF1; }}
.pw-rel .in {{ background: {INSIDE}; }}
.pw-rel .out {{ background: {OUT_HATCH}; }}
.pw-rel-leg {{ display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; font-size: 15px; color: {NAVY}; margin: 0 0 6px !important; }}
.pw-rel-leg .sw {{ display: inline-block; width: 14px; height: 14px; border-radius: 2px; margin-right: 6px; vertical-align: -2px; box-sizing: border-box; }}
.pw-rel-leg .sw.in {{ background: {INSIDE}; border: 1px solid #AEB6C2; }}
.pw-rel-leg .sw.out {{ background: {OUT_HATCH}; border: 1px solid {OUT_HATCH}; }}
.st-key-pw_filled [data-testid="stMetric"] > div {{ display: flex !important; flex-direction: row; gap: 8px; align-items: center; }}
.st-key-pw_filled [data-testid="stMetric"] {{ display: inline-flex !important; align-items: center; gap: 8px; padding: 4px 12px;
  border-radius: 999px; background: #ECEEF1; }}
.st-key-pw_filled [data-testid="stMetricLabel"] {{ margin: 0 !important; min-height: 0 !important; }}
.st-key-pw_filled [data-testid="stMetricLabel"] p, .st-key-pw_filled [data-testid="stMetricValue"],
.st-key-pw_filled [data-testid="stMetricValue"] * {{ font-size: 14px !important; line-height: 20px !important; color: #3B4558 !important; font-weight: 600; }}

/* ---------- section 1: sub-heading of the mapping table, template line */
.pw-sub {{ font-size: 16px !important; font-weight: 600; color: {NAVY}; margin: 8px 0 0 !important; }}
.st-key-pw_tplrow {{ flex-wrap: wrap; row-gap: 8px; }}
.st-key-pw_tplrow .pw-info {{ margin: 0 !important; }}
.st-key-pw_tplrow > [data-testid="stElementContainer"]:has(.pw-info) {{ flex: 1 1 360px; }}

/* ---------- section 3: one card = the toolbar, the chart's Show / Smooth line, the chart */
.st-key-pwc_explore {{ padding: 10px 18px 16px !important; gap: 0 !important; }}
.st-key-pwc_explore [data-testid="stLayoutWrapper"]:has(> [class*="st-key-sensor_"]) {{ margin-bottom: 0 !important; }}
.st-key-pw_controls {{ flex-wrap: wrap; row-gap: 6px; padding: 2px 0 6px; border-bottom: 1px solid #E3E7ED; }}
.st-key-pw_controls > * {{ width: auto !important; flex: none !important; }}
.st-key-pw_controls [data-testid="stCheckbox"] label p {{ font-size: 15px !important; font-weight: 600; color: {NAVY}; }}
.pw-tb-l {{ font-size: 15px !important; font-weight: 600; color: {NAVY}; margin: 0 !important; white-space: nowrap; }}
.st-key-pw_tw [data-testid="stElementContainer"], .st-key-pw_tw [data-testid="stMarkdown"] {{ margin: 0 !important; }}
.st-key-pw_tw [data-testid="stMarkdownContainer"] {{ display: flex; align-items: center; min-height: 38px; }}
/* Results: the two cards of a row end on one line (no empty gap under the shorter one) */
[data-testid="stColumn"]:has(.st-key-pwc_err) > [data-testid="stVerticalBlock"],
[data-testid="stColumn"]:has(.st-key-pwc_rel) > [data-testid="stVerticalBlock"] {{ height: 100%; }}
[data-testid="stColumn"]:has(.st-key-pwc_err) > [data-testid="stVerticalBlock"] > *:has(.st-key-pwc_err),
[data-testid="stColumn"]:has(.st-key-pwc_rel) > [data-testid="stVerticalBlock"] > *:has(.st-key-pwc_rel) {{ flex: 1 1 auto; }}
.st-key-pwc_err, .st-key-pwc_rel {{ height: 100%; }}
/* Explain one depth: a short depth box */
.st-key-card_pw_why [data-testid="stTextInput"] {{ max-width: 280px; }}
.st-key-pw_controls [data-testid="stButton"] {{ margin-left: auto; }}

/* ---------- why */
/* Section 4-5 is not greyed out while it reruns; the old content stays as it is */
.st-key-pw_explore [data-testid="stElementContainer"][data-stale="true"] {{ opacity: 1 !important; transition: none !important; }}
/* The track views opened for this file share one grid cell; all but the shown one are
   hidden with visibility and zero height (never display: none), so a hidden view keeps its width and the browser
   keeps its drawn chart (no new layout or drawing when it is shown again). which view is shown is set in
   the browser (SWITCH_CSS below) */
.st-key-track_view {{ display: grid !important; grid-template-columns: minmax(0, 1fr); }}
.st-key-track_view > * {{ grid-area: 1 / 1; }}
/* the same for the two states of "Input effects at one depth" (section 4) */
/* The Why selector and smoothing switch are Vega parameter inputs of the chart, drawn above it */
.st-key-track_view .vega-embed {{ display: flex !important; flex-direction: column; }}
.st-key-track_view .vega-bindings {{ order: -1; display: flex !important; flex-wrap: wrap; align-items: center;
  gap: 8px 32px; padding: 8px 0 10px !important; margin: 0 0 6px !important; color: {NAVY};
  border-bottom: 1px solid #E3E7ED;
  font-family: "IBM Plex Sans", "Segoe UI", system-ui, Arial, sans-serif !important; font-size: 16px !important; }}
.st-key-track_view .vega-bind {{ display: flex !important; align-items: center; gap: 4px; margin: 0 !important; padding: 0 !important; }}
.st-key-track_view .vega-bind * {{ font-size: 15px !important; font-family: inherit !important; color: {NAVY}; }}
.st-key-track_view .vega-bind label {{ display: inline-flex !important; align-items: center; gap: 6px; cursor: pointer; margin: 0 16px 0 0 !important; }}
.st-key-track_view .vega-bind-name {{ font-weight: 600 !important; width: auto !important; min-width: 0 !important; margin: 0 10px 0 0 !important; }}
.st-key-track_view .vega-bind input {{ accent-color: {NAVY}; width: 18px !important; height: 18px !important; margin: 0 2px 0 0 !important; cursor: pointer; }}
.st-key-track_view .vega-bind input:focus-visible {{ outline: 2px solid {NAVY}; outline-offset: 2px; }}
/* Why track header above the track view (title, legend, average-effect bars) */
.pw-why-title {{ font-size: 18px !important; line-height: 26px !important; font-weight: 600; color: {NAVY}; margin: 4px 0 0 !important; }}
.pw-why-sub {{ font-size: 15px !important; font-weight: 600; color: {NAVY}; margin: 4px 0 0 !important; }}

/* ---------- section 5: download cards - one grid: 4 equal-height cards in a row, 2 x 2 below 1100 px */
.st-key-pw_dl {{ display: grid !important; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 16px !important; align-items: stretch; }}
.st-key-pw_dl > * {{ width: auto !important; min-width: 0; display: flex !important; }}
.st-key-pw_dl > * > [class*="st-key-card_pw_dl_"] {{ flex: 1 1 auto; height: auto !important; }}
.st-key-pw_dl [class*="st-key-pw_dl_btns_"] {{ margin-top: auto; }}
.pw-dl-ico {{ display: inline-flex; align-items: center; justify-content: center; width: 44px; height: 44px; border-radius: 12px;
  background: #EAF0F7; color: {ACCENT}; margin-bottom: 8px; }}
.pw-dl-t {{ display: flex; flex-wrap: nowrap; align-items: center; gap: 8px; font-size: 17px !important; line-height: 24px !important;
  font-weight: 600; color: {NAVY}; margin: 0 0 2px !important; }}
.pw-dl-t .t {{ white-space: nowrap; }}
.pw-dl-t .b {{ flex: none; white-space: nowrap; font-size: 12px; line-height: 16px; font-weight: 600; padding: 2px 8px;
  border-radius: 999px; background: #ECEEF1; }}
.pw-dl-d {{ font-size: 15px !important; line-height: 22px !important; color: {GREY}; margin: 0 0 10px !important; }}

@media (max-width: 1100px) {{
  .st-key-pw_dl {{ grid-template-columns: minmax(0, 1fr); }}
}}
/* consistent spacing: the zero-height sensor and style-only elements take no gap */
[data-testid="stMain"] [data-testid="stLayoutWrapper"]:has(> [class*="st-key-sensor_"]),
[data-testid="stMain"] [data-testid="stElementContainer"]:has(> [data-testid="stHtml"] > style:only-child) {{
  margin-bottom: -1rem; }}
@media (max-width: 900px) {{
  .st-key-pw_src [role="radiogroup"] {{ grid-template-columns: minmax(0, 1fr); }}
  [class*="st-key-pwerr_"] [data-testid="stMetric"] > div {{ grid-template-columns: minmax(0, 1fr); row-gap: 4px; }}
  .st-key-pw_hero {{ padding: 22px 18px 18px !important; }}
}}
@media (prefers-reduced-motion: reduce) {{
  .st-key-pw_src [role="radiogroup"] > div {{ transition: none; }}
  .st-key-pw_src [role="radiogroup"] > div:hover {{ transform: none; }}
}}
/* C-15: How the prediction is adjusted - two cards side by side */
.pw-sub-d {{ font-size: 14px !important; color: {GREY}; margin: 0 0 6px !important; }}
.pw-ab-top {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 6px 10px; }}
.pw-ab-top .pw-card-t {{ margin: 0 !important; }}
.pw-ab-badge {{ font-size: 12.5px; font-weight: 600; padding: 2px 10px; border-radius: 999px; white-space: nowrap; }}
.pw-ab-badge.a {{ background: #E6F1F8; color: #005A8C; }}
.pw-ab-badge.b {{ background: #E3F4EE; color: #00684B; }}
.pw-ab-f {{ margin: 10px 0 8px; padding: 10px 12px; border-radius: 10px; background: #F5F7FA; }}
.pw-ab-f p {{ margin: 0 !important; }}
.pw-ab-f .f {{ font-size: 16px !important; line-height: 24px !important; color: {NAVY}; }}
.pw-ab-f .f b {{ font-variant-numeric: tabular-nums; }}
.pw-ab-f .d {{ font-size: 13px !important; line-height: 19px !important; color: {GREY}; margin-top: 4px !important; }}
.pw-ab-k {{ font-size: 12.5px !important; color: {GREY}; margin: 4px 0 4px !important; }}
.pw-ab-bars {{ display: grid; gap: 5px; margin-bottom: 8px; }}
.pw-ab-row {{ display: grid; grid-template-columns: 104px minmax(0, 1fr) 52px; align-items: center; gap: 8px;
  font-size: 13.5px; color: {NAVY}; }}
.pw-ab-row.b {{ font-weight: 600; }}
.pw-ab-row .bar {{ height: 10px; border-radius: 5px; background: #EEF1F5; overflow: hidden; }}
.pw-ab-row .bar i {{ display: block; height: 100%; border-radius: 5px; }}
.pw-ab-row .v {{ text-align: right; font-variant-numeric: tabular-nums; }}
.pw-ab-cav {{ margin: 4px 0 6px !important; padding: 8px 12px; border-radius: 8px; background: #FFF4E0;
  border-left: 4px solid #B26B00; font-size: 13.5px !important; line-height: 20px !important; color: #5C3B00; }}
/* C-13 / C-14: Explain one depth - quick buttons, sentence, waterfall key, three cards */
.pw-jump {{ margin: 0 0 8px !important; font-size: 13px; color: {GREY}; white-space: normal; }}
.pw-why-s {{ margin: 10px 0 8px !important; padding: 10px 12px; border-radius: 10px; background: #F5F7FA;
  font-size: 14px !important; line-height: 21px !important; color: {NAVY}; }}
.pw-wf-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: baseline; gap: 4px 16px; }}
.pw-wf-key {{ display: flex; gap: 14px; flex-wrap: wrap; margin: 0 !important; font-size: 12.5px; color: {GREY}; }}
.pw-wf-key i {{ display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin-right: 5px;
  vertical-align: -1px; }}
.pw-wf-key i.tick {{ width: 3px; height: 13px; border-radius: 0; background: #17233D; }}
.pw-wf-cards {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 12px; margin: 6px 0 4px; }}
.pw-wf-card {{ border: 1px solid #E4E7EC; border-radius: 10px; padding: 10px 12px; background: #FFFFFF; }}
.pw-wf-card.sel {{ border: 2px solid #2B6CB0; }}
.pw-wf-card p {{ margin: 0 !important; }}
.pw-wf-card .k {{ font-size: 12.5px !important; line-height: 17px !important; color: {GREY}; }}
.pw-wf-card .v {{ font-size: 22px !important; line-height: 30px !important; font-weight: 600; color: {NAVY};
  font-variant-numeric: tabular-nums; }}
.pw-wf-card .v small {{ font-size: 13px; font-weight: 400; color: {GREY}; }}
.pw-wf-card .s {{ font-size: 12.5px !important; line-height: 17px !important; color: {GREY}; }}
.pw-wf-card.sel .s {{ color: #2B6CB0; font-weight: 600; }}
@media screen and (max-width: 900px) {{ .pw-wf-cards {{ grid-template-columns: minmax(0, 1fr); }} }}
/* C-56: the "N of M depths are outside the typical range" line above the chart */
.pw-outline {{ display: flex; align-items: center; gap: 8px; margin: 0 !important; font-size: 14px; color: #17233D; }}
.pw-outline .cg-q {{ display: inline-flex; align-items: center; justify-content: center; width: 15px; height: 15px;
  margin-left: 4px; border: 1px solid #8695A8; border-radius: 50%; font-size: 10px; line-height: 1; color: #525B6B;
  cursor: help; font-weight: 600; }}
.pw-outnow {{ margin-left: 8px; color: #8A3B00; font-weight: 600; }}
/* X-8: the "Show them" / "Next →" button on the same line as the text, both centred: Streamlit's -14px bottom margin
   on the markdown made its box 9 px tall, so the row centred that box and the text sat 6 px below the button's centre.
   A small gap under the row keeps the button off the chart key. */
.st-key-pw_outrow [data-testid="stMarkdownContainer"]:has(> .pw-outline) {{ margin-bottom: 0 !important; }}
.st-key-pw_outrow {{ margin-bottom: 6px; }}
/* C-5: "required" / "optional, filled when empty" as small grey text under the input name */
.pw-req {{ display: block; font-size: 12px; line-height: 16px; color: #525B6B; margin-top: 2px; }}
/* X-2: row check in the Status column (one part per line, the Valid / Typical caption smaller under it) and the summary
   line above the table; colours from .rop-msg-* (red = Not valid, amber = Outside typical range) */
[data-testid="stMarkdownContainer"] p.pw-mstat {{ font-size: 14px; line-height: 19px; margin: 0 0 2px; font-weight: 600; }}
.pw-mstat > span {{ display: block; font-size: inherit; }}
.pw-mstat .rop-msg-note {{ font-weight: 400; }}
[data-testid="stMarkdownContainer"] p.pw-mrange {{ font-size: 12px; line-height: 16px; color: #525B6B; margin: 0 0 6px; }}
.pw-msum {{ font-size: 14px; font-weight: 600; margin: 0 0 8px; }}
@media (forced-colors: active) {{
  .st-key-pw_src [role="radiogroup"] > div, [class*="st-key-pwc_"], .pw-chip {{ border: 1px solid CanvasText; }}
  .st-key-pw_src [role="radiogroup"] > div:has(input:checked) {{ border: 3px solid Highlight; }}
}}
</style>"""


# ---------------------------------------------------------------- the toggles of section 3 in the browser
# ui.common.view_switch sets on <html>: data-pw-i / data-pw-r / data-pw-w = the three switches (1 = on), and
# data-pw-v = "irw", the toggle state whose track view is on screen (no attribute yet: "000", the server's default).
# Everything that depends on the toggles follows these attributes here, so a click changes only CSS.
STATES = [f"{i}{r}{w}" for i in "01" for r in "01" for w in "01"]
_KEEP = ("height: 0 !important; max-height: 0 !important; min-height: 0 !important; overflow: hidden !important; "
         "pointer-events: none;")


def _on(test):
    """Selectors of <html> under which the shown view's state ("irw") passes test."""
    return [f'html[data-pw-v="{s}"]' for s in STATES if test(s)] + (["html:not([data-pw-v])"] if test("000") else [])


def _rule(test, targets, body):
    return ", ".join(f"{h} {t}" for h in _on(test) for t in targets) + " { " + body + " }"


def _kept_hidden(test, target):
    """A block with a chart: hidden but kept with its width (Streamlit's container styles set flex: 1 1 0%, which
    wins over height, and visibility on some inner elements: hence !important, max-height and the descendants)."""
    return _rule(test, [target], _KEEP) + "\n" + _rule(test, [target, target + " *"], "visibility: hidden !important;")


def _gone(test, target, wrapper=True):
    """A block without a chart, and its layout wrapper (no gap left behind). Exact class names only (no [class*=]
    selectors), so a change of the attribute restyles only these elements."""
    targets = [target] + ([f'[data-testid="stLayoutWrapper"]:has(> {target})'] if wrapper else [])
    return _rule(test, targets, "display: none !important;")


def _switch_on(toggle, attr):
    """Streamlit 1.65's own "on" look of a toggle (measured: the track in the primary colour, the thumb moved 14 px)."""
    track = f'html[data-pw-{attr}="1"] {toggle} [data-testid="stCheckbox"] label > div:first-of-type'  # not the card
    return (f"{track} {{ background-color: {ACCENT} !important; }}\n"
            f"{track} > div {{ transform: translateX(14px) !important; }}")


SWITCH_CSS = "\n".join(
    [_kept_hidden(lambda v, s=s: v != s, f".st-key-pw_view_{s}") for s in STATES]
    + [_kept_hidden(lambda v: v[2] == "0", ".st-key-pw_why_head"),  # the SHAP part under the chart (input effects)
       _rule(lambda v: v[2] == "0", [".st-key-pw_why_head"], "margin-bottom: -1rem;"),  # gives back its 1rem gap
       _gone(lambda v: v[1] == "0", ".st-key-pw_cav")]  # the honest caveat under the chart, with the rolling lines
    + [_gone(lambda v, rw=rw: v[1:] != rw, f".st-key-pw_dlv_{rw}_{kind}", wrapper=False)  # download buttons
       for rw in ("00", "01", "10", "11") for kind in ("png", "svg", "html")]
    + [_switch_on(".st-key-pw_inputs", "i"), _switch_on(".st-key-pw_rolling", "r"), _switch_on(".st-key-pw_shap", "w")])
CSS = CSS[:-len("</style>")] + SWITCH_CSS + "\n</style>"
